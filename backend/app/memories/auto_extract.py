"""Background memory extraction — the "ChatGPT memory" feature.

After every chat turn, this module gets called with the user's message and
the assistant's reply. It runs a *cheap* model (Gemini Flash via OpenRouter)
with a tightly-scoped JSON-only prompt to identify 0-N facts about the user
worth saving across sessions. Those facts go through the same `remember_fact`
dedup pipeline so duplicates of existing memories are absorbed instead of
appended.

Design choices:
  - Cheap model (Gemini Flash, ~$0.075/$0.30 per M tok). At ~250 in/50 out
    per call, this is ~$0.00004/turn.
  - JSON-only output, forced via system prompt + temperature 0.
  - Hard cap on output (`memory_auto_extract_max_facts`) — short responses
    are easier to parse, harder to abuse.
  - Heuristic skip rules in `should_extract()` filter ~40% of turns that are
    obviously not memory-worthy (questions, very short messages, errors).
  - Safe-fails to []: any parse error or network blip just means "no new
    memories this turn". The chat keeps working.

Public API: `extract_and_save(user_id, user_message, assistant_message)`
returns the list of `MemoryRecord`s that were newly created or updated.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from openai import AsyncOpenAI

from app.config import settings
from app.memories.schemas import MemoryRecord
from app.memories.service import list_memories, remember_fact

logger = logging.getLogger(__name__)


def _model_chain() -> list[str]:
    """Resolve the comma-separated model fallback chain from config."""
    raw = (settings.memory_auto_extract_models or "").strip()
    if not raw:
        return ["google/gemma-4-31b-it:free"]
    return [m.strip() for m in raw.split(",") if m.strip()]


# Token budget breakdown for the extraction prompt (Gemini Flash counts):
#   System + instructions ........ ~250 tok
#   Existing memories block ...... up to ~400 tok (8 memories * ~50 tok each)
#   User message ................. up to ~200 tok (we truncate to 800 chars)
#   Assistant message ............ up to ~400 tok (truncated to 1500 chars)
#   Output ....................... up to ~150 tok (3 facts * ~50 tok)
# Total per call: ~1400 tok in, ~150 tok out. Roughly $0.00015 per turn.
_USER_MSG_CHAR_LIMIT = 800
_ASSISTANT_MSG_CHAR_LIMIT = 1500
_EXISTING_MEMORIES_LIMIT = 8


# NOTE on string literals: the system prompt embeds literal JSON braces
# (e.g. `{"facts": []}`) as documentation for the model. Python's str.format
# misinterprets these as placeholders, so we build the prompt with simple
# concatenation + an f-string for the one templated value (max_facts).


def _system_prompt(max_facts: int) -> str:
    return (
        "You are a memory-extraction service. Given one chat turn (user message + "
        "assistant reply), identify ONLY stable, durable facts about the USER that "
        "would be useful for an AI assistant to remember in FUTURE conversations.\n\n"
        "Output JSON only, in this exact shape:\n"
        '  {"facts": ["fact 1", "fact 2"]}\n\n'
        "Each fact must:\n"
        "  - Be a short, self-contained sentence about the user (their preferences, "
        "role, goals, ongoing projects, name, location, constraints, tools they use, etc.)\n"
        "  - Be written in third person (\"The user prefers X\" or \"Their primary stack is Y\")\n"
        "  - NOT include trivia about a one-off question, transient session details, "
        "or anything that will obviously not matter next week\n"
        "  - NOT duplicate or rephrase a fact that's already in the \"Existing memories\" "
        "list below — return only NEW or CONTRADICTORY-MUST-UPDATE facts\n\n"
        'If nothing in this turn is worth remembering long-term, return {"facts": []}. '
        "That's the correct answer most of the time.\n\n"
        f"Hard cap: at most {max_facts} facts. Be conservative — quality over coverage."
    )


def _user_prompt(existing_block: str, user_message: str, assistant_message: str) -> str:
    return (
        "Existing memories (may be empty):\n"
        f"{existing_block}\n\n"
        "--- THIS TURN ---\n\n"
        "User said:\n"
        f"{user_message}\n\n"
        "Assistant replied:\n"
        f"{assistant_message}\n\n"
        "--- /THIS TURN ---\n\n"
        "Return JSON only. No commentary."
    )


_QUESTION_PREFIXES = (
    "what", "who", "when", "where", "why", "how", "which", "can you", "could you",
    "would you", "do you", "does", "is ", "are ", "should i", "?",
)


def should_extract(user_message: str, assistant_message: str) -> bool:
    """Fast pre-flight check — skip extraction when the turn is obviously
    not memory-worthy. Saves ~40% of extraction calls."""
    um = (user_message or "").strip()
    am = (assistant_message or "").strip()

    if len(um) < settings.memory_auto_extract_min_chars:
        return False
    if not am:
        return False
    # Don't extract from assistant errors / refusals.
    if am.startswith("⚠️") or "internal error" in am.lower()[:50]:
        return False

    low = um.lower()
    # If the user message looks like a pure question (no statement-style
    # content), it usually doesn't carry user facts. We still extract from
    # the assistant reply, but the assistant rarely volunteers user facts
    # without being prompted, so skip the call entirely.
    if low.endswith("?") and any(low.startswith(p) for p in _QUESTION_PREFIXES):
        # …unless the question contains a self-disclosure marker.
        if not re.search(r"\bi (am|'m|prefer|like|hate|use|work|study|need|want)\b", low):
            return False
    return True


def _format_existing(memories: list[MemoryRecord]) -> str:
    if not memories:
        return "(none yet)"
    return "\n".join(f"- {m.content}" for m in memories[:_EXISTING_MEMORIES_LIMIT])


def _truncate(text: str, limit: int) -> str:
    t = (text or "").strip()
    return t if len(t) <= limit else t[: limit - 1] + "…"


def _parse_facts(raw: str, max_facts: int) -> list[str]:
    """Tolerant JSON parser: handles ```json fences, bare JSON, and trailing
    commentary. Returns at most `max_facts` non-empty strings."""
    if not raw:
        return []
    # Strip markdown code fences if the model added them despite instructions.
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.S)
    if fence:
        cleaned = fence.group(1).strip()
    # Try to find the JSON object boundaries even if the model added prose.
    first = cleaned.find("{")
    last = cleaned.rfind("}")
    if first != -1 and last != -1 and last > first:
        cleaned = cleaned[first : last + 1]
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.info("auto-extract: model returned unparseable JSON: %s", raw[:200])
        return []

    facts = data.get("facts") if isinstance(data, dict) else None
    if not isinstance(facts, list):
        return []

    result: list[str] = []
    seen: set[str] = set()
    for item in facts:
        if not isinstance(item, str):
            continue
        f = item.strip()
        if not f:
            continue
        key = f.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(f)
        if len(result) >= max_facts:
            break
    return result


async def _call_extractor(
    *,
    user_message: str,
    assistant_message: str,
    existing: list[MemoryRecord],
    user_id: str | None = None,
    chat_id: str | None = None,
) -> list[str]:
    """Try each model in the configured chain until one yields parseable
    facts. Returns [] if every model in the chain fails. The chain is
    free-first → paid-last so most turns are zero-cost; the paid model only
    runs when the free tier rate-limits."""
    client = AsyncOpenAI(
        api_key=settings.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
    )

    system = _system_prompt(settings.memory_auto_extract_max_facts)
    user = _user_prompt(
        existing_block=_format_existing(existing),
        user_message=_truncate(user_message, _USER_MSG_CHAR_LIMIT),
        assistant_message=_truncate(assistant_message, _ASSISTANT_MSG_CHAR_LIMIT),
    )
    base_kwargs: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": 200,
        "temperature": 0.0,
        "extra_body": {"usage": {"include": True}},
    }

    last_exc: Exception | None = None
    for model_id in _model_chain():
        try:
            # `response_format` is supported by some OpenAI-compatible endpoints
            # but free Gemma routes through OpenRouter often 400 on it. Try
            # with the hint first, fall back to plain text if rejected.
            try:
                completion = await client.chat.completions.create(
                    model=model_id,
                    **base_kwargs,
                    response_format={"type": "json_object"},
                )
            except Exception:
                completion = await client.chat.completions.create(
                    model=model_id,
                    **base_kwargs,
                )
            # Bill the call regardless of whether the output parses. Free model
            # → $0, but the call count is informative for "how often does
            # auto-extract run" dashboards.
            try:
                from app.billing.logger import schedule_log_openrouter_response
                schedule_log_openrouter_response(
                    response=completion,
                    user_id=user_id,
                    model_id=model_id,
                    task_type="background:memory",
                    conversation_id=chat_id,
                )
            except Exception:
                pass
            raw = (completion.choices[0].message.content or "").strip()
            if not raw:
                logger.info("auto-extract: model %s returned empty content", model_id)
                continue
            parsed = _parse_facts(raw, settings.memory_auto_extract_max_facts)
            if parsed:
                logger.debug("auto-extract: model %s produced %d facts", model_id, len(parsed))
                return parsed
            # Empty list is a valid "nothing to remember" answer. Trust it
            # only when the model returned something parseable (so we don't
            # confuse "no JSON output" with "empty facts list").
            if raw.startswith("{") and '"facts"' in raw:
                return []
            # Otherwise fall through to the next model.
            logger.info("auto-extract: model %s output not usable: %s", model_id, raw[:120])
        except Exception as exc:
            last_exc = exc
            logger.info("auto-extract: model %s failed: %s", model_id, exc)

    if last_exc:
        logger.info("auto-extract: all models in chain failed; skipping this turn")
    return []


async def extract_and_save(
    *,
    user_id: str,
    user_message: str,
    assistant_message: str,
    chat_id: str | None = None,
) -> list[tuple[MemoryRecord, bool]]:
    """Extract memorable facts from this turn and persist them.

    Returns a list of (record, was_update) tuples for the facts that were
    actually saved (after dedup). Returns [] if extraction was skipped or
    produced nothing.
    """
    if not settings.memory_auto_extract_enabled:
        return []
    if not user_id:
        return []
    if not should_extract(user_message, assistant_message):
        return []

    existing = await list_memories(user_id, limit=200)
    candidates = await _call_extractor(
        user_message=user_message,
        assistant_message=assistant_message,
        existing=existing,
        user_id=user_id,
        chat_id=chat_id,
    )
    if not candidates:
        return []

    saved: list[tuple[MemoryRecord, bool]] = []
    for fact in candidates:
        try:
            result = await remember_fact(
                user_id=user_id,
                content=fact,
                tags="auto",
            )
        except Exception as exc:
            logger.warning("auto-extract remember_fact failed for %r: %s", fact, exc)
            continue
        if result.record is not None:
            saved.append((result.record, result.was_update))
    return saved
