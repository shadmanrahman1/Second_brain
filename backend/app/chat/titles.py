"""Background chat-title generation.

After the first turn of a new chat, the frontend's `deriveChatTitle()` uses
the first ~8 words of the user message as the title — which gives "hi",
"what is this?", "# Sprint 4 — Engi…". This module replaces that with a
real LLM-generated title using the free background router model
(`gemma-4-31b-it:free`), matching how ChatGPT and Claude name their chats.

Public API: `generate_title(user_message, assistant_reply) -> str | None`.
Safe-failing — returns None on any error so the chat keeps working with
its placeholder title.
"""

from __future__ import annotations

import logging
import re

from openai import AsyncOpenAI

from app.config import settings
from app.router.model_router import choose_background_model

logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = (
    "You write concise chat titles. Read the user's first message and the "
    "assistant's reply, then output ONE title that captures the topic. "
    "Rules:\n"
    "- 3 to 6 words\n"
    "- No quotes, no surrounding punctuation, no trailing period\n"
    "- Title case (e.g. 'Biomechanics of Tendons')\n"
    "- No prefixes like 'Title:' or 'Chat about:'\n"
    "- If the user message is trivial ('hi', 'thanks'), use 'New Conversation'\n"
    "Just output the title, nothing else."
)

_USER_MSG_CHAR_LIMIT = 600
_ASSISTANT_MSG_CHAR_LIMIT = 800
_OUTPUT_MAX_CHARS = 80
_MIN_USEFUL_USER_CHARS = 4  # below this, don't even call the LLM


def _truncate(text: str, limit: int) -> str:
    t = (text or "").strip()
    return t if len(t) <= limit else t[: limit - 1] + "…"


def _clean_title(raw: str) -> str:
    """Strip wrapping quotes, leading 'Title:' prefixes, trailing punctuation."""
    t = (raw or "").strip()
    # Drop the model's tendency to wrap in quotes
    t = t.strip().strip('"').strip("'").strip("`").strip()
    # Drop 'Title:' / 'Chat:' style prefixes
    t = re.sub(r"^(title|chat|topic|name)\s*:\s*", "", t, flags=re.IGNORECASE)
    # Collapse whitespace
    t = re.sub(r"\s+", " ", t).strip()
    # Drop trailing period (keep ? and ! — sometimes useful)
    t = t.rstrip(".")
    # Hard cap
    if len(t) > _OUTPUT_MAX_CHARS:
        t = t[: _OUTPUT_MAX_CHARS - 1].rstrip() + "…"
    return t


async def generate_title(
    *,
    user_message: str,
    assistant_reply: str,
    user_id: str | None = None,
    chat_id: str | None = None,
) -> str | None:
    """Generate a 3-6 word title for a new chat. Returns None on failure or
    when the input is too trivial to title meaningfully.

    `user_id`/`chat_id` are forwarded to the billing log so background-task
    cost (always run on free models, so $0 — but the call counter still
    matters for usage analytics) is attributed to the right user/chat."""
    user_clean = (user_message or "").strip()
    if len(user_clean) < _MIN_USEFUL_USER_CHARS:
        # User said "hi" or similar — let the frontend keep its placeholder
        # rather than spending an LLM call to confirm "New Conversation".
        return None

    model_id = choose_background_model("title")
    client = AsyncOpenAI(
        api_key=settings.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
    )

    user_prompt = (
        "User's first message:\n"
        f"{_truncate(user_clean, _USER_MSG_CHAR_LIMIT)}\n\n"
        "Assistant's first reply:\n"
        f"{_truncate(assistant_reply or '(empty)', _ASSISTANT_MSG_CHAR_LIMIT)}\n\n"
        "Output the title:"
    )

    try:
        completion = await client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=24,        # tight cap — title is 3-6 words ~30 chars
            temperature=0.3,      # small variability is fine; lower = boring
            extra_body={"usage": {"include": True}},
        )
        raw = (completion.choices[0].message.content or "").strip()
    except Exception as exc:
        logger.info("title generation failed (model=%s): %s", model_id, exc)
        return None

    # Background-task cost log (free models → $0, but the call IS observable
    # in the dashboard for sanity checks).
    try:
        from app.billing.logger import schedule_log_openrouter_response
        schedule_log_openrouter_response(
            response=completion,
            user_id=user_id,
            model_id=model_id,
            task_type="background:title",
            conversation_id=chat_id,
        )
    except Exception:
        pass

    title = _clean_title(raw)
    if not title or len(title) < 3:
        return None
    return title
