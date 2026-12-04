"""
Model routing — picks the right provider/model based on chat mode.

Priority:
    - Fast modes (study, question_bank): Groq — free, ultra-fast (~250 tok/s)
  - Research/synthesis: OpenRouter DeepSeek R1 — best reasoning quality

If Groq fails at runtime, the service.py exception handler will surface the error.

This module also exposes the *smart* router used by the new agent loop
(`supports_tools`, `inject_cache_markers`, `choose_background_model`). The goal:
route ALL background tasks to free models, expose ALLOWED_CHAT_MODELS so the
frontend picker is the sole authority on which model handles each chat turn.
Prompt caching markers are added where the provider supports them (Anthropic
Claude on OpenRouter does).
"""

from __future__ import annotations

from typing import Any, Iterable

from app.config import settings

# ── Groq models (always free tier, fast) ────────────────────────────────────
GROQ_FAST_MODEL = "llama-3.3-70b-versatile"  # best general model on Groq
GROQ_REASON_MODEL = "deepseek-r1-distill-llama-70b"  # reasoning, also on Groq

# ── OpenRouter fallback models (free tier) ───────────────────────────────────
OR_FALLBACK_MODEL = "minimax/minimax-m2.5:free"
OR_VISION_FALLBACK_MODEL = "nvidia/nemotron-nano-12b-v2-vl:free"
OR_CHAT_MODELS = [
    {
        "id": OR_FALLBACK_MODEL,
        "label": "MiniMax M2.5 (Free)",
        "provider": "openrouter",
        "supports_chat": True,
        "recommended_for": "Balanced fallback with good speed and stable quality.",
        "recommended_modes": ["study", "question_bank", "research"],
    },
    {
        "id": "openai/gpt-oss-120b:free",
        "label": "GPT-OSS 120B (Free)",
        "provider": "openrouter",
        "supports_chat": True,
        "recommended_for": "High-capacity open source generation",
        "recommended_modes": ["study", "question_bank", "research"],
    },
    {
        "id": "google/gemma-4-31b-it:free",
        "label": "Gemma 4 31B IT (Free)",
        "provider": "openrouter",
        "supports_chat": True,
        "recommended_for": "Instruction-tuned reasoning",
        "recommended_modes": ["study", "question_bank", "research"],
    },
    {
        "id": "nvidia/nemotron-3-super-120b-a12b:free",
        "label": "Nemotron 3 Super 120B (Free)",
        "provider": "openrouter",
        "supports_chat": True,
        "recommended_for": "Advanced problem solving and detail",
        "recommended_modes": ["study", "question_bank", "research"],
    },
    {
        "id": "z-ai/glm-4.5-air:free",
        "label": "GLM-4.5 Air (Free)",
        "provider": "openrouter",
        "supports_chat": True,
        "recommended_for": "Lightning fast multilingual support",
        "recommended_modes": ["study", "question_bank", "research"],
    },
]

OR_VISION_MODELS = [
    {
        "id": OR_VISION_FALLBACK_MODEL,
        "label": "Nemotron Nano 12B VL (Free)",
        "provider": "openrouter",
        "supports_chat": True,
        "recommended_for": "Image understanding and screenshot analysis.",
        "recommended_modes": ["study", "research"],
    },
    {
        "id": "meta-llama/llama-3.2-11b-vision-instruct",
        "label": "Llama 3.2 11B Vision",
        "provider": "openrouter",
        "supports_chat": True,
        "recommended_for": "Multimodal reasoning over images and text.",
        "recommended_modes": ["study", "research"],
    },
]

# Modes that go to Groq (fast path)
_GROQ_MODES = {"study", "question_bank", "explain", "pdf"}


def _looks_like_vision_model(model_id: str) -> bool:
    text = (model_id or "").strip().lower()
    if not text:
        return False

    markers = [
        "vision",
        "vl",
        "gpt-4o",
        "gemini",
        "llava",
        "pixtral",
    ]
    return any(marker in text for marker in markers)


def choose_model(
    mode: str,
    requested_model: str | None = None,
    has_image: bool = False,
) -> tuple[str, str]:
    """
    Returns (provider, model_id).
    provider is either 'groq' or 'openrouter'.
    """
    # Allow explicit model override from the request
    if requested_model and requested_model.strip():
        m = requested_model.strip()

        if has_image:
            if "/" in m and _looks_like_vision_model(m):
                return ("openrouter", m)
            return ("openrouter", OR_VISION_FALLBACK_MODEL)

        # Detect provider from model string convention
        if (
            "/" in m
            and not m.startswith("llama")
            and not m.startswith("deepseek-r1-distill")
        ):
            return ("openrouter", m)
        return ("groq", m)

    normalized = (mode or "study").strip().lower()

    if has_image:
        return ("openrouter", OR_VISION_FALLBACK_MODEL)

    if normalized in _GROQ_MODES:
        return ("groq", GROQ_FAST_MODEL)

    if normalized == "research":
        return ("openrouter", OR_FALLBACK_MODEL)

    # Default safe fallback
    return ("groq", GROQ_FAST_MODEL)


MODEL_CATALOG = [
    {
        "id": GROQ_FAST_MODEL,
        "label": "Llama 3.3 70B (Fast)",
        "provider": "groq",
        "supports_chat": True,
        "recommended_for": "General study explanations and fast tutoring replies.",
        "recommended_modes": ["study", "question_bank"],
    },
    *OR_CHAT_MODELS,
    *OR_VISION_MODELS,
]


def get_model_catalog() -> list[dict]:
    return MODEL_CATALOG


# ── Background-task routing (free-only, hard rule) ────────────────────────
#
# Background tasks (titles, classification, summary, memory extraction, tool
# selection) ALWAYS route to Group A free models. No fallback to paid, ever.
# This is the fix for W2 and W3 from the master plan.

FREE_BACKGROUND_MODELS: dict[str, str] = {
    "title":          "google/gemma-4-31b-it:free",
    "classify":       "google/gemma-4-31b-it:free",
    "summarize":      "z-ai/glm-4.5-air:free",
    "extract_memory": "meta-llama/llama-3.1-8b-instruct:free",
    "tool_select":    "openai/gpt-oss-120b:free",
}


def choose_background_model(task: str) -> str:
    """Background tasks ALWAYS route to free OpenRouter models.

    Hard rule from master plan v2.1: no fallback to paid for background
    work, ever. Raises ValueError for unknown task keys.
    """
    if task not in FREE_BACKGROUND_MODELS:
        raise ValueError(
            f"Unknown background task: {task!r}. "
            f"Allowed: {sorted(FREE_BACKGROUND_MODELS)}"
        )
    return FREE_BACKGROUND_MODELS[task]


# ── Chat model allowlist (frontend picker is the authority) ───────────────
#
# The frontend ModelPicker sends a model ID; the agent validates it is in
# this set before using it. Unknown IDs fall back to DEFAULT_CHAT_MODEL.
# Only IDs in this set may be used for user-facing chat turns.

DEFAULT_CHAT_MODEL: str = "openai/gpt-oss-120b:free"

ALLOWED_CHAT_MODELS: set[str] = {
    # Local zero-key deterministic grounded reader
    "local/grounded-reader",
    # Group A — free (default + all background)
    "openai/gpt-oss-120b:free",
    "meta-llama/llama-3.1-405b-instruct:free",
    "google/gemma-4-31b-it:free",
    "z-ai/glm-4.5-air:free",
    "meta-llama/llama-3.1-8b-instruct:free",
    "minimax/minimax-m2.5:free",
    "nvidia/nemotron-nano-12b-v2-vl:free",
    # Group B — cheap paid
    "minimax/minimax-m2.5",
    "minimax/minimax-m2",
    "minimax/minimax-m2.7",
    "moonshotai/kimi-k2.5",
    "moonshotai/kimi-k2.6",
    "moonshotai/kimi-k2-thinking",
    # Group C — premium cap (Sonnet 4.5 is the ceiling; Kimi K2-Thinking
    # covers deep-reasoning at 1/27th Opus cost — no Opus 4.7 needed)
    "anthropic/claude-sonnet-4-5",
    "openai/gpt-5",
}

_VISION_CAPABLE_MODELS: set[str] = {
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-nano-12b-v2-vl:free",
    "moonshotai/kimi-k2.5",
    "moonshotai/kimi-k2.6",
    "anthropic/claude-sonnet-4-5",
    "openai/gpt-5",
    "meta-llama/llama-3.2-11b-vision-instruct",
}


def supports_vision(model_id: str) -> bool:
    """True if the selected model accepts image_url multimodal inputs."""
    m = (model_id or "").strip().lower()
    if not m or m.startswith("local/"):
        return False
    return m in _VISION_CAPABLE_MODELS or _looks_like_vision_model(m)

# Models that require an explicit confirmation step before the agent uses them.
# DECISION (2026-05-18): Opus 4.7 removed — 17 turns burns the entire 400 BDT
# monthly budget. Kimi K2-Thinking delivers equivalent deep-reasoning at 1/27th
# the cost. Sonnet 4.5 is the Group C cap. No confirm-modal machinery needed.
# PREMIUM_CONFIRM_REQUIRED is empty; kept as a type-safe set for forward compat
# (Phase C frontend checks it to decide whether to show a modal).
PREMIUM_CONFIRM_REQUIRED: set[str] = set()  # intentionally empty

# Models that we know support OpenAI-style tool calling. Used by the agent
# loop to refuse using non-tool-capable models with `tools=[...]`.
# Free OpenRouter tier models that DO support tools are listed too, so the
# agent can degrade gracefully when the user's paid credits run out.
_TOOL_CAPABLE_PREFIXES: tuple[str, ...] = (
    "anthropic/claude",
    "openai/gpt",
    "google/gemini-2.5",
    "google/gemini-2.0",
    "google/gemini-pro",
    "mistralai/mistral-large",
    "deepseek/deepseek-v3",
    "deepseek/deepseek-r1",
    "meta-llama/llama-3.3",
    # Free models — confirmed to accept `tools=[...]` on OpenRouter routes:
    "openai/gpt-oss",                 # openai/gpt-oss-120b:free
    "meta-llama/llama-3.1",           # meta-llama/llama-3.1-405b-instruct:free
    "z-ai/glm-4",                     # z-ai/glm-4.5-air:free (best-effort)
    "qwen/qwen-2.5",                  # qwen 2.5 family supports tools
)


def supports_tools(model_id: str) -> bool:
    """True if the model is known to accept OpenAI-style `tools=[...]`."""
    m = (model_id or "").strip().lower()
    if not m:
        return False
    return any(m.startswith(prefix) for prefix in _TOOL_CAPABLE_PREFIXES)




def inject_cache_markers(
    messages: list[dict[str, Any]],
    *,
    model_id: str,
) -> list[dict[str, Any]]:
    """Annotate messages with provider-specific prompt-caching markers.

    Anthropic Claude on OpenRouter supports `cache_control: {"type": "ephemeral"}`
    on system + a few message blocks. Setting it shaves ~90% off the cost of
    cached input tokens — huge for long system prompts (skills + tool
    schemas) and long histories.

    We only annotate when the target model is Claude; other providers ignore
    the field but some return errors on unknown keys, so we guard.
    """
    if not messages:
        return messages
    m = (model_id or "").lower()
    if not m.startswith("anthropic/"):
        return messages

    annotated: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            annotated.append(msg)
            continue
        # Cache the system message and the most recent two user messages.
        is_system = msg.get("role") == "system"
        # Note: marking the *last* user message is risky because content keeps
        # changing; safer is to cache the second-to-last user turn after a few turns.
        if is_system:
            annotated.append(_with_cache_control(msg))
        else:
            annotated.append(msg)
    return annotated


def _with_cache_control(msg: dict[str, Any]) -> dict[str, Any]:
    """Re-emit a message with cache_control on its content block."""
    content = msg.get("content")
    if isinstance(content, str):
        return {
            **msg,
            "content": [
                {
                    "type": "text",
                    "text": content,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        }
    if isinstance(content, list):
        new_content: list[Any] = []
        for i, block in enumerate(content):
            if isinstance(block, dict) and i == 0:
                new_content.append({**block, "cache_control": {"type": "ephemeral"}})
            else:
                new_content.append(block)
        return {**msg, "content": new_content}
    return msg


def _iter_known_chat_models() -> Iterable[str]:
    for item in OR_CHAT_MODELS:
        mid = str(item.get("id") or "").strip()
        if mid:
            yield mid
