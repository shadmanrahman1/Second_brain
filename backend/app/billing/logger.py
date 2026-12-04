"""Public cost-logging API. Every paid call goes through one of these.

Design goals:
- Safe-failing: any Appwrite error swallowed, never blocks the request.
- Async-safe: each call wraps the sync Appwrite write in asyncio.to_thread.
- Fire-and-forget option: callers in latency-sensitive paths can use
  `schedule_log_*` which schedules a background task instead of awaiting.

This module never raises. If you find yourself catching exceptions from it,
something is wrong with the wrappers — fix them, don't paper over here.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.billing.appwrite_sync import (
    current_month_yyyy_mm,
    free_docint_pages_used_this_month,
    insert_cost_event,
    iso_now,
)
from app.billing.pricing import (
    AZURE_DOCINT_FREE_PAGES_PER_MONTH,
    compute_docint_cost_usd,
    compute_embed_cost_usd,
)

logger = logging.getLogger(__name__)


# ── OpenRouter LLMs ───────────────────────────────────────────────────────


def _extract_openrouter_usage(response: Any) -> dict[str, Any]:
    """Read the `.usage` block from an OpenAI/OpenRouter response and
    normalize the fields we care about. Returns zeros for missing fields
    so the caller can blindly index without None checks."""
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "cost_usd": 0.0}

    def _get(obj: Any, key: str, default: Any = 0) -> Any:
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    prompt_tokens = int(_get(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(_get(usage, "completion_tokens", 0) or 0)
    cached_tokens = 0
    # OpenAI-style nested: prompt_tokens_details.cached_tokens
    details = _get(usage, "prompt_tokens_details", None)
    if details is not None:
        cached_tokens = int(_get(details, "cached_tokens", 0) or 0)
    # OpenRouter sometimes surfaces cached_tokens flat as well
    flat_cached = _get(usage, "cached_tokens", None)
    if flat_cached:
        cached_tokens = max(cached_tokens, int(flat_cached))
    # `cost` only present when extra_body={"usage": {"include": True}} was set.
    cost_usd = float(_get(usage, "cost", 0.0) or 0.0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "cost_usd": cost_usd,
    }


async def log_openrouter_response(
    *,
    response: Any,
    user_id: str | None,
    model_id: str,
    task_type: str = "chat",
    conversation_id: str | None = None,
) -> None:
    """Log one OpenRouter completion. `response` is the SDK's ChatCompletion
    object (sync or streamed-final-chunk). When `user_id` is None we still
    log under an "anonymous" bucket so the metrics aren't lost, but a real
    user-attributed cost requires the JWT path that supplies user_id."""
    if response is None:
        return
    usage = _extract_openrouter_usage(response)
    # No tokens → no charge; skip entirely (background paths that fall through
    # error handling sometimes hand us empty completions).
    if usage["prompt_tokens"] == 0 and usage["completion_tokens"] == 0:
        return

    payload = {
        "user_id": user_id or "anonymous",
        "timestamp": iso_now(),
        "provider": "openrouter",
        "model_or_service": model_id,
        "task_type": task_type,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "cached_tokens": usage["cached_tokens"],
        "cost_usd": usage["cost_usd"],
        "conversation_id": conversation_id or "",
    }
    try:
        await asyncio.to_thread(insert_cost_event, payload)
    except Exception as exc:
        logger.warning("log_openrouter_response failed: %s", exc)


def schedule_log_openrouter_response(
    *,
    response: Any,
    user_id: str | None,
    model_id: str,
    task_type: str = "chat",
    conversation_id: str | None = None,
) -> None:
    """Fire-and-forget variant. Schedules the log as a background task so the
    caller can return its response immediately. Use this on hot paths like
    the streaming chat endpoint where we don't want billing to add latency."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No event loop — fall back to a direct thread submission, never block.
        try:
            from threading import Thread
            Thread(
                target=insert_cost_event,
                args=({
                    "user_id": user_id or "anonymous",
                    "timestamp": iso_now(),
                    "provider": "openrouter",
                    "model_or_service": model_id,
                    "task_type": task_type,
                    "prompt_tokens": _extract_openrouter_usage(response)["prompt_tokens"],
                    "completion_tokens": _extract_openrouter_usage(response)["completion_tokens"],
                    "cached_tokens": _extract_openrouter_usage(response)["cached_tokens"],
                    "cost_usd": _extract_openrouter_usage(response)["cost_usd"],
                    "conversation_id": conversation_id or "",
                },),
                daemon=True,
            ).start()
        except Exception:
            pass
        return
    loop.create_task(log_openrouter_response(
        response=response,
        user_id=user_id,
        model_id=model_id,
        task_type=task_type,
        conversation_id=conversation_id,
    ))


# ── Azure embeddings ──────────────────────────────────────────────────────


async def log_azure_embed(
    *,
    user_id: str | None,
    token_count: int,
    task_type: str = "embedding:ingest",
    conversation_id: str | None = None,
) -> None:
    if token_count <= 0:
        return
    cost_usd = compute_embed_cost_usd(token_count)
    payload = {
        "user_id": user_id or "anonymous",
        "timestamp": iso_now(),
        "provider": "azure_embed",
        "model_or_service": "text-embedding-3-large",
        "task_type": task_type,
        "prompt_tokens": int(token_count),
        "cost_usd": float(cost_usd),
        "conversation_id": conversation_id or "",
    }
    try:
        await asyncio.to_thread(insert_cost_event, payload)
    except Exception as exc:
        logger.warning("log_azure_embed failed: %s", exc)


def log_azure_embed_sync(
    *,
    user_id: str | None,
    token_count: int,
    task_type: str = "embedding:ingest",
    conversation_id: str | None = None,
) -> None:
    """Sync wrapper for code paths that aren't async (embeddings.py runs
    inside asyncio.to_thread already, so re-entering asyncio is pointless).
    Writes the event directly via the sync Appwrite client."""
    if token_count <= 0:
        return
    cost_usd = compute_embed_cost_usd(token_count)
    payload = {
        "user_id": user_id or "anonymous",
        "timestamp": iso_now(),
        "provider": "azure_embed",
        "model_or_service": "text-embedding-3-large",
        "task_type": task_type,
        "prompt_tokens": int(token_count),
        "cost_usd": float(cost_usd),
        "conversation_id": conversation_id or "",
    }
    try:
        insert_cost_event(payload)
    except Exception as exc:
        logger.warning("log_azure_embed_sync failed: %s", exc)


# ── Azure Document Intelligence ────────────────────────────────────────────


async def log_azure_docint(
    *,
    user_id: str | None,
    pages: int,
    model: str,
    source_id: str | None = None,
) -> None:
    if pages <= 0:
        return
    user_key = user_id or "anonymous"
    month = current_month_yyyy_mm()
    # The free-tier counter is per-user-month, so we need to know how much
    # of the 500-page budget this user has already burned before we can
    # decide which pages of THIS call are free vs paid.
    used = await asyncio.to_thread(free_docint_pages_used_this_month, user_key, month)
    remaining = max(0, AZURE_DOCINT_FREE_PAGES_PER_MONTH - used)
    cost_usd, free_used = compute_docint_cost_usd(pages, model, remaining)

    details = {"free_pages_used_this_call": free_used}
    if source_id:
        details["source_id"] = source_id

    payload = {
        "user_id": user_key,
        "timestamp": iso_now(),
        "provider": "azure_docint",
        "model_or_service": model,
        "task_type": "ocr",
        "pages": int(pages),
        "cost_usd": float(cost_usd),
        "details": _safe_json(details),
    }
    try:
        await asyncio.to_thread(insert_cost_event, payload)
    except Exception as exc:
        logger.warning("log_azure_docint failed: %s", exc)


def log_azure_docint_sync(
    *,
    user_id: str | None,
    pages: int,
    model: str,
    source_id: str | None = None,
) -> None:
    """Sync variant — see log_azure_embed_sync for rationale."""
    if pages <= 0:
        return
    user_key = user_id or "anonymous"
    month = current_month_yyyy_mm()
    used = free_docint_pages_used_this_month(user_key, month)
    remaining = max(0, AZURE_DOCINT_FREE_PAGES_PER_MONTH - used)
    cost_usd, free_used = compute_docint_cost_usd(pages, model, remaining)

    details = {"free_pages_used_this_call": free_used}
    if source_id:
        details["source_id"] = source_id

    payload = {
        "user_id": user_key,
        "timestamp": iso_now(),
        "provider": "azure_docint",
        "model_or_service": model,
        "task_type": "ocr",
        "pages": int(pages),
        "cost_usd": float(cost_usd),
        "details": _safe_json(details),
    }
    try:
        insert_cost_event(payload)
    except Exception as exc:
        logger.warning("log_azure_docint_sync failed: %s", exc)


# ── Free-tier counter helpers (Tavily / Brave) ────────────────────────────


async def log_free_service_call(
    *,
    user_id: str | None,
    provider: str,
    task_type: str,
    details: dict[str, Any] | None = None,
) -> None:
    """Tavily/Brave have no per-call cost but we count them for the free-tier
    meter (Tavily: 1000 searches/month free). Stored as cost_usd=0 events."""
    if provider not in {"tavily", "brave"}:
        return
    payload = {
        "user_id": user_id or "anonymous",
        "timestamp": iso_now(),
        "provider": provider,
        "model_or_service": provider,
        "task_type": task_type,
        "cost_usd": 0.0,
        "details": _safe_json(details or {}),
    }
    try:
        await asyncio.to_thread(insert_cost_event, payload)
    except Exception as exc:
        logger.warning("log_free_service_call failed: %s", exc)


# ── Internals ─────────────────────────────────────────────────────────────


def _safe_json(d: dict[str, Any]) -> str:
    import json
    try:
        return json.dumps(d, default=str)[:2000]
    except Exception:
        return "{}"
