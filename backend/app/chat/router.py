import logging
import re

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from appwrite.client import Client
from appwrite.query import Query
from appwrite.services.tables_db import TablesDB

from app.auth import get_optional_user_id
from app.chat.agent import stream_agent_response
from app.chat.schemas import (
    ChatSendRequest,
    ChatHistoryResponse,
    MessageOut,
    ChatDeleteResponse,
)
from app.chat.service import stream_chat_response
from app.memory.service import load_history, delete_chat_data
from app.pdf.service import (
    get_rag_context,
    get_rag_context_for_documents,
    get_document_overview_context,
)
from app.research.service import (
    run_research,
    build_research_context,
    is_latest_news_query,
    has_recent_sources,
    build_latest_news_digest,
)
from app.router.model_router import (
    get_model_catalog,
    ALLOWED_CHAT_MODELS,
    DEFAULT_CHAT_MODEL,
    PREMIUM_CONFIRM_REQUIRED,
    supports_vision,
)
from app.config import settings

router = APIRouter()
logger = logging.getLogger(__name__)

NO_PROJECT_ID = "__no_project__"
_PAGE_ORDINAL_MAP = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}

_FIGURE_QUERY_TERMS = (
    "figure",
    "diagram",
    "graph",
    "chart",
    "plot",
    "waveform",
    "illustration",
    "schematic",
    "flowchart",
    "image",
)


def _get_db() -> TablesDB:
    client = Client()
    client.set_endpoint(settings.appwrite_endpoint)
    client.set_project(settings.appwrite_project_id)
    client.set_key(settings.appwrite_api_key)
    return TablesDB(client)


def _normalize_row(row: object) -> dict:
    row_dict = row.to_dict() if hasattr(row, "to_dict") else row
    if not isinstance(row_dict, dict):
        return {}
    return row_dict


def _row_id(row: object) -> str:
    row_dict = _normalize_row(row)
    row_id = row_dict.get("$id") or row_dict.get("id")
    if isinstance(row_id, str) and row_id.strip():
        return row_id.strip()

    inner = row_dict.get("data")
    if isinstance(inner, dict):
        nested = inner.get("$id") or inner.get("id")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()

    return ""


def _field(row: object, key: str) -> str:
    row_dict = _normalize_row(row)
    value = row_dict.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()

    inner = row_dict.get("data")
    if isinstance(inner, dict):
        nested = inner.get(key)
        if isinstance(nested, str) and nested.strip():
            return nested.strip()

    return ""


def _extract_requested_page_number(user_message: str) -> int | None:
    text = (user_message or "").strip().lower()
    if not text:
        return None

    match = re.search(r"\bpage\s*(\d{1,4})\b", text)
    if match:
        return int(match.group(1))

    match = re.search(r"\b(\d{1,4})(?:st|nd|rd|th)\s+page\b", text)
    if match:
        return int(match.group(1))

    for word, num in _PAGE_ORDINAL_MAP.items():
        if re.search(rf"\b{word}\s+page\b|\bpage\s+{word}\b", text):
            return num

    return None


def _looks_like_figure_query(user_message: str) -> bool:
    text = (user_message or "").strip().lower()
    if not text:
        return False

    return any(term in text for term in _FIGURE_QUERY_TERMS)


async def _resolve_ready_document_ids_for_chat(
    chat_id: str, max_docs: int = 4
) -> list[str]:
    """Best-effort fallback when client does not send document_ids.

    Resolution order:
    1) chat-scoped documents: project_id == "chat:{chat_id}"
    2) project-scoped documents from the chat row's project_id (if any)
    """
    db = _get_db()

    scope_candidates = [f"chat:{chat_id}"]

    try:
        chat_row = db.get_row(
            database_id=settings.appwrite_db_id,
            table_id=settings.appwrite_chats_collection_id,
            row_id=chat_id,
        )
        project_id = _field(chat_row, "project_id")
        if (
            project_id
            and project_id != NO_PROJECT_ID
            and project_id not in scope_candidates
        ):
            scope_candidates.insert(0, project_id)
    except Exception:
        # Chat row may be unavailable by permissions or not yet created.
        pass

    limit = max(int(max_docs), 1)
    resolved_ids: list[str] = []
    seen: set[str] = set()

    for scope_id in scope_candidates:
        try:
            result = db.list_rows(
                database_id=settings.appwrite_db_id,
                table_id=settings.appwrite_documents_collection_id,
                queries=[
                    Query.equal("project_id", scope_id),
                    Query.equal("status", "ready"),
                    Query.order_desc("$createdAt"),
                    Query.limit(limit),
                ],
            )
        except Exception:
            continue

        rows = getattr(result, "rows", [])
        for row in rows:
            doc_id = _row_id(row)
            if not doc_id or doc_id in seen:
                continue
            seen.add(doc_id)
            resolved_ids.append(doc_id)
            if len(resolved_ids) >= limit:
                return resolved_ids

    return resolved_ids


async def _resolve_study_context_multi(
    document_ids: list[str],
    user_message: str,
    *,
    figure_intent: bool,
    requested_page_number: int | None,
) -> str:
    """Pick the best retrieval strategy for multi-doc study mode in one pass.

    Order: figure+page → figure → page → general → overview fallback. Each
    fallback fires only when the previous returned empty. This collapses the
    earlier always-four-calls pattern down to typically 1-2 vector searches.
    """
    k = settings.rag_context_k

    if figure_intent:
        if requested_page_number is not None:
            context = await get_rag_context_for_documents(
                document_ids,
                user_message,
                k=k,
                page_number=requested_page_number,
                figure_only=True,
            )
            if (context or "").strip():
                return context
        context = await get_rag_context_for_documents(
            document_ids,
            user_message,
            k=k,
            figure_only=True,
        )
        if (context or "").strip():
            return context

    if requested_page_number is not None:
        context = await get_rag_context_for_documents(
            document_ids,
            user_message,
            k=k,
            page_number=requested_page_number,
        )
        if (context or "").strip():
            return context

    context = await get_rag_context_for_documents(
        document_ids,
        user_message,
        k=k,
    )
    if (context or "").strip():
        return context

    return await get_document_overview_context(
        document_ids,
        chunks_per_doc=max(k // 2, 1),
    )


async def _resolve_study_context_single(
    document_id: str,
    user_message: str,
    *,
    figure_intent: bool,
    requested_page_number: int | None,
) -> str:
    """Single-document variant of `_resolve_study_context_multi`."""
    k = settings.rag_context_k

    if figure_intent:
        if requested_page_number is not None:
            context = await get_rag_context(
                document_id,
                user_message,
                k=k,
                page_number=requested_page_number,
                figure_only=True,
            )
            if (context or "").strip():
                return context
        context = await get_rag_context(
            document_id,
            user_message,
            k=k,
            figure_only=True,
        )
        if (context or "").strip():
            return context

    if requested_page_number is not None:
        context = await get_rag_context(
            document_id,
            user_message,
            k=k,
            page_number=requested_page_number,
        )
        if (context or "").strip():
            return context

    context = await get_rag_context(
        document_id,
        user_message,
        k=k,
    )
    if (context or "").strip():
        return context

    return await get_document_overview_context(
        [document_id],
        chunks_per_doc=max(k // 2, 1),
    )


@router.get("/models")
async def list_models():
    """Return available chat models for frontend dropdowns."""
    return {"models": get_model_catalog()}


# Static metadata for the 3-tab ModelPicker. Lifted to module scope so
# `_validate_model_metadata()` can run a startup check that ALL models in
# `ALLOWED_CHAT_MODELS` have a corresponding entry. Without this validation,
# adding a model to the allowed set but forgetting `_MODELS_META` would
# silently drop it from the picker.
_MODELS_META: dict[str, dict] = {
    # ── Group A: Free / Local ────────────────────────────────────────────
    "local/grounded-reader":                  {"label": "Local Grounded Reader (Offline)", "cost_hint": "offline", "cost_per_turn_est": "local", "group": "free"},
    "openai/gpt-oss-120b:free":               {"label": "GPT-OSS 120B",       "cost_hint": "",            "cost_per_turn_est": "free",       "group": "free"},
    "meta-llama/llama-3.1-405b-instruct:free":{"label": "Llama 3.1 405B",     "cost_hint": "",            "cost_per_turn_est": "free",       "group": "free"},
    "google/gemma-4-31b-it:free":             {"label": "Gemma 4 31B 👁️",     "cost_hint": "",            "cost_per_turn_est": "free",       "group": "free"},
    "z-ai/glm-4.5-air:free":                  {"label": "GLM-4.5 Air",        "cost_hint": "",            "cost_per_turn_est": "free",       "group": "free"},
    "meta-llama/llama-3.1-8b-instruct:free":  {"label": "Llama 3.1 8B",       "cost_hint": "",            "cost_per_turn_est": "free",       "group": "free"},
    "minimax/minimax-m2.5:free":              {"label": "MiniMax M2.5 Free",  "cost_hint": "",            "cost_per_turn_est": "free",       "group": "free"},
    "nvidia/nemotron-nano-12b-v2-vl:free":    {"label": "Nemotron 12B VL 👁️", "cost_hint": "",            "cost_per_turn_est": "free",       "group": "free"},
    # ── Group B: Cheap Paid ──────────────────────────────────────────────
    "minimax/minimax-m2.5":                   {"label": "MiniMax M2.5",       "cost_hint": "$0.15/$1.15", "cost_per_turn_est": "~0.3 BDT",   "group": "cheap_paid"},
    "minimax/minimax-m2":                     {"label": "MiniMax M2",         "cost_hint": "$0.26/$1.00", "cost_per_turn_est": "~0.5 BDT",   "group": "cheap_paid"},
    "minimax/minimax-m2.7":                   {"label": "MiniMax M2.7",       "cost_hint": "$0.28/$1.20", "cost_per_turn_est": "~0.5 BDT",   "group": "cheap_paid"},
    "moonshotai/kimi-k2.5":                   {"label": "Kimi K2.5 👁️",       "cost_hint": "$0.40/$1.90", "cost_per_turn_est": "~0.7 BDT",   "group": "cheap_paid"},
    "moonshotai/kimi-k2.6":                   {"label": "Kimi K2.6 ⭐ 👁️",   "cost_hint": "$0.60/$2.50", "cost_per_turn_est": "~0.9 BDT",   "group": "cheap_paid"},
    "moonshotai/kimi-k2-thinking":            {"label": "Kimi K2-Thinking 🧠","cost_hint": "$0.60/$2.50", "cost_per_turn_est": "~0.9 BDT",   "group": "cheap_paid"},
    # ── Group C: Premium ─────────────────────────────────────────────────
    "anthropic/claude-sonnet-4-5":            {"label": "Claude Sonnet 4.5 👁️","cost_hint": "$3/$15",      "cost_per_turn_est": "~4.8 BDT",   "group": "premium"},
    "openai/gpt-5":                           {"label": "GPT-5 👁️",           "cost_hint": "varies",      "cost_per_turn_est": "varies",     "group": "premium"},
}


def _validate_model_metadata() -> None:
    """Module-load sanity check. Logs a warning for any model in
    ALLOWED_CHAT_MODELS that doesn't have a corresponding _MODELS_META entry —
    such models would silently vanish from the frontend picker."""
    missing = [m for m in ALLOWED_CHAT_MODELS if m not in _MODELS_META]
    if missing:
        logger.warning(
            "ModelPicker metadata missing for %d allowed model(s): %s. "
            "They will not appear in /chat/models/grouped. "
            "Add entries to _MODELS_META in chat/router.py.",
            len(missing), missing,
        )
    extra = [m for m in _MODELS_META if m not in ALLOWED_CHAT_MODELS]
    if extra:
        logger.warning(
            "_MODELS_META has %d unused entries (not in ALLOWED_CHAT_MODELS): %s. "
            "These are dead config — consider removing.",
            len(extra), extra,
        )


# Run the check at module import time so warnings show in the uvicorn startup log.
_validate_model_metadata()


@router.get("/models/grouped")
async def list_models_grouped():
    """
    Return the three model groups (free / cheap_paid / premium) for the
    three-tab ModelPicker in the frontend. Source of truth is ALLOWED_CHAT_MODELS
    in model_router.py — no hardcoding in the UI.
    """
    groups: dict[str, list] = {"free": [], "cheap_paid": [], "premium": []}
    for model_id in ALLOWED_CHAT_MODELS:
        meta = _MODELS_META.get(model_id)
        if not meta:
            continue
        groups[meta["group"]].append({
            "id": model_id,
            "label": meta["label"],
            "cost_hint": meta["cost_hint"],
            "cost_per_turn_est": meta["cost_per_turn_est"],
            "requires_confirm": model_id in PREMIUM_CONFIRM_REQUIRED,
            "is_default": model_id == DEFAULT_CHAT_MODEL,
            "supports_vision": supports_vision(model_id),
        })

    # Stable order within each group (match the _MODELS_META insertion order)
    order = list(_MODELS_META.keys())
    for g in groups.values():
        g.sort(key=lambda m: order.index(m["id"]) if m["id"] in order else 999)

    return {
        "groups": [
            {"group": "free",       "label": "🆓 Free",         "models": groups["free"]},
            {"group": "cheap_paid", "label": "💎 Cheap Paid",   "models": groups["cheap_paid"]},
            {"group": "premium",    "label": "🔥 Premium",       "models": groups["premium"]},
        ],
        "default_model": DEFAULT_CHAT_MODEL,
    }


@router.post("/send")
async def send_message(req: ChatSendRequest):
    """
    Send a message and stream the AI response via SSE.
    Frontend reads this with EventSource or fetch + ReadableStream.
    """
    # Merge legacy explain/pdf into Study mode.
    effective_mode = req.mode
    if req.mode in {"explain", "pdf"}:
        effective_mode = "study"

    # In Study mode, include active document context when provided.
    context = ""
    requested_document_ids: list[str] = []
    requested_page_number = _extract_requested_page_number(req.user_message)
    if effective_mode == "study":
        figure_intent = _looks_like_figure_query(req.user_message)
        requested_document_ids = [
            (doc_id or "").strip() for doc_id in (req.document_ids or [])
        ]
        requested_document_ids = [doc_id for doc_id in requested_document_ids if doc_id]

        if not requested_document_ids and not req.document_id:
            requested_document_ids = await _resolve_ready_document_ids_for_chat(
                req.chat_id,
                max_docs=max(settings.rag_context_k // 2, 1),
            )
            if requested_document_ids:
                logger.info(
                    "Auto-resolved %s ready study docs for chat_id=%s",
                    len(requested_document_ids),
                    req.chat_id,
                )

        if requested_document_ids:
            context = await _resolve_study_context_multi(
                requested_document_ids,
                req.user_message,
                figure_intent=figure_intent,
                requested_page_number=requested_page_number,
            )
        elif req.document_id:
            context = await _resolve_study_context_single(
                req.document_id,
                req.user_message,
                figure_intent=figure_intent,
                requested_page_number=requested_page_number,
            )

    # In Research mode, always fetch live web context for grounded responses.
    if effective_mode == "research":
        sources = await run_research(req.user_message)
        if not sources:
            context = "NO_WEB_SOURCES"
        else:
            if is_latest_news_query(req.user_message):
                if not has_recent_sources(sources, settings.tavily_news_days):
                    context = f"INSUFFICIENT_RECENT_SOURCES\n\n{build_research_context(sources)}"
                else:
                    context = (
                        f"LATEST_NEWS_DIGEST\n\n{build_latest_news_digest(sources)}"
                    )
            else:
                context = build_research_context(sources)

    return StreamingResponse(
        stream_chat_response(
            chat_id=req.chat_id,
            user_message=req.user_message,
            mode=effective_mode,
            context=context,
            selected_document_ids=requested_document_ids
            if effective_mode == "study"
            else [],
            requested_model=req.model,
            image_data_url=req.image_data_url,
            response_profile=req.response_profile,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disables nginx buffering on Railway
        },
    )


@router.post("/agent/send")
async def send_agent_message(
    req: ChatSendRequest,
    user_id: str | None = Depends(get_optional_user_id),
):
    """Drive the agent loop (tools + skills + artifacts) for this turn.

    Same request body as /chat/send so the frontend can swap endpoints
    without restructuring the call site. The SSE stream emits the richer
    event set: tool_call, tool_result, artifact, skill_activated, etc.
    """
    document_ids = [doc_id for doc_id in (req.document_ids or []) if (doc_id or "").strip()]
    if not document_ids and req.document_id:
        document_ids = [req.document_id]

    # Combine legacy single image with the new multi-image list. De-dup
    # while preserving order so the model sees images in the user's intent order.
    image_urls: list[str] = []
    seen_imgs: set[str] = set()
    for url in [req.image_data_url] + (req.image_data_urls or []):
        u = (url or "").strip()
        if u and u not in seen_imgs:
            seen_imgs.add(u)
            image_urls.append(u)

    return StreamingResponse(
        stream_agent_response(
            chat_id=req.chat_id,
            user_message=req.user_message,
            user_id=user_id,
            project_id=req.project_id,
            document_ids=document_ids,
            active_page_index=req.active_page_index,
            requested_model=req.model,
            auto_extract_override=req.auto_extract_memories,
            image_urls=image_urls,
            confirmed_premium=bool(req.confirmed_premium),
            source_only=bool(req.source_only),
            privacy_mode=req.privacy_mode,
            worker_mode=req.worker_mode,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{chat_id}/history", response_model=ChatHistoryResponse)
async def get_history(chat_id: str):
    """Fetch full message history for a chat (used on page load)."""
    messages = await load_history(chat_id)
    return ChatHistoryResponse(
        chat_id=chat_id,
        messages=[MessageOut(**m) for m in messages],
    )


@router.delete("/{chat_id}", response_model=ChatDeleteResponse)
async def delete_chat(chat_id: str):
    """Hard-delete chat history and chat record for a given chat id."""
    result = await delete_chat_data(chat_id)
    return ChatDeleteResponse(
        chat_id=chat_id,
        messages_deleted=int(result.get("messages_deleted", 0)),
        chat_deleted=bool(result.get("chat_deleted", False)),
        status="deleted",
    )
