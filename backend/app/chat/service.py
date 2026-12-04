"""
Chat service — main orchestration.

Per-message flow:
  1. Load chat history from Appwrite
  2. Build system prompt (mode-specific + optional RAG context)
  3. Call the chosen OpenRouter model with streaming
  4. Save user message + assistant reply to Appwrite
  5. Yield SSE chunks back to the client
"""

import json
import logging
import re
import uuid
from typing import AsyncGenerator

from openai import AsyncOpenAI  # OpenRouter is OpenAI-compatible

logger = logging.getLogger(__name__)

from app.config import settings
from app.memory.service import load_history, save_message
from app.chat.prompts import build_system_prompt
from app.router.model_router import (
    OR_CHAT_MODELS,
    OR_FALLBACK_MODEL,
    OR_VISION_FALLBACK_MODEL,
    OR_VISION_MODELS,
    choose_model,
)


def _looks_like_file_access_question(user_message: str) -> bool:
    text = (user_message or "").strip().lower()
    if not text:
        return False

    has_file_word = any(k in text for k in ["file", "pdf", "document", "upload"])
    asks_access = any(
        k in text
        for k in [
            "can you see",
            "can u see",
            "can you read",
            "read it",
            "look at",
            "access",
            "open it",
        ]
    )
    return has_file_word and asks_access


def _looks_like_uploaded_document_intent(user_message: str) -> bool:
    text = (user_message or "").strip().lower()
    if not text:
        return False

    doc_words = [
        "file",
        "pdf",
        "document",
        "upload",
        "uploaded",
        "lecture",
        "slides",
        "notes",
    ]
    refers_to_specific_doc = [
        "this file",
        "that file",
        "my file",
        "uploaded file",
        "lecture file",
        "this pdf",
        "that pdf",
        "my pdf",
        "this document",
        "that document",
        "my document",
        "from the file",
        "from this",
        "from my",
        "based on the file",
        "based on this",
    ]

    has_doc_word = any(k in text for k in doc_words)
    has_specific_reference = any(k in text for k in refers_to_specific_doc)

    study_actions = [
        "teach",
        "explain",
        "summarize",
        "summary",
        "overview",
        "about",
        "what is this",
        "what's this",
        "key points",
        "topic",
        "quiz",
        "step by step",
        "walk me through",
        "help me study",
        "revise",
    ]
    has_study_action = any(k in text for k in study_actions)

    doc_reference_cues = ["from", "based on", "using", "uploaded", "this", "that", "my"]
    has_doc_reference_cue = any(k in text for k in doc_reference_cues)

    return has_doc_word and (
        has_specific_reference
        or _looks_like_file_access_question(user_message)
        or (has_study_action and has_doc_reference_cue)
    )


def _effective_mode(mode: str) -> str:
    normalized = (mode or "study").strip().lower()
    if normalized in {"pdf", "explain"}:
        return "study"
    return normalized


def _looks_like_realtime_cutoff_response(text: str) -> bool:
    msg = (text or "").strip().lower()
    if not msg:
        return False

    patterns = [
        "i don't have real-time access",
        "i do not have real-time access",
        "i don't have realtime access",
        "i do not have realtime access",
        "my training data only goes up to",
        "training data only goes up to",
        "knowledge cutoff",
        "up to 2022",
        "up to 2023",
        "cannot browse the internet",
        "can't browse the internet",
        "no internet access",
        "as an ai language model",
    ]
    return any(p in msg for p in patterns)


def _build_research_context_digest(context: str, max_sources: int = 4) -> str:
    raw = (context or "").strip()
    if not raw:
        return "I have live web retrieval enabled, but no source content was available to summarize safely."

    blocks = [b.strip() for b in raw.split("\n\n---\n\n") if b.strip()]
    lines = [
        "I have live web sources for this query. Here is a grounded digest:",
        "",
    ]

    for block in blocks[: max(max_sources, 1)]:
        block_lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not block_lines:
            continue

        title = next(
            (ln for ln in block_lines if re.match(r"^\[\d+\]\s+", ln)), block_lines[0]
        )
        url = next((ln for ln in block_lines if ln.lower().startswith("url:")), "")
        date = next((ln for ln in block_lines if ln.lower().startswith("date:")), "")

        summary = ""
        for ln in block_lines:
            low = ln.lower()
            if re.match(r"^\[\d+\]\s+", ln):
                continue
            if low.startswith("url:") or low.startswith("date:"):
                continue
            summary = ln
            break

        if len(summary) > 240:
            summary = summary[:237].rstrip() + "..."

        lines.append(title)
        if date:
            lines.append(date)
        if summary:
            lines.append(f"Excerpt: {summary}")
        if url:
            lines.append(url)
        lines.append("")

    lines.append(
        "Ask a follow-up and I will answer strictly from these retrieved sources."
    )
    return "\n".join(lines).strip()


async def _stream_openrouter(
    messages: list[dict],
    model_id: str,
):
    client = AsyncOpenAI(
        api_key=settings.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
    )
    return await client.chat.completions.create(
        model=model_id,
        messages=messages,
        stream=True,
        max_tokens=3072,
    )


async def _complete_openrouter(
    messages: list[dict],
    model_id: str,
):
    client = AsyncOpenAI(
        api_key=settings.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
    )
    return await client.chat.completions.create(
        model=model_id,
        messages=messages,
        stream=False,
        max_tokens=3072,
    )


def _openrouter_retry_order(
    primary_model_id: str,
    has_image: bool = False,
) -> list[str]:
    candidates: list[str] = []
    catalog = OR_VISION_MODELS if has_image else OR_CHAT_MODELS
    fallback_model = OR_VISION_FALLBACK_MODEL if has_image else OR_FALLBACK_MODEL

    for item in catalog:
        model_id = str(item.get("id", "")).strip()
        if model_id:
            candidates.append(model_id)

    if fallback_model and fallback_model not in candidates:
        candidates.append(fallback_model)

    # Keep historical fallback available, but try it last.
    if fallback_model in candidates:
        candidates = [m for m in candidates if m != fallback_model] + [fallback_model]

    ordered = [primary_model_id] + [m for m in candidates if m != primary_model_id]

    seen: set[str] = set()
    deduped: list[str] = []
    for model_id in ordered:
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        deduped.append(model_id)

    return deduped


async def _stream_openrouter_with_fallbacks(
    messages: list[dict],
    primary_model_id: str,
    has_image: bool = False,
) -> tuple[object, str]:
    last_error: Exception | None = None

    for candidate_model_id in _openrouter_retry_order(
        primary_model_id,
        has_image=has_image,
    ):
        try:
            stream = await _stream_openrouter(
                messages=messages,
                model_id=candidate_model_id,
            )
            return stream, candidate_model_id
        except Exception as exc:
            last_error = exc

    if last_error is not None:
        raise last_error
    raise RuntimeError("No OpenRouter model candidates available.")


async def _complete_openrouter_with_fallbacks(
    messages: list[dict],
    primary_model_id: str,
    has_image: bool = False,
) -> tuple[object, str]:
    last_error: Exception | None = None

    for candidate_model_id in _openrouter_retry_order(
        primary_model_id,
        has_image=has_image,
    ):
        try:
            completion = await _complete_openrouter(
                messages=messages,
                model_id=candidate_model_id,
            )
            return completion, candidate_model_id
        except Exception as exc:
            last_error = exc

    if last_error is not None:
        raise last_error
    raise RuntimeError("No OpenRouter model candidates available.")


async def stream_chat_response(
    chat_id: str,
    user_message: str,
    mode: str,
    context: str = "",
    selected_document_ids: list[str] | None = None,
    requested_model: str | None = None,
    image_data_url: str | None = None,
    response_profile: str = "auto",
) -> AsyncGenerator[str, None]:
    """
    Main SSE generator. Yields JSON-encoded chunks:
      {"type": "chunk", "content": "..."}
      {"type": "done", "model": "..."}
      {"type": "error", "message": "..."}
    """
    try:
        effective_mode = _effective_mode(mode)
        active_doc_ids = [
            (doc_id or "").strip() for doc_id in (selected_document_ids or [])
        ]
        active_doc_ids = [doc_id for doc_id in active_doc_ids if doc_id]
        has_image = bool((image_data_url or "").strip())
        normalized_user_message = (user_message or "").strip()
        if has_image and not normalized_user_message:
            normalized_user_message = "Please analyze this image."

        persisted_user_message = user_message
        if has_image and not (persisted_user_message or "").strip():
            persisted_user_message = "[Image attached]"

        if settings.emit_thinking_events:
            yield f"data: {json.dumps({'type': 'status', 'status': 'thinking', 'message': 'Thinking...'})}\n\n"

        # Short deterministic guidance for file-access queries to avoid long generic disclaimers.
        if effective_mode != "study" and _looks_like_file_access_question(user_message):
            guidance = (
                "I can read uploaded PDFs in Study mode. "
                "Switch to Study mode and ask again once your document is ready in Documents."
            )
            if settings.emit_thinking_events:
                yield f"data: {json.dumps({'type': 'status', 'status': 'responding', 'message': 'Responding...'})}\n\n"
            yield f"data: {json.dumps({'type': 'chunk', 'content': guidance})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'model': 'system/guidance'})}\n\n"
            await save_message(chat_id, "user", persisted_user_message)
            await save_message(chat_id, "assistant", guidance)
            return

        if (
            effective_mode == "study"
            and active_doc_ids
            and _looks_like_uploaded_document_intent(user_message)
            and not (context or "").strip()
        ):
            guidance = (
                f"I can see {len(active_doc_ids)} selected document(s), but I could not retrieve text chunks from them yet. "
                "Please wait for processing to complete (Ready), or re-process the file in Documents, then ask again."
            )
            if settings.emit_thinking_events:
                yield f"data: {json.dumps({'type': 'status', 'status': 'responding', 'message': 'Responding...'})}\n\n"
            yield f"data: {json.dumps({'type': 'chunk', 'content': guidance})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'model': 'system/guidance'})}\n\n"
            await save_message(chat_id, "user", persisted_user_message)
            await save_message(chat_id, "assistant", guidance)
            return

        if (
            effective_mode == "study"
            and _looks_like_uploaded_document_intent(user_message)
            and not (context or "").strip()
            and not active_doc_ids
        ):
            guidance = (
                "I do not have processed document context for this chat yet. "
                "Upload a PDF in Documents (or wait until it shows Ready), then ask again and I will teach it step by step."
            )
            if settings.emit_thinking_events:
                yield f"data: {json.dumps({'type': 'status', 'status': 'responding', 'message': 'Responding...'})}\n\n"
            yield f"data: {json.dumps({'type': 'chunk', 'content': guidance})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'model': 'system/guidance'})}\n\n"
            await save_message(chat_id, "user", persisted_user_message)
            await save_message(chat_id, "assistant", guidance)
            return

        if effective_mode == "research" and (context or "").strip() == "NO_WEB_SOURCES":
            guidance = (
                "I could not retrieve live web sources for this query right now, so I cannot verify a latest update safely. "
                "Please retry in a moment or refine the query (for example: team + competition + date)."
            )
            if settings.emit_thinking_events:
                yield f"data: {json.dumps({'type': 'status', 'status': 'responding', 'message': 'Responding...'})}\n\n"
            yield f"data: {json.dumps({'type': 'chunk', 'content': guidance})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'model': 'system/guidance'})}\n\n"
            await save_message(chat_id, "user", persisted_user_message)
            await save_message(chat_id, "assistant", guidance)
            return

        if effective_mode == "research" and (context or "").startswith(
            "LATEST_NEWS_DIGEST"
        ):
            digest = (
                (context or "").split("\n\n", 1)[1] if "\n\n" in (context or "") else ""
            )
            guidance = digest.strip() or (
                "I retrieved live sources, but could not produce a safe digest for this latest-news query."
            )
            if settings.emit_thinking_events:
                yield f"data: {json.dumps({'type': 'status', 'status': 'responding', 'message': 'Responding...'})}\n\n"
            yield f"data: {json.dumps({'type': 'chunk', 'content': guidance})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'model': 'system/guidance'})}\n\n"
            await save_message(chat_id, "user", persisted_user_message)
            await save_message(chat_id, "assistant", guidance)
            return

        if effective_mode == "research" and (context or "").startswith(
            "INSUFFICIENT_RECENT_SOURCES"
        ):
            guidance = (
                "I found web sources, but none were clearly recent enough to verify the latest update with confidence. "
                "I can summarize available sources, but I should not assert a latest match result yet."
            )
            if settings.emit_thinking_events:
                yield f"data: {json.dumps({'type': 'status', 'status': 'responding', 'message': 'Responding...'})}\n\n"
            yield f"data: {json.dumps({'type': 'chunk', 'content': guidance})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'model': 'system/guidance'})}\n\n"
            await save_message(chat_id, "user", persisted_user_message)
            await save_message(chat_id, "assistant", guidance)
            return

        # 1. Load history
        history = await load_history(chat_id)
        trimmed_history = history[-settings.max_history_for_prompt :]

        # 2. Build system prompt
        system_prompt = build_system_prompt(
            effective_mode,
            context,
            user_message=normalized_user_message,
            response_profile=response_profile,
        )

        if settings.emit_thinking_events:
            yield f"data: {json.dumps({'type': 'status', 'status': 'responding', 'message': 'Responding...'})}\n\n"

        # 3. Assemble messages array
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(trimmed_history)
        if has_image:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": normalized_user_message,
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": image_data_url},
                        },
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": normalized_user_message})

        # 4. Choose model + provider
        provider, model_id = choose_model(
            effective_mode,
            requested_model=requested_model,
            has_image=has_image,
        )

        # For research synthesis, use a single non-streaming completion so we can
        # enforce a hard fallback if the model emits "no real-time access" disclaimers.
        if (
            effective_mode == "research"
            and (context or "").strip()
            and not (context or "").startswith("INSUFFICIENT_RECENT_SOURCES")
            and not (context or "").startswith("LATEST_NEWS_DIGEST")
            and (context or "").strip() != "NO_WEB_SOURCES"
        ):
            full_response = ""
            response_model = f"{provider}/{model_id}"

            if provider == "groq":
                from groq import AsyncGroq

                try:
                    client = AsyncGroq(api_key=settings.groq_api_key)
                    completion = await client.chat.completions.create(
                        model=model_id,
                        messages=messages,
                        stream=False,
                        max_tokens=2048,
                    )
                    full_response = completion.choices[0].message.content or ""
                except Exception:
                    provider = "openrouter"
                    completion, model_id = await _complete_openrouter_with_fallbacks(
                        messages=messages,
                        primary_model_id=(
                            OR_VISION_FALLBACK_MODEL if has_image else OR_FALLBACK_MODEL
                        ),
                        has_image=has_image,
                    )
                    full_response = completion.choices[0].message.content or ""
                    response_model = f"{provider}/{model_id}"
            else:
                completion, model_id = await _complete_openrouter_with_fallbacks(
                    messages=messages,
                    primary_model_id=model_id,
                    has_image=has_image,
                )
                full_response = completion.choices[0].message.content or ""
                response_model = f"{provider}/{model_id}"

            if _looks_like_realtime_cutoff_response(full_response):
                full_response = _build_research_context_digest(context)
                response_model = "system/guidance"

            yield f"data: {json.dumps({'type': 'chunk', 'content': full_response})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'model': response_model})}\n\n"

            await save_message(chat_id, "user", persisted_user_message)
            await save_message(chat_id, "assistant", full_response)
            return

        # 5. Stream from the appropriate provider
        full_response = ""

        if provider == "groq":
            from groq import AsyncGroq

            try:
                client = AsyncGroq(api_key=settings.groq_api_key)
                stream = await client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    stream=True,
                    max_tokens=2048,
                )
            except Exception:
                # Fallback on transient Groq/network failures.
                provider = "openrouter"
                stream, model_id = await _stream_openrouter_with_fallbacks(
                    messages=messages,
                    primary_model_id=(
                        OR_VISION_FALLBACK_MODEL if has_image else OR_FALLBACK_MODEL
                    ),
                    has_image=has_image,
                )
        else:
            # Some free OpenRouter models are intermittently unavailable (404/429).
            # Retry with a model chain while honoring the user-selected model first.
            stream, model_id = await _stream_openrouter_with_fallbacks(
                messages=messages,
                primary_model_id=model_id,
                has_image=has_image,
            )

        async for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                full_response += delta
                yield f"data: {json.dumps({'type': 'chunk', 'content': delta})}\n\n"

        yield f"data: {json.dumps({'type': 'done', 'model': f'{provider}/{model_id}'})}\n\n"

        # 6. Persist messages after signaling completion to the UI
        await save_message(chat_id, "user", persisted_user_message)
        await save_message(chat_id, "assistant", full_response)

    except Exception as e:
        # Never leak raw exception text (file paths, SDK internals, API keys in URLs) to clients.
        # Log the full trace server-side, return a stable reference the user can quote.
        error_ref = uuid.uuid4().hex[:8]
        logger.exception("chat stream failed (ref=%s, chat_id=%s)", error_ref, chat_id)
        safe_message = (
            f"The assistant ran into an internal error (ref: {error_ref}). "
            "Please retry. If this keeps happening, report the ref to the developer."
        )
        yield f"data: {json.dumps({'type': 'error', 'message': safe_message, 'ref': error_ref})}\n\n"
