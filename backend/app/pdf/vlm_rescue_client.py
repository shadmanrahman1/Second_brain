"""
vlm_rescue_client.py — OpenRouter VLM call helper for per-page OCR rescue.

Handles:
  - base64-encoded JPEG vision messages (OpenAI-compatible format)
  - JSON response parsing with tolerance for markdown fences + prose
  - maps any parse failure to a low-confidence sentinel dict

Does NOT contain cascade logic — that lives in vlm_cascade.py.
"""
from __future__ import annotations

import base64
import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# ── System prompt ─────────────────────────────────────────────────────────────
# Byte-identical across all layers so future caching layers (Kimi/Claude prompt
# cache) can re-use the KV entry. Do NOT edit the wording without updating the
# constant in every environment simultaneously.

VLM_RESCUE_SYSTEM_PROMPT: str = (
    "You are transcribing a single page of a scanned document. The page may "
    "contain printed text, handwritten notes, equations, diagrams, or tables. "
    "Transcribe everything you can read in natural reading order.\n\n"
    "Output ONLY a single valid JSON object with this exact schema:\n\n"
    "{\n"
    '  "transcription": "<full text in reading order, preserving line breaks with \\\\n>",\n'
    '  "confidence": "high" | "medium" | "low",\n'
    '  "uncertain_regions": ["<short description of unclear part>", ...],\n'
    '  "has_unreadable_content": <true|false>,\n'
    '  "content_types": ["printed_text" | "handwriting" | "equation" | "diagram" | "table" | "blank", ...]\n'
    "}\n\n"
    "Rules for confidence:\n"
    '- "high": You read everything clearly. No ambiguity.\n'
    '- "medium": You read most of it, but 1-3 words or phrases were ambiguous.\n'
    '- "low": Substantial portions were unreadable, or the image quality was poor.\n\n'
    "If the page is genuinely blank or only contains a logo/watermark, set "
    'confidence="high", transcription to whatever minimal text exists, and '
    'content_types=["blank"].\n\n'
    "Be honest about uncertainty. A lower layer will retry your page if you mark it low."
)


def parse_vlm_json_response(raw: str) -> dict[str, Any]:
    """Tolerant JSON parser — handles ```json fences and prose around JSON.

    On any parse failure returns a low-confidence sentinel so the cascade
    treats the response as unconfident and falls through to the next layer.
    """
    try:
        cleaned = raw.strip()
        # Strip markdown code fences — models often wrap JSON in ```json ... ```
        if cleaned.startswith("```"):
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start >= 0 and end > start:
                cleaned = cleaned[start : end + 1]
        return json.loads(cleaned)
    except Exception:
        logger.debug("VLM response was not valid JSON; treating as low-confidence. Raw[:200]=%s", raw[:200])
        return {
            "transcription": raw[:4000],
            "confidence": "low",
            "uncertain_regions": ["response was not valid JSON"],
            "has_unreadable_content": True,
            "content_types": [],
        }


async def call_vlm_for_page(
    model_id: str,
    page_jpeg_bytes: bytes,
    user_id: str,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Call an OpenRouter vision model for a single page image.

    Args:
        model_id:        OpenRouter model ID (e.g. "google/gemma-4-31b-it:free")
        page_jpeg_bytes: Raw JPEG bytes of the page to transcribe.
        user_id:         Used for cost tracking; passed in extra_body.
        timeout:         Request timeout in seconds (default 45s per spec).

    Returns:
        Parsed dict with keys: transcription, confidence, uncertain_regions,
        has_unreadable_content, content_types.

    Raises:
        httpx.HTTPStatusError with status 429 when rate-limited (caller catches).
        Any other exception propagates to cascade for error recording.
    """
    from openai import AsyncOpenAI

    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        # Try settings as fallback
        try:
            from app.config import settings as _s
            api_key = _s.openrouter_api_key
        except Exception:
            pass

    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        timeout=timeout,
    )

    b64 = base64.b64encode(page_jpeg_bytes).decode()

    messages = [
        {"role": "system", "content": VLM_RESCUE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                },
                {"type": "text", "text": "Transcribe this page."},
            ],
        },
    ]

    logger.debug("VLM rescue call: model=%s user=%s image_bytes=%d", model_id, user_id, len(page_jpeg_bytes))

    response = await client.chat.completions.create(
        model=model_id,
        messages=messages,
        max_tokens=4000,
        temperature=0.0,
        extra_body={
            "task_type": "ocr_rescue",
            "user_id": user_id,
        },
    )

    raw = (response.choices[0].message.content or "").strip()
    parsed = parse_vlm_json_response(raw)
    logger.debug(
        "VLM rescue response: model=%s confidence=%s chars=%d",
        model_id, parsed.get("confidence"), len(parsed.get("transcription", "")),
    )
    return parsed
