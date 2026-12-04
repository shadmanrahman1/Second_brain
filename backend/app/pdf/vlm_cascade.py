"""
vlm_cascade.py — Per-page VLM rescue cascade orchestrator (Fix 7-bis).

Cascade layers (in order):
  1. Azure DI               — already run by azure_ocr.py; result is in chunk["text"]
  2. google/gemma-4-31b-it:free  — free VLM; rate-limited to 20 req/min
  3. google/gemini-2.5-flash-lite — cheap; ~$0.0007/page
  4. openai/gpt-5-mini           — premium; ~$0.0024/page

Quality modes:
  free_only  — Layers 1+2 only (always 0 cost)
  standard   — Layers 1+2+3 (default)
  frontier   — Layers 1+2+3+4

Model IDs are read from env vars — never hardcoded here.
Concurrency: asyncio.Semaphore(VLM_RESCUE_MAX_CONCURRENT) shared across all
pages of one PDF (default 3).
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# ── Layer configuration ───────────────────────────────────────────────────────

def _layer2_model() -> str:
    return os.environ.get("VLM_RESCUE_LAYER2_MODEL", "google/gemma-4-31b-it:free")

def _layer3_model() -> str:
    return os.environ.get("VLM_RESCUE_LAYER3_MODEL", "google/gemini-2.5-flash-lite")

def _layer4_model() -> str:
    return os.environ.get("VLM_RESCUE_LAYER4_MODEL", "openai/gpt-5-mini")

def _default_quality_mode() -> str:
    return os.environ.get("VLM_RESCUE_DEFAULT_QUALITY_MODE", "standard")

def _max_concurrent() -> int:
    try:
        return int(os.environ.get("VLM_RESCUE_MAX_CONCURRENT", "3"))
    except ValueError:
        return 3

def _page_image_dpi() -> int:
    try:
        return int(os.environ.get("VLM_RESCUE_PAGE_IMAGE_DPI", "200"))
    except ValueError:
        return 200

def _timeout() -> float:
    try:
        return float(os.environ.get("VLM_RESCUE_TIMEOUT_SECONDS", "45"))
    except ValueError:
        return 45.0


def _layers_for_mode(quality_mode: str) -> list[tuple[str, str]]:
    """Return ordered (layer_name, model_id) pairs for the given quality mode."""
    mode = (quality_mode or _default_quality_mode()).strip().lower()
    layers = [("gemma", _layer2_model())]
    if mode in ("standard", "frontier"):
        layers.append(("gemini", _layer3_model()))
    if mode == "frontier":
        layers.append(("gpt5", _layer4_model()))
    return layers


# ── Confidence gate ───────────────────────────────────────────────────────────

def vlm_result_is_confident(parsed_response: dict[str, Any]) -> bool:
    """Return True only when the VLM reports high confidence with real content."""
    return (
        parsed_response.get("confidence") == "high"
        and parsed_response.get("has_unreadable_content") is False
        and len(parsed_response.get("transcription", "")) >= 30
    )


# ── Per-page cascade ──────────────────────────────────────────────────────────

async def process_page_with_cascade(
    page_jpeg_bytes: bytes,
    page_num: int,
    quality_mode: str,
    user_id: str,
    semaphore: asyncio.Semaphore | None = None,
) -> dict[str, Any]:
    """Run the VLM rescue cascade for one page.

    Args:
        page_jpeg_bytes: JPEG image of the page (from render_page_to_jpeg).
        page_num:        1-based page number (for logging and result tagging).
        quality_mode:    "free_only" | "standard" | "frontier"
        user_id:         For cost tracking.
        semaphore:       Shared asyncio.Semaphore limiting concurrent VLM calls.
                         If None, a local semaphore of size 1 is used.

    Returns:
        {
            "page_num":           int,
            "final_text":         str,
            "final_layer":        str,   # "gemma" | "gemini" | "gpt5"
            "cascade_trail":      list,
            "all_layers_uncertain": bool,
        }
    """
    from app.pdf.vlm_rescue_client import call_vlm_for_page

    if semaphore is None:
        semaphore = asyncio.Semaphore(1)

    layers = _layers_for_mode(quality_mode)
    cascade_trail: list[dict[str, Any]] = []
    best_texts: list[tuple[str, str]] = []  # (layer_name, text)

    for layer_name, model_id in layers:
        async with semaphore:
            try:
                parsed = await call_vlm_for_page(
                    model_id=model_id,
                    page_jpeg_bytes=page_jpeg_bytes,
                    user_id=user_id,
                    timeout=_timeout(),
                )
            except Exception as exc:
                exc_str = str(exc)
                is_rate_limit = "429" in exc_str or "rate_limit" in exc_str.lower() or "rate limit" in exc_str.lower()
                error_label = "rate_limit" if is_rate_limit else exc_str[:120]
                logger.warning(
                    "VLM cascade page %d layer=%s error: %s",
                    page_num, layer_name, error_label,
                )
                cascade_trail.append({
                    "layer": layer_name,
                    "model": model_id,
                    "was_confident": False,
                    "output_chars": 0,
                    "error": error_label,
                })
                # Rate-limit or any exception → fall through to next layer
                continue

        transcript = parsed.get("transcription", "")
        confident = vlm_result_is_confident(parsed)

        cascade_trail.append({
            "layer": layer_name,
            "model": model_id,
            "confidence": parsed.get("confidence", "unknown"),
            "was_confident": confident,
            "output_chars": len(transcript),
            "has_unreadable_content": parsed.get("has_unreadable_content"),
            "uncertain_regions": parsed.get("uncertain_regions", []),
            "content_types": parsed.get("content_types", []),
        })

        best_texts.append((layer_name, transcript))

        if confident:
            logger.info(
                "VLM cascade page %d: DONE at layer=%s (confident, %d chars)",
                page_num, layer_name, len(transcript),
            )
            return {
                "page_num": page_num,
                "final_text": transcript,
                "final_layer": layer_name,
                "cascade_trail": cascade_trail,
                "all_layers_uncertain": False,
            }

        logger.info(
            "VLM cascade page %d: layer=%s NOT confident (conf=%s, chars=%d) → next",
            page_num, layer_name, parsed.get("confidence"), len(transcript),
        )

    # No layer was confident — use the longest text across all attempts
    all_uncertain = True
    if best_texts:
        best_layer, best_text = max(best_texts, key=lambda t: len(t[1]))
    else:
        best_layer, best_text = "gemma", ""

    logger.warning(
        "VLM cascade page %d: ALL LAYERS UNCERTAIN — using longest result (%s, %d chars)",
        page_num, best_layer, len(best_text),
    )
    return {
        "page_num": page_num,
        "final_text": best_text,
        "final_layer": best_layer,
        "cascade_trail": cascade_trail,
        "all_layers_uncertain": all_uncertain,
    }


# ── PDF-level rescue orchestrator ─────────────────────────────────────────────

async def run_vlm_rescue_for_pdf(
    page_chunks: list[dict[str, Any]],
    quality_mode: str,
    user_id: str,
) -> list[dict[str, Any]]:
    """Run the VLM rescue cascade over all pages that need it.

    Mutates page_chunks in place: updates text, final_ocr_layer, cascade_trail,
    all_layers_uncertain for rescued pages.

    Args:
        page_chunks:  List of page dicts from _extract_per_page() (with
                      needs_rescue, _single_page_pdf_bytes, etc.).
        quality_mode: "free_only" | "standard" | "frontier"
        user_id:      For cost tracking.

    Returns:
        The same list (mutated), now with final OCR layer info on every page.
    """
    from app.pdf.azure_ocr import render_page_to_jpeg

    rescue_indices = [
        i for i, chunk in enumerate(page_chunks)
        if chunk.get("needs_rescue") and chunk.get("_single_page_pdf_bytes")
    ]

    if not rescue_indices:
        logger.info("VLM rescue: no pages need rescue (all Azure-confident).")
        _stamp_azure_only(page_chunks)
        return page_chunks

    sem = asyncio.Semaphore(_max_concurrent())
    dpi = _page_image_dpi()

    logger.info(
        "VLM rescue: %d/%d pages need rescue (mode=%s, concurrency=%d, dpi=%d)",
        len(rescue_indices), len(page_chunks), quality_mode, _max_concurrent(), dpi,
    )

    async def rescue_one(idx: int) -> tuple[int, dict[str, Any] | Exception]:
        chunk = page_chunks[idx]
        page_num = chunk.get("page_number", idx + 1)
        try:
            pdf_bytes = chunk["_single_page_pdf_bytes"]
            jpeg = await asyncio.to_thread(render_page_to_jpeg, pdf_bytes, dpi)
            result = await process_page_with_cascade(
                jpeg, page_num, quality_mode, user_id, semaphore=sem
            )
            return idx, result
        except Exception as exc:
            logger.error("VLM rescue page %d failed: %s", page_num, exc)
            return idx, exc

    tasks = [rescue_one(i) for i in rescue_indices]
    results = await asyncio.gather(*tasks)

    # Tally for ocr_summary log
    layer_counts: dict[str, int] = {"azure": 0, "gemma": 0, "gemini": 0, "gpt5": 0}
    all_uncertain_count = 0

    for chunk in page_chunks:
        if not chunk.get("needs_rescue"):
            layer_counts["azure"] += 1

    for idx, result in results:
        if isinstance(result, Exception):
            # Keep Azure text, mark as uncertain
            page_chunks[idx]["final_ocr_layer"] = "azure"
            page_chunks[idx]["all_layers_uncertain"] = True
            page_chunks[idx].pop("_single_page_pdf_bytes", None)
            layer_counts["azure"] += 1
            continue

        # Patch the page chunk with cascade results
        page_chunks[idx]["text"] = result["final_text"] or page_chunks[idx].get("text", "")
        page_chunks[idx]["final_ocr_layer"] = result["final_layer"]
        page_chunks[idx]["cascade_trail"] = (
            page_chunks[idx].get("cascade_trail", []) + result["cascade_trail"]
        )
        page_chunks[idx]["all_layers_uncertain"] = result["all_layers_uncertain"]
        page_chunks[idx].pop("_single_page_pdf_bytes", None)

        layer = result["final_layer"]
        layer_counts[layer] = layer_counts.get(layer, 0) + 1
        if result["all_layers_uncertain"]:
            all_uncertain_count += 1

    # Stamp pages that didn't need rescue with azure metadata
    for chunk in page_chunks:
        if "_single_page_pdf_bytes" in chunk:
            chunk.pop("_single_page_pdf_bytes")
        if "final_ocr_layer" not in chunk:
            chunk["final_ocr_layer"] = "azure"
            chunk["all_layers_uncertain"] = False

    logger.info(
        "[ocr_summary] rescue_complete by_layer=azure:%d,gemma:%d,gemini:%d,gpt5:%d "
        "all_uncertain=%d mode=%s",
        layer_counts.get("azure", 0),
        layer_counts.get("gemma", 0),
        layer_counts.get("gemini", 0),
        layer_counts.get("gpt5", 0),
        all_uncertain_count,
        quality_mode,
    )
    return page_chunks


def _stamp_azure_only(page_chunks: list[dict[str, Any]]) -> None:
    """Mark every page as azure-final when no rescue was needed."""
    for chunk in page_chunks:
        chunk.pop("_single_page_pdf_bytes", None)
        if "final_ocr_layer" not in chunk:
            chunk["final_ocr_layer"] = "azure"
        if "all_layers_uncertain" not in chunk:
            chunk["all_layers_uncertain"] = False
