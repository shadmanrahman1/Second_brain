"""
Azure Document Intelligence OCR (Phase B+).

Model selection is profile-driven:
  - profile=handwritten | scanned → `prebuilt-read` with `ocrHighResolution`
    feature. `prebuilt-layout`'s table/structure focus actively hurts
    handwriting recall — the OCR engine assumes typed text grids and discards
    confidence-low strokes. `prebuilt-read` is the text-recall engine and
    +ocrHighResolution doubles the effective DPI for fine pen marks.
  - all other profiles → `prebuilt-layout` (paragraphs + tables + figures).

Large file handling (lifts the practical ceiling above Azure's per-request
payload limit):
  - Whole-doc submission first when bytes <= LARGE_FILE_THRESHOLD.
  - On `InvalidContentLength` OR when the file is large, split into single-
    page PDFs with PyMuPDF and submit each in parallel batches of 4.
  - Page results merge back into the same flat list the caller expects.

Falls back to PyMuPDF text extraction when:
  - Azure credentials are not configured
  - Every Azure attempt fails (size + per-page both)
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import logging
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)


# ── Billing context ──────────────────────────────────────────────────────────
# Same pattern as pdf/embeddings.py — the caller wraps extract_layout in
# `with docint_context(user_id=..., source_id=pdf_id):` and the billing
# logger pulls metadata from this contextvar. Avoids changing every signature.

_CURRENT_DOCINT_CONTEXT: contextvars.ContextVar[dict[str, Any] | None] = (
    contextvars.ContextVar("docint_billing_context", default=None)
)


@contextmanager
def docint_context(
    *,
    user_id: str | None,
    source_id: str | None = None,
):
    """Wrap an extract_layout() call to attach billing metadata."""
    token = _CURRENT_DOCINT_CONTEXT.set({
        "user_id": user_id,
        "source_id": source_id,
    })
    try:
        yield
    finally:
        _CURRENT_DOCINT_CONTEXT.reset(token)


def _log_docint(pages: int, model: str) -> None:
    """Best-effort cost log for a DocInt call. Safe-failing — billing must
    never break OCR."""
    try:
        from app.billing.logger import log_azure_docint_sync
        ctx = _CURRENT_DOCINT_CONTEXT.get() or {}
        log_azure_docint_sync(
            user_id=ctx.get("user_id"),
            pages=int(pages),
            model=model,
            source_id=ctx.get("source_id"),
        )
    except Exception as exc:
        logger.debug("docint billing log skipped: %s", exc)


# Profiles that benefit from the read+HiRes recipe instead of layout. Keep
# this list narrow — layout's table extraction is genuinely useful for typed
# academic content and we don't want to flatten it for "auto" or "text".
_HANDWRITING_PROFILES = {"handwritten", "scanned"}

# Try whole-doc first up to this size, then split. Below this we save on
# round-trips; above it we'd just hit InvalidContentLength anyway because
# Azure's per-request limit on S0 is effectively ~10-20 MB depending on
# render features. Tunable via env if needed.
_LARGE_FILE_THRESHOLD_BYTES = 8 * 1024 * 1024  # 8 MB

# Concurrency cap for per-page submissions. Azure DI S0 allows 15 TPS per
# resource; 4 in flight keeps headroom for retries and other callers.
_PAGE_CONCURRENCY = 4

# Pages with rendered payload exceeding this will be downsampled before
# resubmission (handwritten/HiRes 300dpi scans of A4 can hit 2-3 MB per page).
_MAX_SINGLE_PAGE_BYTES = 3 * 1024 * 1024  # 3 MB safety margin under Azure's ~4 MB single-image cap


def _azure_available() -> bool:
    from app.config import settings
    return bool(settings.azure_docint_endpoint and settings.azure_docint_key)


def _select_model_and_features(
    processing_profile: str | None,
) -> tuple[str, list[str] | None]:
    """Pick the Azure DI model + add-on features for a given upload profile.

    Returns (model_id, features_or_None). Features default to ocrHighResolution
    for the handwriting recipe; layout uses no add-ons (its built-in
    structure detection is already on).
    """
    profile = (processing_profile or "").strip().lower()
    if profile in _HANDWRITING_PROFILES:
        return "prebuilt-read", ["ocrHighResolution"]
    return "prebuilt-layout", None


def _build_features(features: list[str] | None):
    """Resolve string feature names to the SDK's enum where possible."""
    if not features:
        return None
    from azure.ai.documentintelligence.models import DocumentAnalysisFeature
    resolved: list[Any] = []
    for f in features:
        enum_val = getattr(DocumentAnalysisFeature, f.upper(), None) \
            or getattr(DocumentAnalysisFeature, "OCR_HIGH_RESOLUTION", None)
        resolved.append(enum_val if enum_val is not None else f)
    return resolved


def _di_client():
    from azure.ai.documentintelligence import DocumentIntelligenceClient
    from azure.core.credentials import AzureKeyCredential
    from app.config import settings
    return DocumentIntelligenceClient(
        endpoint=settings.azure_docint_endpoint,
        credential=AzureKeyCredential(settings.azure_docint_key),
    )


def _table_to_markdown(table: Any) -> str:
    """Convert an Azure DI table object to a markdown string."""
    if not table:
        return ""
    row_count = getattr(table, "row_count", 0)
    col_count = getattr(table, "column_count", 0)
    cells = getattr(table, "cells", []) or []

    if not row_count or not col_count:
        return ""

    grid: list[list[str]] = [[""] * col_count for _ in range(row_count)]
    for cell in cells:
        r = getattr(cell, "row_index", 0)
        c = getattr(cell, "column_index", 0)
        if 0 <= r < row_count and 0 <= c < col_count:
            grid[r][c] = (getattr(cell, "content", "") or "").strip().replace("|", "\\|")

    lines = []
    if grid:
        lines.append("| " + " | ".join(grid[0]) + " |")
        lines.append("| " + " | ".join(["---"] * col_count) + " |")
        for row in grid[1:]:
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _parse_result_pages(
    result: Any,
    *,
    page_offset: int = 0,
) -> dict[int, str]:
    """Turn an Azure DI AnalyzeResult into {page_number: combined_text}.

    `page_offset` shifts the page numbers — needed when this result came from
    a single-page submission and the page is page N of the original doc.
    """
    pages = getattr(result, "pages", []) or []
    page_paragraphs: dict[int, list[str]] = {}

    # prebuilt-read returns lines under each page; prebuilt-layout returns
    # paragraphs spanning pages with bounding regions. Detect and merge.
    has_paragraphs = bool(getattr(result, "paragraphs", None))
    if has_paragraphs:
        for para in (getattr(result, "paragraphs", []) or []):
            content = (getattr(para, "content", "") or "").strip()
            if not content:
                continue
            regions = getattr(para, "bounding_regions", []) or []
            local_page = int(regions[0].page_number) if regions else 1
            page_num = local_page + page_offset
            page_paragraphs.setdefault(page_num, []).append(content)
    else:
        for page in pages:
            local_page = int(getattr(page, "page_number", 1) or 1)
            page_num = local_page + page_offset
            lines = getattr(page, "lines", []) or []
            buf: list[str] = []
            for line in lines:
                txt = (getattr(line, "content", "") or "").strip()
                if txt:
                    buf.append(txt)
            if buf:
                page_paragraphs.setdefault(page_num, []).append("\n".join(buf))

    page_tables: dict[int, list[str]] = {}
    for table in (getattr(result, "tables", []) or []):
        md = _table_to_markdown(table)
        if not md:
            continue
        regions = getattr(table, "bounding_regions", []) or []
        local_page = int(regions[0].page_number) if regions else 1
        page_num = local_page + page_offset
        page_tables.setdefault(page_num, []).append(md)

    page_text: dict[int, str] = {}
    all_page_nums = set(page_paragraphs.keys()) | set(page_tables.keys())
    for page_num in sorted(all_page_nums):
        parts: list[str] = []
        parts.extend(page_paragraphs.get(page_num, []))
        parts.extend(page_tables.get(page_num, []))
        combined = "\n\n".join(parts).strip()
        if combined:
            page_text[page_num] = combined
    return page_text


def _submit_to_azure(
    pdf_bytes: bytes,
    model_id: str,
    features: list[str] | None,
) -> Any:
    """One synchronous Azure DI submission. Returns the AnalyzeResult."""
    from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
    body = AnalyzeDocumentRequest(bytes_source=pdf_bytes)
    poll_kwargs: dict[str, Any] = {"body": body}
    resolved = _build_features(features)
    if resolved:
        poll_kwargs["features"] = resolved
    client = _di_client()
    poller = client.begin_analyze_document(model_id, **poll_kwargs)
    return poller.result()


def _split_pdf_to_pages(pdf_bytes: bytes) -> list[tuple[int, bytes]]:
    """Slice the source PDF into single-page PDF byte buffers.

    Returns [(page_number, page_bytes), ...] with 1-based page numbers.
    Each output is a standalone PDF document with one page — small enough
    to fit inside Azure DI's per-request payload limit even with HiRes.
    """
    import fitz
    src = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        out: list[tuple[int, bytes]] = []
        for i in range(src.page_count):
            dst = fitz.open()
            try:
                dst.insert_pdf(src, from_page=i, to_page=i)
                buf = dst.tobytes()
                out.append((i + 1, buf))
            finally:
                dst.close()
        return out
    finally:
        src.close()


def _downsample_pdf_page(pdf_bytes: bytes, page_number: int) -> bytes:
    """If a single-page PDF is still too big for Azure (high-DPI scan), render
    it to a 200dpi JPEG-backed PDF instead. Trades some clarity for fit."""
    import fitz
    src = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        page = src.load_page(0)
        # 200 DPI is a sweet spot for handwriting; below 150 loses pen detail.
        pix = page.get_pixmap(matrix=fitz.Matrix(200/72, 200/72), alpha=False)
        jpeg = pix.tobytes("jpeg", jpg_quality=82)
        dst = fitz.open()
        try:
            rect = fitz.Rect(0, 0, pix.width, pix.height)
            page2 = dst.new_page(width=pix.width, height=pix.height)
            page2.insert_image(rect, stream=jpeg)
            buf = dst.tobytes()
            logger.info(
                "Downsampled page %d: %d → %d bytes",
                page_number, len(pdf_bytes), len(buf),
            )
            return buf
        finally:
            dst.close()
    finally:
        src.close()


def render_page_to_jpeg(single_page_pdf_bytes: bytes, dpi: int = 200) -> bytes:
    """Render a single-page PDF to JPEG bytes for VLM vision calls.

    Used by the VLM rescue cascade (Fix 7-bis). Produces a JPEG at `dpi`
    resolution — 200 DPI is the sweet spot for handwritten pages (fine pen
    detail without creating an oversized payload).

    Args:
        single_page_pdf_bytes: bytes of a single-page PDF (from _split_pdf_to_pages).
        dpi: render resolution. Default 200 matches VLM_RESCUE_PAGE_IMAGE_DPI.

    Returns:
        Raw JPEG bytes ready for base64-encoding into a VLM vision message.
    """
    import fitz
    doc = fitz.open(stream=single_page_pdf_bytes, filetype="pdf")
    try:
        page = doc[0]
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        return pix.tobytes("jpeg", jpg_quality=85)
    finally:
        doc.close()


def _page_confidence_metadata(result: Any, page_number: int) -> dict[str, Any]:
    """Extract per-page confidence flags from an Azure DI AnalyzeResult.

    Returns a dict with:
        has_handwriting   — True if any word has a handwriting style.
        avg_confidence    — Mean word-level confidence (0.0–1.0). 1.0 if none.
        low_confidence_lines — Count of lines where avg word confidence < 0.75.
        needs_rescue      — True when confidence falls below the quality gate.
    """
    pages = getattr(result, "pages", []) or []
    target_page = None
    for p in pages:
        local_pn = int(getattr(p, "page_number", 1) or 1)
        # When called from per-page mode page_number is already 1
        if local_pn == 1 or local_pn == page_number:
            target_page = p
            break
    if target_page is None and pages:
        target_page = pages[0]

    if target_page is None:
        return {
            "has_handwriting": False,
            "avg_confidence": 1.0,
            "low_confidence_lines": 0,
            "needs_rescue": False,
        }

    words = getattr(target_page, "words", []) or []
    has_handwriting = False
    confidences: list[float] = []
    for w in words:
        kind = str(getattr(w, "kind", "") or "").lower()
        if "handwriting" in kind or "handwritten" in kind:
            has_handwriting = True
        conf = getattr(w, "confidence", None)
        if conf is not None:
            try:
                confidences.append(float(conf))
            except (TypeError, ValueError):
                pass

    # Also check page-level style for handwriting signal
    styles = getattr(result, "styles", []) or []
    for style in styles:
        is_hw = getattr(style, "is_handwritten", False)
        if is_hw:
            has_handwriting = True
            break

    avg_conf = sum(confidences) / len(confidences) if confidences else 1.0

    # Count lines where the average word confidence is below 0.75
    lines = getattr(target_page, "lines", []) or []
    low_conf_lines = 0
    for line in lines:
        line_words = getattr(line, "words", []) or []
        if not line_words:
            continue
        line_confs = []
        for lw in line_words:
            c = getattr(lw, "confidence", None)
            if c is not None:
                try:
                    line_confs.append(float(c))
                except (TypeError, ValueError):
                    pass
        if line_confs and (sum(line_confs) / len(line_confs)) < 0.75:
            low_conf_lines += 1

    needs_rescue = (
        avg_conf < 0.90
        or (has_handwriting and avg_conf < 0.92)
        or low_conf_lines >= 3
    )

    return {
        "has_handwriting": has_handwriting,
        "avg_confidence": round(avg_conf, 4),
        "low_confidence_lines": low_conf_lines,
        "needs_rescue": needs_rescue,
    }


def _submit_one_page(
    page_number: int,
    page_bytes: bytes,
    model_id: str,
    features: list[str] | None,
) -> tuple[int, dict[int, str] | None, str | None, dict[str, Any]]:
    """Submit one page to Azure, returning parsed text, an error string,
    and per-page confidence metadata."""
    payload = page_bytes
    if len(payload) > _MAX_SINGLE_PAGE_BYTES:
        try:
            payload = _downsample_pdf_page(payload, page_number)
        except Exception as exc:
            logger.warning("Page %d downsample failed: %s", page_number, exc)

    empty_meta: dict[str, Any] = {
        "has_handwriting": False,
        "avg_confidence": 1.0,
        "low_confidence_lines": 0,
        "needs_rescue": False,
    }

    try:
        result = _submit_to_azure(payload, model_id, features)
    except Exception as exc:
        msg = str(exc)
        # If HiRes is still too big at single-page level, retry without it.
        if features and "InvalidContentLength" in msg and model_id == "prebuilt-read":
            logger.warning(
                "Page %d still too large with HiRes; retrying without.",
                page_number,
            )
            try:
                result = _submit_to_azure(payload, model_id, None)
            except Exception as exc2:
                return page_number, None, str(exc2), empty_meta
        else:
            return page_number, None, msg, empty_meta

    page_text = _parse_result_pages(result, page_offset=page_number - 1)
    conf_meta = _page_confidence_metadata(result, page_number)
    return page_number, page_text, None, conf_meta


def _extract_per_page(
    pdf_bytes: bytes,
    model_id: str,
    features: list[str] | None,
    source_tag: str,
    processing_profile: str | None,
    max_pages: int,
) -> list[dict[str, Any]]:
    """Split the PDF and submit each page concurrently to Azure DI.

    Each returned chunk dict includes per-page confidence metadata:
        has_handwriting, avg_confidence, low_confidence_lines, needs_rescue
    and the raw single_page_pdf_bytes so the VLM cascade can render it
    without re-splitting the whole document.
    """
    pages = _split_pdf_to_pages(pdf_bytes)
    if not pages:
        return []
    if len(pages) > max_pages:
        logger.info(
            "Capping per-page submission at max_pages=%d (have %d).",
            max_pages, len(pages),
        )
        pages = pages[:max_pages]

    logger.info(
        "Azure DI per-page mode: %d pages, concurrency=%d, model=%s, features=%s",
        len(pages), _PAGE_CONCURRENCY, model_id, features,
    )

    # Keep the original single-page bytes keyed by page_number so we can
    # attach them to chunks and render JEPGs for the VLM cascade.
    page_bytes_map: dict[int, bytes] = {pn: pb for pn, pb in pages}
    page_text_all: dict[int, str] = {}
    page_conf_all: dict[int, dict[str, Any]] = {}
    failures: list[tuple[int, str]] = []
    successful_pages = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=_PAGE_CONCURRENCY) as ex:
        futures = {
            ex.submit(_submit_one_page, pn, pb, model_id, features): pn
            for pn, pb in pages
        }
        done_count = 0
        for fut in concurrent.futures.as_completed(futures):
            page_num, page_text, err, conf_meta = fut.result()
            done_count += 1
            if err:
                failures.append((page_num, err))
                logger.warning("Page %d failed: %s", page_num, err[:200])
                continue
            if page_text:
                for pn, txt in page_text.items():
                    page_text_all[pn] = txt
                page_conf_all[page_num] = conf_meta
                successful_pages += 1
            if done_count % 5 == 0 or done_count == len(pages):
                logger.info("Per-page progress: %d/%d", done_count, len(pages))

    if successful_pages > 0:
        _log_docint(successful_pages, model_id)

    if failures:
        logger.warning(
            "%d/%d pages failed during per-page OCR. First failures: %s",
            len(failures), len(pages), failures[:3],
        )

    if not page_text_all:
        raise RuntimeError(
            f"Per-page Azure DI returned no usable text "
            f"({len(failures)}/{len(pages)} pages failed). First: {failures[:1]}"
        )

    rescue_needed = sum(
        1 for m in page_conf_all.values() if m.get("needs_rescue")
    )
    logger.info(
        "Azure DI per-page extracted %d page-chunks (model=%s) — "
        "%d pages need VLM rescue",
        len(page_text_all), model_id, rescue_needed,
    )

    chunks: list[dict[str, Any]] = []
    for page_num in sorted(page_text_all.keys()):
        conf_meta = page_conf_all.get(page_num, {
            "has_handwriting": False,
            "avg_confidence": 1.0,
            "low_confidence_lines": 0,
            "needs_rescue": False,
        })
        chunks.append({
            "text": page_text_all[page_num],
            "page_number": page_num,
            "source": source_tag + "_paged",
            "processing_profile": (processing_profile or "auto").lower(),
            # Confidence metadata (Fix 7-bis)
            "has_handwriting": conf_meta["has_handwriting"],
            "avg_confidence": conf_meta["avg_confidence"],
            "low_confidence_lines": conf_meta["low_confidence_lines"],
            "needs_rescue": conf_meta["needs_rescue"],
            "final_ocr_layer": "azure",
            "cascade_trail": [{"layer": "azure", "was_confident": not conf_meta["needs_rescue"],
                               "output_chars": len(page_text_all[page_num])}],
            "all_layers_uncertain": False,
            # Raw single-page PDF bytes — used by VLM cascade to render JPEG.
            # NOT stored in the vector DB — stripped before upsert.
            "_single_page_pdf_bytes": page_bytes_map.get(page_num, b""),
        })
    return chunks


def extract_with_azure(
    pdf_bytes: bytes,
    max_pages: int = 200,
    processing_profile: str | None = None,
) -> list[dict[str, Any]]:
    """
    Run Azure Document Intelligence on raw PDF bytes.

    Returns a flat list of dicts:
        {"text": str, "page_number": int, "source": ..., "processing_profile": str}

    Strategy:
      1. Small docs (< _LARGE_FILE_THRESHOLD_BYTES): try whole-doc submission.
      2. Large docs OR whole-doc that hit InvalidContentLength: per-page split.

    Raises RuntimeError if Azure is not configured or all attempts fail.
    """
    if not _azure_available():
        raise RuntimeError("Azure Document Intelligence not configured")

    model_id, features = _select_model_and_features(processing_profile)
    source_tag = "azure_read_hires" if model_id == "prebuilt-read" else "azure_layout"

    logger.info(
        "Azure DI: model=%s features=%s profile=%s bytes=%d",
        model_id, features, processing_profile, len(pdf_bytes),
    )

    # Step 1 — whole-doc attempt for small files only. For large docs, skip
    # straight to per-page to avoid wasting a guaranteed-to-fail round trip.
    if len(pdf_bytes) <= _LARGE_FILE_THRESHOLD_BYTES:
        try:
            result = _submit_to_azure(pdf_bytes, model_id, features)
            page_text_map = _parse_result_pages(result)
            # Split the source PDF into per-page bytes so any weak page can
            # be rendered as JPEG and routed through the VLM cascade later.
            # Without this, small handwritten PDFs (which take the whole-doc
            # path) silently bypass rescue. Cheap — PyMuPDF split is O(pages).
            try:
                per_page_bytes = dict(_split_pdf_to_pages(pdf_bytes))
            except Exception as _split_exc:
                logger.debug("whole-doc per-page split for rescue failed: %s", _split_exc)
                per_page_bytes = {}
            chunks: list[dict[str, Any]] = []
            for page_num in sorted(page_text_map.keys())[:max_pages]:
                conf_meta = _page_confidence_metadata(result, page_num)
                chunks.append({
                    "text": page_text_map[page_num],
                    "page_number": page_num,
                    "source": source_tag,
                    "processing_profile": (processing_profile or "auto").lower(),
                    # Per-page rescue metadata. Mirrors what _extract_per_page
                    # produces so the cascade orchestrator can treat both paths
                    # uniformly.
                    "has_handwriting": conf_meta["has_handwriting"],
                    "avg_confidence": conf_meta["avg_confidence"],
                    "low_confidence_lines": conf_meta["low_confidence_lines"],
                    "needs_rescue": conf_meta["needs_rescue"],
                    "final_ocr_layer": "azure",
                    "cascade_trail": [{
                        "layer": "azure",
                        "was_confident": not conf_meta["needs_rescue"],
                        "output_chars": len(page_text_map[page_num]),
                    }],
                    "all_layers_uncertain": False,
                    "_single_page_pdf_bytes": per_page_bytes.get(page_num, b""),
                })
            # Bill the actual pages Azure processed (not chunk count — Azure
            # charges per page regardless of how many chunks we sliced it into).
            pages_count = len(getattr(result, "pages", []) or []) or len(chunks)
            _log_docint(pages_count, model_id)
            logger.info(
                "Azure DI extracted %d page-chunks (whole-doc, model=%s, billed_pages=%d, rescue_needed=%d)",
                len(chunks), model_id, pages_count,
                sum(1 for c in chunks if c.get("needs_rescue")),
            )
            return chunks
        except Exception as exc:
            msg = str(exc)
            if "InvalidContentLength" in msg:
                logger.warning(
                    "Whole-doc Azure DI hit InvalidContentLength; falling back to per-page split."
                )
            else:
                # Non-size error: try once more without HiRes (the cheap shot)
                # before going per-page, since per-page is much slower.
                if features and model_id == "prebuilt-read":
                    logger.warning(
                        "Azure DI whole-doc failed (%s); retrying without HiRes.",
                        msg[:120],
                    )
                    try:
                        result = _submit_to_azure(pdf_bytes, model_id, None)
                        page_text_map = _parse_result_pages(result)
                        try:
                            per_page_bytes = dict(_split_pdf_to_pages(pdf_bytes))
                        except Exception:
                            per_page_bytes = {}
                        chunks = []
                        for page_num in sorted(page_text_map.keys())[:max_pages]:
                            conf_meta = _page_confidence_metadata(result, page_num)
                            chunks.append({
                                "text": page_text_map[page_num],
                                "page_number": page_num,
                                "source": "azure_read",
                                "processing_profile": (processing_profile or "auto").lower(),
                                "has_handwriting": conf_meta["has_handwriting"],
                                "avg_confidence": conf_meta["avg_confidence"],
                                "low_confidence_lines": conf_meta["low_confidence_lines"],
                                "needs_rescue": conf_meta["needs_rescue"],
                                "final_ocr_layer": "azure",
                                "cascade_trail": [{
                                    "layer": "azure",
                                    "was_confident": not conf_meta["needs_rescue"],
                                    "output_chars": len(page_text_map[page_num]),
                                }],
                                "all_layers_uncertain": False,
                                "_single_page_pdf_bytes": per_page_bytes.get(page_num, b""),
                            })
                        pages_count = len(getattr(result, "pages", []) or []) or len(chunks)
                        _log_docint(pages_count, model_id)
                        return chunks
                    except Exception as exc2:
                        msg2 = str(exc2)
                        if "InvalidContentLength" not in msg2:
                            raise
                        # else fall through to per-page
                else:
                    raise

    # Step 2 — per-page split with concurrent submission.
    return _extract_per_page(
        pdf_bytes,
        model_id,
        features,
        source_tag,
        processing_profile,
        max_pages,
    )


def extract_layout(
    pdf_bytes: bytes,
    *,
    max_pages: int = 200,
    processing_profile: str | None = None,
) -> list[dict[str, Any]] | None:
    """
    Public entry point.  Returns Azure-extracted chunks, or None if Azure
    is unavailable (caller falls back to PyMuPDF).

    `processing_profile` selects the engine: 'handwritten' or 'scanned' triggers
    prebuilt-read + ocrHighResolution; everything else uses prebuilt-layout.
    Large files are automatically split into per-page submissions.
    """
    if not _azure_available():
        logger.debug("Azure OCR skipped: credentials not configured")
        return None
    try:
        return extract_with_azure(
            pdf_bytes,
            max_pages=max_pages,
            processing_profile=processing_profile,
        )
    except Exception as exc:
        logger.warning("Azure Document Intelligence failed, falling back to PyMuPDF: %s", exc)
        return None
