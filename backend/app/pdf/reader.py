"""Structured document reader for PDFs and images.

Handles:
  - Native PDF text layer + reading order + Markdown tables
  - Printed page labels vs physical PDF page indices (margin + PDF labels)
  - Outline/TOC + running heading hierarchy
  - Bitmap + vector figure detection with internal diagram labels, captions, and bboxes
  - Equation-preserving chunking
  - Local CPU OCR fallback (RapidOCR + Windows 11 WinRT OCR fallback) with uncertainty flags
  - Deterministic disk caching by (content_hash, parser_settings_hash)
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.storage.sqlite_store import get_library_dir

logger = logging.getLogger(__name__)

_RAPID_OCR = None
_RAPID_OCR_LOCK = threading.Lock()
_RAPID_OCR_FAILED = False

_CAPTION_RE = re.compile(
    r"^(?:figure|fig\.?|scheme|diagram|chart|table|চিত্র)\s*[\d\.a-zA-Z]*\s*[:\.\-–—]?",
    re.IGNORECASE,
)
_EQUATION_RE = re.compile(
    r"(?:=|\\sum|\\int|\\alpha|\\beta|\\sigma|\\bar\{|\\sqrt|q\s*\(|p_\\theta|p\s*\(|∇|∑|∫|∂|≈|≤|≥)"
)
_ROMAN_RE = re.compile(r"^[ivxlcdm]{1,7}$", re.IGNORECASE)
_ARABIC_PAGE_RE = re.compile(r"^(?:page\s*)?(\d{1,4})$", re.IGNORECASE)
_HEADING_PREFIX_RE = re.compile(
    r"^(?:chapter\s+\d+|section\s+\d+|\d+(?:\.\d+){0,3}\s+[A-Z\u0980-\u09FF])",
    re.IGNORECASE,
)


def compute_parser_settings_hash(
    processing_profile: str = "auto",
    quality_mode: str = "standard",
    privacy_mode: str = "local_default",
) -> str:
    raw = f"{processing_profile}:{quality_mode}:{privacy_mode}:v2"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def image_bytes_to_pdf_bytes(image_bytes: bytes, filename: str = "image.png") -> bytes:
    """Wrap a standalone image (PNG/JPG/WEBP) losslessly into a 1-page PDF."""
    img = fitz.open(stream=image_bytes, filetype=Path(filename).suffix.lstrip(".") or "png")
    try:
        pdf_bytes = img.convert_to_pdf()
        return pdf_bytes
    finally:
        img.close()


def _get_rapid_ocr():
    global _RAPID_OCR, _RAPID_OCR_FAILED
    if _RAPID_OCR is not None:
        return _RAPID_OCR
    if _RAPID_OCR_FAILED:
        return None
    with _RAPID_OCR_LOCK:
        if _RAPID_OCR is not None:
            return _RAPID_OCR
        if _RAPID_OCR_FAILED:
            return None
        try:
            from rapidocr_onnxruntime import RapidOCR

            _RAPID_OCR = RapidOCR()
            return _RAPID_OCR
        except Exception as exc:
            logger.warning("RapidOCR unavailable (%s); will use WinRT fallback if needed.", exc)
            _RAPID_OCR_FAILED = True
            return None


def _winrt_ocr_png_bytes(png_bytes: bytes) -> tuple[str, float]:
    """Windows 11 built-in CPU OCR fallback via Windows.Media.Ocr."""
    if sys.platform != "win32" or not png_bytes:
        return "", 0.0
    import tempfile

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tf.write(png_bytes)
            tmp_path = tf.name

        ps_script = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
[void][Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' }})[0]
function Await($WinRtTask, $ResultType) {{
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}}
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync("{tmp_path}")) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) {{ exit 0 }}
$result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
Write-Output $result.Text
"""
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=25,
        )
        text = (proc.stdout or "").strip()
        # WinRT OCR does not return per-line confidence scores; treat as moderate unless dense.
        conf = 0.78 if len(text) >= 40 else 0.55
        return text, conf
    except Exception as exc:
        logger.debug("WinRT OCR fallback failed: %s", exc)
        return "", 0.0
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def run_cpu_ocr_on_png(png_bytes: bytes) -> tuple[str, float, str]:
    """Run local CPU OCR on PNG bytes. Returns (text, mean_confidence, engine_name)."""
    if not png_bytes:
        return "", 0.0, "none"

    ocr = _get_rapid_ocr()
    if ocr is not None:
        try:
            import numpy as np
            from PIL import Image

            img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            arr = np.array(img)
            result, _ = ocr(arr)
            if result:
                lines: list[str] = []
                confs: list[float] = []
                for item in result:
                    if len(item) >= 3:
                        txt = str(item[1] or "").strip()
                        conf = float(item[2] or 0.0)
                        if txt:
                            lines.append(txt)
                            confs.append(conf)
                mean_conf = sum(confs) / len(confs) if confs else 0.0
                return "\n".join(lines).strip(), mean_conf, "rapidocr_cpu"
            return "", 0.0, "rapidocr_cpu"
        except Exception as exc:
            logger.warning("RapidOCR execution error: %s", exc)

    win_text, win_conf = _winrt_ocr_png_bytes(png_bytes)
    if win_text:
        return win_text, win_conf, "winrt_cpu"
    return "", 0.0, "none"


def _normalize_line(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _detect_margin_page_label(page: Any) -> str:
    """Inspect top/bottom 10% margins for a printed page number (Arabic or Roman)."""
    h = float(page.rect.height or 1.0)
    try:
        blocks = page.get_text("blocks") or []
    except Exception:
        return ""

    candidates: list[tuple[float, str]] = []
    for b in blocks:
        if not isinstance(b, (tuple, list)) or len(b) < 5:
            continue
        if len(b) > 6 and int(b[6] or 0) != 0:
            continue
        y0, y1 = float(b[1]), float(b[3])
        if y0 > 0.12 * h and y1 < 0.88 * h:
            continue
        txt = _normalize_line(str(b[4] or ""))
        if not txt or len(txt) > 16:
            continue
        if _ROMAN_RE.match(txt):
            candidates.append((y1, txt.lower()))
        else:
            m = _ARABIC_PAGE_RE.match(txt)
            if m:
                candidates.append((y1, m.group(1)))

    if not candidates:
        return ""
    # Prefer footer over header
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _extract_page_headings(page: Any) -> list[str]:
    """Detect section/chapter headings on a page using font size + numbering heuristics."""
    headings: list[str] = []
    try:
        pdict = page.get_text("dict") or {}
    except Exception:
        return headings

    sizes: list[float] = []
    line_records: list[tuple[float, float, bool, str]] = []
    for b in pdict.get("blocks", []):
        if int(b.get("type", -1)) != 0:
            continue
        for line in b.get("lines", []):
            spans = line.get("spans", [])
            if not spans:
                continue
            txt = _normalize_line("".join(str(s.get("text", "")) for s in spans))
            if not txt:
                continue
            max_sz = max(float(s.get("size", 10.0) or 10.0) for s in spans)
            is_bold = any(bool((s.get("flags", 0) or 0) & 16) or "bold" in str(s.get("font", "")).lower() for s in spans)
            y0 = float(line.get("bbox", [0, 0, 0, 0])[1])
            sizes.append(max_sz)
            line_records.append((y0, max_sz, is_bold, txt))

    median_sz = sorted(sizes)[len(sizes) // 2] if sizes else 11.0
    line_records.sort(key=lambda r: r[0])

    for _, sz, is_bold, txt in line_records:
        if len(txt) > 120 or len(txt) < 3:
            continue
        if sz >= median_sz * 1.18 or (is_bold and _HEADING_PREFIX_RE.match(txt)):
            if not _CAPTION_RE.match(txt):
                if txt not in headings:
                    headings.append(txt)
    return headings


def _merge_rects(rects: list[fitz.Rect], pad: float = 8.0) -> list[fitz.Rect]:
    """Merge overlapping or closely adjacent bounding boxes."""
    if not rects:
        return []
    merged: list[fitz.Rect] = []
    for r in sorted(rects, key=lambda x: (round(x.y0, 1), round(x.x0, 1))):
        expanded = fitz.Rect(r.x0 - pad, r.y0 - pad, r.x1 + pad, r.y1 + pad)
        placed = False
        for i, existing in enumerate(merged):
            if existing.intersects(expanded):
                merged[i] = existing | r
                placed = True
                break
        if not placed:
            merged.append(fitz.Rect(r))
    # Second pass to collapse chained overlaps
    changed = True
    while changed and len(merged) > 1:
        changed = False
        out: list[fitz.Rect] = []
        for r in merged:
            ex = fitz.Rect(r.x0 - pad, r.y0 - pad, r.x1 + pad, r.y1 + pad)
            hit = False
            for i, e in enumerate(out):
                if e.intersects(ex):
                    out[i] = e | r
                    hit = True
                    changed = True
                    break
            if not hit:
                out.append(r)
        merged = out
    return merged


def _detect_figures_on_page(
    page: Any,
    page_index: int,
    text_blocks: list[tuple[fitz.Rect, str]],
    cache_figures_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Detect both bitmap and vector-drawing figures, pair captions + internal labels."""
    pw = max(float(page.rect.width), 1.0)
    ph = max(float(page.rect.height), 1.0)
    page_area = pw * ph

    raw_rects: list[fitz.Rect] = []

    # 1. Bitmap image blocks
    try:
        pdict = page.get_text("dict") or {}
        for block in pdict.get("blocks", []):
            if int(block.get("type", -1)) == 1:
                bb = block.get("bbox")
                if bb and len(bb) == 4:
                    r = fitz.Rect(bb)
                    if (r.width * r.height) / page_area >= 0.01:
                        raw_rects.append(r)
    except Exception:
        pass

    # 2. Vector graphics clusters (critical for technical schematics like ISFET)
    try:
        clusters = page.cluster_drawings(x_tolerance=28.0, y_tolerance=28.0) or []
        for bb in clusters:
            r = fitz.Rect(bb)
            if r.width < 36 or r.height < 36:
                continue
            area_ratio = (r.width * r.height) / page_area
            if area_ratio < 0.015 or area_ratio > 0.92:
                continue
            aspect = max(r.width / max(r.height, 1.0), r.height / max(r.width, 1.0))
            if aspect > 14.0:
                continue
            raw_rects.append(r)
    except Exception:
        pass

    figure_rects = _merge_rects(raw_rects, pad=24.0)
    if not figure_rects:
        return []

    caption_blocks = [(r, txt) for r, txt in text_blocks if _CAPTION_RE.match(txt)]
    results: list[dict[str, Any]] = []

    for fig_idx, rect in enumerate(figure_rects, start=1):
        # Slightly expand rect when capturing internal diagram labels
        label_zone = fitz.Rect(
            max(0.0, rect.x0 - 14.0),
            max(0.0, rect.y0 - 14.0),
            min(pw, rect.x1 + 14.0),
            min(ph, rect.y1 + 14.0),
        )
        internal_labels: list[str] = []
        for tb_rect, tb_txt in text_blocks:
            if label_zone.intersects(tb_rect) and not _CAPTION_RE.match(tb_txt):
                if len(tb_txt) <= 140 and tb_txt not in internal_labels:
                    internal_labels.append(tb_txt)

        # Pair nearest caption (below or above within 95pt)
        caption = ""
        best_dist = 95.0
        for c_rect, c_txt in caption_blocks:
            vert_dist = min(
                abs(c_rect.y0 - rect.y1),
                abs(rect.y0 - c_rect.y1),
            )
            horiz_overlap = min(c_rect.x1, rect.x1) - max(c_rect.x0, rect.x0)
            if horiz_overlap > -60 and vert_dist < best_dist:
                best_dist = vert_dist
                caption = c_txt

        # Collect nearby non-caption prose for context
        nearby: list[str] = []
        for tb_rect, tb_txt in text_blocks:
            if tb_txt == caption or tb_txt in internal_labels:
                continue
            if abs(tb_rect.y0 - rect.y1) < 120 or abs(rect.y0 - tb_rect.y1) < 120:
                nearby.append(tb_txt)
        nearby_text = " ".join(nearby[:2])[:400]

        crop_rect = fitz.Rect(
            max(0.0, rect.x0 - 12.0),
            max(0.0, rect.y0 - 12.0),
            min(pw, rect.x1 + 12.0),
            min(ph, rect.y1 + 12.0),
        )
        bbox_xywh = [
            round(crop_rect.x0, 2),
            round(crop_rect.y0, 2),
            round(crop_rect.width, 2),
            round(crop_rect.height, 2),
        ]
        norm_bbox = [
            round(crop_rect.x0 / pw, 4),
            round(crop_rect.y0 / ph, 4),
            round(crop_rect.width / pw, 4),
            round(crop_rect.height / ph, 4),
        ]

        figure_path = ""
        if cache_figures_dir is not None:
            cache_figures_dir.mkdir(parents=True, exist_ok=True)
            out_file = cache_figures_dir / f"p{page_index}_f{fig_idx}.png"
            if not out_file.exists():
                try:
                    pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), clip=crop_rect, alpha=False)
                    out_file.write_bytes(pix.tobytes("png"))
                except Exception as exc:
                    logger.debug("Figure crop render failed p%s f%s: %s", page_index, fig_idx, exc)
            if out_file.exists():
                figure_path = str(out_file)

        results.append(
            {
                "figure_index": fig_idx,
                "bbox": bbox_xywh,
                "norm_bbox": norm_bbox,
                "caption": caption,
                "internal_labels": internal_labels,
                "nearby_text": nearby_text,
                "figure_path": figure_path,
            }
        )

    return results


def _table_to_markdown(rows: list[list[Any]]) -> str:
    norm_rows: list[list[str]] = []
    for row in rows:
        cleaned = [_normalize_line(str(c or "")).replace("|", "\\|") for c in row]
        if any(cleaned):
            norm_rows.append(cleaned)
    if not norm_rows:
        return ""
    header = norm_rows[0]
    width = max(len(header), *(len(r) for r in norm_rows))
    header += [""] * (width - len(header))
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
    for row in norm_rows[1:]:
        lines.append("| " + " | ".join(row + [""] * (width - len(row))) + " |")
    return "\n".join(lines)


def parse_document_bytes(
    file_bytes: bytes,
    *,
    filename: str,
    content_hash: str,
    processing_profile: str = "auto",
    quality_mode: str = "standard",
    privacy_mode: str = "local_default",
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Parse PDF or image bytes into structured pages, TOC, figures, and chunks.

    Caches parsed output by `(content_hash, parser_settings_hash)` so repeated
    reads or evaluation runs do not re-run OCR or rendering.
    """
    ext = Path(filename).suffix.lower()
    is_image = ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    pdf_bytes = image_bytes_to_pdf_bytes(file_bytes, filename) if is_image else file_bytes

    settings_hash = compute_parser_settings_hash(processing_profile, quality_mode, privacy_mode)
    cache_dir = get_library_dir() / "cache" / f"{content_hash}_{settings_hash}"
    cache_json = cache_dir / "parsed.json"
    figures_dir = cache_dir / "figures"

    if cache_json.exists():
        try:
            cached = json.loads(cache_json.read_text(encoding="utf-8"))
            if cached.get("pages") and cached.get("chunks") is not None:
                return cached
        except Exception:
            pass

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        page_count = doc.page_count
        raw_toc = doc.get_toc(simple=True) or []
        toc_entries: list[dict[str, Any]] = []
        heading_by_start_page: dict[int, str] = {}
        for level, title, pno in raw_toc:
            clean_title = _normalize_line(str(title))
            if not clean_title or pno < 1:
                continue
            toc_entries.append(
                {
                    "level": int(level),
                    "title": clean_title,
                    "page_index": int(pno),
                    "page_label": str(pno),
                }
            )
            heading_by_start_page[int(pno)] = clean_title

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=max(int(settings.pdf_chunk_size), 400),
            chunk_overlap=max(int(settings.pdf_chunk_overlap), 40),
            length_function=len,
        )

        pages_out: list[dict[str, Any]] = []
        chunks_out: list[dict[str, Any]] = []
        running_heading = ""
        chunk_idx = 0
        total_figures = 0

        force_ocr = processing_profile in {"scanned", "handwritten"} or is_image
        disable_ocr = processing_profile == "text"

        for page_index in range(1, page_count + 1):
            page = doc[page_index - 1]
            pw = float(page.rect.width or 0.0)
            ph = float(page.rect.height or 0.0)

            fitz_label = _normalize_line(page.get_label() or "")
            margin_label = _detect_margin_page_label(page)
            page_label = fitz_label if (fitz_label and fitz_label != str(page_index)) else (margin_label or fitz_label or str(page_index))

            # Update running heading from TOC or visual page headers
            if page_index in heading_by_start_page:
                running_heading = heading_by_start_page[page_index]
            detected_headings = _extract_page_headings(page)
            if detected_headings:
                if page_index not in heading_by_start_page:
                    running_heading = detected_headings[0]
                    toc_entries.append(
                        {
                            "level": 1 if "chapter" in detected_headings[0].lower() else 2,
                            "title": detected_headings[0],
                            "page_index": page_index,
                            "page_label": page_label,
                        }
                    )
                if len(detected_headings) > 1 and detected_headings[1] not in running_heading:
                    page_heading_path = f"{running_heading} > {detected_headings[1]}"
                else:
                    page_heading_path = running_heading
            else:
                page_heading_path = running_heading

            # Native blocks + tables
            text_blocks: list[tuple[fitz.Rect, str]] = []
            ordered_sections: list[tuple[float, float, str, str, list[float]]] = []

            try:
                blocks = page.get_text("blocks") or []
            except Exception:
                blocks = []

            for b in blocks:
                if not isinstance(b, (tuple, list)) or len(b) < 5:
                    continue
                block_type = int(b[6]) if len(b) > 6 else 0
                if block_type != 0:
                    continue
                rect = fitz.Rect(float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                lines_clean = [_normalize_line(ln) for ln in str(b[4] or "").splitlines()]
                txt = "\n".join(ln for ln in lines_clean if ln).strip()
                if not txt:
                    continue
                text_blocks.append((rect, txt))
                bkind = "equation" if _EQUATION_RE.search(txt) else "paragraph"
                ordered_sections.append(
                    (
                        rect.y0,
                        rect.x0,
                        bkind,
                        txt,
                        [round(rect.x0, 2), round(rect.y0, 2), round(rect.width, 2), round(rect.height, 2)],
                    )
                )

            if settings.pdf_extract_tables:
                try:
                    finder = page.find_tables()
                    tables = getattr(finder, "tables", []) if finder else []
                except Exception:
                    tables = []
                for t_idx, tbl in enumerate(tables, start=1):
                    md = ""
                    try:
                        if callable(getattr(tbl, "to_markdown", None)):
                            md = str(tbl.to_markdown() or "").strip()
                        elif callable(getattr(tbl, "extract", None)):
                            md = _table_to_markdown(tbl.extract() or [])
                    except Exception:
                        md = ""
                    if md:
                        bb = getattr(tbl, "bbox", (0, 0, 0, 0))
                        ordered_sections.append(
                            (
                                float(bb[1]),
                                float(bb[0]),
                                "table",
                                f"[TABLE {t_idx}]\n{md}",
                                [round(float(bb[0]), 2), round(float(bb[1]), 2), round(float(bb[2] - bb[0]), 2), round(float(bb[3] - bb[1]), 2)],
                            )
                        )

            ordered_sections.sort(key=lambda item: (round(item[0], 2), round(item[1], 2)))
            native_text = "\n\n".join(item[3] for item in ordered_sections).strip()

            # Check if page needs CPU OCR fallback
            has_bitmap = False
            try:
                has_bitmap = bool(page.get_images(full=False))
            except Exception:
                has_bitmap = False

            ocr_text = ""
            ocr_source = "native"
            ocr_conf = 1.0
            is_uncertain = False

            should_ocr = (
                not disable_ocr
                and (
                    force_ocr
                    or (len(native_text) < 80 and (has_bitmap or is_image))
                )
            )
            if should_ocr:
                pix = page.get_pixmap(matrix=fitz.Matrix(200 / 72.0, 200 / 72.0), alpha=False)
                png_bytes = pix.tobytes("png")
                ocr_text, ocr_conf, engine = run_cpu_ocr_on_png(png_bytes)
                if ocr_text:
                    ocr_source = engine if not native_text else f"native+{engine}"
                    clean_chars = len(re.sub(r"[^A-Za-z0-9\u0980-\u09FF]", "", ocr_text))
                    if (
                        ocr_conf < 0.68
                        or (processing_profile == "handwritten" and ocr_conf < 0.82)
                        or (not native_text and clean_chars < 18)
                    ):
                        is_uncertain = True
                elif not native_text:
                    ocr_source = "empty_scan"
                    ocr_conf = 0.0
                    is_uncertain = True

            merged_text = native_text
            if ocr_text:
                if merged_text:
                    merged_text = f"{merged_text}\n\n[CPU OCR]\n{ocr_text}".strip()
                else:
                    merged_text = ocr_text

            # Detect figures (bitmap + vector)
            figures = _detect_figures_on_page(
                page,
                page_index,
                text_blocks,
                cache_figures_dir=figures_dir,
            )
            total_figures += len(figures)

            has_equations = any(item[2] == "equation" for item in ordered_sections)
            pages_out.append(
                {
                    "page_index": page_index,
                    "page_label": page_label,
                    "width": round(pw, 2),
                    "height": round(ph, 2),
                    "native_text": native_text,
                    "ocr_text": ocr_text,
                    "merged_text": merged_text,
                    "ocr_source": ocr_source,
                    "ocr_confidence": round(ocr_conf, 3),
                    "is_uncertain": is_uncertain,
                    "heading_path": page_heading_path,
                    "has_figures": len(figures) > 0,
                    "has_equations": has_equations,
                }
            )

            # Build chunks: keep equations/tables atomic when reasonable, split long prose
            uncertain_prefix = (
                f"[UNCERTAIN_OCR confidence={ocr_conf:.2f} — verify against original page image]\n"
                if is_uncertain and ocr_text
                else ""
            )
            if ordered_sections:
                prose_buf: list[str] = []

                def _flush_prose() -> None:
                    nonlocal chunk_idx
                    joined = "\n\n".join(prose_buf).strip()
                    prose_buf.clear()
                    if not joined:
                        return
                    for piece in splitter.split_text(joined):
                        p_txt = piece.strip()
                        if not p_txt:
                            continue
                        chunks_out.append(
                            {
                                "chunk_index": chunk_idx,
                                "page_index": page_index,
                                "page_label": page_label,
                                "block_type": "paragraph",
                                "heading_path": page_heading_path,
                                "caption": "",
                                "nearby_text": "",
                                "text": f"{uncertain_prefix}{p_txt}".strip(),
                                "bbox": [],
                                "norm_bbox": [],
                                "figure_path": "",
                                "is_figure": False,
                                "is_uncertain": is_uncertain,
                                "source_layer": ocr_source,
                            }
                        )
                        chunk_idx += 1

                for _, _, bkind, txt, bbox in ordered_sections:
                    if bkind in {"equation", "table"} and len(txt) <= 1200:
                        _flush_prose()
                        chunks_out.append(
                            {
                                "chunk_index": chunk_idx,
                                "page_index": page_index,
                                "page_label": page_label,
                                "block_type": bkind,
                                "heading_path": page_heading_path,
                                "caption": "",
                                "nearby_text": "",
                                "text": f"{uncertain_prefix}{txt}".strip(),
                                "bbox": bbox,
                                "norm_bbox": [
                                    round(bbox[0] / pw, 4) if pw else 0.0,
                                    round(bbox[1] / ph, 4) if ph else 0.0,
                                    round(bbox[2] / pw, 4) if pw else 0.0,
                                    round(bbox[3] / ph, 4) if ph else 0.0,
                                ],
                                "figure_path": "",
                                "is_figure": False,
                                "is_uncertain": is_uncertain,
                                "source_layer": ocr_source,
                            }
                        )
                        chunk_idx += 1
                    else:
                        prose_buf.append(txt)
                _flush_prose()

            if ocr_text and (not native_text or ocr_text not in native_text):
                for piece in splitter.split_text(ocr_text):
                    p_txt = piece.strip()
                    if not p_txt:
                        continue
                    chunks_out.append(
                        {
                            "chunk_index": chunk_idx,
                            "page_index": page_index,
                            "page_label": page_label,
                            "block_type": "ocr",
                            "heading_path": page_heading_path,
                            "caption": "",
                            "nearby_text": "",
                            "text": f"{uncertain_prefix}{p_txt}".strip(),
                            "bbox": [],
                            "norm_bbox": [],
                            "figure_path": "",
                            "is_figure": False,
                            "is_uncertain": is_uncertain,
                            "source_layer": ocr_source,
                        }
                    )
                    chunk_idx += 1
            elif is_uncertain and not native_text:
                chunks_out.append(
                    {
                        "chunk_index": chunk_idx,
                        "page_index": page_index,
                        "page_label": page_label,
                        "block_type": "ocr",
                        "heading_path": page_heading_path,
                        "caption": "",
                        "nearby_text": "",
                        "text": f"[UNCERTAIN_OCR confidence={ocr_conf:.2f} — illegible or low-confidence handwritten/scanned page; verify against original page image]",
                        "bbox": [],
                        "norm_bbox": [],
                        "figure_path": "",
                        "is_figure": False,
                        "is_uncertain": True,
                        "source_layer": ocr_source,
                    }
                )
                chunk_idx += 1

            # Emit [FIGURE] chunks combining caption + internal diagram labels + nearby text
            for fig in figures:
                parts = [f"[FIGURE {fig['figure_index']}] Page {page_index} (Label {page_label})"]
                if fig["caption"]:
                    parts.append(f"Caption: {fig['caption']}")
                if fig["internal_labels"]:
                    parts.append("Figure Labels: " + " | ".join(fig["internal_labels"]))
                if fig["nearby_text"]:
                    parts.append(f"Nearby Context: {fig['nearby_text']}")
                fig_text = "\n".join(parts)
                chunks_out.append(
                    {
                        "chunk_index": chunk_idx,
                        "page_index": page_index,
                        "page_label": page_label,
                        "block_type": "figure",
                        "heading_path": page_heading_path,
                        "caption": fig["caption"],
                        "nearby_text": fig["nearby_text"],
                        "text": fig_text,
                        "bbox": fig["bbox"],
                        "norm_bbox": fig["norm_bbox"],
                        "figure_path": fig["figure_path"],
                        "is_figure": True,
                        "is_uncertain": bool(is_uncertain and not native_text),
                        "source_layer": "figure_region",
                    }
                )
                chunk_idx += 1

            if callable(progress_callback):
                progress_callback(page_index, page_count)

        # Update TOC page labels using parsed page_label map
        label_map = {p["page_index"]: p["page_label"] for p in pages_out}
        for entry in toc_entries:
            entry["page_label"] = label_map.get(entry["page_index"], str(entry["page_index"]))

        payload = {
            "content_hash": content_hash,
            "settings_hash": settings_hash,
            "page_count": page_count,
            "figure_count": total_figures,
            "toc": toc_entries,
            "pages": pages_out,
            "chunks": chunks_out,
        }
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return payload
    finally:
        doc.close()


def render_page_png(
    local_path: str,
    content_hash: str,
    page_index: int,
    dpi: int = 150,
) -> bytes:
    """Render and cache an original page as PNG bytes."""
    dpi = max(72, min(int(dpi), 300))
    cache_dir = get_library_dir() / "renders" / content_hash
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"p{page_index}_{dpi}.png"
    if cache_file.exists():
        return cache_file.read_bytes()

    src = Path(local_path)
    raw = src.read_bytes()
    if src.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        raw = image_bytes_to_pdf_bytes(raw, src.name)

    doc = fitz.open(stream=raw, filetype="pdf")
    try:
        idx = max(0, min(page_index - 1, doc.page_count - 1))
        page = doc[idx]
        scale = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        png = pix.tobytes("png")
        cache_file.write_bytes(png)
        return png
    finally:
        doc.close()


def render_crop_png(
    local_path: str,
    content_hash: str,
    page_index: int,
    bbox_xywh: list[float],
    dpi: int = 180,
) -> bytes:
    """Render and cache a cropped region `[x, y, w, h]` of a page as PNG bytes."""
    dpi = max(72, min(int(dpi), 300))
    key = "_".join(f"{v:.1f}" for v in bbox_xywh[:4])
    cache_dir = get_library_dir() / "renders" / content_hash
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"crop_p{page_index}_{key}_{dpi}.png"
    if cache_file.exists():
        return cache_file.read_bytes()

    src = Path(local_path)
    raw = src.read_bytes()
    if src.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        raw = image_bytes_to_pdf_bytes(raw, src.name)

    doc = fitz.open(stream=raw, filetype="pdf")
    try:
        idx = max(0, min(page_index - 1, doc.page_count - 1))
        page = doc[idx]
        x, y, w, h = [float(v) for v in bbox_xywh[:4]]
        clip = fitz.Rect(x, y, x + w, y + h) & page.rect
        if clip.is_empty:
            clip = page.rect
        scale = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
        png = pix.tobytes("png")
        cache_file.write_bytes(png)
        return png
    finally:
        doc.close()
