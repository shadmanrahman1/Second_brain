"""Office-format artifact generators (docx, pptx, xlsx, pdf).

Heavy libs are imported inside each function so the backend starts even when
the user hasn't installed `python-docx` / `python-pptx` / `openpyxl` /
`weasyprint` yet. The error message tells them what to install.
"""

from __future__ import annotations

import html as html_lib
import io
import re
from typing import Any


def _preview(text: str, limit: int = 300) -> str:
    cleaned = " ".join(text.split())
    return cleaned[:limit]


# ── DOCX ──────────────────────────────────────────────────────────────────

# Expected spec shape:
#   {
#     "sections": [
#       {"heading": "Title", "paragraphs": ["para 1", "para 2"], "level": 1},
#       ...
#     ],
#     "title": "optional doc title"
#   }


def build_docx(spec: dict[str, Any]) -> tuple[bytes, str]:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError(
            "DOCX artifacts require `python-docx`. Install with: pip install python-docx"
        ) from exc

    doc = Document()
    preview_parts: list[str] = []

    title = str(spec.get("title") or "").strip()
    if title:
        doc.add_heading(title, level=0)
        preview_parts.append(title)

    sections = spec.get("sections") or []
    if not isinstance(sections, list) or not sections:
        # Allow simple {body: "..."} as a convenience shortcut.
        body = str(spec.get("body") or "").strip()
        if not body:
            raise ValueError(
                "docx artifact requires `spec.sections` or `spec.body`."
            )
        for para in body.split("\n\n"):
            doc.add_paragraph(para.strip())
        preview_parts.append(body)
    else:
        for section in sections:
            heading = str(section.get("heading") or "").strip()
            level = int(section.get("level", 1))
            level = max(1, min(level, 4))
            if heading:
                doc.add_heading(heading, level=level)
                preview_parts.append(heading)
            paragraphs = section.get("paragraphs") or []
            if isinstance(paragraphs, str):
                paragraphs = [paragraphs]
            for para in paragraphs:
                text = str(para or "").strip()
                if not text:
                    continue
                doc.add_paragraph(text)
                preview_parts.append(text)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue(), _preview(" \n".join(preview_parts))


# ── PPTX ──────────────────────────────────────────────────────────────────

# Expected spec shape:
#   {
#     "title": "optional deck title",
#     "slides": [
#       {"title": "Slide 1", "bullets": ["point 1", "point 2"], "notes": "..."},
#       ...
#     ]
#   }


def build_pptx(spec: dict[str, Any]) -> tuple[bytes, str]:
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt
    except ImportError as exc:
        raise RuntimeError(
            "PPTX artifacts require `python-pptx`. Install with: pip install python-pptx"
        ) from exc

    prs = Presentation()
    slides = spec.get("slides") or []
    if not isinstance(slides, list) or not slides:
        raise ValueError("pptx artifact requires `spec.slides`.")

    deck_title = str(spec.get("title") or "").strip()
    preview_parts: list[str] = []

    # Optional title slide.
    if deck_title:
        layout = prs.slide_layouts[0]  # title slide
        slide = prs.slides.add_slide(layout)
        slide.shapes.title.text = deck_title
        preview_parts.append(deck_title)

    content_layout = prs.slide_layouts[1]  # title + content
    for idx, raw_slide in enumerate(slides):
        if not isinstance(raw_slide, dict):
            continue
        slide_title = str(raw_slide.get("title") or f"Slide {idx + 1}").strip()
        bullets = raw_slide.get("bullets") or []
        if isinstance(bullets, str):
            bullets = [bullets]

        slide = prs.slides.add_slide(content_layout)
        if slide.shapes.title is not None:
            slide.shapes.title.text = slide_title
        preview_parts.append(slide_title)

        # Body placeholder = idx 1 in standard layouts.
        body_shape = None
        for shape in slide.placeholders:
            if shape.placeholder_format.idx == 1:
                body_shape = shape
                break

        if body_shape is None:
            # Fall back to an explicit textbox if the layout lacks a body placeholder.
            body_shape = slide.shapes.add_textbox(
                Inches(0.5), Inches(1.5), Inches(9), Inches(5)
            )

        tf = body_shape.text_frame
        tf.clear()
        for bi, bullet in enumerate(bullets):
            text = str(bullet or "").strip()
            if not text:
                continue
            para = tf.paragraphs[0] if bi == 0 else tf.add_paragraph()
            para.text = text
            para.font.size = Pt(18)
            preview_parts.append(text)

        notes = str(raw_slide.get("notes") or "").strip()
        if notes:
            slide.notes_slide.notes_text_frame.text = notes

    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue(), _preview(" \n".join(preview_parts))


# ── XLSX ──────────────────────────────────────────────────────────────────

# Expected spec shape:
#   {
#     "sheets": [
#       {"name": "Sheet1", "rows": [["A1","B1"], ["A2","B2"]]},
#       ...
#     ]
#   }


def build_xlsx(spec: dict[str, Any]) -> tuple[bytes, str]:
    try:
        from openpyxl import Workbook
    except ImportError as exc:
        raise RuntimeError(
            "XLSX artifacts require `openpyxl`. Install with: pip install openpyxl"
        ) from exc

    wb = Workbook()
    # Workbook() ships with a default sheet; we replace it with the first user sheet.
    sheets = spec.get("sheets") or []
    if not isinstance(sheets, list) or not sheets:
        raise ValueError("xlsx artifact requires `spec.sheets`.")

    default_sheet = wb.active
    if default_sheet is not None:
        wb.remove(default_sheet)

    preview_parts: list[str] = []

    for sheet_spec in sheets:
        name = str(sheet_spec.get("name") or "Sheet")[:31]  # Excel limit
        rows = sheet_spec.get("rows") or []
        ws = wb.create_sheet(title=name or "Sheet")
        preview_parts.append(f"[{name}]")
        for row in rows:
            if not isinstance(row, list):
                continue
            ws.append([_coerce_cell(c) for c in row])
            preview_parts.append(" | ".join(str(c) for c in row[:4]))

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue(), _preview(" \n".join(preview_parts))


def _coerce_cell(value: Any) -> Any:
    # openpyxl handles int/float/str/bool/date natively; nested dicts/lists must be stringified.
    if isinstance(value, (int, float, bool, str)) or value is None:
        return value
    return str(value)


# ── PDF ───────────────────────────────────────────────────────────────────

# Expected spec shape:
#   {"html": "<html>...</html>"}  OR  {"markdown": "..."}


def build_pdf(spec: dict[str, Any]) -> tuple[bytes, str]:
    html_body = str(spec.get("html") or "").strip()
    markdown_body = str(spec.get("markdown") or "").strip()

    if not html_body and not markdown_body:
        raise ValueError("pdf artifact requires `spec.html` or `spec.markdown`.")

    if not html_body and markdown_body:
        html_body = _markdown_to_html(markdown_body)

    try:
        from weasyprint import HTML  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PDF artifacts require `weasyprint`. Install with: pip install weasyprint. "
            "On Windows you may also need GTK runtime: see weasyprint docs."
        ) from exc

    pdf_bytes = HTML(string=_wrap_html(html_body)).write_pdf()
    if not isinstance(pdf_bytes, (bytes, bytearray)):
        raise RuntimeError("weasyprint returned no bytes")
    return bytes(pdf_bytes), _preview(_strip_tags(html_body))


def _wrap_html(body: str) -> str:
    if "<html" in body.lower():
        return body
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<style>body{font-family:Helvetica,Arial,sans-serif;color:#222;line-height:1.5;"
        "max-width:780px;margin:2em auto;padding:0 1em}"
        "h1,h2,h3{color:#111} pre{background:#f4f4f4;padding:1em;border-radius:4px}"
        "</style></head><body>" + body + "</body></html>"
    )


def _markdown_to_html(md: str) -> str:
    """Tiny markdown → HTML converter. We don't pull in `markdown` to keep the
    dependency surface small; this handles 90% of LLM-emitted markdown."""
    # Escape HTML first so user content can't inject scripts.
    text = html_lib.escape(md)

    # Code blocks ```lang\n...\n```
    text = re.sub(
        r"```([\w-]*)\n([\s\S]*?)```",
        lambda m: f"<pre><code>{m.group(2)}</code></pre>",
        text,
    )
    # Inline code
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    # Headings
    for level in range(6, 0, -1):
        text = re.sub(
            rf"(?m)^{'#' * level}\s+(.+)$",
            rf"<h{level}>\1</h{level}>",
            text,
        )
    # Bold / italic
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    # Bullet lists (very rough — one nesting level)
    lines: list[str] = []
    in_list = False
    for line in text.splitlines():
        if re.match(r"^\s*[-*]\s+", line):
            if not in_list:
                lines.append("<ul>")
                in_list = True
            lines.append("<li>" + re.sub(r"^\s*[-*]\s+", "", line) + "</li>")
        else:
            if in_list:
                lines.append("</ul>")
                in_list = False
            lines.append(line)
    if in_list:
        lines.append("</ul>")
    text = "\n".join(lines)
    # Paragraphs
    text = re.sub(r"\n{2,}", "</p><p>", text)
    return "<p>" + text + "</p>"


def _strip_tags(html_text: str) -> str:
    text = re.sub(r"<script.*?</script>", "", html_text, flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", "", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return html_lib.unescape(text)
