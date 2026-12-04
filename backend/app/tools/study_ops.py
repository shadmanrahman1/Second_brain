"""Shared typed operations used across direct reader, agent tools, OpenCode worker, and eval."""

from __future__ import annotations

import base64
import datetime as dt
import html
import json
import os
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup

from app.artifacts.service import create_artifact as create_artifact_record
from app.pdf.ingestion import get_local_document
from app.pdf.reader import render_crop_png, render_page_png
from app.pdf.retrieval import format_evidence_for_prompt, retrieve_evidence
from app.project_memory.service import (
    create_project_memory,
    query_project_memories,
)
from app.storage.sqlite_store import get_connection


def op_search_sources(
    *,
    document_ids: list[str],
    query: str,
    active_document_id: str | None = None,
    active_page_index: int | None = None,
    k: int = 8,
    enable_query_expansion: bool = True,
    use_embeddings: bool = False,
    privacy_mode: str = "local_default",
) -> dict[str, Any]:
    bundle = retrieve_evidence(
        document_ids,
        query,
        active_document_id=active_document_id,
        active_page_index=active_page_index,
        k=k,
        enable_query_expansion=enable_query_expansion,
        use_embeddings=use_embeddings,
        privacy_mode=privacy_mode,
    )
    return {
        "query": query,
        "evidence_sufficient": bundle.evidence_sufficient,
        "insufficiency_reason": bundle.insufficiency_reason,
        "chapters_covered": bundle.chapters_covered,
        "retrieval_ms": bundle.retrieval_ms,
        "citations": bundle.citations,
        "formatted_context": format_evidence_for_prompt(bundle),
        "items": bundle.items,
    }


def op_read_page(document_id: str, page_index: int) -> dict[str, Any]:
    doc = get_local_document(document_id)
    if not doc:
        return {"error": f"Document not found: {document_id}"}
    with get_connection() as conn:
        page_row = conn.execute(
            "SELECT * FROM document_pages WHERE document_id = ? AND page_index = ?",
            (document_id, int(page_index)),
        ).fetchone()
        chunks = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, chunk_index, block_type, heading_path, caption, text, bbox_json, norm_bbox_json, is_figure, is_uncertain
                FROM document_chunks
                WHERE document_id = ? AND page_index = ?
                ORDER BY chunk_index ASC
                """,
                (document_id, int(page_index)),
            ).fetchall()
        ]
    if not page_row:
        return {"error": f"Page {page_index} not found in document {document_id}"}
    p = dict(page_row)
    return {
        "document_id": document_id,
        "filename": doc["filename"],
        "version_num": doc["version_num"],
        "page_index": p["page_index"],
        "page_label": p["page_label"],
        "heading_path": p["heading_path"],
        "ocr_source": p["ocr_source"],
        "ocr_confidence": p["ocr_confidence"],
        "is_uncertain": bool(p["is_uncertain"]),
        "text": p["merged_text"],
        "chunks": chunks,
        "page_image_url": f"/pdf/documents/{document_id}/page/{int(page_index)}/image",
    }


def op_view_crop(
    document_id: str,
    page_index: int,
    bbox: list[float] | None = None,
    *,
    include_base64: bool = False,
) -> dict[str, Any]:
    doc = get_local_document(document_id)
    if not doc or not doc.get("local_path") or not Path(doc["local_path"]).exists():
        return {"error": f"Original file unavailable for {document_id}"}

    if bbox and len(bbox) == 4:
        png = render_crop_png(doc["local_path"], doc["content_hash"], int(page_index), bbox, dpi=180)
        bb_str = ",".join(f"{float(v):.2f}" for v in bbox)
        url = f"/pdf/documents/{document_id}/crop?page={int(page_index)}&bbox={bb_str}"
    else:
        png = render_page_png(doc["local_path"], doc["content_hash"], int(page_index), dpi=150)
        url = f"/pdf/documents/{document_id}/page/{int(page_index)}/image"

    res: dict[str, Any] = {
        "document_id": document_id,
        "filename": doc["filename"],
        "version_num": doc["version_num"],
        "page_index": int(page_index),
        "bbox": bbox or [],
        "image_url": url,
        "bytes": len(png),
    }
    if include_base64:
        res["data_url"] = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    return res


def op_get_decisions(
    project_id: str,
    *,
    mode: str = "current",
    as_of: str | None = None,
    query: str = "",
) -> dict[str, Any]:
    res = query_project_memories(project_id, mode=mode, as_of=as_of, query=query)
    return {
        "project_id": project_id,
        "mode": res["mode"],
        "as_of": res["as_of"],
        "records": [r.model_dump() for r in res["records"]],
    }


def op_record_decision(
    *,
    project_id: str,
    user_id: str,
    title: str,
    content: str,
    kind: str = "decision",
    status: str = "provisional",
    origin: str = "assistant_suggestion",
    source_ref: dict[str, Any] | None = None,
    effective_at: str | None = None,
    supersedes_id: str | None = None,
) -> dict[str, Any]:
    rec = create_project_memory(
        project_id=project_id,
        user_id=user_id,
        kind=kind,
        status=status,
        title=title,
        content=content,
        origin=origin,
        source_ref=source_ref,
        effective_at=effective_at,
        supersedes_id=supersedes_id,
    )
    return rec.model_dump()


async def op_fetch_source(
    *,
    url: str = "",
    query: str = "",
    source_only: bool = False,
    privacy_mode: str = "local_default",
) -> dict[str, Any]:
    """Fetch external web evidence when explicitly allowed."""
    if source_only:
        return {
            "error": True,
            "reason": "Source-only study mode is enabled; external web fetch is disabled for this request.",
        }
    if privacy_mode == "local_only":
        return {
            "error": True,
            "reason": "Local-only privacy mode is active; external network requests are blocked.",
        }

    fetched_at = dt.datetime.now(dt.timezone.utc).isoformat()
    if url.strip():
        target = url.strip()
        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                resp = await client.get(target)
                resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "html.parser")
                for tag in soup(["script", "style", "noscript"]):
                    tag.decompose()
                title = (soup.title.string or target).strip() if soup.title and soup.title.string else target
                text = " ".join(soup.get_text(" ", strip=True).split())[:4500]
            return {
                "error": False,
                "fetched_at": fetched_at,
                "sources": [{"title": title, "url": target, "published_date": "", "fetched_at": fetched_at, "excerpt": text[:600], "content": text}],
            }
        except Exception as exc:
            return {"error": True, "reason": f"Failed fetching URL {target}: {exc}"}

    if query.strip():
        try:
            from app.research.service import run_research

            sources = await run_research(query.strip())
            if not sources:
                return {"error": True, "reason": "No external sources returned (check TAVILY_API_KEY or network)."}
            out = []
            for s in sources[:5]:
                out.append(
                    {
                        "title": s.get("title", ""),
                        "url": s.get("url", ""),
                        "published_date": s.get("published_date") or s.get("date") or "",
                        "fetched_at": fetched_at,
                        "excerpt": (s.get("excerpt") or s.get("content") or "")[:600],
                    }
                )
            return {"error": False, "fetched_at": fetched_at, "sources": out}
        except Exception as exc:
            return {"error": True, "reason": f"External search failed: {exc}"}

    return {"error": True, "reason": "Provide either url or query."}


async def op_create_study_artifact(
    *,
    chat_id: str,
    user_id: str | None,
    artifact_type: str,
    title: str,
    source_citations: list[dict[str, Any]] | None = None,
    table_rows: list[list[str]] | None = None,
    diagram_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a cited study diagram (HTML/SVG) or comparison table (Markdown) artifact."""
    cites = source_citations or []
    cite_lines = [
        f"- {c.get('filename', c.get('document_id', 'Source'))} (v{c.get('version_num', 1)}), "
        f"PDF p.{c.get('page_index', '?')} / Label p.{c.get('page_label', '?')}"
        for c in cites[:6]
    ]
    cite_footer = "\n".join(cite_lines) if cite_lines else "- Selected lecture sources"

    if artifact_type == "study_diagram_svg":
        spec = diagram_spec or {}
        subtitle = html.escape(str(spec.get("subtitle", "Assistant-Generated Study Sketch (Exam Drawing Guide — Not Original Lecture Figure)")))
        nodes = spec.get("nodes") or [
            {"label": "Reference Electrode (Ag/AgCl)", "note": "Sets fixed solution potential", "color": "#10b981"},
            {"label": "Electrolyte Solution (H+ ions)", "note": "Analytes modulate interface charge", "color": "#38bdf8"},
            {"label": "Gate Insulator (Si3N4 / Ta2O5)", "note": "Ion-sensitive dielectric surface", "color": "#f59e0b"},
            {"label": "p-Type Si Channel (Source / Drain)", "note": "Modulated drain current Id", "color": "#a78bfa"},
        ]
        blocks_svg: list[str] = []
        y = 76
        for idx, n in enumerate(nodes[:6]):
            lbl = html.escape(str(n.get("label", f"Layer {idx + 1}")))
            note = html.escape(str(n.get("note", "")))
            col = html.escape(str(n.get("color", "#10b981")))
            blocks_svg.append(
                f'<rect x="70" y="{y}" width="540" height="58" rx="10" fill="#18181b" stroke="{col}" stroke-width="2"/>'
                f'<text x="90" y="{y + 24}" fill="#f4f4f5" font-size="15" font-weight="700" font-family="system-ui, sans-serif">{lbl}</text>'
                f'<text x="90" y="{y + 44}" fill="#a1a1aa" font-size="12" font-family="system-ui, sans-serif">{note}</text>'
            )
            if idx < len(nodes[:6]) - 1:
                blocks_svg.append(f'<line x1="340" y1="{y + 58}" x2="340" y2="{y + 74}" stroke="#52525b" stroke-width="2" marker-end="url(#arr)"/>')
            y += 74

        svg_height = max(280, y + 60)
        cite_html = "".join(f"<li>{html.escape(ln.lstrip('- '))}</li>" for ln in cite_lines) or "<li>Selected workspace source</li>"
        body_html = f"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>{html.escape(title)}</title></head>
<body style="margin:0;padding:18px;background:#0f0f0e;color:#e4e4e7;font-family:system-ui,sans-serif;">
  <div style="display:inline-block;padding:4px 10px;border-radius:999px;background:rgba(245,158,11,0.16);border:1px solid rgba(245,158,11,0.4);color:#fcd34d;font-size:11px;font-weight:600;margin-bottom:10px;">
    ASSISTANT-GENERATED STUDY SKETCH · NOT ORIGINAL FIGURE
  </div>
  <h2 style="margin:0 0 6px 0;font-size:18px;color:#fafafa;">{html.escape(title)}</h2>
  <p style="margin:0 0 14px 0;font-size:12px;color:#a1a1aa;">{subtitle}</p>
  <svg viewBox="0 0 680 {svg_height}" width="100%" style="background:#141413;border:1px solid rgba(255,255,255,0.1);border-radius:12px;">
    <defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#71717a"/></marker></defs>
    {"".join(blocks_svg)}
  </svg>
  <div style="margin-top:14px;padding:10px 12px;border-radius:8px;background:#18181b;border:1px solid rgba(255,255,255,0.08);font-size:12px;">
    <div style="font-weight:600;color:#34d399;margin-bottom:4px;">Grounded Source Pages</div>
    <ul style="margin:0;padding-left:18px;color:#d4d4d8;">{cite_html}</ul>
  </div>
</body>
</html>"""
        record = await create_artifact_record(
            chat_id=chat_id,
            user_id=user_id,
            kind="html",
            title=title,
            spec={"body": body_html, "title": title, "is_study_sketch": True, "citations": cites},
        )
        return record.model_dump()

    # Default: comparison_table_md
    rows = table_rows or [
        ["Aspect", "Source A", "Source B", "Citation"],
        ["Summary", "See primary evidence", "See secondary evidence", ", ".join(f"p.{c.get('page_index','?')}" for c in cites[:2]) or "p.1"],
    ]
    header = "| " + " | ".join(str(x) for x in rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in rows[0]) + " |"
    body_rows = "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in rows[1:])
    md = f"# {title}\n\n{header}\n{sep}\n{body_rows}\n\n## Cited Source Pages\n{cite_footer}\n"
    record = await create_artifact_record(
        chat_id=chat_id,
        user_id=user_id,
        kind="markdown",
        title=title,
        spec={"body": md, "citations": cites},
    )
    return record.model_dump()
