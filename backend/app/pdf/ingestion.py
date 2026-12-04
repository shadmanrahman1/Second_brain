"""Persistent local-first document ingestion, deduplication, and versioning.

Keeps original files on disk (`library/originals/<sha256><ext>`), tracks
version lineage (`stable_doc_id`, `version_num`, `supersedes_doc_id`), persists
job progress in SQLite (`ingestion_jobs`), and writes structured pages, TOC,
figures, and FTS5 chunks atomically without duplicate evidence.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import mimetypes
import uuid
from pathlib import Path
from typing import Any

from app.pdf.reader import compute_parser_settings_hash, parse_document_bytes
from app.storage.sqlite_store import get_connection, get_library_dir, now_iso

logger = logging.getLogger(__name__)


def _store_original_file(file_bytes: bytes, filename: str, content_hash: str) -> Path:
    ext = Path(filename).suffix.lower() or ".pdf"
    originals_dir = get_library_dir() / "originals"
    originals_dir.mkdir(parents=True, exist_ok=True)
    target = originals_dir / f"{content_hash}{ext}"
    if not target.exists():
        target.write_bytes(file_bytes)
    return target


def _write_parsed_to_sqlite(document_id: str, parsed: dict[str, Any]) -> None:
    """Atomically replace pages, TOC, chunks, and FTS rows for `document_id`."""
    pages = parsed.get("pages", [])
    toc = parsed.get("toc", [])
    chunks = parsed.get("chunks", [])
    ts = now_iso()

    with get_connection() as conn:
        # Clear any partial prior artifacts for this exact document_id (safe retry)
        conn.execute("DELETE FROM document_chunks_fts WHERE document_id = ?", (document_id,))
        conn.execute("DELETE FROM document_chunks WHERE document_id = ?", (document_id,))
        conn.execute("DELETE FROM document_pages WHERE document_id = ?", (document_id,))
        conn.execute("DELETE FROM document_toc WHERE document_id = ?", (document_id,))

        for p in pages:
            conn.execute(
                """
                INSERT INTO document_pages (
                    document_id, page_index, page_label, width, height,
                    native_text, ocr_text, merged_text, ocr_source, ocr_confidence,
                    is_uncertain, heading_path, has_figures, has_equations
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    int(p["page_index"]),
                    str(p.get("page_label", p["page_index"])),
                    float(p.get("width", 0.0)),
                    float(p.get("height", 0.0)),
                    str(p.get("native_text", "")),
                    str(p.get("ocr_text", "")),
                    str(p.get("merged_text", "")),
                    str(p.get("ocr_source", "native")),
                    float(p.get("ocr_confidence", 1.0)),
                    1 if p.get("is_uncertain") else 0,
                    str(p.get("heading_path", "")),
                    1 if p.get("has_figures") else 0,
                    1 if p.get("has_equations") else 0,
                ),
            )

        for t in toc:
            conn.execute(
                """
                INSERT INTO document_toc (id, document_id, level, title, page_index, page_label)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    uuid.uuid4().hex[:16],
                    document_id,
                    int(t.get("level", 1)),
                    str(t.get("title", "")),
                    int(t.get("page_index", 1)),
                    str(t.get("page_label", t.get("page_index", 1))),
                ),
            )

        for c in chunks:
            cid = f"{document_id}:c{int(c['chunk_index'])}"
            conn.execute(
                """
                INSERT INTO document_chunks (
                    id, document_id, chunk_index, page_index, page_label,
                    block_type, heading_path, caption, nearby_text, text,
                    bbox_json, norm_bbox_json, figure_path, is_figure, is_uncertain, source_layer
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    document_id,
                    int(c["chunk_index"]),
                    int(c["page_index"]),
                    str(c.get("page_label", c["page_index"])),
                    str(c.get("block_type", "paragraph")),
                    str(c.get("heading_path", "")),
                    str(c.get("caption", "")),
                    str(c.get("nearby_text", "")),
                    str(c.get("text", "")),
                    json.dumps(c.get("bbox", [])),
                    json.dumps(c.get("norm_bbox", [])),
                    str(c.get("figure_path", "")),
                    1 if c.get("is_figure") else 0,
                    1 if c.get("is_uncertain") else 0,
                    str(c.get("source_layer", "native")),
                ),
            )
            conn.execute(
                """
                INSERT INTO document_chunks_fts (chunk_id, document_id, heading_path, caption, text)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    document_id,
                    str(c.get("heading_path", "")),
                    str(c.get("caption", "")),
                    str(c.get("text", "")),
                ),
            )

        conn.execute(
            """
            UPDATE documents
            SET page_count = ?, chunk_count = ?, figure_count = ?,
                status = 'ready', progress_current = ?, progress_total = ?,
                error_message = '', updated_at = ?
            WHERE id = ?
            """,
            (
                int(parsed.get("page_count", 0)),
                len(chunks),
                int(parsed.get("figure_count", 0)),
                int(parsed.get("page_count", 0)),
                int(parsed.get("page_count", 0)),
                ts,
                document_id,
            ),
        )


def register_upload(
    file_bytes: bytes,
    *,
    filename: str,
    project_id: str,
    user_id: str = "local-user",
    processing_profile: str = "auto",
    quality_mode: str = "standard",
    privacy_mode: str = "local_default",
    supersedes_doc_id: str | None = None,
    document_id_override: str | None = None,
) -> dict[str, Any]:
    """Register an uploaded PDF/image in SQLite with dedup & version lineage."""
    content_hash = hashlib.sha256(file_bytes).hexdigest()
    local_path = _store_original_file(file_bytes, filename, content_hash)
    mime_type, _ = mimetypes.guess_type(filename)
    mime_type = mime_type or "application/pdf"
    settings_hash = compute_parser_settings_hash(processing_profile, quality_mode, privacy_mode)
    ts = now_iso()

    with get_connection() as conn:
        # 1. Exact duplicate check (same project + same bytes)
        dup = conn.execute(
            "SELECT * FROM documents WHERE project_id = ? AND content_hash = ? ORDER BY version_num DESC LIMIT 1",
            (project_id, content_hash),
        ).fetchone()
        if dup is not None:
            dup_dict = dict(dup)
            if dup_dict["status"] == "ready" and int(dup_dict.get("chunk_count") or 0) > 0:
                return {"document": dup_dict, "deduplicated": True, "job_id": None}
            # Interrupted or errored job -> reset cleanly without creating a second doc row
            doc_id = dup_dict["id"]
            job_id = uuid.uuid4().hex[:16]
            conn.execute(
                """
                UPDATE documents
                SET status = 'pending', processing_profile = ?, quality_mode = ?,
                    privacy_mode = ?, parser_settings_hash = ?, error_message = '', updated_at = ?
                WHERE id = ?
                """,
                (processing_profile, quality_mode, privacy_mode, settings_hash, ts, doc_id),
            )
            conn.execute(
                """
                INSERT INTO ingestion_jobs (id, document_id, status, stage, pages_done, pages_total, attempts, error, created_at, updated_at)
                VALUES (?, ?, 'queued', 'queued', 0, 0, 0, '', ?, ?)
                """,
                (job_id, doc_id, ts, ts),
            )
            refreshed = dict(conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone())
            return {"document": refreshed, "deduplicated": False, "job_id": job_id}

        # 2. Revision check (same filename in project OR explicit supersedes_doc_id)
        prev = None
        if supersedes_doc_id:
            prev = conn.execute("SELECT * FROM documents WHERE id = ?", (supersedes_doc_id,)).fetchone()
        if prev is None:
            prev = conn.execute(
                "SELECT * FROM documents WHERE project_id = ? AND filename = ? ORDER BY version_num DESC LIMIT 1",
                (project_id, filename),
            ).fetchone()

        if prev is not None:
            stable_doc_id = prev["stable_doc_id"]
            version_num = int(prev["version_num"]) + 1
            actual_supersedes = prev["id"]
        else:
            stable_doc_id = f"doc_{uuid.uuid4().hex[:12]}"
            version_num = 1
            actual_supersedes = None

        doc_id = document_id_override or uuid.uuid4().hex[:16]
        job_id = uuid.uuid4().hex[:16]
        conn.execute(
            """
            INSERT INTO documents (
                id, stable_doc_id, version_num, supersedes_doc_id, project_id, user_id,
                filename, mime_type, content_hash, byte_size, local_path, storage_file_id,
                page_count, chunk_count, figure_count, status, progress_current, progress_total,
                error_message, processing_profile, quality_mode, privacy_mode, parser_settings_hash,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', 0, 0, 0, 'pending', 0, 0, '', ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                stable_doc_id,
                version_num,
                actual_supersedes,
                project_id,
                user_id,
                filename,
                mime_type,
                content_hash,
                len(file_bytes),
                str(local_path),
                processing_profile,
                quality_mode,
                privacy_mode,
                settings_hash,
                ts,
                ts,
            ),
        )
        conn.execute(
            """
            INSERT INTO ingestion_jobs (id, document_id, status, stage, pages_done, pages_total, attempts, error, created_at, updated_at)
            VALUES (?, ?, 'queued', 'queued', 0, 0, 0, '', ?, ?)
            """,
            (job_id, doc_id, ts, ts),
        )
        doc_row = dict(conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone())
    return {"document": doc_row, "deduplicated": False, "job_id": job_id}


def run_ingestion_job_sync(
    document_id: str,
    job_id: str | None = None,
    *,
    index_vectors: bool = False,
) -> dict[str, Any]:
    """Synchronously execute an ingestion job (parse, figure crops, FTS5, optional embeddings)."""
    with get_connection() as conn:
        doc = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        if doc is None:
            raise ValueError(f"Document not found: {document_id}")
        doc_dict = dict(doc)
        if not job_id:
            jrow = conn.execute(
                "SELECT id FROM ingestion_jobs WHERE document_id = ? ORDER BY created_at DESC LIMIT 1",
                (document_id,),
            ).fetchone()
            job_id = jrow["id"] if jrow else uuid.uuid4().hex[:16]
            if not jrow:
                ts = now_iso()
                conn.execute(
                    """
                    INSERT INTO ingestion_jobs (id, document_id, status, stage, pages_done, pages_total, attempts, error, created_at, updated_at)
                    VALUES (?, ?, 'running', 'parsing', 0, 0, 1, '', ?, ?)
                    """,
                    (job_id, document_id, ts, ts),
                )
        ts = now_iso()
        conn.execute(
            "UPDATE documents SET status = 'processing', error_message = '', updated_at = ? WHERE id = ?",
            (ts, document_id),
        )
        conn.execute(
            "UPDATE ingestion_jobs SET status = 'running', stage = 'parsing', attempts = attempts + 1, error = '', updated_at = ? WHERE id = ?",
            (ts, job_id),
        )

    def _on_progress(done: int, total: int) -> None:
        pts = now_iso()
        with get_connection() as conn:
            conn.execute(
                "UPDATE documents SET progress_current = ?, progress_total = ?, updated_at = ? WHERE id = ?",
                (done, total, pts, document_id),
            )
            conn.execute(
                "UPDATE ingestion_jobs SET pages_done = ?, pages_total = ?, updated_at = ? WHERE id = ?",
                (done, total, pts, job_id),
            )

    try:
        local_path = Path(doc_dict["local_path"])
        file_bytes = local_path.read_bytes()
        parsed = parse_document_bytes(
            file_bytes,
            filename=doc_dict["filename"],
            content_hash=doc_dict["content_hash"],
            processing_profile=doc_dict.get("processing_profile", "auto"),
            quality_mode=doc_dict.get("quality_mode", "standard"),
            privacy_mode=doc_dict.get("privacy_mode", "local_default"),
            progress_callback=_on_progress,
        )
        _write_parsed_to_sqlite(document_id, parsed)

        if index_vectors and doc_dict.get("privacy_mode") != "local_only" and parsed.get("chunks"):
            try:
                from app.pdf.service import _embed_texts
                from app.pdf.vector_store import upsert_qdrant

                chunks = parsed["chunks"]
                vectors = _embed_texts([c["text"] for c in chunks]).tolist()
                q_records = [
                    {
                        "text": c["text"],
                        "page_number": c["page_index"],
                        "page_label": c.get("page_label", str(c["page_index"])),
                        "heading_path": c.get("heading_path", ""),
                        "bbox": c.get("bbox", []),
                        "norm_bbox": c.get("norm_bbox", []),
                        "is_figure": bool(c.get("is_figure")),
                        "is_uncertain": bool(c.get("is_uncertain")),
                        "source": c.get("source_layer", "native"),
                        "processing_profile": doc_dict.get("processing_profile", "auto"),
                    }
                    for c in chunks
                ]
                upsert_qdrant(document_id, vectors, q_records)
            except Exception as vec_exc:
                logger.warning("Optional Qdrant vector upsert skipped for %s: %s", document_id, vec_exc)

        fts = now_iso()
        with get_connection() as conn:
            conn.execute(
                "UPDATE ingestion_jobs SET status = 'completed', stage = 'ready', updated_at = ? WHERE id = ?",
                (fts, job_id),
            )
            final_doc = dict(conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone())
        return final_doc
    except Exception as exc:
        err = str(exc)[:400]
        ets = now_iso()
        with get_connection() as conn:
            conn.execute(
                "UPDATE documents SET status = 'error', error_message = ?, updated_at = ? WHERE id = ?",
                (err, ets, document_id),
            )
            conn.execute(
                "UPDATE ingestion_jobs SET status = 'failed', stage = 'error', error = ?, updated_at = ? WHERE id = ?",
                (err, ets, job_id),
            )
        raise


async def ingest_local_bytes(
    file_bytes: bytes,
    *,
    filename: str,
    project_id: str,
    user_id: str = "local-user",
    processing_profile: str = "auto",
    quality_mode: str = "standard",
    privacy_mode: str = "local_default",
    supersedes_doc_id: str | None = None,
    document_id_override: str | None = None,
    run_sync: bool = True,
    index_vectors: bool = False,
) -> dict[str, Any]:
    """Register upload and either execute immediately (awaiting completion) or queue."""
    reg = register_upload(
        file_bytes,
        filename=filename,
        project_id=project_id,
        user_id=user_id,
        processing_profile=processing_profile,
        quality_mode=quality_mode,
        privacy_mode=privacy_mode,
        supersedes_doc_id=supersedes_doc_id,
        document_id_override=document_id_override,
    )
    if reg["deduplicated"] or not run_sync:
        return reg

    final_doc = await asyncio.to_thread(
        run_ingestion_job_sync,
        reg["document"]["id"],
        reg["job_id"],
        index_vectors=index_vectors,
    )
    return {"document": final_doc, "deduplicated": False, "job_id": reg["job_id"]}


async def resume_interrupted_jobs() -> int:
    """Resume any queued or interrupted ingestion jobs cleanly on startup."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT j.id AS job_id, j.document_id
            FROM ingestion_jobs j
            JOIN documents d ON d.id = j.document_id
            WHERE j.status IN ('queued', 'running') AND d.local_path != ''
            ORDER BY j.created_at ASC
            """
        ).fetchall()
    resumed = 0
    for r in rows:
        try:
            await asyncio.to_thread(run_ingestion_job_sync, r["document_id"], r["job_id"])
            resumed += 1
        except Exception as exc:
            logger.warning("Failed resuming interrupted job %s: %s", r["job_id"], exc)
    return resumed


def list_local_documents(project_id: str | None = None, include_superseded: bool = True) -> list[dict[str, Any]]:
    with get_connection() as conn:
        if project_id:
            rows = conn.execute(
                "SELECT * FROM documents WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
        docs = [dict(r) for r in rows]
        if not include_superseded:
            superseded_ids = {d["supersedes_doc_id"] for d in docs if d.get("supersedes_doc_id")}
            docs = [d for d in docs if d["id"] not in superseded_ids]
        for d in docs:
            j = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE document_id = ? ORDER BY created_at DESC LIMIT 1",
                (d["id"],),
            ).fetchone()
            d["job"] = dict(j) if j else None
        return docs


def get_local_document(document_id: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        doc = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        if not doc:
            return None
        d = dict(doc)
        pages = [
            dict(p)
            for p in conn.execute(
                """
                SELECT document_id, page_index, page_label, width, height, ocr_source,
                       ocr_confidence, is_uncertain, heading_path, has_figures, has_equations
                FROM document_pages
                WHERE document_id = ?
                ORDER BY page_index ASC
                """,
                (document_id,),
            ).fetchall()
        ]
        toc = [
            dict(t)
            for t in conn.execute(
                "SELECT level, title, page_index, page_label FROM document_toc WHERE document_id = ? ORDER BY page_index ASC, rowid ASC",
                (document_id,),
            ).fetchall()
        ]
        job = conn.execute(
            "SELECT * FROM ingestion_jobs WHERE document_id = ? ORDER BY created_at DESC LIMIT 1",
            (document_id,),
        ).fetchone()
        d["pages"] = pages
        d["toc"] = toc
        d["job"] = dict(job) if job else None
        return d


def delete_local_document(document_id: str) -> bool:
    with get_connection() as conn:
        conn.execute("DELETE FROM document_chunks_fts WHERE document_id = ?", (document_id,))
        conn.execute("DELETE FROM document_chunks WHERE document_id = ?", (document_id,))
        conn.execute("DELETE FROM document_pages WHERE document_id = ?", (document_id,))
        conn.execute("DELETE FROM document_toc WHERE document_id = ?", (document_id,))
        conn.execute("DELETE FROM ingestion_jobs WHERE document_id = ?", (document_id,))
        cur = conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return (cur.rowcount or 0) > 0
