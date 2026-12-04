from __future__ import annotations

import uuid
from typing import Any

from appwrite.client import Client
from appwrite.query import Query
from appwrite.services.tables_db import TablesDB

from app.config import settings
from app.memory.service import delete_chat_data
from app.pdf.service import delete_pdf_document
from app.storage.sqlite_store import get_connection, now_iso


def _appwrite_enabled() -> bool:
    p = (settings.appwrite_project_id or "").strip().lower()
    k = (settings.appwrite_api_key or "").strip().lower()
    return bool(p and k and "your_" not in p and "your_" not in k)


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


def _row_id(row_dict: dict) -> str:
    row_id = row_dict.get("$id") or row_dict.get("id")
    return row_id if isinstance(row_id, str) else ""


def _field(row_dict: dict, key: str) -> str:
    value = row_dict.get(key)
    if isinstance(value, str) and value.strip():
        return value

    inner = row_dict.get("data")
    if isinstance(inner, dict):
        inner_value = inner.get(key)
        if isinstance(inner_value, str) and inner_value.strip():
            return inner_value

    return ""


def _list_rows_for_project(db: TablesDB, table_id: str, project_id: str) -> list[dict]:
    rows: list[dict] = []
    cursor_after: str | None = None

    while True:
        queries = [
            Query.equal("project_id", project_id),
            Query.order_asc("$id"),
            Query.limit(100),
        ]
        if cursor_after:
            queries.append(Query.cursor_after(cursor_after))

        result = db.list_rows(
            database_id=settings.appwrite_db_id,
            table_id=table_id,
            queries=queries,
        )

        batch = getattr(result, "rows", [])
        if not batch:
            break

        batch_dicts = [_normalize_row(row) for row in batch]
        rows.extend(batch_dicts)

        if len(batch) < 100:
            break

        last_id = _row_id(batch_dicts[-1]) if batch_dicts else ""
        if not last_id:
            break
        cursor_after = last_id

    return rows


# ── Local-first Project & Chat CRUD ────────────────────────────────────────


def ensure_default_project(user_id: str) -> dict[str, Any]:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM projects WHERE user_id = ? ORDER BY updated_at DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        if row:
            return dict(row)
        pid = uuid.uuid4().hex[:16]
        ts = now_iso()
        conn.execute(
            """
            INSERT INTO projects (id, user_id, name, privacy_mode, allow_external_providers, created_at, updated_at)
            VALUES (?, ?, ?, 'local_default', 1, ?, ?)
            """,
            (pid, user_id, "My Research Workspace", ts, ts),
        )
        return dict(
            conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
        )


def list_projects(user_id: str) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM projects WHERE user_id = ? ORDER BY updated_at DESC",
            (user_id,),
        ).fetchall()
    if not rows:
        return [ensure_default_project(user_id)]
    return [dict(r) for r in rows]


def create_project(
    user_id: str,
    name: str,
    privacy_mode: str = "local_default",
    allow_external_providers: bool = True,
) -> dict[str, Any]:
    pid = uuid.uuid4().hex[:16]
    ts = now_iso()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO projects (id, user_id, name, privacy_mode, allow_external_providers, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (pid, user_id, name.strip(), privacy_mode, 1 if allow_external_providers else 0, ts, ts),
        )
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
    return dict(row)


def rename_project(project_id: str, name: str) -> dict[str, Any] | None:
    ts = now_iso()
    with get_connection() as conn:
        conn.execute(
            "UPDATE projects SET name = ?, updated_at = ? WHERE id = ?",
            (name.strip(), ts, project_id),
        )
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    return dict(row) if row else None


def get_project_settings(project_id: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    return dict(row) if row else None


def update_project_settings(
    project_id: str,
    *,
    privacy_mode: str | None = None,
    allow_external_providers: bool | None = None,
) -> dict[str, Any] | None:
    ts = now_iso()
    with get_connection() as conn:
        existing = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not existing:
            conn.execute(
                """
                INSERT INTO projects (id, user_id, name, privacy_mode, allow_external_providers, created_at, updated_at)
                VALUES (?, 'local-user', ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    project_id,
                    privacy_mode or "local_default",
                    1 if (allow_external_providers is None or allow_external_providers) else 0,
                    ts,
                    ts,
                ),
            )
        else:
            new_mode = privacy_mode or existing["privacy_mode"]
            new_ext = (
                existing["allow_external_providers"]
                if allow_external_providers is None
                else (1 if allow_external_providers else 0)
            )
            conn.execute(
                "UPDATE projects SET privacy_mode = ?, allow_external_providers = ?, updated_at = ? WHERE id = ?",
                (new_mode, new_ext, ts, project_id),
            )
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    return dict(row) if row else None


def list_chats(user_id: str, project_id: str | None = None) -> list[dict[str, Any]]:
    with get_connection() as conn:
        if project_id:
            rows = conn.execute(
                "SELECT * FROM chats WHERE user_id = ? AND project_id = ? ORDER BY updated_at DESC",
                (user_id, project_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM chats WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
    return [dict(r) for r in rows]


def create_chat(
    user_id: str,
    *,
    project_id: str = "__no_project__",
    title: str = "New Chat",
    model_used: str = "",
) -> dict[str, Any]:
    cid = uuid.uuid4().hex[:16]
    ts = now_iso()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO chats (id, project_id, user_id, title, model_used, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (cid, project_id or "__no_project__", user_id, title.strip() or "New Chat", model_used, ts, ts),
        )
        row = conn.execute("SELECT * FROM chats WHERE id = ?", (cid,)).fetchone()
    return dict(row)


def update_chat(chat_id: str, *, title: str | None = None, project_id: str | None = None) -> dict[str, Any] | None:
    ts = now_iso()
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        if not row:
            return None
        new_title = title.strip() if title is not None and title.strip() else row["title"]
        new_proj = project_id.strip() if project_id is not None and project_id.strip() else row["project_id"]
        conn.execute(
            "UPDATE chats SET title = ?, project_id = ?, updated_at = ? WHERE id = ?",
            (new_title, new_proj, ts, chat_id),
        )
        updated = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
    return dict(updated) if updated else None


async def delete_project_data(project_id: str) -> dict[str, int | bool]:
    chats_deleted = 0
    messages_deleted = 0
    documents_deleted = 0
    project_deleted = False

    # 1. Local SQLite cascade delete
    with get_connection() as conn:
        chat_rows = conn.execute("SELECT id FROM chats WHERE project_id = ?", (project_id,)).fetchall()
        for r in chat_rows:
            cid = r["id"]
            cur = conn.execute("DELETE FROM chat_messages WHERE chat_id = ?", (cid,))
            messages_deleted += cur.rowcount or 0
        cur_chats = conn.execute("DELETE FROM chats WHERE project_id = ?", (project_id,))
        chats_deleted += cur_chats.rowcount or 0

        doc_rows = conn.execute("SELECT id FROM documents WHERE project_id = ?", (project_id,)).fetchall()
        for dr in doc_rows:
            did = dr["id"]
            conn.execute("DELETE FROM document_chunks_fts WHERE document_id = ?", (did,))
            conn.execute("DELETE FROM document_chunks WHERE document_id = ?", (did,))
            conn.execute("DELETE FROM document_pages WHERE document_id = ?", (did,))
            conn.execute("DELETE FROM document_toc WHERE document_id = ?", (did,))
            conn.execute("DELETE FROM ingestion_jobs WHERE document_id = ?", (did,))
        cur_docs = conn.execute("DELETE FROM documents WHERE project_id = ?", (project_id,))
        documents_deleted += cur_docs.rowcount or 0

        conn.execute("DELETE FROM project_memories WHERE project_id = ?", (project_id,))
        cur_proj = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        if (cur_proj.rowcount or 0) > 0:
            project_deleted = True

    # 2. Appwrite cascade delete (when configured)
    if _appwrite_enabled():
        try:
            db = _get_db()
            chat_rows_aw = _list_rows_for_project(
                db, settings.appwrite_chats_collection_id, project_id
            )
            for row in chat_rows_aw:
                chat_id = _row_id(row)
                if not chat_id:
                    continue
                result = await delete_chat_data(chat_id)
                messages_deleted += int(result.get("messages_deleted", 0))
                if bool(result.get("chat_deleted", False)):
                    chats_deleted += 1

            document_rows_aw = _list_rows_for_project(
                db, settings.appwrite_documents_collection_id, project_id
            )
            for row in document_rows_aw:
                document_id = _row_id(row)
                if not document_id:
                    continue
                storage_file_id = _field(row, "storage_file_id") or None
                await delete_pdf_document(document_id, storage_file_id)
                documents_deleted += 1

            try:
                db.delete_row(
                    database_id=settings.appwrite_db_id,
                    table_id=settings.appwrite_projects_collection_id,
                    row_id=project_id,
                )
                project_deleted = True
            except Exception:
                pass
        except Exception:
            pass

    return {
        "chats_deleted": chats_deleted,
        "messages_deleted": messages_deleted,
        "documents_deleted": documents_deleted,
        "project_deleted": project_deleted,
    }
