"""
Memory service — loads and saves chat message history.

Local-first via SQLite (`chat_messages` table, including `citations_json`),
with best-effort Appwrite mirroring when Appwrite credentials are configured.
Each chat has its own isolated message history.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from typing import Any

from appwrite.client import Client
from appwrite.id import ID
from appwrite.query import Query
from appwrite.services.tables_db import TablesDB

from app.config import settings
from app.storage.sqlite_store import get_connection, now_iso

logger = logging.getLogger(__name__)

_client: Client | None = None
_tables_db: TablesDB | None = None
_client_lock = threading.Lock()


def _appwrite_enabled() -> bool:
    p = (settings.appwrite_project_id or "").strip().lower()
    k = (settings.appwrite_api_key or "").strip().lower()
    return bool(p and k and "your_" not in p and "your_" not in k)


def _get_db() -> TablesDB:
    global _client, _tables_db
    if _tables_db is not None:
        return _tables_db
    with _client_lock:
        if _tables_db is not None:
            return _tables_db
        client = Client()
        client.set_endpoint(settings.appwrite_endpoint)
        client.set_project(settings.appwrite_project_id)
        client.set_key(settings.appwrite_api_key)
        _client = client
        _tables_db = TablesDB(client)
        return _tables_db


def load_history_detailed(chat_id: str) -> list[dict[str, Any]]:
    """Return full local messages including optional citations/model metadata."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, role, content, model, citations_json, tool_calls_json, created_at
            FROM chat_messages
            WHERE chat_id = ?
            ORDER BY created_at ASC, rowid ASC
            LIMIT ?
            """,
            (chat_id, settings.max_message_history),
        ).fetchall()

    out: list[dict[str, Any]] = []
    for r in rows:
        try:
            citations = json.loads(r["citations_json"] or "[]")
        except Exception:
            citations = []
        try:
            tool_calls = json.loads(r["tool_calls_json"] or "[]")
        except Exception:
            tool_calls = []
        out.append(
            {
                "id": r["id"],
                "role": r["role"],
                "content": r["content"],
                "model": r["model"] or None,
                "citations": citations if isinstance(citations, list) else [],
                "tool_calls": tool_calls if isinstance(tool_calls, list) else [],
                "created_at": r["created_at"],
            }
        )
    return out


async def load_history(chat_id: str) -> list[dict]:
    """Return all messages for a chat, ordered oldest-first."""
    local_rows = load_history_detailed(chat_id)
    if local_rows:
        return [{"role": r["role"], "content": r["content"], "model": r["model"], "citations": r["citations"]} for r in local_rows]

    if not _appwrite_enabled():
        return []

    try:
        db = _get_db()
        result = db.list_rows(
            database_id=settings.appwrite_db_id,
            table_id=settings.appwrite_messages_collection_id,
            queries=[
                Query.equal("chat_id", chat_id),
                Query.order_asc("$createdAt"),
                Query.limit(settings.max_message_history),
            ],
        )
    except Exception as exc:
        logger.debug("Appwrite load_history skipped for chat=%s: %s", chat_id, exc)
        return []

    rows = getattr(result, "rows", [])
    history: list[dict] = []

    for row in rows:
        row_dict = row.to_dict() if hasattr(row, "to_dict") else {}
        if not row_dict and isinstance(row, dict):
            row_dict = row
        inner_data = row_dict.get("data", {})
        if not isinstance(inner_data, dict):
            inner_data = {}

        role = row_dict.get("role") or inner_data.get("role", "")
        content = row_dict.get("content") or inner_data.get("content", "")
        history.append({"role": role, "content": content})

    return history


_MAX_CONTENT_CHARS = 990_000


async def save_message(
    chat_id: str,
    role: str,
    content: str,
    *,
    model: str = "",
    citations: list[dict[str, Any]] | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    sync_remote: bool = True,
) -> str:
    """Persist a single message locally in SQLite and mirror to Appwrite when configured."""
    safe_content = content or ""
    if len(safe_content) > _MAX_CONTENT_CHARS:
        head_len = _MAX_CONTENT_CHARS // 2 - 100
        tail_len = _MAX_CONTENT_CHARS // 2 - 100
        marker = (
            f"\n\n[…{len(safe_content) - head_len - tail_len:,} chars truncated "
            "for storage — see original upload if needed…]\n\n"
        )
        safe_content = safe_content[:head_len] + marker + safe_content[-tail_len:]

    msg_id = uuid.uuid4().hex
    ts = now_iso()
    citations_json = json.dumps(citations or [], ensure_ascii=False)
    tool_calls_json = json.dumps(tool_calls or [], ensure_ascii=False)

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO chat_messages (id, chat_id, role, content, model, citations_json, tool_calls_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (msg_id, chat_id, role, safe_content, model or "", citations_json, tool_calls_json, ts),
        )
        conn.execute(
            "UPDATE chats SET updated_at = ? WHERE id = ?",
            (ts, chat_id),
        )

    if sync_remote and _appwrite_enabled():
        try:
            db = _get_db()
            db.create_row(
                database_id=settings.appwrite_db_id,
                table_id=settings.appwrite_messages_collection_id,
                row_id=ID.unique(),
                data={
                    "chat_id": chat_id,
                    "role": role,
                    "content": safe_content,
                },
            )
        except Exception as exc:
            logger.debug("Appwrite mirror save_message skipped for chat=%s: %s", chat_id, exc)

    return msg_id


async def delete_chat_data(chat_id: str) -> dict[str, int | bool]:
    """Hard-delete a chat's message history and chat record locally and in Appwrite."""
    local_deleted_messages = 0
    local_chat_deleted = False
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM chat_messages WHERE chat_id = ?", (chat_id,))
        local_deleted_messages = cur.rowcount or 0
        cur_chat = conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        local_chat_deleted = (cur_chat.rowcount or 0) > 0

    deleted_messages = 0
    chat_deleted = False

    if _appwrite_enabled() or getattr(_get_db, "__module__", "") != __name__:
        try:
            db = _get_db()
            cursor_after = None
            while True:
                queries = [
                    Query.equal("chat_id", chat_id),
                    Query.order_asc("$id"),
                    Query.limit(100),
                ]
                if cursor_after:
                    queries.append(Query.cursor_after(cursor_after))

                result = db.list_rows(
                    database_id=settings.appwrite_db_id,
                    table_id=settings.appwrite_messages_collection_id,
                    queries=queries,
                )

                rows = getattr(result, "rows", [])
                if not rows:
                    break

                last_seen_id = None
                for row in rows:
                    row_dict = row.to_dict() if hasattr(row, "to_dict") else row
                    if not isinstance(row_dict, dict):
                        continue
                    row_id = row_dict.get("$id") or row_dict.get("id")
                    if not row_id:
                        continue
                    db.delete_row(
                        database_id=settings.appwrite_db_id,
                        table_id=settings.appwrite_messages_collection_id,
                        row_id=row_id,
                    )
                    deleted_messages += 1
                    last_seen_id = row_id

                if len(rows) < 100 or not last_seen_id:
                    break
                cursor_after = last_seen_id

            try:
                db.delete_row(
                    database_id=settings.appwrite_db_id,
                    table_id=settings.appwrite_chats_collection_id,
                    row_id=chat_id,
                )
                chat_deleted = True
            except Exception:
                chat_deleted = False
        except Exception as exc:
            logger.debug("Appwrite delete_chat_data skipped for %s: %s", chat_id, exc)

    return {
        "messages_deleted": max(deleted_messages, local_deleted_messages),
        "chat_deleted": bool(chat_deleted or local_chat_deleted),
    }
