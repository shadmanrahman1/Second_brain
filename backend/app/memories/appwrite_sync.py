"""Appwrite-backed storage for memory records.

Same auto-setup-on-first-use pattern as `app.artifacts.appwrite_sync`:
the `memories` table is created on first read/write, with all columns
defined inline so column provisioning is synchronous.

All operations are safe-failing: if Appwrite is unreachable, the calls
return None / [] / False rather than crash. Memory features degrade
gracefully — the chat keeps working without persistence.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from appwrite.client import Client
from appwrite.id import ID
from appwrite.query import Query
from appwrite.services.tables_db import TablesDB

from app.auth import appwrite_configured
from app.config import settings
from app.memories.schemas import MemoryRecord

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_client: Client | None = None
_tables_db: TablesDB | None = None
_setup_attempted = False
_table_ready = False

_CONTENT_MAX = 2000
_TAGS_MAX = 200
_TABLE_ID = "memories"  # not configurable via settings yet — simple is fine


def _get_tables_db() -> TablesDB:
    global _client, _tables_db
    if _tables_db is not None:
        return _tables_db
    with _lock:
        if _tables_db is None:
            client = Client()
            client.set_endpoint(settings.appwrite_endpoint)
            client.set_project(settings.appwrite_project_id)
            client.set_key(settings.appwrite_api_key)
            _client = client
            _tables_db = TablesDB(client)
        return _tables_db


def _is_already_exists(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "409" in msg or "already exist" in msg


def _ensure_table() -> bool:
    global _setup_attempted, _table_ready
    if not appwrite_configured():
        return False
    if _table_ready:
        return True
    if _setup_attempted:
        return False

    _setup_attempted = True
    tables = _get_tables_db()
    db_id = settings.appwrite_db_id

    # Inline columns so creation is atomic and synchronous (see notes in
    # app.artifacts.appwrite_sync for why per-column creation is racy).
    columns: list[dict[str, Any]] = [
        {"type": "string", "key": "user_id", "size": 64, "required": True},
        {"type": "string", "key": "content", "size": _CONTENT_MAX, "required": True},
        {"type": "string", "key": "tags", "size": _TAGS_MAX, "required": False},
        {"type": "string", "key": "created_at", "size": 40, "required": False},
        {"type": "string", "key": "updated_at", "size": 40, "required": False},
    ]

    try:
        try:
            tables.create_table(
                database_id=db_id,
                table_id=_TABLE_ID,
                name="memories",
                columns=columns,
            )
            logger.info("appwrite memories table created")
        except Exception as exc:
            if not _is_already_exists(exc):
                raise
        _table_ready = True
        return True
    except Exception as exc:
        logger.warning(
            "could not set up appwrite memories table (memory features disabled): %s",
            exc,
        )
        return False


def _row_to_record(row: Any) -> MemoryRecord | None:
    row_dict = row if isinstance(row, dict) else getattr(row, "to_dict", lambda: {})()
    if not row_dict:
        return None
    memory_id = row_dict.get("$id") or row_dict.get("id")
    if not memory_id:
        return None
    fields = row_dict.get("data") if isinstance(row_dict.get("data"), dict) else row_dict
    try:
        return MemoryRecord(
            id=str(memory_id),
            user_id=str(fields.get("user_id") or ""),
            content=str(fields.get("content") or ""),
            tags=str(fields.get("tags") or ""),
            created_at=str(fields.get("created_at") or row_dict.get("$createdAt") or ""),
            updated_at=str(fields.get("updated_at") or row_dict.get("$updatedAt") or ""),
        )
    except Exception as exc:
        logger.warning("failed to coerce memory row: %s", exc)
        return None


# ── Public surface (sync; service.py wraps with asyncio.to_thread) ────────


def create_sync(
    *,
    user_id: str,
    content: str,
    tags: str,
    created_at: str,
    updated_at: str,
) -> MemoryRecord | None:
    if not _ensure_table():
        return None
    tables = _get_tables_db()
    data = {
        "user_id": user_id,
        "content": content[:_CONTENT_MAX],
        "tags": (tags or "")[:_TAGS_MAX],
        "created_at": created_at[:40],
        "updated_at": updated_at[:40],
    }
    try:
        row = tables.create_row(
            database_id=settings.appwrite_db_id,
            table_id=_TABLE_ID,
            row_id=ID.unique(),
            data=data,
        )
    except Exception as exc:
        logger.warning("memory create failed: %s", exc)
        return None
    return _row_to_record(row)


def update_sync(
    *,
    memory_id: str,
    content: str,
    tags: str,
    updated_at: str,
) -> MemoryRecord | None:
    if not _ensure_table():
        return None
    tables = _get_tables_db()
    try:
        row = tables.update_row(
            database_id=settings.appwrite_db_id,
            table_id=_TABLE_ID,
            row_id=memory_id,
            data={
                "content": content[:_CONTENT_MAX],
                "tags": (tags or "")[:_TAGS_MAX],
                "updated_at": updated_at[:40],
            },
        )
    except Exception as exc:
        logger.warning("memory update failed (id=%s): %s", memory_id, exc)
        return None
    return _row_to_record(row)


def list_for_user_sync(user_id: str, limit: int = 200) -> list[MemoryRecord]:
    if not _ensure_table():
        return []
    tables = _get_tables_db()
    try:
        result = tables.list_rows(
            database_id=settings.appwrite_db_id,
            table_id=_TABLE_ID,
            queries=[
                Query.equal("user_id", user_id),
                Query.order_desc("$updatedAt"),
                Query.limit(max(1, min(limit, 500))),
            ],
        )
    except Exception as exc:
        logger.warning("memory list failed (user=%s): %s", user_id, exc)
        return []
    rows = getattr(result, "rows", []) or []
    records: list[MemoryRecord] = []
    for row in rows:
        rec = _row_to_record(row)
        if rec is not None:
            records.append(rec)
    return records


def delete_sync(memory_id: str) -> bool:
    if not _ensure_table():
        return False
    tables = _get_tables_db()
    try:
        tables.delete_row(
            database_id=settings.appwrite_db_id,
            table_id=_TABLE_ID,
            row_id=memory_id,
        )
        return True
    except Exception as exc:
        logger.warning("memory delete failed (id=%s): %s", memory_id, exc)
        return False


def get_sync(memory_id: str) -> MemoryRecord | None:
    if not _ensure_table():
        return None
    tables = _get_tables_db()
    try:
        row = tables.get_row(
            database_id=settings.appwrite_db_id,
            table_id=_TABLE_ID,
            row_id=memory_id,
        )
    except Exception:
        return None
    return _row_to_record(row)
