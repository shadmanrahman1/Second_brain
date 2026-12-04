"""Mirror artifact metadata to Appwrite so it survives `data/` being wiped.

Design notes:
- File blobs stay on local disk (fast). Only the ArtifactRecord metadata
  (kind, title, spec, paths, timestamps) is mirrored to an `artifacts`
  Appwrite collection.
- Every operation here MUST be safe-failing. If the Appwrite collection
  doesn't exist yet, or the network is down, we log a warning and return
  None — local-filesystem storage continues to work uninterrupted.
- We try to auto-create the collection on first use, so the user doesn't
  have to run a separate setup script.
- The Appwrite row id == our artifact_id (16-char hex, fits the SDK's
  [a-zA-Z0-9_-]{1,36} constraint).

Used by `service.py` (mirror writes) and `storage.py` (read-through cache).
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any

from appwrite.client import Client
from appwrite.exception import AppwriteException
from appwrite.query import Query
from appwrite.services.tables_db import TablesDB

from app.artifacts.schemas import ArtifactRecord
from app.auth import appwrite_configured
from app.config import settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_client: Client | None = None
_tables_db: TablesDB | None = None
_setup_attempted = False
_collection_ready = False

# Spec JSON can be large (e.g. multi-slide PPTX). 64KB is plenty for any
# realistic artifact while staying well under Appwrite's string limit.
_SPEC_MAX_LEN = 64_000
_PREVIEW_MAX_LEN = 800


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


def _ensure_collection() -> bool:
    """Try to create the `artifacts` table + its columns if they don't exist.
    Returns True if the collection is usable, False otherwise. Idempotent —
    only attempts setup once per process."""
    global _setup_attempted, _collection_ready
    if not appwrite_configured():
        return False
    if _collection_ready:
        return True
    if _setup_attempted:
        return False

    _setup_attempted = True
    tables = _get_tables_db()

    table_id = settings.appwrite_artifacts_collection_id
    db_id = settings.appwrite_db_id

    def _safe(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if _is_already_exists(exc):
                return None
            # For schema-setup we surface unexpected errors so we can see them
            # in logs; the outer try/except will still mark the collection
            # as unusable and we'll fall back to local-only.
            raise

    # Inline column definitions. Creating the table this way provisions all
    # columns synchronously (status=available immediately) instead of the
    # async per-column path, which races with the first row insert and
    # silently drops field data while columns are still pending.
    columns = [
        {"type": "string", "key": "chat_id", "size": 64, "required": True},
        {"type": "string", "key": "kind", "size": 16, "required": True},
        {"type": "string", "key": "title", "size": 240, "required": True},
        {"type": "integer", "key": "version", "required": True},
        {"type": "string", "key": "spec", "size": _SPEC_MAX_LEN, "required": False},
        {"type": "string", "key": "preview", "size": _PREVIEW_MAX_LEN, "required": False},
        {"type": "string", "key": "file_path", "size": 600, "required": False},
        {"type": "string", "key": "download_url", "size": 240, "required": False},
        {"type": "string", "key": "created_at", "size": 40, "required": False},
        {"type": "string", "key": "updated_at", "size": 40, "required": False},
        {"type": "string", "key": "user_id", "size": 64, "required": False},
    ]

    try:
        _safe(
            tables.create_table,
            database_id=db_id,
            table_id=table_id,
            name="artifacts",
            columns=columns,
        )
        _collection_ready = True
        logger.info("appwrite artifacts table '%s' ready", table_id)
        return True
    except Exception as exc:
        logger.warning(
            "could not auto-create appwrite artifacts table '%s' "
            "(falling back to local-only storage): %s",
            table_id,
            exc,
        )
        return False


def _serialize_spec(spec: dict[str, Any]) -> str:
    """Spec is freeform JSON. Stringify, truncate if too large for Appwrite."""
    try:
        s = json.dumps(spec, ensure_ascii=False)
    except (TypeError, ValueError):
        return ""
    if len(s) > _SPEC_MAX_LEN:
        # Keep a sentinel so reads can detect truncation. Local _meta JSON
        # always has the full spec, so this is only a degraded fallback.
        return s[: _SPEC_MAX_LEN - 100] + '..."__truncated__":true}'
    return s


def _record_to_data(record: ArtifactRecord) -> dict[str, Any]:
    return {
        "chat_id": record.chat_id,
        "user_id": record.user_id or "",
        "kind": record.kind,
        "title": record.title[:240],
        "version": record.version,
        "spec": _serialize_spec(record.spec),
        "preview": (record.preview or "")[:_PREVIEW_MAX_LEN],
        "file_path": (record.file_path or "")[:600],
        "download_url": (record.download_url or "")[:240],
        "created_at": (record.created_at or "")[:40],
        "updated_at": (record.updated_at or "")[:40],
    }


def _data_to_record(row: dict[str, Any]) -> ArtifactRecord | None:
    row = row if isinstance(row, dict) else getattr(row, "to_dict", lambda: {})()
    artifact_id = row.get("$id") or row.get("id")
    if not artifact_id:
        return None

    # Appwrite TablesDB SDK ≥ 1.9 nests user-defined column values under a
    # `data` key, alongside `$id`, `$createdAt`, etc. Older shapes returned
    # the columns at the top level. Support both so we don't break if the
    # SDK shape changes again.
    nested = row.get("data") if isinstance(row.get("data"), dict) else None
    fields = nested if nested is not None else row

    spec_raw = fields.get("spec") or "{}"
    try:
        spec = json.loads(spec_raw)
        if not isinstance(spec, dict):
            spec = {"_raw": spec_raw}
    except json.JSONDecodeError:
        spec = {"_raw": spec_raw}

    try:
        return ArtifactRecord(
            id=str(artifact_id),
            chat_id=str(fields.get("chat_id") or ""),
            user_id=(str(fields.get("user_id") or "") or None),
            kind=str(fields.get("kind") or "txt"),
            title=str(fields.get("title") or "Untitled"),
            version=int(fields.get("version") or 1),
            spec=spec,
            preview=str(fields.get("preview") or ""),
            download_url=str(fields.get("download_url") or ""),
            file_path=str(fields.get("file_path") or ""),
            created_at=str(fields.get("created_at") or row.get("$createdAt") or ""),
            updated_at=str(fields.get("updated_at") or row.get("$updatedAt") or ""),
        )
    except Exception as exc:
        logger.warning("failed to coerce appwrite row to ArtifactRecord: %s", exc)
        return None


# ── Public API (all sync; called via asyncio.to_thread by service.py) ─────


def upsert_record_sync(record: ArtifactRecord) -> bool:
    """Mirror an artifact record to Appwrite. Safe-fails to False if Appwrite
    is unreachable or the collection is missing."""
    if not _ensure_collection():
        return False
    tables_db = _get_tables_db()
    data = _record_to_data(record)
    try:
        # Try update first (common case for existing artifacts).
        tables_db.update_row(
            database_id=settings.appwrite_db_id,
            table_id=settings.appwrite_artifacts_collection_id,
            row_id=record.id,
            data=data,
        )
        return True
    except Exception:
        pass

    try:
        tables_db.create_row(
            database_id=settings.appwrite_db_id,
            table_id=settings.appwrite_artifacts_collection_id,
            row_id=record.id,
            data=data,
        )
        return True
    except Exception as exc:
        logger.warning("appwrite artifact upsert failed (id=%s): %s", record.id, exc)
        return False


def get_record_sync(artifact_id: str) -> ArtifactRecord | None:
    if not _ensure_collection():
        return None
    tables_db = _get_tables_db()
    try:
        row = tables_db.get_row(
            database_id=settings.appwrite_db_id,
            table_id=settings.appwrite_artifacts_collection_id,
            row_id=artifact_id,
        )
    except Exception:
        return None
    return _data_to_record(row if isinstance(row, dict) else getattr(row, "to_dict", lambda: {})())


def list_for_chat_sync(chat_id: str) -> list[ArtifactRecord]:
    if not _ensure_collection():
        return []
    tables_db = _get_tables_db()
    try:
        result = tables_db.list_rows(
            database_id=settings.appwrite_db_id,
            table_id=settings.appwrite_artifacts_collection_id,
            queries=[
                Query.equal("chat_id", chat_id),
                Query.order_desc("$updatedAt"),
                Query.limit(100),
            ],
        )
    except Exception as exc:
        logger.warning("appwrite artifacts list_for_chat(%s) failed: %s", chat_id, exc)
        return []
    rows = getattr(result, "rows", []) or []
    records: list[ArtifactRecord] = []
    for row in rows:
        row_dict = row if isinstance(row, dict) else getattr(row, "to_dict", lambda: {})()
        rec = _data_to_record(row_dict)
        if rec is not None:
            records.append(rec)
    return records


def delete_record_sync(artifact_id: str) -> bool:
    if not _ensure_collection():
        return False
    tables_db = _get_tables_db()
    try:
        tables_db.delete_row(
            database_id=settings.appwrite_db_id,
            table_id=settings.appwrite_artifacts_collection_id,
            row_id=artifact_id,
        )
        return True
    except Exception:
        return False
