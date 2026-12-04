"""Local-disk storage for artifact blobs + metadata, with optional Appwrite
mirror of the metadata for durability across a `data/` wipe.

Layout on disk:
  data/artifacts/<user_id_or_anon>/<artifact_id>.v<version>.<ext>
  data/artifacts/_meta/<artifact_id>.json   (the ArtifactRecord)

Layout in Appwrite (when the `artifacts` collection is reachable):
  rows in <appwrite_artifacts_collection_id>, row_id == artifact_id.
  See `appwrite_sync.py` for details.

Why local-first for file blobs:
  - artifacts are generated frequently and would burn through Appwrite bucket quota
  - download serving is a single FastAPI route — no SDK round-trip
  - local IO is sub-ms; the panel feels instant

Why Appwrite mirror for metadata:
  - if `data/` gets wiped, the user still sees their artifact list
  - the spec is recoverable so the artifact can be re-rendered into a new
    blob on demand
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from pathlib import Path

from app.artifacts import appwrite_sync
from app.artifacts.schemas import ArtifactRecord

logger = logging.getLogger(__name__)

# Resolve to backend/data/artifacts so it survives uvicorn --reload cycles
# regardless of where the user invoked the server from.
_BASE_DIR = Path(__file__).resolve().parents[2] / "data" / "artifacts"
_META_DIR = _BASE_DIR / "_meta"
_io_lock = threading.Lock()


def _ensure_dirs(user_id: str | None) -> Path:
    user_segment = user_id or "_anon"
    target = _BASE_DIR / user_segment
    target.mkdir(parents=True, exist_ok=True)
    _META_DIR.mkdir(parents=True, exist_ok=True)
    return target


def _meta_path(artifact_id: str) -> Path:
    return _META_DIR / f"{artifact_id}.json"


def write_artifact_blob_sync(
    *,
    user_id: str | None,
    artifact_id: str,
    version: int,
    extension: str,
    body: bytes,
) -> str:
    """Write the artifact file and return its absolute path."""
    user_dir = _ensure_dirs(user_id)
    file_path = user_dir / f"{artifact_id}.v{version}.{extension}"
    with _io_lock:
        with open(file_path, "wb") as f:
            f.write(body)
    return str(file_path)


def _write_local_record(record: ArtifactRecord) -> None:
    _ensure_dirs(record.user_id)
    path = _meta_path(record.id)
    with _io_lock:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(record.model_dump(), f, ensure_ascii=False, indent=2)


def write_artifact_record_sync(record: ArtifactRecord) -> None:
    """Write the canonical record to local _meta, then mirror to Appwrite.
    The Appwrite mirror is best-effort — local is the source of truth for the
    spec body; Appwrite is the durability backup."""
    _write_local_record(record)
    try:
        appwrite_sync.upsert_record_sync(record)
    except Exception as exc:
        logger.warning("appwrite mirror upsert failed for %s: %s", record.id, exc)


def _read_local_record(artifact_id: str) -> ArtifactRecord | None:
    path = _meta_path(artifact_id)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ArtifactRecord.model_validate(data)
    except Exception as exc:
        logger.warning("failed to read local meta for %s: %s", artifact_id, exc)
        return None


def read_artifact_record_sync(artifact_id: str) -> ArtifactRecord | None:
    """Local first (fast), Appwrite as fallback if local copy is missing
    (e.g. user wiped `data/` and came back)."""
    rec = _read_local_record(artifact_id)
    if rec is not None:
        return rec
    try:
        remote = appwrite_sync.get_record_sync(artifact_id)
    except Exception as exc:
        logger.warning("appwrite get failed for %s: %s", artifact_id, exc)
        remote = None
    if remote is not None:
        # Rehydrate the local meta sidecar so subsequent reads are fast.
        try:
            _write_local_record(remote)
        except Exception:
            pass
    return remote


def read_artifact_blob_sync(file_path: str) -> bytes:
    with open(file_path, "rb") as f:
        return f.read()


def list_chat_artifacts_sync(chat_id: str) -> list[ArtifactRecord]:
    """Merge local + Appwrite results for this chat.

    Strategy:
      1. Scan local _meta for this chat's artifacts (always trusted source).
      2. Pull Appwrite rows for this chat (catches local-wipe recovery).
      3. Merge by id, prefer local copies (they have the full untruncated spec).
      4. Lazy-backfill: any local-only records get pushed to Appwrite so the
         set converges over time without needing a one-shot migration script.
    """
    local: dict[str, ArtifactRecord] = {}
    if _META_DIR.exists():
        for entry in os.listdir(_META_DIR):
            if not entry.endswith(".json"):
                continue
            try:
                with open(_META_DIR / entry, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue
            if data.get("chat_id") != chat_id:
                continue
            try:
                rec = ArtifactRecord.model_validate(data)
                local[rec.id] = rec
            except Exception:
                continue

    remote: dict[str, ArtifactRecord] = {}
    try:
        for rec in appwrite_sync.list_for_chat_sync(chat_id):
            remote[rec.id] = rec
    except Exception as exc:
        logger.warning("appwrite list_for_chat(%s) failed: %s", chat_id, exc)

    merged: dict[str, ArtifactRecord] = {**remote, **local}  # local wins

    # Lazy backfill local-only ids to Appwrite. Best-effort.
    local_only = set(local) - set(remote)
    for aid in local_only:
        try:
            appwrite_sync.upsert_record_sync(local[aid])
        except Exception:
            pass

    # Rehydrate any remote-only metadata to local _meta so future reads are fast.
    for aid in (set(remote) - set(local)):
        try:
            _write_local_record(remote[aid])
        except Exception:
            pass

    records = list(merged.values())
    records.sort(key=lambda r: r.updated_at, reverse=True)
    return records


def delete_artifact_sync(artifact_id: str) -> bool:
    record = read_artifact_record_sync(artifact_id)
    if record is None:
        return False
    try:
        if record.file_path and os.path.exists(record.file_path):
            os.remove(record.file_path)
    except OSError:
        pass
    try:
        if _meta_path(artifact_id).exists():
            os.remove(_meta_path(artifact_id))
    except OSError:
        pass
    try:
        appwrite_sync.delete_record_sync(artifact_id)
    except Exception as exc:
        logger.warning("appwrite delete failed for %s: %s", artifact_id, exc)
    return True


# ── async wrappers ────────────────────────────────────────────────────────


async def write_artifact_blob(
    *,
    user_id: str | None,
    artifact_id: str,
    version: int,
    extension: str,
    body: bytes,
) -> str:
    return await asyncio.to_thread(
        write_artifact_blob_sync,
        user_id=user_id,
        artifact_id=artifact_id,
        version=version,
        extension=extension,
        body=body,
    )


async def write_artifact_record(record: ArtifactRecord) -> None:
    await asyncio.to_thread(write_artifact_record_sync, record)


async def read_artifact_record(artifact_id: str) -> ArtifactRecord | None:
    return await asyncio.to_thread(read_artifact_record_sync, artifact_id)


async def read_artifact_blob(file_path: str) -> bytes:
    return await asyncio.to_thread(read_artifact_blob_sync, file_path)


async def list_chat_artifacts(chat_id: str) -> list[ArtifactRecord]:
    return await asyncio.to_thread(list_chat_artifacts_sync, chat_id)


async def delete_artifact(artifact_id: str) -> bool:
    return await asyncio.to_thread(delete_artifact_sync, artifact_id)
