"""High-level artifact orchestration: create / get / update / list.

Storage is local filesystem (see `storage.py`); the agent loop and the
artifacts router both call into this service rather than touching files
directly.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import Any

from app.artifacts.generators import build_artifact_bytes
from app.artifacts.schemas import (
    KIND_TO_EXT,
    ArtifactKind,
    ArtifactRecord,
)
from app.artifacts.storage import (
    list_chat_artifacts as storage_list,
    read_artifact_blob as storage_read_blob,
    read_artifact_record as storage_read_record,
    write_artifact_blob,
    write_artifact_record,
)


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _download_url(artifact_id: str) -> str:
    # Relative URL — frontend prepends VITE_API_URL.
    return f"/artifacts/{artifact_id}/download"


async def create_artifact(
    *,
    chat_id: str,
    user_id: str | None,
    kind: ArtifactKind,
    title: str,
    spec: dict[str, Any],
) -> ArtifactRecord:
    artifact_id = uuid.uuid4().hex[:16]
    version = 1
    ext = KIND_TO_EXT[kind]

    body, preview = await asyncio.to_thread(build_artifact_bytes, kind, spec)
    file_path = await write_artifact_blob(
        user_id=user_id,
        artifact_id=artifact_id,
        version=version,
        extension=ext,
        body=body,
    )

    now = _now()
    record = ArtifactRecord(
        id=artifact_id,
        chat_id=chat_id,
        user_id=user_id,
        kind=kind,
        title=title.strip()[:200] or "Untitled",
        version=version,
        spec=spec,
        preview=preview,
        download_url=_download_url(artifact_id),
        file_path=file_path,
        created_at=now,
        updated_at=now,
    )
    await write_artifact_record(record)
    return record


async def update_artifact(
    *,
    artifact_id: str,
    spec: dict[str, Any],
    title: str | None = None,
) -> ArtifactRecord:
    existing = await storage_read_record(artifact_id)
    if existing is None:
        raise LookupError(f"artifact {artifact_id} not found")

    next_version = existing.version + 1
    ext = KIND_TO_EXT[existing.kind]
    body, preview = await asyncio.to_thread(build_artifact_bytes, existing.kind, spec)
    file_path = await write_artifact_blob(
        user_id=existing.user_id,
        artifact_id=artifact_id,
        version=next_version,
        extension=ext,
        body=body,
    )

    updated = existing.model_copy(
        update={
            "version": next_version,
            "spec": spec,
            "preview": preview,
            "file_path": file_path,
            "title": (title.strip() if title else existing.title)[:200] or existing.title,
            "updated_at": _now(),
        }
    )
    await write_artifact_record(updated)
    return updated


async def get_artifact(artifact_id: str) -> ArtifactRecord | None:
    return await storage_read_record(artifact_id)


async def list_chat_artifacts(chat_id: str) -> list[ArtifactRecord]:
    return await storage_list(chat_id)


async def read_artifact_bytes(artifact_id: str) -> tuple[ArtifactRecord, bytes]:
    record = await storage_read_record(artifact_id)
    if record is None:
        raise LookupError(f"artifact {artifact_id} not found")
    body = await storage_read_blob(record.file_path)
    return record, body
