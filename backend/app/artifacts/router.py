"""FastAPI router for artifacts.

POST   /artifacts                 — create
GET    /artifacts/{id}            — fetch metadata
PATCH  /artifacts/{id}            — update spec (bumps version)
GET    /artifacts/{id}/download   — download the rendered file
GET    /artifacts/by-chat/{cid}   — list artifacts for a chat
DELETE /artifacts/{id}            — delete
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Response, status

from app.artifacts.schemas import (
    KIND_TO_MIME,
    ArtifactListResponse,
    ArtifactRecord,
    CreateArtifactRequest,
    UpdateArtifactRequest,
)
from app.artifacts.service import (
    create_artifact,
    get_artifact,
    list_chat_artifacts,
    read_artifact_bytes,
    update_artifact,
)
from app.artifacts.storage import delete_artifact
from app.auth import get_optional_user_id

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("", response_model=ArtifactRecord)
async def create_endpoint(
    req: CreateArtifactRequest,
    user_id: str | None = Depends(get_optional_user_id),
) -> ArtifactRecord:
    try:
        return await create_artifact(
            chat_id=req.chat_id,
            user_id=user_id,
            kind=req.kind,
            title=req.title,
            spec=req.spec,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get("/by-chat/{chat_id}", response_model=ArtifactListResponse)
async def list_endpoint(chat_id: str) -> ArtifactListResponse:
    records = await list_chat_artifacts(chat_id)
    return ArtifactListResponse(artifacts=records)


@router.get("/{artifact_id}", response_model=ArtifactRecord)
async def get_endpoint(artifact_id: str) -> ArtifactRecord:
    record = await get_artifact(artifact_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"artifact {artifact_id} not found",
        )
    return record


@router.patch("/{artifact_id}", response_model=ArtifactRecord)
async def patch_endpoint(
    artifact_id: str,
    req: UpdateArtifactRequest,
) -> ArtifactRecord:
    try:
        return await update_artifact(
            artifact_id=artifact_id,
            spec=req.spec,
            title=req.title,
        )
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get("/{artifact_id}/download")
async def download_endpoint(artifact_id: str) -> Response:
    try:
        record, body = await read_artifact_bytes(artifact_id)
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    mime = KIND_TO_MIME.get(record.kind, "application/octet-stream")
    # Sanitize filename — strip path separators that the model might have wedged into the title.
    safe_name = "".join(c for c in record.title if c.isalnum() or c in (" ", "-", "_", ".")).strip()
    if not safe_name:
        safe_name = record.id
    ext = record.file_path.rsplit(".", 1)[-1]
    filename = f"{safe_name}.{ext}"

    return Response(
        content=body,
        media_type=mime,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "private, max-age=300",
        },
    )


@router.delete("/{artifact_id}")
async def delete_endpoint(artifact_id: str) -> dict[str, bool]:
    ok = await delete_artifact(artifact_id)
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"artifact {artifact_id} not found",
        )
    return {"deleted": True}
