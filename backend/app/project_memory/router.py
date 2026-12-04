from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query

from app.auth import get_optional_user_id
from app.project_memory.schemas import (
    ProjectMemoryCreateRequest,
    ProjectMemoryRecord,
    ProjectMemoryUpdateRequest,
)
from app.project_memory.service import (
    create_project_memory,
    delete_project_memory,
    get_project_memory,
    query_project_memories,
    update_project_memory,
)

router = APIRouter()


@router.get("")
async def list_project_memories(
    project_id: str = Query(..., min_length=1),
    mode: str = Query(default="current"),
    as_of: Optional[str] = Query(default=None),
    q: str = Query(default=""),
):
    result = query_project_memories(project_id, mode=mode, as_of=as_of, query=q)
    return {
        "project_id": project_id,
        "mode": result["mode"],
        "as_of": result["as_of"],
        "records": [r.model_dump() for r in result["records"]],
    }


@router.post("", response_model=ProjectMemoryRecord)
async def create_memory_endpoint(
    req: ProjectMemoryCreateRequest,
    user_id: str | None = Depends(get_optional_user_id),
):
    try:
        return create_project_memory(
            project_id=req.project_id,
            user_id=user_id or "local-user",
            kind=req.kind,
            status=req.status,
            title=req.title,
            content=req.content,
            origin=req.origin,
            source_ref=req.source_ref,
            effective_at=req.effective_at,
            supersedes_id=req.supersedes_id,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.patch("/{memory_id}", response_model=ProjectMemoryRecord)
async def update_memory_endpoint(
    memory_id: str,
    req: ProjectMemoryUpdateRequest,
    project_id: Optional[str] = Query(default=None),
):
    updated = update_project_memory(
        memory_id,
        project_id=project_id,
        title=req.title,
        content=req.content,
        kind=req.kind,
        status=req.status,
        effective_at=req.effective_at,
        source_ref=req.source_ref,
    )
    if not updated:
        raise HTTPException(404, "Project memory record not found")
    return updated


@router.post("/{memory_id}/supersede", response_model=ProjectMemoryRecord)
async def supersede_memory_endpoint(
    memory_id: str,
    req: ProjectMemoryCreateRequest,
    user_id: str | None = Depends(get_optional_user_id),
):
    existing = get_project_memory(memory_id, project_id=req.project_id)
    if not existing:
        raise HTTPException(404, "Target project memory record not found in this project")
    return create_project_memory(
        project_id=req.project_id,
        user_id=user_id or "local-user",
        kind=req.kind,
        status=req.status,
        title=req.title,
        content=req.content,
        origin=req.origin,
        source_ref=req.source_ref,
        effective_at=req.effective_at,
        supersedes_id=memory_id,
    )


@router.delete("/{memory_id}")
async def delete_memory_endpoint(
    memory_id: str,
    project_id: Optional[str] = Query(default=None),
):
    ok = delete_project_memory(memory_id, project_id=project_id)
    if not ok:
        raise HTTPException(404, "Project memory record not found")
    return {"deleted": True, "id": memory_id}
