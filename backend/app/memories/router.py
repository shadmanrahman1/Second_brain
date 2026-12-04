"""GET    /memories                  — list user's memories
POST   /memories                  — manually add one (no LLM involvement)
PATCH  /memories/{id}             — edit
DELETE /memories/{id}             — forget
"""

from __future__ import annotations

import datetime as dt

from fastapi import APIRouter, Depends, HTTPException, status

from app.auth import get_current_user_id
from app.memories import service
from app.memories.appwrite_sync import update_sync
from app.memories.schemas import (
    CreateMemoryRequest,
    MemoryListResponse,
    MemoryRecord,
    UpdateMemoryRequest,
)

router = APIRouter()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


@router.get("", response_model=MemoryListResponse)
async def list_endpoint(user_id: str = Depends(get_current_user_id)) -> MemoryListResponse:
    items = await service.list_memories(user_id)
    return MemoryListResponse(memories=items)


@router.post("", response_model=MemoryRecord)
async def create_endpoint(
    req: CreateMemoryRequest,
    user_id: str = Depends(get_current_user_id),
) -> MemoryRecord:
    result = await service.remember_fact(
        user_id=user_id,
        content=req.content,
        tags=req.tags,
    )
    if result.record is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="memory store is unavailable",
        )
    return result.record


@router.patch("/{memory_id}", response_model=MemoryRecord)
async def update_endpoint(
    memory_id: str,
    req: UpdateMemoryRequest,
    user_id: str = Depends(get_current_user_id),
) -> MemoryRecord:
    # Ownership check — fetch first, verify, then update.
    existing = await service.get_memory(memory_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="memory not found",
        )
    if existing.user_id and existing.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="not your memory",
        )

    import asyncio  # local import to keep top of file tidy

    updated = await asyncio.to_thread(
        update_sync,
        memory_id=memory_id,
        content=req.content,
        tags=req.tags,
        updated_at=_now(),
    )
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="memory update failed",
        )
    return updated


@router.delete("/{memory_id}")
async def delete_endpoint(
    memory_id: str,
    user_id: str = Depends(get_current_user_id),
) -> dict[str, bool]:
    existing = await service.get_memory(memory_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="memory not found",
        )
    if existing.user_id and existing.user_id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="not your memory",
        )
    ok = await service.forget_memory(memory_id)
    return {"deleted": ok}
