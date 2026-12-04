"""Pydantic models for the memories API + tool surface."""

from __future__ import annotations

from pydantic import BaseModel, Field


class MemoryRecord(BaseModel):
    id: str
    user_id: str
    content: str = Field(..., max_length=2000)
    # Free-form comma-separated tags ("preference,coding-style"). Optional —
    # makes filtering and admin UI easier without imposing a schema.
    tags: str = ""
    created_at: str
    updated_at: str


class CreateMemoryRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=2000)
    tags: str = Field(default="", max_length=200)


class UpdateMemoryRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=2000)
    tags: str = Field(default="", max_length=200)


class MemoryListResponse(BaseModel):
    memories: list[MemoryRecord]
