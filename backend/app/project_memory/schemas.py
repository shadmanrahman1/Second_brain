from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

MemoryKind = Literal["decision", "preference", "fact", "open_question"]
MemoryStatus = Literal[
    "provisional",
    "accepted",
    "superseded",
    "retracted",
    "open",
    "resolved",
]
MemoryOrigin = Literal["user_confirmed", "assistant_suggestion", "manual_ui"]


class ProjectMemoryCreateRequest(BaseModel):
    project_id: str = Field(..., min_length=1)
    kind: MemoryKind = "decision"
    status: MemoryStatus = "provisional"
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1, max_length=4000)
    origin: MemoryOrigin = "manual_ui"
    source_ref: dict[str, Any] = Field(default_factory=dict)
    effective_at: Optional[str] = None
    supersedes_id: Optional[str] = None


class ProjectMemoryUpdateRequest(BaseModel):
    title: Optional[str] = None
    content: Optional[str] = None
    kind: Optional[MemoryKind] = None
    status: Optional[MemoryStatus] = None
    effective_at: Optional[str] = None
    source_ref: Optional[dict[str, Any]] = None


class ProjectMemoryRecord(BaseModel):
    id: str
    project_id: str
    user_id: str
    kind: MemoryKind
    status: MemoryStatus
    title: str
    content: str
    origin: MemoryOrigin
    source_ref: dict[str, Any]
    recorded_at: str
    effective_at: str
    supersedes_id: Optional[str] = None
    superseded_by_id: Optional[str] = None
    created_at: str
    updated_at: str
