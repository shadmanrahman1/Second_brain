"""Pydantic models for the artifacts API + tool surface."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ArtifactKind = Literal[
    "markdown",
    "code",
    "html",
    "docx",
    "pptx",
    "xlsx",
    "pdf",
    # Structured-data text formats. Each one is a code/text artifact under the
    # hood but exposed as its own kind so the LLM tool schema makes them visible
    # and the file extension + MIME come out right on download.
    "json",
    "csv",
    "yaml",
    "xml",
    "txt",
]

KIND_TO_EXT: dict[str, str] = {
    "markdown": "md",
    "code": "txt",
    "html": "html",
    "docx": "docx",
    "pptx": "pptx",
    "xlsx": "xlsx",
    "pdf": "pdf",
    "json": "json",
    "csv": "csv",
    "yaml": "yaml",
    "xml": "xml",
    "txt": "txt",
}

KIND_TO_MIME: dict[str, str] = {
    "markdown": "text/markdown",
    "code": "text/plain",
    "html": "text/html",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "pdf": "application/pdf",
    "json": "application/json",
    "csv": "text/csv",
    "yaml": "application/yaml",
    "xml": "application/xml",
    "txt": "text/plain",
}


class ArtifactRecord(BaseModel):
    """The minimal info the UI needs to display an artifact."""

    id: str
    chat_id: str
    user_id: str | None = None
    kind: ArtifactKind
    title: str
    version: int
    spec: dict[str, Any]
    preview: str = ""
    download_url: str
    file_path: str
    created_at: str
    updated_at: str


class CreateArtifactRequest(BaseModel):
    chat_id: str
    kind: ArtifactKind
    title: str = Field(..., min_length=1, max_length=200)
    spec: dict[str, Any]


class UpdateArtifactRequest(BaseModel):
    spec: dict[str, Any]
    title: str | None = None


class ArtifactListResponse(BaseModel):
    artifacts: list[ArtifactRecord]
