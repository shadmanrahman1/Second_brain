from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


StudyResponseProfile = Literal[
    "auto",
    "quick",
    "deep",
    "exam",
    "visual",
]

PrivacyMode = Literal["local_only", "local_default", "configured_external"]
WorkerMode = Literal["direct", "agent", "opencode"]


class ChatSendRequest(BaseModel):
    chat_id: str
    user_message: str
    mode: Literal["study", "explain", "question_bank", "pdf", "research"] = "study"
    project_id: Optional[str] = None
    document_id: Optional[str] = None  # legacy single-document field
    document_ids: Optional[list[str]] = None  # multi-document study context
    active_page_index: Optional[int] = None  # page currently open in adjacent Document Viewer
    model: Optional[str] = None
    image_data_url: Optional[str] = None
    image_data_urls: Optional[list[str]] = None
    response_profile: StudyResponseProfile = "auto"
    auto_extract_memories: Optional[bool] = None
    confirmed_premium: Optional[bool] = None
    source_only: bool = False
    privacy_mode: PrivacyMode = "local_default"
    worker_mode: WorkerMode = "agent"


class MessageOut(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    model: Optional[str] = None
    citations: list[dict[str, Any]] = Field(default_factory=list)


class ChatHistoryResponse(BaseModel):
    chat_id: str
    messages: list[MessageOut]


class ChatDeleteResponse(BaseModel):
    chat_id: str
    messages_deleted: int
    chat_deleted: bool
    status: Literal["deleted"]
