from typing import Literal, Optional
from pydantic import BaseModel, Field


PrivacyMode = Literal["local_only", "local_default", "configured_external"]


class ProjectCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    privacy_mode: PrivacyMode = "local_default"
    allow_external_providers: bool = True


class ProjectRenameRequest(BaseModel):
    project_id: str
    name: str = Field(..., min_length=1, max_length=120)


class ProjectSettingsUpdateRequest(BaseModel):
    privacy_mode: Optional[PrivacyMode] = None
    allow_external_providers: Optional[bool] = None


class ProjectOut(BaseModel):
    id: str
    user_id: str
    name: str
    privacy_mode: PrivacyMode = "local_default"
    allow_external_providers: bool = True
    created_at: str
    updated_at: str


class ChatCreateRequest(BaseModel):
    project_id: str = "__no_project__"
    title: str = "New Chat"
    model_used: str = ""


class ChatUpdateRequest(BaseModel):
    title: Optional[str] = None
    project_id: Optional[str] = None


class ChatOut(BaseModel):
    id: str
    project_id: str
    user_id: str
    title: str
    model_used: str
    created_at: str
    updated_at: str


class ProjectDeleteRequest(BaseModel):
    project_id: str


class ProjectDeleteResponse(BaseModel):
    project_id: str
    chats_deleted: int
    messages_deleted: int
    documents_deleted: int
    project_deleted: bool
    status: Literal["deleted"]
