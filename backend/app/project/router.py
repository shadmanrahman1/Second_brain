from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response

from app.auth import get_optional_user_id
from app.project.schemas import (
    ChatCreateRequest,
    ChatOut,
    ChatUpdateRequest,
    ProjectCreateRequest,
    ProjectDeleteRequest,
    ProjectDeleteResponse,
    ProjectOut,
    ProjectRenameRequest,
    ProjectSettingsUpdateRequest,
)
from app.project.service import (
    create_chat,
    create_project,
    delete_project_data,
    get_project_settings,
    list_chats,
    list_projects,
    rename_project,
    update_chat,
    update_project_settings,
)
from app.storage.export_backup import export_project_json

router = APIRouter()


@router.get("/list", response_model=list[ProjectOut])
async def list_projects_endpoint(user_id: str | None = Depends(get_optional_user_id)):
    rows = list_projects(user_id or "local-user")
    return [
        ProjectOut(
            id=r["id"],
            user_id=r["user_id"],
            name=r["name"],
            privacy_mode=r.get("privacy_mode", "local_default"),
            allow_external_providers=bool(r.get("allow_external_providers", 1)),
            created_at=r["created_at"],
            updated_at=r["updated_at"],
        )
        for r in rows
    ]


@router.post("/create", response_model=ProjectOut)
async def create_project_endpoint(
    req: ProjectCreateRequest,
    user_id: str | None = Depends(get_optional_user_id),
):
    r = create_project(
        user_id or "local-user",
        req.name,
        privacy_mode=req.privacy_mode,
        allow_external_providers=req.allow_external_providers,
    )
    return ProjectOut(
        id=r["id"],
        user_id=r["user_id"],
        name=r["name"],
        privacy_mode=r.get("privacy_mode", "local_default"),
        allow_external_providers=bool(r.get("allow_external_providers", 1)),
        created_at=r["created_at"],
        updated_at=r["updated_at"],
    )


@router.post("/rename", response_model=ProjectOut)
async def rename_project_endpoint(req: ProjectRenameRequest):
    r = rename_project(req.project_id, req.name)
    if not r:
        raise HTTPException(404, "Project not found")
    return ProjectOut(
        id=r["id"],
        user_id=r["user_id"],
        name=r["name"],
        privacy_mode=r.get("privacy_mode", "local_default"),
        allow_external_providers=bool(r.get("allow_external_providers", 1)),
        created_at=r["created_at"],
        updated_at=r["updated_at"],
    )


@router.get("/chats", response_model=list[ChatOut])
async def list_chats_endpoint(
    project_id: str | None = None,
    user_id: str | None = Depends(get_optional_user_id),
):
    rows = list_chats(user_id or "local-user", project_id=project_id)
    return [ChatOut(**r) for r in rows]


@router.post("/chats/create", response_model=ChatOut)
async def create_chat_endpoint(
    req: ChatCreateRequest,
    user_id: str | None = Depends(get_optional_user_id),
):
    r = create_chat(
        user_id or "local-user",
        project_id=req.project_id,
        title=req.title,
        model_used=req.model_used,
    )
    return ChatOut(**r)


@router.patch("/chats/{chat_id}", response_model=ChatOut)
async def update_chat_endpoint(chat_id: str, req: ChatUpdateRequest):
    r = update_chat(chat_id, title=req.title, project_id=req.project_id)
    if not r:
        raise HTTPException(404, "Chat not found")
    return ChatOut(**r)


@router.get("/{project_id}/settings")
async def get_project_settings_endpoint(project_id: str):
    r = get_project_settings(project_id)
    if not r:
        return {
            "id": project_id,
            "privacy_mode": "local_default",
            "allow_external_providers": True,
        }
    return {
        "id": r["id"],
        "privacy_mode": r.get("privacy_mode", "local_default"),
        "allow_external_providers": bool(r.get("allow_external_providers", 1)),
    }


@router.put("/{project_id}/settings")
async def update_project_settings_endpoint(
    project_id: str,
    req: ProjectSettingsUpdateRequest,
):
    r = update_project_settings(
        project_id,
        privacy_mode=req.privacy_mode,
        allow_external_providers=req.allow_external_providers,
    )
    if not r:
        raise HTTPException(404, "Project not found")
    return {
        "id": r["id"],
        "privacy_mode": r.get("privacy_mode", "local_default"),
        "allow_external_providers": bool(r.get("allow_external_providers", 1)),
    }


@router.get("/{project_id}/export")
async def export_project_endpoint(project_id: str):
    payload = export_project_json(project_id)
    return Response(
        content=payload,
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="second-brain-{project_id}.json"'
        },
    )


@router.post("/delete", response_model=ProjectDeleteResponse)
async def delete_project(req: ProjectDeleteRequest):
    result = await delete_project_data(req.project_id)
    return ProjectDeleteResponse(
        project_id=req.project_id,
        chats_deleted=int(result.get("chats_deleted", 0)),
        messages_deleted=int(result.get("messages_deleted", 0)),
        documents_deleted=int(result.get("documents_deleted", 0)),
        project_deleted=bool(result.get("project_deleted", False)),
        status="deleted",
    )
