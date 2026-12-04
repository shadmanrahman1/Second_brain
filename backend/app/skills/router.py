"""GET /skills            — list available skills
POST /skills/reload    — rescan ./skills/ on disk
"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from app.skills.registry import skills_registry

router = APIRouter()


class SkillSummary(BaseModel):
    slug: str
    name: str
    description: str
    triggers: list[str]
    tools_required: list[str]
    default_model: str | None = None


class SkillsListResponse(BaseModel):
    skills: list[SkillSummary]


class ReloadResponse(BaseModel):
    loaded: int


@router.get("", response_model=SkillsListResponse)
async def list_skills() -> SkillsListResponse:
    items = [
        SkillSummary(
            slug=s.slug,
            name=s.name,
            description=s.description,
            triggers=s.triggers,
            tools_required=s.tools_required,
            default_model=s.default_model,
        )
        for s in skills_registry.list()
    ]
    return SkillsListResponse(skills=items)


@router.post("/reload", response_model=ReloadResponse)
async def reload_skills() -> ReloadResponse:
    count = await skills_registry.reload()
    return ReloadResponse(loaded=count)
