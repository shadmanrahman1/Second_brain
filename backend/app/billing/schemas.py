"""Pydantic shapes for billing router responses + budget editing."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


Provider = Literal[
    "openrouter",
    "azure_embed",
    "azure_docint",
    "tavily",
    "brave",
]

TaskType = Literal[
    "chat",
    "background:title",
    "background:summarize",
    "background:memory",
    "background:tool_select",
    "background:classify",
    "embedding:ingest",
    "embedding:query",
    "ocr",
    "research",
    "tavily:search",
    "brave:research",
    "other",
]


class CostEvent(BaseModel):
    """One row in cost_events. Append-only — once written, never edited."""

    id: str
    user_id: str
    timestamp: str
    provider: Provider
    model_or_service: str
    task_type: TaskType | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    pages: int | None = None
    cost_usd: float = 0.0
    conversation_id: str | None = None
    details: str | None = None  # JSON string


class CostEventListResponse(BaseModel):
    events: list[CostEvent]
    total: int
    page: int
    size: int


class SegmentSummary(BaseModel):
    spent_usd: float
    spent_bdt: float
    budget_bdt: float
    percent_used: float
    projected_month_end_bdt: float


class AzureSummary(BaseModel):
    embed_spent_usd: float
    embed_spent_bdt: float
    docint_spent_usd: float
    docint_spent_bdt: float
    docint_free_pages_used: int
    docint_free_pages_total: int
    total_spent_usd: float
    total_spent_bdt: float
    budget_bdt: float
    percent_used: float
    projected_month_end_bdt: float


class OpenRouterSummary(SegmentSummary):
    free_calls: int = 0
    paid_calls: int = 0


class FreeServicesSummary(BaseModel):
    tavily_calls: int = 0
    tavily_free_remaining: int = 1000
    brave_calls: int = 0


class CostSummaryResponse(BaseModel):
    month: str
    now: str
    day_of_month: int
    days_in_month: int

    openrouter: OpenRouterSummary
    azure: AzureSummary
    free_services: FreeServicesSummary

    grand_total_usd: float
    grand_total_bdt: float
    grand_budget_bdt: float
    grand_percent_used: float
    grand_projected_month_end_bdt: float

    # Soft-block flag: when True, the frontend should downgrade its default
    # model to a free Group A model and show the "budget cap hit" banner.
    over_budget_openrouter: bool = False
    over_budget_azure: bool = False
    over_hard_ceiling: bool = False


class ByModelEntry(BaseModel):
    model_or_service: str
    provider: Provider
    spent_usd: float
    spent_bdt: float
    calls: int


class ByModelResponse(BaseModel):
    month: str
    entries: list[ByModelEntry]


class ByConversationEntry(BaseModel):
    conversation_id: str
    spent_usd: float
    spent_bdt: float
    calls: int


class ByConversationResponse(BaseModel):
    month: str
    entries: list[ByConversationEntry]


class BudgetRecord(BaseModel):
    month_yyyy_mm: str
    budget_bdt_openrouter: float
    budget_bdt_azure: float
    budget_bdt_total: float


class UpdateBudgetRequest(BaseModel):
    month_yyyy_mm: str | None = Field(
        default=None,
        description="Defaults to current month when omitted.",
    )
    budget_bdt_openrouter: float | None = None
    budget_bdt_azure: float | None = None
