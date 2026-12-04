"""REST surface for the cost dashboard.

All endpoints require an authenticated user. The summary endpoint is the
load-bearing one — it powers the dashboard card in Settings and the optional
top-strip cost pill. It computes everything from the raw cost_events list
in one read so the UI can render with a single fetch.

Defensive design notes:
- Every endpoint degrades gracefully when Appwrite is down (empty rows,
  default budgets). Cost visibility is nice-to-have; if it's broken, the
  chat still works.
- "anonymous" user_id is reserved for events logged before auth was set up.
  These accumulate in a system-wide bucket so we don't lose visibility, but
  they don't show up under any user's dashboard.
"""

from __future__ import annotations

import calendar
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.auth import get_current_user_id
from app.billing.appwrite_sync import (
    current_month_yyyy_mm,
    get_budget_row,
    list_all_events_for_month,
    list_events_for_month,
    upsert_budget_row,
)
from app.billing.pricing import (
    AZURE_DOCINT_FREE_PAGES_PER_MONTH,
    usd_to_bdt,
)
from app.billing.schemas import (
    AzureSummary,
    BudgetRecord,
    ByConversationEntry,
    ByConversationResponse,
    ByModelEntry,
    ByModelResponse,
    CostEvent,
    CostEventListResponse,
    CostSummaryResponse,
    FreeServicesSummary,
    OpenRouterSummary,
    UpdateBudgetRequest,
)
from app.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()


# ── Helpers ────────────────────────────────────────────────────────────────


def _normalize_month(month: str | None) -> str:
    """Accept YYYY-MM (or empty → current). Reject anything else so we don't
    accidentally do a server-wide scan because someone passed an empty filter."""
    if not month:
        return current_month_yyyy_mm()
    candidate = month.strip()
    if len(candidate) != 7 or candidate[4] != "-":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="month must be YYYY-MM (e.g. 2026-05)",
        )
    try:
        year, mon = int(candidate[:4]), int(candidate[5:7])
        if not 1 <= mon <= 12:
            raise ValueError
        datetime(year, mon, 1, tzinfo=timezone.utc)
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="month must be a valid YYYY-MM date",
        )
    return candidate


def _days_in_month_for(month_yyyy_mm: str) -> int:
    year, mon = int(month_yyyy_mm[:4]), int(month_yyyy_mm[5:7])
    return calendar.monthrange(year, mon)[1]


def _today_in_month(month_yyyy_mm: str) -> int:
    """Day-of-month to use for projection. For the current month this is
    `now.day`; for past months it's the full days-in-month (projection is
    moot for a closed month — total IS the actual)."""
    now = datetime.now(timezone.utc)
    if now.strftime("%Y-%m") == month_yyyy_mm:
        return max(1, now.day)
    return _days_in_month_for(month_yyyy_mm)


def _project_month_end(spent_so_far: float, day_in_month: int, days_in_month: int) -> float:
    """Linear projection — naive, but more useful than nothing. Two-week
    averages would smooth the noise but you'd need ~14 days of data to start
    being meaningful, so we just project from the running rate."""
    if day_in_month <= 0:
        return spent_so_far
    daily_rate = spent_so_far / day_in_month
    return round(daily_rate * days_in_month, 2)


def _coerce_event(raw: dict) -> CostEvent | None:
    """Best-effort row → CostEvent. Returns None when the row is malformed
    (e.g. a row left over from an earlier schema migration)."""
    try:
        return CostEvent(
            id=str(raw.get("id") or raw.get("$id") or ""),
            user_id=str(raw.get("user_id") or ""),
            timestamp=str(raw.get("timestamp") or ""),
            provider=raw.get("provider") or "openrouter",  # default keeps Literal valid
            model_or_service=str(raw.get("model_or_service") or ""),
            task_type=raw.get("task_type"),
            prompt_tokens=raw.get("prompt_tokens"),
            completion_tokens=raw.get("completion_tokens"),
            cached_tokens=raw.get("cached_tokens"),
            pages=raw.get("pages"),
            cost_usd=float(raw.get("cost_usd") or 0.0),
            conversation_id=raw.get("conversation_id"),
            details=raw.get("details"),
        )
    except Exception:
        return None


def _resolve_budget(
    user_id: str, month: str
) -> tuple[float, float, dict]:
    """Returns (budget_openrouter_bdt, budget_azure_bdt, last_alert_sent_dict).
    Falls back to settings defaults when no row exists for the month yet."""
    row = get_budget_row(user_id, month)
    if not row:
        return (
            float(settings.default_budget_bdt_openrouter),
            float(settings.default_budget_bdt_azure),
            {},
        )
    last_alert_raw = row.get("last_alert_sent") or "{}"
    try:
        import json
        last_alert = json.loads(last_alert_raw) if isinstance(last_alert_raw, str) else {}
    except Exception:
        last_alert = {}
    return (
        float(row.get("budget_bdt_openrouter") or settings.default_budget_bdt_openrouter),
        float(row.get("budget_bdt_azure") or settings.default_budget_bdt_azure),
        last_alert if isinstance(last_alert, dict) else {},
    )


# ── /billing/summary ──────────────────────────────────────────────────────


@router.get("/summary", response_model=CostSummaryResponse)
async def get_summary(
    month: str | None = Query(default=None),
    user_id: str = Depends(get_current_user_id),
) -> CostSummaryResponse:
    """One-shot summary for the dashboard card. Aggregates all this-month
    events into segment totals + projection. Returns zeros (not 404) when
    the user has no cost history yet — the dashboard renders cleanly empty."""
    month_yyyy_mm = _normalize_month(month)
    events = list_all_events_for_month(user_id, month_yyyy_mm)

    or_usd = 0.0
    or_free_calls = 0
    or_paid_calls = 0
    embed_usd = 0.0
    docint_usd = 0.0
    docint_pages = 0
    tavily_calls = 0
    brave_calls = 0

    for raw in events:
        provider = raw.get("provider")
        cost = float(raw.get("cost_usd") or 0.0)
        if provider == "openrouter":
            or_usd += cost
            model = str(raw.get("model_or_service") or "")
            # Heuristic: OpenRouter "free" models all end in ":free". A paid
            # call may still have cost=0 if the request didn't return usage,
            # so the suffix is the most reliable signal.
            if model.endswith(":free") or cost <= 0:
                or_free_calls += 1
            else:
                or_paid_calls += 1
        elif provider == "azure_embed":
            embed_usd += cost
        elif provider == "azure_docint":
            docint_usd += cost
            docint_pages += int(raw.get("pages") or 0)
        elif provider == "tavily":
            tavily_calls += 1
        elif provider == "brave":
            brave_calls += 1

    budget_or_bdt, budget_az_bdt, _ = _resolve_budget(user_id, month_yyyy_mm)

    days_in_month = _days_in_month_for(month_yyyy_mm)
    day = _today_in_month(month_yyyy_mm)

    or_bdt = round(usd_to_bdt(or_usd), 2)
    embed_bdt = round(usd_to_bdt(embed_usd), 2)
    docint_bdt = round(usd_to_bdt(docint_usd), 2)
    azure_total_bdt = round(embed_bdt + docint_bdt, 2)

    or_projected = _project_month_end(or_bdt, day, days_in_month)
    az_projected = _project_month_end(azure_total_bdt, day, days_in_month)

    grand_usd = or_usd + embed_usd + docint_usd
    grand_bdt = round(usd_to_bdt(grand_usd), 2)
    grand_budget_bdt = budget_or_bdt + budget_az_bdt
    grand_pct = (
        round(100.0 * grand_bdt / grand_budget_bdt, 1)
        if grand_budget_bdt > 0 else 0.0
    )

    over_or = or_bdt >= budget_or_bdt and budget_or_bdt > 0
    over_az = azure_total_bdt >= budget_az_bdt and budget_az_bdt > 0
    over_hard = grand_bdt >= grand_budget_bdt * float(settings.cost_hard_ceiling_multiplier)

    return CostSummaryResponse(
        month=month_yyyy_mm,
        now=datetime.now(timezone.utc).isoformat(),
        day_of_month=day,
        days_in_month=days_in_month,
        openrouter=OpenRouterSummary(
            spent_usd=round(or_usd, 4),
            spent_bdt=or_bdt,
            budget_bdt=budget_or_bdt,
            percent_used=(
                round(100.0 * or_bdt / budget_or_bdt, 1) if budget_or_bdt > 0 else 0.0
            ),
            projected_month_end_bdt=or_projected,
            free_calls=or_free_calls,
            paid_calls=or_paid_calls,
        ),
        azure=AzureSummary(
            embed_spent_usd=round(embed_usd, 4),
            embed_spent_bdt=embed_bdt,
            docint_spent_usd=round(docint_usd, 4),
            docint_spent_bdt=docint_bdt,
            docint_free_pages_used=min(docint_pages, AZURE_DOCINT_FREE_PAGES_PER_MONTH),
            docint_free_pages_total=AZURE_DOCINT_FREE_PAGES_PER_MONTH,
            total_spent_usd=round(embed_usd + docint_usd, 4),
            total_spent_bdt=azure_total_bdt,
            budget_bdt=budget_az_bdt,
            percent_used=(
                round(100.0 * azure_total_bdt / budget_az_bdt, 1)
                if budget_az_bdt > 0 else 0.0
            ),
            projected_month_end_bdt=az_projected,
        ),
        free_services=FreeServicesSummary(
            tavily_calls=tavily_calls,
            tavily_free_remaining=max(0, 1000 - tavily_calls),
            brave_calls=brave_calls,
        ),
        grand_total_usd=round(grand_usd, 4),
        grand_total_bdt=grand_bdt,
        grand_budget_bdt=grand_budget_bdt,
        grand_percent_used=grand_pct,
        grand_projected_month_end_bdt=round(or_projected + az_projected, 2),
        over_budget_openrouter=over_or,
        over_budget_azure=over_az,
        over_hard_ceiling=over_hard,
    )


# ── /billing/events ───────────────────────────────────────────────────────


@router.get("/events", response_model=CostEventListResponse)
async def get_events(
    month: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    size: int = Query(default=50, ge=1, le=500),
    user_id: str = Depends(get_current_user_id),
) -> CostEventListResponse:
    """Paginated event log. Used by the dashboard's "drill into raw events"
    table. Always sorted newest-first because that's how you scan for
    'what just cost me a lot'."""
    month_yyyy_mm = _normalize_month(month)
    raw_rows = list_events_for_month(user_id, month_yyyy_mm, page=page, size=size)
    events: list[CostEvent] = []
    for raw in raw_rows:
        ev = _coerce_event(raw)
        if ev is not None:
            events.append(ev)
    # `total` is approximated as len(events) on this page when caller asks for
    # full counts they should hit /summary which sees everything. Cheap.
    return CostEventListResponse(
        events=events,
        total=len(events),
        page=page,
        size=size,
    )


# ── /billing/by-model ─────────────────────────────────────────────────────


@router.get("/by-model", response_model=ByModelResponse)
async def get_by_model(
    month: str | None = Query(default=None),
    user_id: str = Depends(get_current_user_id),
) -> ByModelResponse:
    month_yyyy_mm = _normalize_month(month)
    events = list_all_events_for_month(user_id, month_yyyy_mm)
    buckets: dict[tuple[str, str], dict] = {}
    for raw in events:
        provider = raw.get("provider") or "openrouter"
        model = str(raw.get("model_or_service") or "")
        if not model:
            continue
        key = (provider, model)
        bucket = buckets.setdefault(key, {"usd": 0.0, "calls": 0})
        bucket["usd"] += float(raw.get("cost_usd") or 0.0)
        bucket["calls"] += 1

    entries = sorted(
        (
            ByModelEntry(
                model_or_service=model,
                provider=provider,  # type: ignore[arg-type]
                spent_usd=round(bucket["usd"], 4),
                spent_bdt=round(usd_to_bdt(bucket["usd"]), 2),
                calls=bucket["calls"],
            )
            for (provider, model), bucket in buckets.items()
        ),
        key=lambda e: e.spent_usd,
        reverse=True,
    )
    return ByModelResponse(month=month_yyyy_mm, entries=entries)


# ── /billing/by-conversation ──────────────────────────────────────────────


@router.get("/by-conversation", response_model=ByConversationResponse)
async def get_by_conversation(
    month: str | None = Query(default=None),
    user_id: str = Depends(get_current_user_id),
) -> ByConversationResponse:
    """Top conversations by spend this month. The killer view for spotting
    a runaway agent loop — sort descending, the worst offenders rise to top."""
    month_yyyy_mm = _normalize_month(month)
    events = list_all_events_for_month(user_id, month_yyyy_mm)
    buckets: dict[str, dict] = {}
    for raw in events:
        conv_id = str(raw.get("conversation_id") or "")
        if not conv_id:
            continue
        bucket = buckets.setdefault(conv_id, {"usd": 0.0, "calls": 0})
        bucket["usd"] += float(raw.get("cost_usd") or 0.0)
        bucket["calls"] += 1

    entries = sorted(
        (
            ByConversationEntry(
                conversation_id=conv_id,
                spent_usd=round(bucket["usd"], 4),
                spent_bdt=round(usd_to_bdt(bucket["usd"]), 2),
                calls=bucket["calls"],
            )
            for conv_id, bucket in buckets.items()
        ),
        key=lambda e: e.spent_usd,
        reverse=True,
    )
    return ByConversationResponse(month=month_yyyy_mm, entries=entries[:25])


# ── /billing/budgets ──────────────────────────────────────────────────────


@router.get("/budgets", response_model=BudgetRecord)
async def get_budget(
    month: str | None = Query(default=None),
    user_id: str = Depends(get_current_user_id),
) -> BudgetRecord:
    month_yyyy_mm = _normalize_month(month)
    budget_or, budget_az, _ = _resolve_budget(user_id, month_yyyy_mm)
    return BudgetRecord(
        month_yyyy_mm=month_yyyy_mm,
        budget_bdt_openrouter=budget_or,
        budget_bdt_azure=budget_az,
        budget_bdt_total=budget_or + budget_az,
    )


@router.put("/budgets", response_model=BudgetRecord)
async def update_budget(
    req: UpdateBudgetRequest,
    user_id: str = Depends(get_current_user_id),
) -> BudgetRecord:
    """Update the user's budget for a month (defaults to current). Partial
    updates allowed — pass only the segment you want to change."""
    month_yyyy_mm = _normalize_month(req.month_yyyy_mm)
    current_or, current_az, last_alert = _resolve_budget(user_id, month_yyyy_mm)
    new_or = float(req.budget_bdt_openrouter) if req.budget_bdt_openrouter is not None else current_or
    new_az = float(req.budget_bdt_azure) if req.budget_bdt_azure is not None else current_az
    if new_or < 0 or new_az < 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="budgets must be non-negative BDT amounts",
        )
    row = upsert_budget_row(user_id, month_yyyy_mm, new_or, new_az, last_alert)
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="could not persist budget update — Appwrite unreachable",
        )
    return BudgetRecord(
        month_yyyy_mm=month_yyyy_mm,
        budget_bdt_openrouter=new_or,
        budget_bdt_azure=new_az,
        budget_bdt_total=new_or + new_az,
    )
