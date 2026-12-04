"""Appwrite storage for cost_events + cost_budgets.

Same auto-setup-on-first-use pattern as memories/artifacts. Both collections
are created on first touch; subsequent calls hit a cached `_ready` flag.

The aggregation helpers below pull all this-month's events for a user and
sum them in-process. For a personal-scale app (< 10k events/month) this is
fine — Appwrite's list_rows is capped at 500 rows per call but we paginate.
At 100k events/month we'd want a cost_summary_monthly rollup collection;
that's the day-30 optimization called out in the spec review.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from typing import Any

from appwrite.client import Client
from appwrite.id import ID
from appwrite.query import Query
from appwrite.services.tables_db import TablesDB

from app.auth import appwrite_configured
from app.config import settings

logger = logging.getLogger(__name__)


_lock = threading.Lock()
_client: Client | None = None
_tables_db: TablesDB | None = None
_events_ready = False
_events_attempted = False
_budgets_ready = False
_budgets_attempted = False


def _get_tables_db() -> TablesDB:
    global _client, _tables_db
    if _tables_db is not None:
        return _tables_db
    with _lock:
        if _tables_db is None:
            c = Client()
            c.set_endpoint(settings.appwrite_endpoint)
            c.set_project(settings.appwrite_project_id)
            c.set_key(settings.appwrite_api_key)
            _client = c
            _tables_db = TablesDB(c)
        return _tables_db


def _is_already_exists(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "409" in msg or "already exist" in msg


def _add_string_col(tables: TablesDB, table_id: str, key: str, size: int, required: bool) -> None:
    """Add one string column, tolerating already-exists."""
    try:
        tables.create_string_column(
            database_id=settings.appwrite_db_id,
            table_id=table_id,
            key=key,
            size=size,
            required=required,
        )
    except Exception as exc:
        if not _is_already_exists(exc):
            raise


def _add_int_col(tables: TablesDB, table_id: str, key: str, required: bool) -> None:
    try:
        tables.create_integer_column(
            database_id=settings.appwrite_db_id,
            table_id=table_id,
            key=key,
            required=required,
        )
    except Exception as exc:
        if not _is_already_exists(exc):
            raise


def _add_float_col(tables: TablesDB, table_id: str, key: str, required: bool) -> None:
    try:
        tables.create_float_column(
            database_id=settings.appwrite_db_id,
            table_id=table_id,
            key=key,
            required=required,
        )
    except Exception as exc:
        if not _is_already_exists(exc):
            raise


def _ensure_events_table() -> bool:
    """Create cost_events with the right column types.

    Appwrite's inline `columns=[{"type": "float", ...}]` syntax on create_table
    rejects anything other than string-typed columns ('Invalid type for
    attribute: float'). Use the dedicated per-type column methods after the
    table exists. Each column add is idempotent (409-tolerant) so re-runs
    against a partially-built table converge."""
    global _events_attempted, _events_ready
    if not appwrite_configured():
        return False
    if _events_ready:
        return True
    if _events_attempted:
        return False
    _events_attempted = True

    tables = _get_tables_db()
    db_id = settings.appwrite_db_id
    table_id = settings.appwrite_cost_events_collection_id

    try:
        # 1. Empty table first (idempotent).
        try:
            tables.create_table(
                database_id=db_id,
                table_id=table_id,
                name="cost_events",
            )
            logger.info("appwrite cost_events table created")
        except Exception as exc:
            if not _is_already_exists(exc):
                raise

        # 2. Columns via typed methods. Order doesn't matter; each is
        #    independent and 409-safe.
        _add_string_col(tables, table_id, "user_id",          64,   True)
        _add_string_col(tables, table_id, "timestamp",        40,   True)
        _add_string_col(tables, table_id, "provider",         32,   True)
        _add_string_col(tables, table_id, "model_or_service", 128,  True)
        _add_string_col(tables, table_id, "task_type",        48,   False)
        _add_int_col(tables,    table_id, "prompt_tokens",          False)
        _add_int_col(tables,    table_id, "completion_tokens",      False)
        _add_int_col(tables,    table_id, "cached_tokens",          False)
        _add_int_col(tables,    table_id, "pages",                  False)
        _add_float_col(tables,  table_id, "cost_usd",               True)
        _add_string_col(tables, table_id, "conversation_id", 64,   False)
        _add_string_col(tables, table_id, "details",         2000, False)

        _events_ready = True
        return True
    except Exception as exc:
        logger.warning("could not set up cost_events table: %s", exc)
        return False


def _ensure_budgets_table() -> bool:
    global _budgets_attempted, _budgets_ready
    if not appwrite_configured():
        return False
    if _budgets_ready:
        return True
    if _budgets_attempted:
        return False
    _budgets_attempted = True

    tables = _get_tables_db()
    db_id = settings.appwrite_db_id
    table_id = settings.appwrite_cost_budgets_collection_id

    try:
        try:
            tables.create_table(
                database_id=db_id,
                table_id=table_id,
                name="cost_budgets",
            )
            logger.info("appwrite cost_budgets table created")
        except Exception as exc:
            if not _is_already_exists(exc):
                raise

        _add_string_col(tables, table_id, "user_id",                64, True)
        _add_string_col(tables, table_id, "month_yyyy_mm",          8,  True)
        _add_float_col(tables,  table_id, "budget_bdt_openrouter",      True)
        _add_float_col(tables,  table_id, "budget_bdt_azure",           True)
        _add_string_col(tables, table_id, "last_alert_sent",        200, False)

        _budgets_ready = True
        return True
    except Exception as exc:
        logger.warning("could not set up cost_budgets table: %s", exc)
        return False


# ── Row coercion ──────────────────────────────────────────────────────────


def _row_data(row: Any) -> dict[str, Any]:
    """Pull user-defined fields out of an Appwrite TablesDB row. Fields live
    under `data` in this SDK; `$id`/`$createdAt`/etc. are siblings."""
    d = row if isinstance(row, dict) else getattr(row, "to_dict", lambda: {})()
    if not isinstance(d, dict):
        return {}
    inner = d.get("data") if isinstance(d.get("data"), dict) else d
    return inner if isinstance(inner, dict) else {}


def _row_id(row: Any) -> str:
    d = row if isinstance(row, dict) else getattr(row, "to_dict", lambda: {})()
    return str((d or {}).get("$id") or (d or {}).get("id") or "")


# ── Public surface (all sync; logger.py wraps with asyncio.to_thread) ────


def insert_cost_event(payload: dict[str, Any]) -> bool:
    """Append one row to cost_events. Returns True on success, False on
    Appwrite failure — caller should NOT raise; cost logging is best-effort."""
    if not _ensure_events_table():
        return False
    tables = _get_tables_db()
    try:
        tables.create_row(
            database_id=settings.appwrite_db_id,
            table_id=settings.appwrite_cost_events_collection_id,
            row_id=ID.unique(),
            data=payload,
        )
        return True
    except Exception as exc:
        logger.warning("cost_event insert failed: %s", exc)
        return False


def _month_prefix(month_yyyy_mm: str) -> str:
    """For string-timestamp filtering: `2026-05` matches `2026-05-*`."""
    return month_yyyy_mm[:7]


def list_events_for_month(
    user_id: str,
    month_yyyy_mm: str,
    *,
    page: int = 1,
    size: int = 500,
) -> list[dict[str, Any]]:
    """Return all this-month events for `user_id`. The default 500 page size
    is Appwrite's max per list_rows call; the router paginates beyond that.

    The query uses `Query.starts_with("timestamp", "2026-05")` to do
    month-bucket filtering server-side — fast even with months of history.
    """
    if not _ensure_events_table():
        return []
    tables = _get_tables_db()
    prefix = _month_prefix(month_yyyy_mm)
    page = max(1, int(page))
    size = max(1, min(int(size), 500))
    offset = (page - 1) * size
    try:
        result = tables.list_rows(
            database_id=settings.appwrite_db_id,
            table_id=settings.appwrite_cost_events_collection_id,
            queries=[
                Query.equal("user_id", user_id),
                Query.starts_with("timestamp", prefix),
                Query.order_desc("timestamp"),
                Query.limit(size),
                Query.offset(offset),
            ],
        )
    except Exception as exc:
        logger.warning("cost_events list failed (user=%s month=%s): %s",
                       user_id, month_yyyy_mm, exc)
        return []
    out: list[dict[str, Any]] = []
    for row in getattr(result, "rows", []) or []:
        fields = _row_data(row)
        if not fields:
            continue
        fields = dict(fields)
        fields["id"] = _row_id(row)
        out.append(fields)
    return out


def list_all_events_for_month(
    user_id: str, month_yyyy_mm: str
) -> list[dict[str, Any]]:
    """Page through every cost_event this month — used for aggregation. We
    cap at 10 pages (5000 events) which is wildly past expected usage; if
    we ever exceed that the day-30 rollup collection becomes necessary."""
    out: list[dict[str, Any]] = []
    for page in range(1, 11):
        batch = list_events_for_month(user_id, month_yyyy_mm, page=page, size=500)
        if not batch:
            break
        out.extend(batch)
        if len(batch) < 500:
            break
    return out


def get_budget_row(user_id: str, month_yyyy_mm: str) -> dict[str, Any] | None:
    if not _ensure_budgets_table():
        return None
    tables = _get_tables_db()
    try:
        result = tables.list_rows(
            database_id=settings.appwrite_db_id,
            table_id=settings.appwrite_cost_budgets_collection_id,
            queries=[
                Query.equal("user_id", user_id),
                Query.equal("month_yyyy_mm", month_yyyy_mm),
                Query.limit(1),
            ],
        )
    except Exception as exc:
        logger.warning("budget read failed (user=%s month=%s): %s",
                       user_id, month_yyyy_mm, exc)
        return None
    rows = getattr(result, "rows", []) or []
    if not rows:
        return None
    fields = _row_data(rows[0])
    fields = dict(fields)
    fields["id"] = _row_id(rows[0])
    return fields


def upsert_budget_row(
    user_id: str,
    month_yyyy_mm: str,
    budget_bdt_openrouter: float,
    budget_bdt_azure: float,
    last_alert_sent: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not _ensure_budgets_table():
        return None
    tables = _get_tables_db()
    existing = get_budget_row(user_id, month_yyyy_mm)
    payload = {
        "user_id": user_id,
        "month_yyyy_mm": month_yyyy_mm,
        "budget_bdt_openrouter": float(budget_bdt_openrouter),
        "budget_bdt_azure": float(budget_bdt_azure),
        "last_alert_sent": json.dumps(last_alert_sent or {})[:200],
    }
    try:
        if existing:
            row = tables.update_row(
                database_id=settings.appwrite_db_id,
                table_id=settings.appwrite_cost_budgets_collection_id,
                row_id=existing["id"],
                data=payload,
            )
        else:
            row = tables.create_row(
                database_id=settings.appwrite_db_id,
                table_id=settings.appwrite_cost_budgets_collection_id,
                row_id=ID.unique(),
                data=payload,
            )
    except Exception as exc:
        logger.warning("budget upsert failed: %s", exc)
        return None
    fields = _row_data(row)
    fields = dict(fields)
    fields["id"] = _row_id(row)
    return fields


def free_docint_pages_used_this_month(user_id: str, month_yyyy_mm: str) -> int:
    """Sum the `pages` field across all azure_docint events this month.

    Used by logger.log_docint to know how many of the 500 free pages are
    already gone before computing cost on the new pages.
    """
    events = list_all_events_for_month(user_id, month_yyyy_mm)
    return sum(
        int(e.get("pages") or 0)
        for e in events
        if e.get("provider") == "azure_docint"
    )


def current_month_yyyy_mm() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()
