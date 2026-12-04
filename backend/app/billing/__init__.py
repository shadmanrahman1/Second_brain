"""Cost dashboard — append-only cost_events log + monthly budgets.

See ../cost-dashboard-spec.md for the design discussion. This package adds:

- `pricing.py`   — Azure-only pricing tables (OpenRouter cost comes from the
                   API response itself; we never compute it locally).
- `logger.py`    — single source of truth for writing cost events.
- `appwrite_sync.py` — schema setup + low-level read/write/aggregate.
- `schemas.py`   — Pydantic types used by the router.
- `router.py`    — `/billing/*` REST endpoints.

The whole module is safe-failing: if Appwrite is unreachable, log calls
silently no-op so chat / OCR / embedding paths never break because billing
is down.
"""
