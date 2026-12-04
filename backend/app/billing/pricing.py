"""Azure pricing tables + helpers.

OpenRouter cost is NOT computed here. OpenRouter returns the actual charged
amount in the response when you set `extra_body={"usage": {"include": True}}`,
which is what app.billing.logger.record_openrouter_response reads. Computing
LLM cost from a static price table drifts the moment a model price changes
or a new model lands — and there are 14 models in this app's ALLOWED_CHAT_MODELS
plus 4-5 background-task models, all of which OpenRouter can re-price.

Azure pricing is computed here because the SDK responses don't include cost.
Numbers are conservative; revise when Microsoft publishes new sheets.
"""

from __future__ import annotations

from app.config import settings


# ── Azure OpenAI text-embedding-3-large ──────────────────────────────────────
# https://azure.microsoft.com/en-us/pricing/details/cognitive-services/openai-service/
# As of 2026: $0.13 per 1M input tokens (standard).
AZURE_EMBED_USD_PER_M_TOKENS: float = 0.13


# ── Azure Document Intelligence ──────────────────────────────────────────────
# https://azure.microsoft.com/en-us/pricing/details/ai-document-intelligence/
# Standard tier (S0). prebuilt-read is the cheap text-recall engine;
# prebuilt-layout is the structure-extracting engine (paragraphs + tables).
# Free-tier (F0) gives 500 pages/month across both models combined.
AZURE_DOCINT_USD_PER_1K_PAGES: dict[str, float] = {
    "prebuilt-read":   1.50,
    "prebuilt-layout": 10.00,
    # If a future model id appears, default to layout's higher rate so we
    # over-estimate rather than under-estimate.
}
AZURE_DOCINT_DEFAULT_RATE = 10.00
# Free-tier page allowance. Sourced from settings at import time so a tier
# upgrade is just an env change + restart (Azure F0 = 500, S0 unmetered).
AZURE_DOCINT_FREE_PAGES_PER_MONTH: int = int(
    getattr(settings, "azure_docint_free_pages_per_month", 500)
)


def compute_embed_cost_usd(token_count: int) -> float:
    """Cost for `token_count` embedding-input tokens.

    Returns USD. The pdf/embeddings.py hook is the only caller; query-time
    embeddings (one query → ~10-30 tokens) and ingest-time embeddings
    (one PDF → 10k-100k tokens) both go through the same Azure deployment
    so the same rate applies.
    """
    if token_count <= 0:
        return 0.0
    return float(token_count) * AZURE_EMBED_USD_PER_M_TOKENS / 1_000_000.0


def compute_docint_cost_usd(
    pages: int,
    model: str,
    free_pages_remaining: int,
) -> tuple[float, int]:
    """Returns (cost_usd, free_pages_used_from_this_call).

    Honors the 500-pages/month free-tier allowance. `free_pages_remaining`
    is computed by the logger from this month's existing cost_events for
    this user.
    """
    if pages <= 0:
        return 0.0, 0
    free_used = min(pages, max(0, free_pages_remaining))
    paid_pages = pages - free_used
    rate = AZURE_DOCINT_USD_PER_1K_PAGES.get(model, AZURE_DOCINT_DEFAULT_RATE)
    cost = float(paid_pages) * rate / 1000.0
    return cost, free_used


def usd_to_bdt(usd: float) -> float:
    """USD → BDT via the configured rate. Used at display time only — the
    cost_events row stores USD so the same data survives FX changes."""
    return float(usd) * float(settings.usd_to_bdt)
