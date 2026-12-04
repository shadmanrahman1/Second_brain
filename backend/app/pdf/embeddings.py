"""
Azure-powered embedding layer (Phase B).

Primary:  Azure OpenAI text-embedding-3-large  (3072 dims, $0.13/1M tokens)
Fallback: Jina jina-embeddings-v2-base-en      (768 dims, free)
          Local SentenceTransformer             (384 dims, offline)

The dimension mismatch between providers is handled by _ensure_dims():
  - Azure  → 3072 (native)
  - Jina   → 768  (zero-padded to 3072 when Azure down)
  - Local  → 384  (zero-padded to 3072 when all remote down)

Zero-padding is safe for cosine similarity as long as ALL vectors in the
collection use the same padding strategy (they will after migration).
"""

from __future__ import annotations

import contextvars
import logging
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np

from app.config import settings

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_TARGET_DIM = 3072  # text-embedding-3-large native output

# ── Singleton locks ──────────────────────────────────────────────────────────
_local_embedder = None
_local_lock = threading.Lock()


# ── Billing context ──────────────────────────────────────────────────────────
# The embed entry point doesn't know the caller's user_id or task_type.
# Rather than change every call signature in the codebase, the caller wraps
# its `embed_texts(...)` call in `with embed_context(user_id=..., ...):` and
# the Azure path reads from this contextvar. Threadsafe and asyncio-aware
# because contextvars propagate across `await`.

_CURRENT_EMBED_CONTEXT: contextvars.ContextVar[dict[str, Any] | None] = (
    contextvars.ContextVar("embed_billing_context", default=None)
)


@contextmanager
def embed_context(
    *,
    user_id: str | None,
    task_type: str = "embedding:ingest",
    conversation_id: str | None = None,
):
    """Wrap an embed_texts() call to attach billing metadata. Optional; if
    not set, the resulting cost_event row is logged under user_id="anonymous"
    which is still useful for system-wide totals."""
    token = _CURRENT_EMBED_CONTEXT.set({
        "user_id": user_id,
        "task_type": task_type,
        "conversation_id": conversation_id,
    })
    try:
        yield
    finally:
        _CURRENT_EMBED_CONTEXT.reset(token)




# ── Dimension normaliser ─────────────────────────────────────────────────────

def _ensure_dims(vectors: np.ndarray) -> np.ndarray:
    """Pad or truncate to _TARGET_DIM."""
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError(f"Invalid embedding shape: {vectors.shape}")
    actual = vectors.shape[1]
    if actual == _TARGET_DIM:
        return vectors.astype("float32")
    if actual > _TARGET_DIM:
        logger.warning("Truncating embedding %d→%d dims", actual, _TARGET_DIM)
        return vectors[:, :_TARGET_DIM].astype("float32")
    pad = _TARGET_DIM - actual
    logger.warning("Padding embedding %d→%d dims (zero-pad)", actual, _TARGET_DIM)
    return np.pad(vectors, ((0, 0), (0, pad)), mode="constant").astype("float32")


# ── Azure OpenAI ─────────────────────────────────────────────────────────────

def _embed_azure(texts: list[str]) -> np.ndarray:
    """
    Embed via Azure OpenAI text-embedding-3-large.
    Uses the openai SDK pointed at the Azure endpoint.
    """
    if not settings.azure_openai_endpoint or not settings.azure_openai_api_key:
        raise ValueError("Azure OpenAI credentials not configured")

    from openai import AzureOpenAI  # lazy import — only needed when Azure is active

    client = AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version="2024-02-01",
    )

    # Batch in chunks of 100 (Azure limit per request)
    all_vectors: list[list[float]] = []
    total_tokens = 0  # captured from response.usage; used for billing log below
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(
            model=settings.azure_embed_deployment,
            input=batch,
            dimensions=_TARGET_DIM,
        )
        all_vectors.extend([d.embedding for d in resp.data])
        usage = getattr(resp, "usage", None)
        if usage is not None:
            total_tokens += int(getattr(usage, "total_tokens", 0) or 0)

    if len(all_vectors) != len(texts):
        raise ValueError("Azure embedding response size mismatch")

    # Billing log — sync write, runs inside the same to_thread the caller
    # already used. user_id/task_type come from the contextvar set by the
    # caller's `with embed_context(...):` wrapper. Best-effort; never raises.
    try:
        from app.billing.logger import log_azure_embed_sync
        ctx = _CURRENT_EMBED_CONTEXT.get() or {}
        log_azure_embed_sync(
            user_id=ctx.get("user_id"),
            token_count=total_tokens,
            task_type=ctx.get("task_type", "embedding:ingest"),
            conversation_id=ctx.get("conversation_id"),
        )
    except Exception:
        # Billing must never break embeddings.
        pass

    return _ensure_dims(np.array(all_vectors, dtype="float32"))


# ── Jina fallback ────────────────────────────────────────────────────────────

def _embed_jina(texts: list[str]) -> np.ndarray:
    if not settings.jina_api_key:
        raise ValueError("JINA_API_KEY not configured")
    url = "https://api.jina.ai/v1/embeddings"
    headers = {"Authorization": f"Bearer {settings.jina_api_key}", "Content-Type": "application/json"}
    payload = {"model": settings.jina_embedding_model, "input": texts}
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
    items = resp.json().get("data", [])
    vectors = [item.get("embedding") or item.get("values", []) for item in items]
    if len(vectors) != len(texts):
        raise ValueError("Jina embedding response size mismatch")
    return _ensure_dims(np.array(vectors, dtype="float32"))


# ── Local SentenceTransformer fallback ───────────────────────────────────────

def _embed_local(texts: list[str]) -> np.ndarray:
    global _local_embedder
    if _local_embedder is None:
        with _local_lock:
            if _local_embedder is None:
                from sentence_transformers import SentenceTransformer
                _local_embedder = SentenceTransformer(settings.embedding_model)
    raw = _local_embedder.encode(texts, show_progress_bar=False).astype("float32")
    return _ensure_dims(raw)


# ── Public entry point ───────────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Embed `texts` using the best available provider.
    Always returns an (N, 3072) float32 array.

    Cascade: Azure → Jina → Local
    """
    cascade = [
        ("Azure text-embedding-3-large", _embed_azure),
        ("Jina fallback", _embed_jina),
        ("Local SentenceTransformer", _embed_local),
    ]
    last_exc: Exception | None = None
    for name, fn in cascade:
        try:
            vectors = fn(texts)
            if name != "Azure text-embedding-3-large":
                logger.warning("Azure embeddings unavailable; used %s instead", name)
            return vectors
        except Exception as exc:
            logger.warning("%s failed: %s", name, exc)
            last_exc = exc
    raise RuntimeError(f"All embedding providers failed. Last error: {last_exc}")
