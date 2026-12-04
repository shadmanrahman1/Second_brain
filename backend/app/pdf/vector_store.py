"""
vector_store.py  — unified vector store abstraction (Phase B+)

Backends:
  qdrant  — local Docker Qdrant (default, recommended)
  astra   — DataStax Astra (legacy, hibernates on free tier)

Selection: VECTOR_BACKEND env var (default: qdrant)

Qdrant startup:
  docker run -d --name qdrant -p 6333:6333 -p 6334:6334 \
    -v F:/Skill_WORK/CODE/custom_gpt/qdrant_storage:/qdrant/storage \
    qdrant/qdrant
"""
from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)


# ── Qdrant backend ─────────────────────────────────────────────────────────

_qdrant_client = None
_qdrant_lock = threading.Lock()


class QdrantUnavailableError(RuntimeError):
    """Raised when the Qdrant Docker service can't be reached. Distinct from
    QdrantClient's own exception types so callers can surface a friendly
    message ('Qdrant is not running — try `docker start qdrant`') instead of
    a raw connection-refused traceback."""


def _get_qdrant():
    """Resolve a QdrantClient. Prefers embedded mode (no Docker, no separate
    process) when `qdrant_path` is set; falls back to server mode against
    `qdrant_url` only when path is empty.

    The same QdrantClient API works for both modes — collection_exists,
    create_collection, upsert, search, scroll, delete all behave identically.
    The only constraint of embedded mode is single-process exclusive lock on
    the storage directory (irrelevant for a single uvicorn worker)."""
    global _qdrant_client
    if _qdrant_client is not None:
        return _qdrant_client
    with _qdrant_lock:
        if _qdrant_client is not None:
            return _qdrant_client
        import os
        from app.config import settings
        from qdrant_client import QdrantClient

        path = (settings.qdrant_path or "").strip()
        if path:
            # Embedded mode. Resolve relative paths against the backend dir
            # (where uvicorn is launched from) so the storage location is
            # deterministic regardless of cwd at import time.
            abs_path = path if os.path.isabs(path) else os.path.abspath(path)
            try:
                os.makedirs(abs_path, exist_ok=True)
                logger.info("Opening embedded Qdrant at %s", abs_path)
                client = QdrantClient(path=abs_path)
                # Probe so any lock / permissions issue surfaces here, not
                # deep inside the first upsert/search call.
                client.get_collections()
            except Exception as exc:
                raise QdrantUnavailableError(
                    f"Embedded Qdrant at {abs_path} failed to open. Common "
                    f"causes: (1) another process holds the lock — kill any "
                    f"stray uvicorn or migration scripts; (2) folder permissions. "
                    f"Underlying error: {exc}"
                ) from exc
            _qdrant_client = client
            return _qdrant_client

        # Server mode fallback.
        url = settings.qdrant_url
        logger.info("Connecting to Qdrant server at %s", url)
        try:
            client = QdrantClient(url=url, timeout=30)
            client.get_collections()
        except Exception as exc:
            raise QdrantUnavailableError(
                f"Qdrant at {url} is unreachable. Either set QDRANT_PATH to "
                f"use embedded mode (recommended), or start the Docker "
                f"container with: `docker start qdrant`. Underlying error: {exc}"
            ) from exc
        _qdrant_client = client
        return _qdrant_client


def _ensure_qdrant_collection(collection: str, dim: int) -> None:
    from qdrant_client.models import Distance, VectorParams
    client = _get_qdrant()
    if client.collection_exists(collection):
        return
    logger.info("Creating Qdrant collection '%s' with dim=%d", collection, dim)
    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )


def upsert_qdrant(
    document_id: str,
    embeddings: list[list[float]],
    chunk_records: list[dict[str, Any]],
) -> None:
    from app.config import settings
    from qdrant_client.models import PointStruct
    collection = settings.qdrant_pdf_collection

    # Collection dimension is fixed at the SYSTEM target dim, not the dim of
    # whatever batch happened to arrive first. This prevents the silent-break
    # case where the first upload uses a fallback embedder (e.g. local
    # SentenceTransformer → 384-dim) and creates a 384-dim collection that
    # then rejects every subsequent 3072-dim Azure batch.
    target_dim = settings.azure_embed_dimension
    if embeddings and len(embeddings[0]) != target_dim:
        # The cascade should always pad/truncate to target_dim, but log loudly
        # if something slipped through — easier to debug than a silent dim mismatch.
        logger.warning(
            "upsert_qdrant: incoming embedding dim %d != settings.azure_embed_dimension %d. "
            "Upsert will fail unless collection was created at the incoming dim.",
            len(embeddings[0]), target_dim,
        )
    _ensure_qdrant_collection(collection, target_dim)
    client = _get_qdrant()

    # Delete old chunks for this document
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    client.delete(
        collection_name=collection,
        points_selector=Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
        ),
    )

    points = []
    for i, (rec, vec) in enumerate(zip(chunk_records, embeddings)):
        points.append(PointStruct(
            id=abs(hash(f"{document_id}:{i}")) % (2**63),
            vector=vec,
            payload={
                "document_id": document_id,
                "text": rec.get("text", ""),
                "page_number": rec.get("page_number", 1),
                "page_label": rec.get("page_label", str(rec.get("page_number", 1))),
                "heading_path": rec.get("heading_path", ""),
                "bbox": rec.get("bbox", []),
                "norm_bbox": rec.get("norm_bbox", []),
                "chunk_index": i,
                "source": rec.get("source", ""),
                "is_figure": rec.get("is_figure", False),
                "is_uncertain": rec.get("is_uncertain", False),
                "processing_profile": rec.get("processing_profile", "auto"),
            },
        ))

    # Upsert in batches of 100
    for i in range(0, len(points), 100):
        client.upsert(collection_name=collection, points=points[i:i+100])

    logger.info("Qdrant: upserted %d chunks for document %s", len(points), document_id)


def search_qdrant(
    query_vector: list[float],
    document_ids: list[str] | None,
    k: int,
    page_number: int | None = None,
    figure_only: bool = False,
) -> list[dict[str, Any]]:
    from app.config import settings
    from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny
    collection = settings.qdrant_pdf_collection
    client = _get_qdrant()
    if not client.collection_exists(collection):
        return []

    must = []
    if document_ids:
        must.append(FieldCondition(key="document_id", match=MatchAny(any=document_ids)))
    if page_number is not None:
        must.append(FieldCondition(key="page_number", match=MatchValue(value=page_number)))
    if figure_only:
        must.append(FieldCondition(key="is_figure", match=MatchValue(value=True)))

    flt = Filter(must=must) if must else None
    # qdrant-client 1.18+ deprecated `client.search()` in favor of
    # `client.query_points(...)`. The return shape is `QueryResponse` with a
    # `.points` list of `ScoredPoint`s (same payload + score as before).
    response = client.query_points(
        collection_name=collection,
        query=query_vector,
        query_filter=flt,
        limit=k,
        with_payload=True,
    )
    hits = response.points
    return [
        {
            "document_id": h.payload.get("document_id", ""),
            "text": h.payload.get("text", ""),
            "page_number": h.payload.get("page_number", 1),
            "chunk_index": h.payload.get("chunk_index", 0),
            "source": h.payload.get("source", ""),
            "is_figure": h.payload.get("is_figure", False),
            "processing_profile": h.payload.get("processing_profile", "auto"),
            "$similarity": h.score,
        }
        for h in hits
    ]


def delete_qdrant(document_id: str) -> None:
    from app.config import settings
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    client = _get_qdrant()
    client.delete(
        collection_name=settings.qdrant_pdf_collection,
        points_selector=Filter(
            must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
        ),
    )
    logger.info("Qdrant: deleted all chunks for document %s", document_id)
