"""
PDF service — vector indexing and retrieval.

Supported vector backends:
  - astra (recommended)
  - faiss (legacy/local only)
"""

from typing import Any, Literal, cast
import asyncio
import base64
import logging
import os
import re
import threading

import fitz  # PyMuPDF
import numpy as np
import httpx
from astrapy import DataAPIClient
from astrapy.constants import VectorMetric
from astrapy.info import CollectionDefinition
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from app.config import settings
from appwrite.client import Client
from appwrite.id import ID
from appwrite.input_file import InputFile
from appwrite.query import Query
from appwrite.services.tables_db import TablesDB
from appwrite.services.storage import Storage

# Singletons protected by threading locks. These functions are called via
# asyncio.to_thread from async paths, so multiple worker threads can race
# on first-init without locking.
_embedder: SentenceTransformer | None = None
_openai_embed_client: OpenAI | None = None
_openrouter_vision_client: OpenAI | None = None
_astra_collection = None
_embedder_lock = threading.Lock()
_openai_embed_client_lock = threading.Lock()
_openrouter_vision_client_lock = threading.Lock()
_astra_collection_lock = threading.Lock()
logger = logging.getLogger(__name__)

# Authoritative list lives below at line ~402 to be near _selected_backend(),
# so we don't double-declare it up here. The duplicate `= {"astra"}` placeholder
# was a leftover from the Phase B+ Qdrant cutover and silently masked Qdrant
# until module-import order shifted it (a latent bug).
PDFProcessingProfile = Literal["auto", "text", "scanned", "handwritten", "visual"]
ALLOWED_PDF_PROCESSING_PROFILES: set[str] = {
    "auto",
    "text",
    "scanned",
    "handwritten",
    "visual",
}


def _normalize_processing_profile(profile: str | None) -> PDFProcessingProfile:
    normalized = (profile or "auto").strip().lower()
    if normalized not in ALLOWED_PDF_PROCESSING_PROFILES:
        return "auto"
    return cast(PDFProcessingProfile, normalized)


def _resolve_processing_controls(profile: str | None) -> dict[str, int | bool | str]:
    normalized = _normalize_processing_profile(profile)
    controls: dict[str, int | bool | str] = {
        "profile": normalized,
        "ocr_enabled": bool(settings.pdf_enable_ocr_fallback),
        "ocr_min_chars_per_page": max(int(settings.pdf_ocr_min_chars_per_page), 0),
        "ocr_max_pages_per_document": max(
            int(settings.pdf_ocr_max_pages_per_document),
            0,
        ),
        "figure_index_enabled": bool(settings.pdf_enable_figure_indexing),
        "max_figures_per_document": max(int(settings.pdf_max_figures_per_document), 0),
    }

    if normalized == "text":
        controls["ocr_enabled"] = False
        controls["ocr_max_pages_per_document"] = 0
        controls["figure_index_enabled"] = False
        controls["max_figures_per_document"] = 0
    elif normalized == "scanned":
        controls["ocr_enabled"] = True
        controls["ocr_min_chars_per_page"] = 10000
        controls["ocr_max_pages_per_document"] = max(
            int(controls["ocr_max_pages_per_document"]),
            8,
        )
        controls["figure_index_enabled"] = False
        controls["max_figures_per_document"] = 0
    elif normalized == "handwritten":
        controls["ocr_enabled"] = True
        controls["ocr_min_chars_per_page"] = 10000
        controls["ocr_max_pages_per_document"] = max(
            int(controls["ocr_max_pages_per_document"]),
            10,
        )
        controls["figure_index_enabled"] = False
        controls["max_figures_per_document"] = 0
    elif normalized == "visual":
        controls["ocr_enabled"] = True
        controls["ocr_min_chars_per_page"] = max(
            int(controls["ocr_min_chars_per_page"]),
            200,
        )
        controls["ocr_max_pages_per_document"] = max(
            int(controls["ocr_max_pages_per_document"]),
            8,
        )
        controls["figure_index_enabled"] = True
        controls["max_figures_per_document"] = max(
            int(controls["max_figures_per_document"]),
            8,
        )

    return controls


def _embedding_provider() -> str:
    return settings.embedding_provider.lower().strip()


def _get_openai_embed_client() -> OpenAI:
    global _openai_embed_client
    if _openai_embed_client is None:
        with _openai_embed_client_lock:
            if _openai_embed_client is None:
                if not settings.openai_api_key:
                    raise ValueError("OPENAI_API_KEY is required for OpenAI embeddings")
                _openai_embed_client = OpenAI(api_key=settings.openai_api_key)
    return _openai_embed_client


def _embed_texts_openai(texts: list[str]) -> np.ndarray:
    client = _get_openai_embed_client()
    resp = client.embeddings.create(model=settings.embedding_model, input=texts)
    vectors = [d.embedding for d in resp.data]
    return _ensure_embedding_dimensions(np.array(vectors, dtype="float32"))


def _embed_texts_gemini(texts: list[str]) -> np.ndarray:
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is required for Gemini embeddings")

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": settings.gemini_api_key,
    }

    batch_url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_embedding_model}:batchEmbedContents"
    )
    batch_payload: dict[str, Any] = {
        "requests": [
            {
                "model": f"models/{settings.gemini_embedding_model}",
                "content": {"parts": [{"text": t}]},
                "outputDimensionality": settings.astra_vector_dimension,
            }
            for t in texts
        ]
    }

    with httpx.Client(timeout=60.0) as client:
        batch_resp = client.post(batch_url, headers=headers, json=batch_payload)
        if batch_resp.is_success:
            data = batch_resp.json()
            embeddings = data.get("embeddings", [])
            vectors = [item.get("values", []) for item in embeddings]
            if len(vectors) == len(texts):
                return np.array(vectors, dtype="float32")

        # Fallback path for API variants that don't support batch in this account/region.
        single_url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{settings.gemini_embedding_model}:embedContent"
        )
        vectors: list[list[float]] = []
        for t in texts:
            single_payload = {
                "model": f"models/{settings.gemini_embedding_model}",
                "content": {"parts": [{"text": t}]},
                "outputDimensionality": settings.astra_vector_dimension,
            }
            resp = client.post(single_url, headers=headers, json=single_payload)
            resp.raise_for_status()
            item = resp.json().get("embedding", {})
            vals = item.get("values", [])
            vectors.append(vals)

    if len(vectors) != len(texts):
        raise ValueError("Gemini embeddings response size mismatch")
    return _ensure_embedding_dimensions(np.array(vectors, dtype="float32"))


def _embed_texts_openrouter(texts: list[str]) -> np.ndarray:
    if not settings.openrouter_api_key:
        raise ValueError("OPENROUTER_API_KEY is required for OpenRouter embeddings")

    url = "https://openrouter.ai/api/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.openrouter_embedding_model,
        "input": texts,
    }

    with httpx.Client(timeout=60.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    items = data.get("data", [])
    vectors = [item.get("embedding", []) for item in items]
    if len(vectors) != len(texts):
        raise ValueError("OpenRouter embeddings response size mismatch")
    return _ensure_embedding_dimensions(np.array(vectors, dtype="float32"))


def _embed_texts_jina(texts: list[str]) -> np.ndarray:
    if not settings.jina_api_key:
        raise ValueError("JINA_API_KEY is required for Jina embeddings")

    url = "https://api.jina.ai/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {settings.jina_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.jina_embedding_model,
        "input": texts,
    }

    with httpx.Client(timeout=60.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    items = data.get("data", [])
    vectors = [item.get("embedding") or item.get("values", []) for item in items]
    if len(vectors) != len(texts):
        raise ValueError("Jina embeddings response size mismatch")
    return _ensure_embedding_dimensions(np.array(vectors, dtype="float32"))


def _ensure_embedding_dimensions(vectors: np.ndarray) -> np.ndarray:
    """Normalize embedding dimensions to ASTRA_VECTOR_DIMENSION for reliability."""
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("Embedding response shape is invalid")

    expected_dim = settings.astra_vector_dimension
    actual_dim = vectors.shape[1]

    if actual_dim == expected_dim:
        return vectors.astype("float32")

    if actual_dim > expected_dim:
        logger.warning(
            "Embedding dimension %s > expected %s. Truncating vectors.",
            actual_dim,
            expected_dim,
        )
        return vectors[:, :expected_dim].astype("float32")

    logger.warning(
        "Embedding dimension %s < expected %s. Zero-padding vectors.",
        actual_dim,
        expected_dim,
    )
    pad_width = expected_dim - actual_dim
    padded = np.pad(vectors, ((0, 0), (0, pad_width)), mode="constant")
    return padded.astype("float32")


def _embed_texts_local(texts: list[str]) -> np.ndarray:
    """Local SentenceTransformer fallback used when remote providers fail."""
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                _embedder = SentenceTransformer(settings.embedding_model)
    return _ensure_embedding_dimensions(
        _embedder.encode(texts, show_progress_bar=False).astype("float32")
    )


def _embed_texts(texts: list[str]):
    """Resolve which embedder to use, in priority order.

    Phase B+ policy (locked per master plan v2.1 W4):
      1. Azure text-embedding-3-large (when endpoint+key configured) — primary
      2. Local SentenceTransformer — offline fallback only
      3. Legacy paid providers (openai / gemini / openrouter / jina) — ONLY
         when `EMBEDDING_PROVIDER` is explicitly set to one of those values
         AND Azure is NOT configured. This is the escape hatch for offline
         experimentation; do not rely on it in production.

    The old default of cascading openai → gemini → openrouter → jina was the
    cost leak called out in W4 — it would silently burn paid quota the moment
    any of those API keys was set. That auto-cascade is now removed.
    """
    from app.config import settings as _s
    if _s.azure_openai_endpoint and _s.azure_openai_api_key:
        from app.pdf.embeddings import embed_texts as _azure_embed
        return _azure_embed(texts)

    # No Azure configured. The legacy paid cascade is ONLY available behind
    # an explicit `EMBEDDING_PROVIDER` setting. The default ('local') goes
    # straight to sentence-transformers.
    provider = _embedding_provider()
    if provider == "local" or not provider:
        return _embed_texts_local(texts)
    if provider == "openai":
        logger.warning("Using paid OpenAI embeddings (EMBEDDING_PROVIDER=openai). Consider Azure or local.")
        return _embed_texts_openai(texts)
    if provider == "gemini":
        logger.warning("Using paid Gemini embeddings (EMBEDDING_PROVIDER=gemini). Consider Azure or local.")
        try:
            return _embed_texts_gemini(texts)
        except Exception as exc:
            logger.exception("Gemini embeddings failed; falling back to local model: %s", exc)
            return _embed_texts_local(texts)
    if provider == "openrouter":
        logger.warning("Using paid OpenRouter embeddings (EMBEDDING_PROVIDER=openrouter). Consider Azure or local.")
        try:
            return _embed_texts_openrouter(texts)
        except Exception as exc:
            logger.exception("OpenRouter embeddings failed; falling back to local model: %s", exc)
            return _embed_texts_local(texts)
    if provider == "jina":
        logger.warning("Using paid Jina embeddings (EMBEDDING_PROVIDER=jina). Consider Azure or local.")
        try:
            return _embed_texts_jina(texts)
        except Exception as exc:
            logger.exception("Jina embeddings failed; falling back to local model: %s", exc)
            return _embed_texts_local(texts)
    # Unknown provider value → safe default
    logger.warning("Unknown EMBEDDING_PROVIDER=%r, falling back to local embedder.", provider)
    return _embed_texts_local(texts)


def _get_clients():
    client = Client()
    client.set_endpoint(settings.appwrite_endpoint)
    client.set_project(settings.appwrite_project_id)
    client.set_key(settings.appwrite_api_key)
    return TablesDB(client), Storage(client)


def _get_astra_collection():
    global _astra_collection
    if _astra_collection is not None:
        return _astra_collection
    with _astra_collection_lock:
        if _astra_collection is not None:
            return _astra_collection
        if (
            not settings.astra_db_api_endpoint
            or not settings.astra_db_application_token
        ):
            raise ValueError(
                "ASTRA_DB_API_ENDPOINT / ASTRA_DB_APPLICATION_TOKEN not configured"
            )

        client = DataAPIClient()
        database = client.get_database(
            settings.astra_db_api_endpoint,
            token=settings.astra_db_application_token,
        )
        # Phase B: use pdf_chunks_v2 (3072-dim) when Azure embeddings are active.
        from app.config import settings as _s
        _use_v2 = bool(_s.azure_openai_endpoint and _s.azure_openai_api_key)
        _collection_name = _s.astra_pdf_collection if _use_v2 else _s.astra_vector_collection
        _dimension = _s.azure_embed_dimension if _use_v2 else _s.astra_vector_dimension
        collection = database.get_collection(_collection_name)
        try:
            # Force a real API probe. `find()` can be lazy and not raise until consumed.
            list(collection.find({}, limit=1))
        except Exception as probe_exc:
            try:
                collection = database.create_collection(
                    _collection_name,
                    definition=(
                        CollectionDefinition.builder()
                        .set_vector_dimension(_dimension)
                        .set_vector_metric(VectorMetric.COSINE)
                        .build()
                    ),
                )
            except Exception as create_exc:
                logger.error(f"Failed to create Astra collection: {create_exc}")
                logger.error(f"Collection name: {settings.astra_vector_collection}")
                logger.error(f"Vector dimension: {settings.astra_vector_dimension}")
                logger.error(f"Initial collection probe failed with: {probe_exc}")
                raise RuntimeError(
                    f"Astra collection '{settings.astra_vector_collection}' was not found and "
                    "could not be auto-created. Create it manually with vector dimension "
                    f"{settings.astra_vector_dimension}, or grant collection-create permissions "
                    f"to the Astra token. Underlying error: {create_exc}"
                ) from create_exc
        _astra_collection = collection
        return _astra_collection


def _vector_id(document_id: str, idx: int) -> str:
    return f"{document_id}:{idx}"


ALLOWED_VECTOR_BACKENDS = {"astra", "faiss", "qdrant"}


def _selected_backend() -> str:
    backend = settings.vector_backend.lower().strip()
    if backend not in ALLOWED_VECTOR_BACKENDS:
        raise ValueError(
            f"Unsupported VECTOR_BACKEND: {backend}. Allowed: {', '.join(sorted(ALLOWED_VECTOR_BACKENDS))}"
        )
    return backend


def _upsert_astra(
    document_id: str,
    embeddings: list[list[float]],
    chunk_records: list[dict[str, Any]],
) -> None:
    collection = _get_astra_collection()
    try:
        collection.delete_many({"document_id": document_id})
    except Exception as exc:
        # If the collection was dropped out-of-band, refresh handle and retry once.
        msg = str(exc).lower()
        if (
            "does not exist" in msg
            or "no collection" in msg
            or "collection or table" in msg
        ):
            global _astra_collection
            _astra_collection = None
            collection = _get_astra_collection()
            collection.delete_many({"document_id": document_id})
        else:
            raise
    docs: list[dict[str, Any]] = []
    for fallback_idx, (record, vector) in enumerate(zip(chunk_records, embeddings)):
        text = str(record.get("text", "")).strip()
        if not text:
            continue

        chunk_index = record.get("chunk_index")
        if not isinstance(chunk_index, int) or chunk_index < 0:
            chunk_index = fallback_idx

        row: dict[str, Any] = {
            "_id": _vector_id(document_id, chunk_index),
            "document_id": document_id,
            "chunk_index": chunk_index,
            "text": text,
            "$vector": vector,
        }

        page_number = record.get("page_number")
        if isinstance(page_number, int) and page_number > 0:
            row["page_number"] = page_number

        source = str(record.get("source", "")).strip()
        if source:
            row["source"] = source

        if bool(record.get("is_figure")):
            row["is_figure"] = True

        figure_id = str(record.get("figure_id", "")).strip()
        if figure_id:
            row["figure_id"] = figure_id

        figure_file_id = str(record.get("figure_file_id", "")).strip()
        if figure_file_id:
            row["figure_file_id"] = figure_file_id

        bbox = record.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            try:
                row["bbox"] = [float(v) for v in bbox]
            except (TypeError, ValueError):
                pass

        docs.append(row)

    if docs:
        collection.insert_many(docs)


def _parse_chunk_row(row: dict[str, Any]) -> dict[str, Any] | None:
    text = str(row.get("text", "")).strip()
    if not text:
        return None

    parsed: dict[str, Any] = {"text": text}

    chunk_index = row.get("chunk_index")
    if isinstance(chunk_index, int):
        parsed["chunk_index"] = chunk_index

    page_number = row.get("page_number")
    if isinstance(page_number, int) and page_number > 0:
        parsed["page_number"] = page_number

    source = str(row.get("source", "")).strip()
    if source:
        parsed["source"] = source

    if bool(row.get("is_figure")):
        parsed["is_figure"] = True

    figure_id = str(row.get("figure_id", "")).strip()
    if figure_id:
        parsed["figure_id"] = figure_id

    figure_file_id = str(row.get("figure_file_id", "")).strip()
    if figure_file_id:
        parsed["figure_file_id"] = figure_file_id

    bbox = row.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            parsed["bbox"] = [float(v) for v in bbox]
        except (TypeError, ValueError):
            pass

    return parsed


def _search_astra_rows(
    document_id: str,
    query_vec: list[float],
    k: int,
    page_number: int | None = None,
    figure_only: bool = False,
) -> list[dict[str, Any]]:
    collection = _get_astra_collection()
    filters: dict[str, Any] = {"document_id": document_id}
    if isinstance(page_number, int) and page_number > 0:
        filters["page_number"] = page_number
    if figure_only:
        filters["is_figure"] = True

    try:
        cursor = collection.find(
            filters,
            sort={"$vector": query_vec},
            limit=k,
        )
    except Exception as exc:
        # Handle deleted/missing collection gracefully for retrieval calls.
        msg = str(exc).lower()
        if (
            "does not exist" in msg
            or "no collection" in msg
            or "collection or table" in msg
        ):
            global _astra_collection
            _astra_collection = None
            collection = _get_astra_collection()
            cursor = collection.find(
                filters,
                sort={"$vector": query_vec},
                limit=k,
            )
        else:
            raise

    results: list[dict[str, Any]] = []
    for row in cursor:
        parsed = _parse_chunk_row(row)
        if parsed:
            results.append(parsed)

    return results


def _search_astra(
    document_id: str,
    query_vec: list[float],
    k: int,
    page_number: int | None = None,
    figure_only: bool = False,
) -> list[str]:
    rows = _search_astra_rows(
        document_id,
        query_vec,
        k,
        page_number=page_number,
        figure_only=figure_only,
    )
    return [str(row.get("text", "")) for row in rows if row.get("text")]


def _format_chunk_label(row: dict[str, Any], fallback_chunk_number: int) -> str:
    labels: list[str] = []

    if bool(row.get("is_figure")):
        labels.append("Figure")

    page_number = row.get("page_number")
    if isinstance(page_number, int) and page_number > 0:
        labels.append(f"Page {page_number}")

    chunk_index = row.get("chunk_index")
    if isinstance(chunk_index, int) and chunk_index >= 0:
        labels.append(f"Chunk {chunk_index + 1}")

    source = str(row.get("source", "")).lower()
    if "ocr" in source:
        labels.append("OCR")

    if not labels:
        labels.append(f"Chunk {fallback_chunk_number}")

    return " | ".join(labels)


def _format_context_entry(row: dict[str, Any], fallback_chunk_number: int) -> str:
    lines = [f"[{_format_chunk_label(row, fallback_chunk_number)}]"]

    text = str(row.get("text", "")).strip()
    if text:
        lines.append(text)

    if bool(row.get("is_figure")):
        figure_file_id = str(row.get("figure_file_id", "")).strip()
        if figure_file_id:
            asset_url = _build_document_asset_url(figure_file_id)
            if asset_url:
                lines.append(f"[Figure Asset URL]\n{asset_url}")

        bbox = row.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            try:
                bbox_values = [float(v) for v in bbox]
                lines.append(
                    "[Figure BBox XYWH] "
                    + ", ".join(f"{value:.2f}" for value in bbox_values)
                )
            except (TypeError, ValueError):
                pass

    return "\n".join(lines)


def _normalize_text_line(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _table_to_markdown(rows: list[list[Any]]) -> str:
    normalized_rows: list[list[str]] = []
    for row in rows:
        normalized_row = [
            _normalize_text_line(str(cell or "")).replace("|", "\\|") for cell in row
        ]
        if any(cell for cell in normalized_row):
            normalized_rows.append(normalized_row)

    if not normalized_rows:
        return ""

    header = normalized_rows[0]
    if not any(header):
        header = [f"column_{idx + 1}" for idx in range(len(header))]

    width = max(len(header), *(len(row) for row in normalized_rows))
    header += [""] * (width - len(header))

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]

    for row in normalized_rows[1:]:
        padded = row + [""] * (width - len(row))
        lines.append("| " + " | ".join(padded) + " |")

    return "\n".join(lines).strip()


def _extract_page_layout_text(page: Any) -> str:
    sections: list[tuple[float, float, str]] = []

    try:
        blocks = page.get_text("blocks") or []
    except Exception:
        blocks = []

    for block in blocks:
        if not isinstance(block, (tuple, list)) or len(block) < 5:
            continue

        x0, y0 = float(block[0]), float(block[1])
        text = str(block[4] or "")

        # PyMuPDF marks text blocks with block_type=0.
        block_type = 0
        if len(block) > 6:
            try:
                block_type = int(block[6])
            except (TypeError, ValueError):
                block_type = 0

        if block_type != 0:
            continue

        normalized_lines = [_normalize_text_line(line) for line in text.splitlines()]
        normalized_text = "\n".join(line for line in normalized_lines if line).strip()
        if not normalized_text:
            continue

        sections.append((y0, x0, normalized_text))

    if settings.pdf_extract_tables:
        try:
            finder = page.find_tables()
            tables = getattr(finder, "tables", []) if finder else []
        except Exception:
            tables = []

        for table_index, table in enumerate(tables, start=1):
            markdown_table = ""

            to_markdown = getattr(table, "to_markdown", None)
            if callable(to_markdown):
                try:
                    markdown_table = str(to_markdown() or "").strip()
                except Exception:
                    markdown_table = ""

            if not markdown_table:
                extract_rows = getattr(table, "extract", None)
                if callable(extract_rows):
                    try:
                        rows = extract_rows() or []
                    except Exception:
                        rows = []
                    markdown_table = _table_to_markdown(rows)

            if not markdown_table:
                continue

            bbox = getattr(table, "bbox", None) or (0.0, 0.0, 0.0, 0.0)
            x0 = float(bbox[0]) if len(bbox) > 0 else 0.0
            y0 = float(bbox[1]) if len(bbox) > 1 else 0.0
            sections.append((y0, x0, f"[TABLE {table_index}]\n{markdown_table}"))

    sections.sort(key=lambda item: (round(item[0], 2), round(item[1], 2)))
    return "\n\n".join(item[2] for item in sections).strip()


def _extract_text_from_openai_content(content: Any) -> str:
    if content is None:
        return ""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and item.get("text"):
                    parts.append(str(item.get("text", "")).strip())
                continue

            text_part = getattr(item, "text", None)
            if text_part:
                parts.append(str(text_part).strip())

        return "\n".join(part for part in parts if part).strip()

    return str(content).strip()


def _bbox_xyxy_to_xywh(bbox: Any) -> list[float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None

    try:
        x0, y0, x1, y1 = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None

    width = max(x1 - x0, 0.0)
    height = max(y1 - y0, 0.0)
    if width <= 0 or height <= 0:
        return None

    return [x0, y0, width, height]


def _build_document_asset_url(file_id: str) -> str:
    clean_file_id = (file_id or "").strip()
    if not clean_file_id:
        return ""

    endpoint = settings.appwrite_endpoint.rstrip("/")
    return (
        f"{endpoint}/storage/buckets/{settings.appwrite_document_assets_bucket_id}/files/"
        f"{clean_file_id}/view?project={settings.appwrite_project_id}"
    )


def _extract_figure_blocks(page: Any) -> list[dict[str, Any]]:
    try:
        page_dict = page.get_text("dict") or {}
    except Exception:
        page_dict = {}

    blocks = page_dict.get("blocks", []) if isinstance(page_dict, dict) else []
    if not isinstance(blocks, list):
        return []

    page_area = max(float(page.rect.width * page.rect.height), 1.0)
    min_area_ratio = max(float(settings.pdf_figure_min_block_area_ratio), 0.0)

    figures: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if int(block.get("type", -1)) != 1:
            continue

        bbox_xyxy = block.get("bbox")
        bbox_xywh = _bbox_xyxy_to_xywh(bbox_xyxy)
        if not bbox_xywh:
            continue

        width = bbox_xywh[2]
        height = bbox_xywh[3]
        area_ratio = (width * height) / page_area
        if area_ratio < min_area_ratio:
            continue

        figures.append(
            {
                "bbox_xyxy": [float(v) for v in bbox_xyxy],
                "bbox_xywh": bbox_xywh,
            }
        )

    figures.sort(
        key=lambda item: (
            round(float(item["bbox_xyxy"][1]), 2),
            round(float(item["bbox_xyxy"][0]), 2),
        )
    )
    return figures


def _render_figure_crop_png(page: Any, bbox_xyxy: list[float]) -> bytes:
    if len(bbox_xyxy) != 4:
        return b""

    dpi = max(int(settings.pdf_figure_render_dpi), 72)
    scale = dpi / 72.0

    try:
        clip = fitz.Rect(
            float(bbox_xyxy[0]),
            float(bbox_xyxy[1]),
            float(bbox_xyxy[2]),
            float(bbox_xyxy[3]),
        )
        pixmap = page.get_pixmap(
            matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False
        )
        return pixmap.tobytes("png")
    except Exception:
        return b""


def _caption_figure_with_openrouter(
    image_bytes: bytes,
    page_number: int,
    figure_index: int,
) -> str:
    model_id = (settings.pdf_figure_caption_model or "").strip()
    if not model_id or not image_bytes:
        return ""

    if not settings.openrouter_api_key:
        return ""

    image_b64 = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:image/png;base64,{image_b64}"

    prompt = (
        "Describe this textbook figure in one precise sentence. "
        "Focus on what the diagram or chart conveys for studying. "
        "Do not include extra preamble."
    )

    try:
        client = _get_openrouter_vision_client()
        response = client.chat.completions.create(
            model=model_id,
            temperature=0,
            max_tokens=140,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        )
    except Exception as exc:
        logger.warning(
            "Figure caption request failed for page=%s figure=%s: %s",
            page_number,
            figure_index,
            exc,
        )
        return ""

    if not response.choices:
        return ""

    caption = _normalize_text_line(
        _extract_text_from_openai_content(response.choices[0].message.content)
    )
    if len(caption) > 280:
        caption = caption[:277].rstrip() + "..."
    return caption


def _upload_figure_asset(
    storage: Storage,
    document_id: str,
    page_number: int,
    figure_index: int,
    image_bytes: bytes,
) -> str:
    if not image_bytes:
        return ""

    filename = f"{document_id}-p{page_number}-f{figure_index}.png"
    uploaded = storage.create_file(
        bucket_id=settings.appwrite_document_assets_bucket_id,
        file_id=ID.unique(),
        file=InputFile.from_bytes(image_bytes, filename),
    )

    uploaded_dict = uploaded.to_dict() if hasattr(uploaded, "to_dict") else uploaded
    if isinstance(uploaded_dict, dict):
        file_id = uploaded_dict.get("$id") or uploaded_dict.get("id")
        if isinstance(file_id, str) and file_id.strip():
            return file_id.strip()

    return ""


def _create_figure_record(
    db: TablesDB,
    document_id: str,
    file_id: str,
    page_number: int,
    caption: str,
    bbox_xywh: list[float],
) -> str:
    row_id = ID.unique()
    bbox_csv = ",".join(f"{v:.2f}" for v in bbox_xywh)

    attempts = [
        {
            "document_id": document_id,
            "file_id": file_id,
            "page_number": page_number,
            "caption": caption,
            "bbox": bbox_csv,
        },
        {
            "file_id": file_id,
            "page_number": page_number,
            "caption": caption,
        },
    ]

    for payload in attempts:
        try:
            db.create_row(
                database_id=settings.appwrite_db_id,
                table_id=settings.appwrite_figures_collection_id,
                row_id=row_id,
                data=payload,
            )
            return row_id
        except Exception:
            continue

    return ""


def _index_page_figures(
    document_id: str,
    page: Any,
    page_number: int,
    db: TablesDB | None,
    storage: Storage | None,
    remaining_budget: int,
    figure_index_enabled: bool,
) -> tuple[list[dict[str, Any]], int]:
    if not figure_index_enabled:
        return [], 0
    if remaining_budget <= 0:
        return [], 0
    if db is None or storage is None:
        return [], 0

    figure_blocks = _extract_figure_blocks(page)
    if not figure_blocks:
        return [], 0

    per_page_limit = max(int(settings.pdf_max_figures_per_page), 1)
    target_count = min(len(figure_blocks), per_page_limit, remaining_budget)

    records: list[dict[str, Any]] = []
    used = 0

    for figure_index, figure in enumerate(figure_blocks[:target_count], start=1):
        bbox_xyxy = figure.get("bbox_xyxy") or []
        bbox_xywh = figure.get("bbox_xywh") or []
        if len(bbox_xyxy) != 4 or len(bbox_xywh) != 4:
            continue

        image_bytes = _render_figure_crop_png(page, bbox_xyxy)
        if not image_bytes:
            continue

        file_id = ""
        try:
            file_id = _upload_figure_asset(
                storage,
                document_id,
                page_number,
                figure_index,
                image_bytes,
            )
        except Exception as exc:
            logger.warning(
                "Figure asset upload failed for doc=%s page=%s figure=%s: %s",
                document_id,
                page_number,
                figure_index,
                exc,
            )

        caption = _caption_figure_with_openrouter(
            image_bytes,
            page_number,
            figure_index,
        )
        if not caption:
            caption = (
                f"Figure extracted from page {page_number}. "
                "Visual details are present but auto-captioning was unavailable."
            )

        figure_row_id = ""
        if file_id:
            try:
                figure_row_id = _create_figure_record(
                    db,
                    document_id,
                    file_id,
                    page_number,
                    caption,
                    [float(v) for v in bbox_xywh],
                )
            except Exception as exc:
                logger.warning(
                    "Figure metadata persistence failed for doc=%s page=%s: %s",
                    document_id,
                    page_number,
                    exc,
                )

        figure_id = (
            figure_row_id or file_id or f"{document_id}:p{page_number}:f{figure_index}"
        )
        records.append(
            {
                "text": f"[FIGURE] Page {page_number}: {caption}",
                "page_number": page_number,
                "source": "figure",
                "is_figure": True,
                "figure_id": figure_id,
                "figure_file_id": file_id,
                "bbox": [float(v) for v in bbox_xywh],
            }
        )
        used += 1

    return records, used


def _get_openrouter_vision_client() -> OpenAI:
    global _openrouter_vision_client
    if _openrouter_vision_client is None:
        if not settings.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY is required for vision extraction")
        _openrouter_vision_client = OpenAI(
            api_key=settings.openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
            timeout=settings.pdf_ocr_timeout_seconds,
        )
    return _openrouter_vision_client


def _ocr_page_with_openrouter(page: Any, page_number: int) -> str:
    model_id = (settings.pdf_ocr_model or "").strip()
    if not model_id:
        return ""

    dpi = max(int(settings.pdf_ocr_render_dpi), 72)
    scale = dpi / 72.0

    try:
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        image_bytes = pixmap.tobytes("png")
    except Exception as exc:
        logger.warning("Failed rendering page %s for OCR: %s", page_number, exc)
        return ""

    image_b64 = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:image/png;base64,{image_b64}"

    prompt = (
        "Extract all readable text from this PDF page. Preserve headings, lists, and "
        "table structure whenever possible. Return plain text plus markdown tables. "
        "Do not add explanations or hallucinated content."
    )

    try:
        client = _get_openrouter_vision_client()
        response = client.chat.completions.create(
            model=model_id,
            temperature=0,
            max_tokens=2400,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        )
    except Exception as exc:
        logger.warning("OCR request failed for page %s: %s", page_number, exc)
        return ""

    if not response.choices:
        return ""

    content = response.choices[0].message.content
    return _extract_text_from_openai_content(content)


def _build_page_aware_chunks(
    pdf_bytes: bytes,
    *,
    document_id: str | None = None,
    db: TablesDB | None = None,
    storage: Storage | None = None,
    processing_profile: str | None = None,
    quality_mode: str | None = None,
    user_id: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    # Phase B: try Azure Document Intelligence first (tables + paragraphs + page numbers).
    # Profile is passed through so handwritten/scanned uploads use prebuilt-read
    # with ocrHighResolution instead of prebuilt-layout — see azure_ocr.py.
    from app.pdf.azure_ocr import extract_layout as _azure_extract
    normalized_profile = _normalize_processing_profile(processing_profile)
    azure_pages = _azure_extract(pdf_bytes, processing_profile=normalized_profile)
    if azure_pages is not None:
        # ── VLM rescue cascade (Fix 7-bis) ───────────────────────────────
        # azure_pages may already carry needs_rescue=True on weak pages.
        # Run cascade synchronously via asyncio.run (we're in a threadpool
        # worker called via asyncio.to_thread — no outer loop collision).
        _qmode = (quality_mode or os.environ.get("VLM_RESCUE_DEFAULT_QUALITY_MODE", "standard")).strip().lower()
        _uid = user_id or "system"
        pages_needing_rescue = sum(1 for p in azure_pages if p.get("needs_rescue"))

        if pages_needing_rescue > 0 and _qmode != "azure_only":
            logger.info(
                "[ocr_summary] VLM cascade starting: %d/%d pages need rescue "
                "(mode=%s, doc=%s)",
                pages_needing_rescue, len(azure_pages), _qmode, document_id,
            )
            import asyncio as _asyncio
            from app.pdf.vlm_cascade import (
                run_vlm_rescue_for_pdf as _run_cascade,
                _stamp_azure_only as _stamp_fallback,
            )
            # Defensive: any cascade failure must NOT take down the whole PDF.
            # We keep Azure text on every page if something blows up — the
            # user still gets searchable content, just possibly weaker on
            # handwritten pages. Spec §2 constraint: billing/OCR-rescue must
            # never break the primary ingest path.
            try:
                try:
                    azure_pages = _asyncio.run(_run_cascade(azure_pages, _qmode, _uid))
                except RuntimeError:
                    # Already inside an event loop (shouldn't happen in to_thread,
                    # but handle gracefully).
                    import concurrent.futures as _cf
                    with _cf.ThreadPoolExecutor(max_workers=1) as _ex:
                        azure_pages = _ex.submit(
                            lambda: _asyncio.run(_run_cascade(azure_pages, _qmode, _uid))
                        ).result()
            except Exception as _cascade_exc:
                logger.error(
                    "VLM cascade failed (doc=%s, mode=%s); falling back to Azure-only text: %s",
                    document_id, _qmode, _cascade_exc,
                )
                _stamp_fallback(azure_pages)
        else:
            # No rescue needed — stamp everything azure-final
            from app.pdf.vlm_cascade import _stamp_azure_only as _stamp
            _stamp(azure_pages)

        # ── Build chunk records from (possibly rescued) page text ─────────
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.pdf_chunk_size,
            chunk_overlap=settings.pdf_chunk_overlap,
            length_function=len,
        )
        chunk_records: list[dict[str, Any]] = []
        page_count = max((p["page_number"] for p in azure_pages), default=1)

        # Tally per-layer counts for ocr_summary log
        layer_counts: dict[str, int] = {}
        for page_data in azure_pages:
            layer = page_data.get("final_ocr_layer", "azure")
            layer_counts[layer] = layer_counts.get(layer, 0) + 1

        for page_data in azure_pages:
            page_text = page_data.get("text", "")
            page_num  = page_data["page_number"]
            page_source = page_data.get("source", "azure_layout")
            final_layer = page_data.get("final_ocr_layer", "azure")
            cascade_trail = page_data.get("cascade_trail", [])
            all_uncertain = page_data.get("all_layers_uncertain", False)

            if page_source == final_layer or final_layer != "azure":
                page_source = f"azure+{final_layer}" if final_layer != "azure" else page_source

            sub_chunks = splitter.split_text(page_text)
            for sub in sub_chunks:
                if not sub.strip():
                    continue
                chunk_records.append({
                    "text":                 sub,
                    "page_number":          page_num,
                    "chunk_index":          len(chunk_records),
                    "document_id":          document_id or "",
                    "source":               page_source,
                    "is_figure":            False,
                    "processing_profile":   normalized_profile,
                    # Cascade metadata — propagated from page to every derived chunk
                    "final_ocr_layer":      final_layer,
                    "cascade_trail":        cascade_trail,
                    "all_layers_uncertain": all_uncertain,
                })

        logger.info(
            "[ocr_summary] doc=%s profile=%s quality=%s pages=%d "
            "by_layer=%s chunks=%d",
            document_id, normalized_profile, _qmode, page_count,
            ",".join(f"{k}:{v}" for k, v in sorted(layer_counts.items())),
            len(chunk_records),
        )
        return chunk_records, page_count

    # Fallback: PyMuPDF text extraction path (pre-Phase B).
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        page_count = doc.page_count
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.pdf_chunk_size,
            chunk_overlap=settings.pdf_chunk_overlap,
            length_function=len,
        )

        chunk_records: list[dict[str, Any]] = []
        chunk_index = 0
        controls = _resolve_processing_controls(processing_profile)
        selected_profile = str(controls["profile"])
        min_chars = int(controls["ocr_min_chars_per_page"])
        ocr_enabled = bool(controls["ocr_enabled"])
        ocr_pages_left = int(controls["ocr_max_pages_per_document"])
        figure_index_enabled = bool(controls["figure_index_enabled"])
        figure_budget = int(controls["max_figures_per_document"])

        logger.info(
            "PDF processing profile resolved: profile=%s ocr=%s ocr_pages=%s figures=%s figure_budget=%s",
            selected_profile,
            ocr_enabled,
            ocr_pages_left,
            figure_index_enabled,
            figure_budget,
        )

        if ocr_enabled and not settings.openrouter_api_key:
            logger.warning(
                "PDF OCR fallback is enabled, but OPENROUTER_API_KEY is missing. OCR will be skipped."
            )
            ocr_enabled = False

        if figure_index_enabled and not settings.openrouter_api_key:
            logger.warning(
                "PDF figure indexing is enabled, but OPENROUTER_API_KEY is missing. "
                "Figure captions will use fallback text."
            )

        for page_number, page in enumerate(doc, start=1):
            page_text = _extract_page_layout_text(page)
            source = "layout"

            if not page_text:
                page_text = (page.get_text() or "").strip()
                source = "plain"

            should_ocr = (
                ocr_enabled and ocr_pages_left > 0 and len(page_text) < min_chars
            )
            if should_ocr:
                ocr_text = _ocr_page_with_openrouter(page, page_number).strip()
                ocr_pages_left -= 1
                if ocr_text:
                    if page_text:
                        page_text = f"{page_text}\n\n[OCR Fallback]\n{ocr_text}".strip()
                        source = f"{source}+ocr"
                    else:
                        page_text = ocr_text
                        source = "ocr"

            if page_text:
                for chunk in splitter.split_text(page_text):
                    text = chunk.strip()
                    if not text:
                        continue

                    chunk_records.append(
                        {
                            "chunk_index": chunk_index,
                            "page_number": page_number,
                            "text": text,
                            "source": source,
                            "processing_profile": selected_profile,
                        }
                    )
                    chunk_index += 1

            if document_id and figure_index_enabled and figure_budget > 0:
                figure_records, used = _index_page_figures(
                    document_id,
                    page,
                    page_number,
                    db,
                    storage,
                    figure_budget,
                    figure_index_enabled=figure_index_enabled,
                )
                figure_budget = max(figure_budget - used, 0)

                for figure_record in figure_records:
                    figure_record["chunk_index"] = chunk_index
                    chunk_records.append(figure_record)
                    chunk_index += 1

        return chunk_records, page_count
    finally:
        doc.close()


def _safe_update_document_status(
    db: TablesDB,
    document_id: str,
    data: dict[str, Any],
    optional_keys: tuple[str, ...] = (),
) -> None:
    """Update Appwrite document while tolerating optional fields missing from schema."""
    try:
        db.update_row(
            database_id=settings.appwrite_db_id,
            table_id=settings.appwrite_documents_collection_id,
            row_id=document_id,
            data=data,
        )
        return
    except Exception:
        if not optional_keys:
            raise

    reduced = dict(data)
    removed_any = False
    for key in optional_keys:
        if key in reduced:
            removed_any = True
            reduced.pop(key)

    if not removed_any:
        raise

    db.update_row(
        database_id=settings.appwrite_db_id,
        table_id=settings.appwrite_documents_collection_id,
        row_id=document_id,
        data=reduced,
    )


async def process_pdf(
    document_id: str,
    storage_file_id: str,
    processing_profile: str | None = None,
    user_id: str | None = None,
    quality_mode: str | None = None,
) -> int:
    db, storage = _get_clients()
    normalized_profile = _normalize_processing_profile(processing_profile)
    try:
        pdf_bytes = storage.get_file_download(
            bucket_id=settings.appwrite_pdf_bucket_id,
            file_id=storage_file_id,
        )

        # _build_page_aware_chunks is a long sync function (Azure SDK + PyMuPDF
        # + OpenRouter fallback). Calling it directly from this async path
        # blocks the entire uvicorn event loop for the full duration of an
        # OCR run, which makes /health and every other endpoint unresponsive
        # until indexing finishes. Push it to the threadpool.
        #
        # The docint_context wrapper attaches user_id + source_id (document_id)
        # to the cost log emitted inside azure_ocr.extract_with_azure. We
        # propagate it across the to_thread boundary via contextvars (they're
        # copied automatically into worker threads).
        from app.pdf.azure_ocr import docint_context
        with docint_context(user_id=user_id, source_id=document_id):
            chunk_records, page_count = await asyncio.to_thread(
                _build_page_aware_chunks,
                pdf_bytes,
                document_id=document_id,
                db=db,
                storage=storage,
                processing_profile=normalized_profile,
                quality_mode=quality_mode,
                user_id=user_id,
            )
        chunk_count = len(chunk_records)
        figure_count = sum(1 for record in chunk_records if record.get("is_figure"))
        if chunk_count == 0:
            raise ValueError(
                "No extractable text found in this PDF. If this is scanned, enable PDF_ENABLE_OCR_FALLBACK and configure OPENROUTER_API_KEY."
            )

        # Same pattern for embeddings — attach user_id + ingest task_type so
        # the per-chunk embed call shows up under this user's monthly tab.
        from app.pdf.embeddings import embed_context
        with embed_context(
            user_id=user_id,
            task_type="embedding:ingest",
            conversation_id=document_id,
        ):
            embeddings = _embed_texts(
                [str(record["text"]) for record in chunk_records]
            ).tolist()

        backend = _selected_backend()
        if backend == "qdrant":
            from app.pdf.vector_store import upsert_qdrant
            await asyncio.to_thread(upsert_qdrant, document_id, embeddings, chunk_records)
        elif backend == "astra":
            _upsert_astra(document_id, embeddings, chunk_records)
        else:
            raise ValueError(f"VECTOR_BACKEND={backend} not supported for indexing.")

        _safe_update_document_status(
            db,
            document_id,
            {
                "status": "ready",
                "chunk_count": chunk_count,
                "page_count": page_count,
                "vector_backend": backend,
                "has_vision_index": figure_count > 0,
                "figure_count": figure_count,
                "processing_profile": normalized_profile,
            },
            optional_keys=(
                "vector_backend",
                "page_count",
                "has_vision_index",
                "figure_count",
                "processing_profile",
            ),
        )
        return chunk_count
    except Exception as exc:
        error_message = str(exc)[:400]
        try:
            _safe_update_document_status(
                db,
                document_id,
                {
                    "status": "error",
                    "chunk_count": 0,
                    "error_message": error_message,
                    "processing_profile": normalized_profile,
                },
                optional_keys=("error_message", "processing_profile"),
            )
        except Exception:
            _safe_update_document_status(
                db,
                document_id,
                {
                    "status": "error",
                    "chunk_count": 0,
                    "processing_profile": normalized_profile,
                },
                optional_keys=("processing_profile",),
            )
        raise


async def get_rag_context(
    document_id: str,
    query: str,
    k: int = 5,
    page_number: int | None = None,
    figure_only: bool = False,
    *,
    user_id: str | None = None,
    conversation_id: str | None = None,
) -> str:
    # Embedding libs (SentenceTransformer + httpx.Client for remote providers) are sync.
    # Run them in a worker thread so the FastAPI event loop is not blocked.
    # embed_context tags the Azure-embed cost log with the calling user.
    from app.pdf.embeddings import embed_context
    with embed_context(
        user_id=user_id,
        task_type="embedding:query",
        conversation_id=conversation_id,
    ):
        embedded = await asyncio.to_thread(_embed_texts, [query])
    query_vec = embedded[0].tolist()

    backend = _selected_backend()
    if backend == "qdrant":
        from app.pdf.vector_store import search_qdrant
        top_rows = await asyncio.to_thread(
            search_qdrant,
            query_vec,
            [document_id],
            k,
            page_number,
            figure_only,
        )
    elif backend == "astra":
        top_rows = await asyncio.to_thread(
            _search_astra_rows,
            document_id,
            query_vec,
            k,
            page_number,
            figure_only,
        )
    else:
        raise ValueError(f"VECTOR_BACKEND={backend} not supported for search.")

    top_rows = [row for row in top_rows if row.get("text")]
    return "\n\n---\n\n".join(
        _format_context_entry(row, i + 1) for i, row in enumerate(top_rows)
    )


async def get_rag_context_for_documents(
    document_ids: list[str],
    query: str,
    k: int = 8,
    page_number: int | None = None,
    figure_only: bool = False,
    *,
    user_id: str | None = None,
    conversation_id: str | None = None,
) -> str:
    """Build a single study context from multiple documents in scope."""
    clean_doc_ids: list[str] = []
    seen: set[str] = set()
    for doc_id in document_ids:
        normalized = (doc_id or "").strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        clean_doc_ids.append(normalized)

    if not clean_doc_ids:
        return ""

    from app.pdf.embeddings import embed_context
    with embed_context(
        user_id=user_id,
        task_type="embedding:query",
        conversation_id=conversation_id,
    ):
        embedded = await asyncio.to_thread(_embed_texts, [query])
    query_vec = embedded[0].tolist()
    backend = _selected_backend()

    total_k = max(int(k), 1)
    doc_count = len(clean_doc_ids)
    per_doc_k = max(total_k // max(doc_count, 1), 1)

    sections: list[str] = []

    if backend == "qdrant":
        # Qdrant can filter by multiple doc IDs in one query — more efficient
        from app.pdf.vector_store import search_qdrant
        rows = await asyncio.to_thread(
            search_qdrant, query_vec, clean_doc_ids, total_k, page_number, figure_only
        )
        rows = [row for row in rows if row.get("text")]
        if rows:
            sections.append("\n\n---\n\n".join(
                _format_context_entry(row, i + 1) for i, row in enumerate(rows)
            ))
    elif backend == "astra":
        for idx, document_id in enumerate(clean_doc_ids):
            rows = await asyncio.to_thread(
                _search_astra_rows,
                document_id,
                query_vec,
                per_doc_k,
                page_number,
                figure_only,
            )
            rows = [row for row in rows if row.get("text")]
            if not rows:
                continue

            section_body = "\n\n---\n\n".join(
                _format_context_entry(row, i + 1) for i, row in enumerate(rows)
            )
            title = f"[Document {idx + 1} | {document_id}]"
            if isinstance(page_number, int) and page_number > 0:
                title = (
                    f"[Document {idx + 1} | {document_id} | Requested Page {page_number}]"
                )
            if figure_only:
                title = f"{title[:-1]} | Figure Focus]" if title.endswith("]") else title

            sections.append(f"{title}\n\n{section_body}")

    return "\n\n====\n\n".join(sections)


async def get_document_overview_context(
    document_ids: list[str], chunks_per_doc: int = 2
) -> str:
    """Return deterministic starter chunks per selected document.

    This is used as a fallback when query-based vector retrieval returns no hits,
    so Study mode can still answer from selected documents.
    """
    clean_doc_ids: list[str] = []
    seen: set[str] = set()
    for doc_id in document_ids:
        normalized = (doc_id or "").strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        clean_doc_ids.append(normalized)

    if not clean_doc_ids:
        return ""

    backend = _selected_backend()
    limit = max(int(chunks_per_doc), 1)

    sections: list[str] = []
    for idx, document_id in enumerate(clean_doc_ids):
        # Backend-aware "first N chunks per document" retrieval. Used as the
        # fallback when vector search returns no hits, so the model still has
        # SOME context to answer from.
        parsed_rows: list[dict[str, Any]] = []
        if backend == "qdrant":
            from app.pdf.vector_store import _get_qdrant
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            try:
                client = _get_qdrant()
                hits, _ = client.scroll(
                    collection_name=settings.qdrant_pdf_collection,
                    scroll_filter=Filter(
                        must=[
                            FieldCondition(
                                key="document_id",
                                match=MatchValue(value=document_id),
                            )
                        ]
                    ),
                    limit=limit,
                    with_payload=True,
                )
                # Sort by chunk_index since Qdrant scroll order isn't guaranteed.
                hit_rows = [
                    {
                        "document_id": h.payload.get("document_id", ""),
                        "text": h.payload.get("text", ""),
                        "page_number": h.payload.get("page_number", 1),
                        "chunk_index": h.payload.get("chunk_index", 0),
                        "source": h.payload.get("source", ""),
                        "is_figure": h.payload.get("is_figure", False),
                    }
                    for h in hits
                ]
                hit_rows.sort(key=lambda r: r.get("chunk_index", 0))
                parsed_rows = hit_rows[:limit]
            except Exception as exc:
                logger.warning(
                    "Qdrant overview scroll failed for doc %s: %s", document_id, exc
                )
                continue
        elif backend == "astra":
            collection = _get_astra_collection()
            rows = list(
                collection.find(
                    {"document_id": document_id},
                    sort={"chunk_index": 1},
                    limit=limit,
                )
            )
            parsed_rows = [
                parsed for parsed in (_parse_chunk_row(row) for row in rows) if parsed
            ]
        else:
            logger.warning(
                "get_document_overview_context: unsupported backend %r", backend
            )
            continue

        if not parsed_rows:
            continue

        section_body = "\n\n---\n\n".join(
            _format_context_entry(row, i + 1) for i, row in enumerate(parsed_rows)
        )
        sections.append(f"[Document {idx + 1} | {document_id}]\n\n{section_body}")

    return "\n\n====\n\n".join(sections)


async def delete_pdf_document(
    document_id: str, storage_file_id: str | None = None
) -> None:
    """Delete PDF artifacts from Astra vectors, storage, and Appwrite documents table."""
    db, storage = _get_clients()

    # Best-effort figure metadata + asset cleanup.
    try:
        figure_rows_result = db.list_rows(
            database_id=settings.appwrite_db_id,
            table_id=settings.appwrite_figures_collection_id,
            queries=[
                Query.equal("document_id", document_id),
                Query.limit(200),
            ],
        )
        figure_rows = getattr(figure_rows_result, "rows", [])
        for row in figure_rows:
            row_dict = row.to_dict() if hasattr(row, "to_dict") else row
            if not isinstance(row_dict, dict):
                continue

            inner = row_dict.get("data", {})
            if not isinstance(inner, dict):
                inner = {}

            file_id = row_dict.get("file_id") or inner.get("file_id")
            if isinstance(file_id, str) and file_id.strip():
                try:
                    storage.delete_file(
                        bucket_id=settings.appwrite_document_assets_bucket_id,
                        file_id=file_id.strip(),
                    )
                except Exception:
                    pass

            row_id = row_dict.get("$id") or row_dict.get("id")
            if isinstance(row_id, str) and row_id.strip():
                try:
                    db.delete_row(
                        database_id=settings.appwrite_db_id,
                        table_id=settings.appwrite_figures_collection_id,
                        row_id=row_id.strip(),
                    )
                except Exception:
                    pass
    except Exception:
        pass

    # Best-effort vector cleanup.
    try:
        collection = _get_astra_collection()
        collection.delete_many({"document_id": document_id})
    except Exception:
        pass

    # Best-effort storage cleanup.
    if storage_file_id:
        try:
            storage.delete_file(
                bucket_id=settings.appwrite_pdf_bucket_id,
                file_id=storage_file_id,
            )
        except Exception:
            pass

    db.delete_row(
        database_id=settings.appwrite_db_id,
        table_id=settings.appwrite_documents_collection_id,
        row_id=document_id,
    )
