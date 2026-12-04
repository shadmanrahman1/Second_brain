import asyncio
from pathlib import Path
from typing import Optional

from appwrite.client import Client
from appwrite.services.tables_db import TablesDB
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
)
from fastapi.responses import FileResponse, Response

from app.auth import get_optional_user_id
from app.config import settings
from app.pdf.ingestion import (
    delete_local_document,
    get_local_document,
    ingest_local_bytes,
    list_local_documents,
    register_upload,
    run_ingestion_job_sync,
)
from app.pdf.reader import render_crop_png, render_page_png
from app.pdf.schemas import (
    PDFDeleteRequest,
    PDFDeleteResponse,
    PDFProcessRequest,
    PDFProcessResponse,
    PDFReprocessRequest,
)
from app.pdf.service import (
    _safe_update_document_status,
    delete_pdf_document,
    process_pdf,
)

router = APIRouter()

_ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _appwrite_enabled() -> bool:
    p = (settings.appwrite_project_id or "").strip().lower()
    k = (settings.appwrite_api_key or "").strip().lower()
    return bool(p and k and "your_" not in p and "your_" not in k)


def _get_db() -> TablesDB:
    client = Client()
    client.set_endpoint(settings.appwrite_endpoint)
    client.set_project(settings.appwrite_project_id)
    client.set_key(settings.appwrite_api_key)
    return TablesDB(client)


async def _run_processing(
    document_id: str,
    storage_file_id: str,
    processing_profile: str,
    user_id: str | None = None,
    quality_mode: str | None = None,
):
    db = _get_db()
    try:
        await process_pdf(
            document_id,
            storage_file_id,
            processing_profile=processing_profile,
            user_id=user_id,
            quality_mode=quality_mode,
        )
    except Exception as e:
        import traceback

        traceback.print_exc()
        error_message = str(e)[:400]
        try:
            _safe_update_document_status(
                db,
                document_id,
                {"status": "error", "error_message": error_message},
                optional_keys=("error_message",),
            )
        except Exception:
            _safe_update_document_status(db, document_id, {"status": "error"})


@router.post("/upload")
async def upload_local_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    project_id: str = Form(default="__no_project__"),
    processing_profile: str = Form(default="auto"),
    quality_mode: str = Form(default="standard"),
    privacy_mode: str = Form(default="local_default"),
    supersedes_doc_id: Optional[str] = Form(default=None),
    background: bool = Form(default=False),
    user_id: str | None = Depends(get_optional_user_id),
):
    """Local-first upload for PDFs and images with dedup, versioning, and FTS5 indexing."""
    filename = Path(file.filename or "document.pdf").name
    ext = Path(filename).suffix.lower()
    if ext not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            f"Unsupported file type {ext!r}. Supported: {', '.join(sorted(_ALLOWED_EXTENSIONS))}",
        )
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(400, "Uploaded file is empty.")

    uid = user_id or "local-user"
    if background:
        reg = register_upload(
            raw_bytes,
            filename=filename,
            project_id=project_id,
            user_id=uid,
            processing_profile=processing_profile,
            quality_mode=quality_mode,
            privacy_mode=privacy_mode,
            supersedes_doc_id=supersedes_doc_id,
        )
        if not reg["deduplicated"] and reg["job_id"]:
            background_tasks.add_task(
                run_ingestion_job_sync,
                reg["document"]["id"],
                reg["job_id"],
                index_vectors=False,
            )
        return {
            "document": reg["document"],
            "deduplicated": reg["deduplicated"],
            "job_id": reg["job_id"],
        }

    result = await ingest_local_bytes(
        raw_bytes,
        filename=filename,
        project_id=project_id,
        user_id=uid,
        processing_profile=processing_profile,
        quality_mode=quality_mode,
        privacy_mode=privacy_mode,
        supersedes_doc_id=supersedes_doc_id,
        run_sync=True,
        index_vectors=False,
    )
    return result


@router.get("/documents")
async def list_documents_endpoint(
    project_id: Optional[str] = None,
    include_superseded: bool = True,
):
    docs = list_local_documents(project_id=project_id, include_superseded=include_superseded)
    return {"documents": docs}


@router.get("/documents/{document_id}")
async def get_document_detail(document_id: str):
    doc = get_local_document(document_id)
    if not doc:
        raise HTTPException(404, f"Document not found: {document_id}")
    return doc


@router.get("/documents/{document_id}/file")
async def get_document_file(document_id: str):
    doc = get_local_document(document_id)
    if not doc or not doc.get("local_path") or not Path(doc["local_path"]).exists():
        raise HTTPException(404, "Original document file not found locally.")
    return FileResponse(
        path=doc["local_path"],
        media_type=doc.get("mime_type") or "application/pdf",
        filename=doc.get("filename") or "document.pdf",
    )


@router.get("/documents/{document_id}/page/{page_index}/image")
async def get_document_page_image(
    document_id: str,
    page_index: int,
    dpi: int = 150,
):
    doc = get_local_document(document_id)
    if not doc or not doc.get("local_path") or not Path(doc["local_path"]).exists():
        raise HTTPException(404, "Document file not found locally.")
    if page_index < 1 or (doc.get("page_count") and page_index > int(doc["page_count"])):
        raise HTTPException(404, f"Page {page_index} out of range.")
    png = await asyncio.to_thread(
        render_page_png,
        doc["local_path"],
        doc["content_hash"],
        page_index,
        dpi,
    )
    return Response(
        content=png,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/documents/{document_id}/crop")
async def get_document_crop_image(
    document_id: str,
    page: int,
    bbox: str,
    dpi: int = 180,
):
    doc = get_local_document(document_id)
    if not doc or not doc.get("local_path") or not Path(doc["local_path"]).exists():
        raise HTTPException(404, "Document file not found locally.")
    try:
        vals = [float(x.strip()) for x in bbox.split(",") if x.strip()]
        if len(vals) != 4:
            raise ValueError("Expected 4 comma-separated floats")
    except Exception as exc:
        raise HTTPException(400, f"Invalid bbox parameter: {exc}")
    png = await asyncio.to_thread(
        render_crop_png,
        doc["local_path"],
        doc["content_hash"],
        page,
        vals,
        dpi,
    )
    return Response(
        content=png,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.post("/documents/{document_id}/retry")
async def retry_document_ingestion(document_id: str):
    doc = get_local_document(document_id)
    if not doc:
        raise HTTPException(404, "Document not found.")
    updated = await asyncio.to_thread(run_ingestion_job_sync, document_id, None)
    return {"document": updated, "status": updated.get("status", "ready")}


@router.post("/process", response_model=PDFProcessResponse)
async def trigger_processing(
    req: PDFProcessRequest,
    background_tasks: BackgroundTasks,
    user_id: str | None = Depends(get_optional_user_id),
):
    """Trigger PDF vector processing as a background task (Appwrite flow)."""
    if not _appwrite_enabled():
        raise HTTPException(503, "Appwrite is not configured; use POST /pdf/upload for local documents.")
    db = _get_db()
    _safe_update_document_status(
        db,
        req.document_id,
        {
            "status": "processing",
            "processing_profile": req.processing_profile,
        },
        optional_keys=("processing_profile",),
    )

    background_tasks.add_task(
        _run_processing,
        req.document_id,
        req.storage_file_id,
        req.processing_profile,
        user_id,
        req.quality_mode,
    )

    return PDFProcessResponse(
        document_id=req.document_id,
        status="processing",
        message="PDF processing started. Poll Appwrite for status updates.",
    )


@router.post("/delete", response_model=PDFDeleteResponse)
async def delete_document(req: PDFDeleteRequest):
    delete_local_document(req.document_id)
    if _appwrite_enabled():
        try:
            await delete_pdf_document(req.document_id, req.storage_file_id)
        except Exception:
            pass
    return PDFDeleteResponse(document_id=req.document_id, status="deleted")


@router.post("/reprocess", response_model=PDFProcessResponse)
async def reprocess_document(
    req: PDFReprocessRequest,
    background_tasks: BackgroundTasks,
    user_id: str | None = Depends(get_optional_user_id),
):
    """Re-run ingestion for an existing document (local SQLite first, else Appwrite)."""
    local_doc = get_local_document(req.document_id)
    if local_doc:
        from app.storage.sqlite_store import get_connection, now_iso

        with get_connection() as conn:
            conn.execute(
                "UPDATE documents SET processing_profile = ?, quality_mode = ?, updated_at = ? WHERE id = ?",
                (req.processing_profile, req.quality_mode, now_iso(), req.document_id),
            )
        background_tasks.add_task(run_ingestion_job_sync, req.document_id, None)
        return PDFProcessResponse(
            document_id=req.document_id,
            status="processing",
            message=f"Re-processing local document with profile={req.processing_profile}.",
        )

    if not _appwrite_enabled():
        raise HTTPException(404, "Document not found locally and Appwrite is not configured.")

    db = _get_db()
    try:
        row = db.get_row(
            database_id=settings.appwrite_db_id,
            table_id=settings.appwrite_documents_collection_id,
            row_id=req.document_id,
        )
    except Exception as exc:
        raise HTTPException(404, f"Document not found: {exc}")

    row_dict = row.to_dict() if hasattr(row, "to_dict") else row
    if not isinstance(row_dict, dict):
        raise HTTPException(500, "Unexpected Appwrite row shape")

    inner = row_dict.get("data") if isinstance(row_dict.get("data"), dict) else {}
    storage_file_id = (
        row_dict.get("storage_file_id")
        or inner.get("storage_file_id")
        or row_dict.get("file_id")
        or inner.get("file_id")
        or row_dict.get("storage_id")
        or inner.get("storage_id")
    )
    if not isinstance(storage_file_id, str) or not storage_file_id.strip():
        raise HTTPException(
            422,
            "Document has no storage_file_id — cannot re-process. Re-upload instead.",
        )

    _safe_update_document_status(
        db,
        req.document_id,
        {"status": "processing", "processing_profile": req.processing_profile},
        optional_keys=("processing_profile",),
    )

    background_tasks.add_task(
        _run_processing,
        req.document_id,
        storage_file_id.strip(),
        req.processing_profile,
        user_id,
        req.quality_mode,
    )

    return PDFProcessResponse(
        document_id=req.document_id,
        status="processing",
        message=f"Re-processing with profile={req.processing_profile}.",
    )
