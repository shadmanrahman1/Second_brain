from pydantic import BaseModel
from typing import Literal


PDFProcessingProfile = Literal[
    "auto",
    "text",
    "scanned",
    "handwritten",
    "visual",
]


OCRQualityMode = Literal["free_only", "standard", "frontier", "azure_only"]


class PDFProcessRequest(BaseModel):
    document_id: str  # Appwrite documents collection ID
    storage_file_id: str  # Appwrite storage file ID
    processing_profile: PDFProcessingProfile = "auto"
    quality_mode: OCRQualityMode = "standard"  # VLM rescue cascade quality


class PDFProcessResponse(BaseModel):
    document_id: str
    status: Literal["processing", "ready", "error"]
    chunk_count: int = 0
    message: str = ""


class PDFDeleteRequest(BaseModel):
    document_id: str
    storage_file_id: str | None = None


class PDFDeleteResponse(BaseModel):
    document_id: str
    status: Literal["deleted"]
    message: str = "Document deleted"


class PDFReprocessRequest(BaseModel):
    """Re-run extraction + embedding + Qdrant upsert for an existing document
    under a (possibly new) processing profile. Used by the Document Library
    UI's 'Re-process with...' dropdown so users can switch a doc that was
    auto-detected as text-mode over to the Handwritten recipe."""

    document_id: str
    processing_profile: PDFProcessingProfile = "auto"
    quality_mode: OCRQualityMode = "standard"  # VLM rescue cascade quality
