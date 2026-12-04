import logging
import os
import warnings
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.artifacts.router import router as artifacts_router
from app.billing.router import router as billing_router
from app.chat.router import router as chat_router
from app.config import settings
from app.memories.router import router as memories_router
from app.opencode_worker.runner import resolve_opencode_exe
from app.pdf.router import router as pdf_router
from app.project.router import router as project_router
from app.research.router import router as research_router
from app.skills.router import router as skills_router
from app.storage.sqlite_store import init_db

# Importing app.tools registers all built-in tools as a side effect.
import app.tools  # noqa: F401

warnings.filterwarnings("ignore", category=DeprecationWarning)
logger = logging.getLogger(__name__)


def _is_set(value: str) -> bool:
    v = (value or "").strip()
    low = v.lower()
    return bool(v) and "your_" not in low and low not in {"changeme", "todo"}


def _opencode_cli_available() -> bool:
    return resolve_opencode_exe() is not None


def _local_cpu_ocr_available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except Exception:
        return os.name == "nt"


def get_system_capabilities() -> dict:
    appwrite_ok = _is_set(settings.appwrite_project_id) and _is_set(settings.appwrite_api_key)
    return {
        "status": "ok",
        "service": "studymind-api",
        "vector_backend": settings.vector_backend.lower().strip(),
        "appwrite_configured": appwrite_ok,
        "local_sqlite_ready": True,
        "default_privacy_mode": settings.default_privacy_mode,
        "providers": {
            "openrouter": _is_set(settings.openrouter_api_key),
            "appwrite": appwrite_ok,
            "azure_ocr": _is_set(settings.azure_docint_endpoint) and _is_set(settings.azure_docint_key),
            "azure_embed": _is_set(settings.azure_openai_endpoint) and _is_set(settings.azure_openai_api_key),
            "tavily": _is_set(settings.tavily_api_key),
            "groq": _is_set(settings.groq_api_key),
            "local_llm": _is_set(settings.local_llm_base_url),
            "opencode_cli": _opencode_cli_available(),
            "local_cpu_ocr": _local_cpu_ocr_available(),
        },
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    try:
        from app.pdf.ingestion import resume_interrupted_jobs
        await resume_interrupted_jobs()
    except Exception as exc:
        logger.debug("Ingestion resume skipped during startup: %s", exc)
    yield


app = FastAPI(
    title="StudyMind API",
    description="Personal AI study and research tool backend (Local-First Second Brain)",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        settings.frontend_url,
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:5175",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router, prefix="/chat", tags=["chat"])
app.include_router(pdf_router, prefix="/pdf", tags=["pdf"])
app.include_router(research_router, prefix="/research", tags=["research"])
app.include_router(project_router, prefix="/project", tags=["project"])
app.include_router(artifacts_router, prefix="/artifacts", tags=["artifacts"])
app.include_router(skills_router, prefix="/skills", tags=["skills"])
app.include_router(memories_router, prefix="/memories", tags=["memories"])
app.include_router(billing_router, prefix="/billing", tags=["billing"])

try:
    from app.project_memory.router import router as project_memory_router
    app.include_router(project_memory_router, prefix="/project-memory", tags=["project-memory"])
except ImportError:
    pass


@app.get("/health")
async def health():
    return get_system_capabilities()


@app.get("/system/status")
async def system_status():
    return get_system_capabilities()
