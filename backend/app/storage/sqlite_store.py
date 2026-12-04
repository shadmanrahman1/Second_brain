"""Local-first SQLite + FTS5 persistence layer for Second Brain.

Provides durable local storage (WAL mode, FTS5 unicode61 full-text index)
for projects, chats, messages, versioned documents, ingestion jobs, pages,
TOC entries, chunks/figures, and project memory lineage.

Respects `SECOND_BRAIN_DB_PATH` and `SECOND_BRAIN_LIBRARY_DIR` environment
variables so automated tests and evaluation runs stay strictly isolated from
the user's personal workspace database.
"""

from __future__ import annotations

import datetime as dt
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_BACKEND_DIR = Path(__file__).resolve().parents[2]
_INIT_LOCK = threading.Lock()
_INITIALIZED_PATHS: set[str] = set()


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def get_db_path() -> Path:
    raw = os.environ.get("SECOND_BRAIN_DB_PATH", "").strip()
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else (_BACKEND_DIR / p).resolve()
    return (_BACKEND_DIR / "data" / "second_brain.db").resolve()


def get_library_dir() -> Path:
    raw = os.environ.get("SECOND_BRAIN_LIBRARY_DIR", "").strip()
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else (_BACKEND_DIR / p).resolve()
    return (_BACKEND_DIR / "data" / "library").resolve()


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db(force: bool = False) -> Path:
    """Create all local Second Brain tables and FTS5 index if missing."""
    db_path = get_db_path()
    key = str(db_path)
    if not force and key in _INITIALIZED_PATHS and db_path.exists():
        return db_path

    with _INIT_LOCK:
        if not force and key in _INITIALIZED_PATHS and db_path.exists():
            return db_path
        conn = _connect(db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    privacy_mode TEXT NOT NULL DEFAULT 'local_default',
                    allow_external_providers INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_projects_user ON projects(user_id);

                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL DEFAULT '__no_project__',
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT 'New Chat',
                    model_used TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chats_user ON chats(user_id);
                CREATE INDEX IF NOT EXISTS idx_chats_project ON chats(project_id);

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id TEXT PRIMARY KEY,
                    chat_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    tool_calls_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chat_messages_chat ON chat_messages(chat_id, created_at);

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    stable_doc_id TEXT NOT NULL,
                    version_num INTEGER NOT NULL DEFAULT 1,
                    supersedes_doc_id TEXT DEFAULT NULL,
                    project_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    mime_type TEXT NOT NULL DEFAULT 'application/pdf',
                    content_hash TEXT NOT NULL,
                    byte_size INTEGER NOT NULL DEFAULT 0,
                    local_path TEXT NOT NULL DEFAULT '',
                    storage_file_id TEXT NOT NULL DEFAULT '',
                    page_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    figure_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'pending',
                    progress_current INTEGER NOT NULL DEFAULT 0,
                    progress_total INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT NOT NULL DEFAULT '',
                    processing_profile TEXT NOT NULL DEFAULT 'auto',
                    quality_mode TEXT NOT NULL DEFAULT 'standard',
                    privacy_mode TEXT NOT NULL DEFAULT 'local_default',
                    parser_settings_hash TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_documents_project ON documents(project_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(project_id, content_hash);
                CREATE INDEX IF NOT EXISTS idx_documents_stable ON documents(stable_doc_id, version_num);

                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    stage TEXT NOT NULL DEFAULT 'queued',
                    pages_done INTEGER NOT NULL DEFAULT 0,
                    pages_total INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_status ON ingestion_jobs(status);
                CREATE INDEX IF NOT EXISTS idx_jobs_doc ON ingestion_jobs(document_id);

                CREATE TABLE IF NOT EXISTS document_pages (
                    document_id TEXT NOT NULL,
                    page_index INTEGER NOT NULL,
                    page_label TEXT NOT NULL DEFAULT '',
                    width REAL NOT NULL DEFAULT 0,
                    height REAL NOT NULL DEFAULT 0,
                    native_text TEXT NOT NULL DEFAULT '',
                    ocr_text TEXT NOT NULL DEFAULT '',
                    merged_text TEXT NOT NULL DEFAULT '',
                    ocr_source TEXT NOT NULL DEFAULT 'native',
                    ocr_confidence REAL NOT NULL DEFAULT 1.0,
                    is_uncertain INTEGER NOT NULL DEFAULT 0,
                    heading_path TEXT NOT NULL DEFAULT '',
                    has_figures INTEGER NOT NULL DEFAULT 0,
                    has_equations INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (document_id, page_index)
                );

                CREATE TABLE IF NOT EXISTS document_toc (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    level INTEGER NOT NULL DEFAULT 1,
                    title TEXT NOT NULL,
                    page_index INTEGER NOT NULL,
                    page_label TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_toc_doc ON document_toc(document_id, page_index);

                CREATE TABLE IF NOT EXISTS document_chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page_index INTEGER NOT NULL,
                    page_label TEXT NOT NULL DEFAULT '',
                    block_type TEXT NOT NULL DEFAULT 'paragraph',
                    heading_path TEXT NOT NULL DEFAULT '',
                    caption TEXT NOT NULL DEFAULT '',
                    nearby_text TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    bbox_json TEXT NOT NULL DEFAULT '[]',
                    norm_bbox_json TEXT NOT NULL DEFAULT '[]',
                    figure_path TEXT NOT NULL DEFAULT '',
                    is_figure INTEGER NOT NULL DEFAULT 0,
                    is_uncertain INTEGER NOT NULL DEFAULT 0,
                    source_layer TEXT NOT NULL DEFAULT 'native'
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_page ON document_chunks(document_id, page_index, chunk_index);

                CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    document_id UNINDEXED,
                    heading_path,
                    caption,
                    text,
                    tokenize='unicode61'
                );

                CREATE TABLE IF NOT EXISTS project_memories (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'decision',
                    status TEXT NOT NULL DEFAULT 'provisional',
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    origin TEXT NOT NULL DEFAULT 'manual_ui',
                    source_ref_json TEXT NOT NULL DEFAULT '{}',
                    recorded_at TEXT NOT NULL,
                    effective_at TEXT NOT NULL,
                    supersedes_id TEXT DEFAULT NULL,
                    superseded_by_id TEXT DEFAULT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_pm_project ON project_memories(project_id, effective_at);
                CREATE INDEX IF NOT EXISTS idx_pm_status ON project_memories(project_id, status);
                """
            )
            conn.commit()
            _INITIALIZED_PATHS.add(key)
        finally:
            conn.close()
    return db_path


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Yield an initialized SQLite connection that commits/closes cleanly."""
    db_path = init_db()
    conn = _connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
