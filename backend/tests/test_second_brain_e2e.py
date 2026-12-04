"""End-to-end tests for Second Brain local-first ingestion, retrieval, memory, and guardrails."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.eval.build_fixtures import CORPUS_DIR, generate_all_fixtures
from app.main import app
from app.opencode_worker.runner import run_opencode_task
from app.pdf.ingestion import register_upload, resume_interrupted_jobs
from app.project_memory.service import create_project_memory, query_project_memories
from app.storage.sqlite_store import get_connection, init_db
from app.tools.study_ops import op_fetch_source, op_read_page


@pytest.fixture()
def isolated_client(tmp_path, monkeypatch):
    monkeypatch.setenv("SECOND_BRAIN_DB_PATH", str(tmp_path / "test_brain.db"))
    monkeypatch.setenv("SECOND_BRAIN_LIBRARY_DIR", str(tmp_path / "test_library"))
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "test_qdrant"))
    init_db()
    generate_all_fixtures()
    return TestClient(app)


def _parse_sse_events(raw_text: str) -> list[dict]:
    events: list[dict] = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line.startswith("data: "):
            continue
        try:
            events.append(json.loads(line[len("data: "):]))
        except Exception:
            continue
    return events


def test_upload_deduplication_and_version_lineage(isolated_client: TestClient):
    v1_bytes = (CORPUS_DIR / "isfet_biosensor_lecture_v1.pdf").read_bytes()
    v2_bytes = (CORPUS_DIR / "isfet_biosensor_lecture_v2.pdf").read_bytes()

    r1 = isolated_client.post(
        "/pdf/upload",
        data={"project_id": "proj-bme", "processing_profile": "auto"},
        files={"file": ("isfet_biosensor_lecture_v1.pdf", v1_bytes, "application/pdf")},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["deduplicated"] is False
    doc1 = d1["document"]
    assert doc1["status"] == "ready"
    assert doc1["version_num"] == 1
    assert doc1["figure_count"] >= 1

    # Duplicate upload must deduplicate rather than duplicate rows
    r_dup = isolated_client.post(
        "/pdf/upload",
        data={"project_id": "proj-bme", "processing_profile": "auto"},
        files={"file": ("isfet_biosensor_lecture_v1.pdf", v1_bytes, "application/pdf")},
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["deduplicated"] is True
    assert r_dup.json()["document"]["id"] == doc1["id"]

    # Revision v2 supersedes v1 while leaving v1 inspectable
    r2 = isolated_client.post(
        "/pdf/upload",
        data={
            "project_id": "proj-bme",
            "processing_profile": "auto",
            "supersedes_doc_id": doc1["id"],
        },
        files={"file": ("isfet_biosensor_lecture_v2.pdf", v2_bytes, "application/pdf")},
    )
    assert r2.status_code == 200
    doc2 = r2.json()["document"]
    assert doc2["version_num"] == 2
    assert doc2["supersedes_doc_id"] == doc1["id"]

    # v1 remains directly inspectable via detail endpoint
    det1 = isolated_client.get(f"/pdf/documents/{doc1['id']}")
    assert det1.status_code == 200
    assert det1.json()["version_num"] == 1

    # Default listing (with include_superseded=false) hides superseded v1; include_superseded=true returns both
    cur_list = isolated_client.get(
        "/pdf/documents",
        params={"project_id": "proj-bme", "include_superseded": "false"},
    ).json()["documents"]
    assert [d["id"] for d in cur_list] == [doc2["id"]]
    all_list = isolated_client.get(
        "/pdf/documents",
        params={"project_id": "proj-bme", "include_superseded": "true"},
    ).json()["documents"]
    assert {d["id"] for d in all_list} == {doc1["id"], doc2["id"]}


def test_interrupted_ingestion_job_resumes(isolated_client: TestClient):
    v1_bytes = (CORPUS_DIR / "isfet_biosensor_lecture_v1.pdf").read_bytes()
    reg = register_upload(
        v1_bytes,
        filename="queued_lecture.pdf",
        project_id="proj-resume",
        user_id="local-user",
    )
    assert reg["deduplicated"] is False
    doc_id = reg["document"]["id"]

    # Simulate crash while queued/running
    with get_connection() as conn:
        row = conn.execute("SELECT status FROM documents WHERE id = ?", (doc_id,)).fetchone()
        assert row["status"] == "pending"

    resumed = asyncio.run(resume_interrupted_jobs())
    assert resumed == 1

    det = isolated_client.get(f"/pdf/documents/{doc_id}").json()
    assert det["status"] == "ready"
    assert det["page_count"] == 4


def test_bangla_english_isfet_figure_crop_and_scanned_ocr(isolated_client: TestClient):
    v2_bytes = (CORPUS_DIR / "isfet_biosensor_lecture_v2.pdf").read_bytes()
    up = isolated_client.post(
        "/pdf/upload",
        data={"project_id": "proj-bme", "processing_profile": "auto", "privacy_mode": "local_only"},
        files={"file": ("isfet_biosensor_lecture_v2.pdf", v2_bytes, "application/pdf")},
    ).json()
    doc = up["document"]
    doc_id = doc["id"]

    # Page 3 (scanned image-only) must have OCR text extracted; Page 4 (noisy smudge) must trigger uncertainty
    det = isolated_client.get(f"/pdf/documents/{doc_id}").json()
    pages_by_idx = {p["page_index"]: p for p in det["pages"]}
    assert pages_by_idx[3]["ocr_source"] in ("rapidocr_cpu", "winrt_cpu")
    p3 = op_read_page(doc_id, 3)
    assert "clark" in p3["text"].lower() or "ptfe" in p3["text"].lower()
    assert bool(pages_by_idx[4]["is_uncertain"]) is True

    # Ask Bangla-English figure question in strict local_only privacy mode
    resp = isolated_client.post(
        "/chat/agent/send",
        json={
            "chat_id": "chat-isfet",
            "user_message": "এই ISFET figure-এ reference electrode কোনটা? Exam-এ কীভাবে আঁকব?",
            "mode": "study",
            "project_id": "proj-bme",
            "document_id": doc_id,
            "document_ids": [doc_id],
            "active_page_index": 2,
            "model": "local/grounded-reader",
            "source_only": True,
            "privacy_mode": "local_only",
        },
    )
    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    ev_frames = [e for e in events if e.get("type") == "evidence"]
    assert ev_frames and ev_frames[0]["citations"]
    top_cit = ev_frames[0]["citations"][0]
    assert top_cit["document_id"] == doc_id
    assert top_cit["page_index"] == 2
    assert top_cit["crop_url"]

    # Verify cropped original figure PNG renders and serves HTTP 200 PNG bytes
    crop_resp = isolated_client.get(top_cit["crop_url"])
    assert crop_resp.status_code == 200
    assert crop_resp.content[:4] == b"\x89PNG"

    # Page image endpoint also returns PNG
    page_resp = isolated_client.get(f"/pdf/documents/{doc_id}/page/2/image")
    assert page_resp.status_code == 200
    assert page_resp.content[:4] == b"\x89PNG"

    # Check Assistant Study Sketch artifact & Original Source Figure distinction in reply
    chunks_txt = "".join(e.get("content", "") for e in events if e.get("type") == "chunk")
    assert "Ag/AgCl" in chunks_txt
    assert "Original Source Figure" in chunks_txt
    art_events = [e for e in events if e.get("type") == "artifact"]
    assert art_events and "Study Sketch" in art_events[0]["title"]


def test_long_book_printed_offset_and_cross_chapter_retrieval(isolated_client: TestClient):
    book_bytes = (CORPUS_DIR / "diffusion_models_book.pdf").read_bytes()
    doc = isolated_client.post(
        "/pdf/upload",
        data={"project_id": "proj-book", "processing_profile": "auto"},
        files={"file": ("diffusion_models_book.pdf", book_bytes, "application/pdf")},
    ).json()["document"]
    doc_id = doc["id"]

    det = isolated_client.get(f"/pdf/documents/{doc_id}").json()
    pages_by_idx = {p["page_index"]: p for p in det["pages"]}
    assert pages_by_idx[1]["page_label"] == "i"
    assert pages_by_idx[7]["page_label"] == "3"
    assert pages_by_idx[14]["page_label"] == "10"

    # Cross-chapter query linking Ch. 2 (PDF p.7 / printed 3) + Ch. 5 (PDF p.14 / printed 10)
    resp = isolated_client.post(
        "/chat/agent/send",
        json={
            "chat_id": "chat-book",
            "user_message": "How does \\bar{\\alpha}_t from Chapter 2 connect to DDIM Deterministic Sampling in Chapter 5?",
            "mode": "study",
            "project_id": "proj-book",
            "document_ids": [doc_id],
            "model": "local/grounded-reader",
            "source_only": True,
            "privacy_mode": "local_only",
        },
    )
    events = _parse_sse_events(resp.text)
    ev = [e for e in events if e.get("type") == "evidence"][0]
    cited_pages = {c["page_index"] for c in ev["citations"]}
    assert 7 in cited_pages
    assert 14 in cited_pages


def test_project_memory_lineage_temporal_isolation_and_guardrails(isolated_client: TestClient):
    # Guardrail: assistant_suggestion cannot self-promote to accepted
    sug = create_project_memory(
        project_id="track-a-mri-ius",
        user_id="local-user",
        kind="decision",
        status="accepted",
        title="Unconfirmed Auto Suggestion",
        content="Should stay provisional.",
        origin="assistant_suggestion",
    )
    assert sug.status == "provisional"

    r1 = isolated_client.post(
        "/project-memory",
        json={
            "project_id": "track-a-mri-ius",
            "kind": "decision",
            "status": "provisional",
            "title": "Metric Choice",
            "content": "Initial Dice + HD95 metric.",
            "origin": "user_confirmed",
            "effective_at": "2026-09-10T10:00:00Z",
        },
    ).json()

    r2 = isolated_client.post(
        f"/project-memory/{r1['id']}/supersede",
        json={
            "project_id": "track-a-mri-ius",
            "kind": "decision",
            "status": "accepted",
            "title": "Metric Choice v2",
            "content": "Final accepted TRE + NGF metric.",
            "origin": "user_confirmed",
            "effective_at": "2026-09-20T10:00:00Z",
        },
    ).json()
    assert r2["supersedes_id"] == r1["id"]

    # Isolated second project record must not leak into Track A
    isolated_client.post(
        "/project-memory",
        json={
            "project_id": "cpet-rehab",
            "kind": "decision",
            "status": "accepted",
            "title": "VO2 Window",
            "content": "Use 30s VO2 average.",
            "origin": "user_confirmed",
            "effective_at": "2026-09-18T10:00:00Z",
        },
    )

    curr = query_project_memories("track-a-mri-ius", mode="current")
    titles_curr = {r.title for r in curr["records"]}
    assert "Metric Choice v2" in titles_curr
    assert "Metric Choice" not in titles_curr
    assert "VO2 Window" not in titles_curr

    as_of_early = query_project_memories("track-a-mri-ius", mode="as_of", as_of="2026-09-15T12:00:00Z")
    assert [r.title for r in as_of_early["records"]] == ["Metric Choice"]

    hist = query_project_memories("track-a-mri-ius", mode="history")
    assert any(r.status == "superseded" and r.superseded_by_id == r2["id"] for r in hist["records"])


def test_local_only_zero_outbound_network_and_source_only_abstention(isolated_client: TestClient, monkeypatch):
    def _forbid_network(*args, **kwargs):
        raise AssertionError("Outbound HTTP call attempted in local_only mode!")

    monkeypatch.setattr(httpx.AsyncClient, "post", _forbid_network)
    monkeypatch.setattr(httpx.AsyncClient, "get", _forbid_network)

    # source_only blocks web fetch tool
    res_block = asyncio.run(op_fetch_source(query="NCT09998888 stent", source_only=True, privacy_mode="local_default"))
    assert res_block["error"] is True

    # local_only also blocks web fetch tool
    res_local = asyncio.run(op_fetch_source(url="https://example.com", source_only=False, privacy_mode="local_only"))
    assert res_local["error"] is True

    book_bytes = (CORPUS_DIR / "diffusion_models_book.pdf").read_bytes()
    doc_id = isolated_client.post(
        "/pdf/upload",
        data={"project_id": "proj-priv", "privacy_mode": "local_only"},
        files={"file": ("diffusion_models_book.pdf", book_bytes, "application/pdf")},
    ).json()["document"]["id"]

    # Unanswerable query in strict local_only + source_only mode -> abstains without network calls
    resp = isolated_client.post(
        "/chat/agent/send",
        json={
            "chat_id": "chat-abstain",
            "user_message": "What were the NCT09998888 OCT stent survival hazard ratios?",
            "mode": "study",
            "project_id": "proj-priv",
            "document_ids": [doc_id],
            "model": "google/gemma-4-31b-it:free",
            "source_only": True,
            "privacy_mode": "local_only",
        },
    )
    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    answer = "".join(e.get("content", "") for e in events if e.get("type") == "chunk")
    assert any(cue in answer.lower() for cue in ("do not contain enough evidence", "could not find supporting evidence"))


def test_opencode_worker_timeout_terminates_process_tree(isolated_client: TestClient, tmp_path, monkeypatch):
    import os
    import signal

    # The runner checks its provider configuration before launching the mocked process.
    monkeypatch.setattr("app.opencode_worker.runner.settings.openrouter_api_key", "test-placeholder")

    # The fake spawn below launches a local script that exceeds the timeout.
    sleeper = tmp_path / "hang_worker.py"
    sleeper.write_text("import time; time.sleep(30)", encoding="utf-8")

    killed_pids: list[int] = []
    monkeypatch.setattr("app.opencode_worker.runner.resolve_opencode_exe", lambda: sys.executable)

    def _fake_kill(pid: int) -> None:
        killed_pids.append(pid)
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    monkeypatch.setattr("app.opencode_worker.runner._kill_process_tree", _fake_kill)

    orig_spawn = asyncio.create_subprocess_exec

    async def _fake_spawn(*args, **kwargs):
        return await orig_spawn(
            sys.executable,
            str(sleeper),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_spawn)

    out = asyncio.run(
        run_opencode_task(
            prompt="Synthesize across files",
            document_ids=[],
            project_id="proj-oc",
            privacy_mode="configured_external",
            timeout_seconds=0.8,
        )
    )
    assert out["ok"] is False
    assert out["worker_status"] == "timeout"
    assert len(killed_pids) == 1
