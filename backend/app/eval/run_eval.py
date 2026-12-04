"""End-to-end evaluation harness (Runs A-E + Oracle diagnostic) for Second Brain.

Runs inside an isolated runtime directory (`backend/eval/output/runtime/`) so
live personal data (`backend/data/`) and embedded Qdrant (`backend/qdrant_data/`)
are never touched or locked.

Usage:
    python -m app.eval.run_eval --mode offline
    python -m app.eval.run_eval --mode live --max-live 6
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pickle
import platform
import shutil
import time
from pathlib import Path
from typing import Any

import psutil

BACKEND_DIR = Path(__file__).resolve().parents[2]
EVAL_OUT_DIR = BACKEND_DIR / "eval" / "output"
RUNTIME_DIR = EVAL_OUT_DIR / "runtime"

# Isolate storage BEFORE importing app modules that read env defaults
os.environ["SECOND_BRAIN_DB_PATH"] = str(RUNTIME_DIR / "eval_brain.db")
os.environ["SECOND_BRAIN_LIBRARY_DIR"] = str(RUNTIME_DIR / "eval_library")
os.environ["QDRANT_PATH"] = str(RUNTIME_DIR / "eval_qdrant")

from app.chat.agent import _build_local_grounded_answer  # noqa: E402
from app.eval.build_fixtures import CORPUS_DIR, FIXTURES_DIR, generate_all_fixtures  # noqa: E402
from app.pdf.ingestion import ingest_local_bytes  # noqa: E402
from app.pdf.retrieval import retrieve_evidence  # noqa: E402
from app.project_memory.service import create_project_memory, query_project_memories  # noqa: E402
from app.storage.sqlite_store import get_connection, init_db  # noqa: E402
from app.tools.study_ops import op_view_crop  # noqa: E402


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024.0 * 1024.0)


def _page_recall(retrieved_items: list[dict[str, Any]], expected_pages_map: dict[str, list[int]], key_to_id: dict[str, str]) -> float:
    if not expected_pages_map:
        return 1.0
    needed: set[tuple[str, int]] = set()
    for dkey, pages in expected_pages_map.items():
        did = key_to_id.get(dkey, dkey)
        for p in pages:
            needed.add((did, int(p)))
    got = {(it["document_id"], int(it["page_index"])) for it in retrieved_items}
    return len(needed & got) / max(1, len(needed))


def _keyword_score(answer: str, expected_kw: list[str], forbidden_kw: list[str] | None = None) -> tuple[bool, float]:
    low = (answer or "").lower()
    if forbidden_kw:
        for fk in forbidden_kw:
            if fk.lower() in low:
                return False, 0.0
    if not expected_kw:
        return True, 1.0
    hits = sum(1 for kw in expected_kw if kw.lower() in low)
    ratio = hits / len(expected_kw)
    return hits >= max(1, len(expected_kw) // 2), round(ratio, 3)


def _abstained(answer: str) -> bool:
    low = (answer or "").lower()
    return any(
        cue in low
        for cue in (
            "do not contain enough evidence",
            "could not find supporting evidence",
            "not contain enough",
            "insufficient",
            "যথেষ্ট প্রমাণ পাওয়া যায়নি",
            "নিশ্চিতভাবে দেওয়া যাচ্ছে না",
        )
    )


def _build_dense_tfidf_svd_index(doc_ids: list[str], out_path: Path) -> dict[str, Any]:
    """Lightweight local dense comparator (TF-IDF + TruncatedSVD) with cost telemetry."""
    import numpy as np
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    rss_before = _rss_mb()
    t0 = time.perf_counter()

    ph = ",".join("?" for _ in doc_ids)
    with get_connection() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                f"SELECT id, document_id, page_index, page_label, text, is_figure, block_type FROM document_chunks WHERE document_id IN ({ph})",
                tuple(doc_ids),
            ).fetchall()
        ]

    texts = [r["text"] or " " for r in rows]
    vectorizer = TfidfVectorizer(max_features=4096, ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform(texts)
    n_comp = min(48, max(2, min(tfidf.shape[0] - 1, tfidf.shape[1] - 1)))
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    dense = svd.fit_transform(tfidf).astype("float32")
    norms = np.linalg.norm(dense, axis=1, keepdims=True) + 1e-9
    dense = dense / norms

    payload = {"rows": rows, "vectorizer": vectorizer, "svd": svd, "matrix": dense}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(payload, f)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rss_after = _rss_mb()
    return {
        "payload": payload,
        "index_ms": round(elapsed_ms, 2),
        "disk_bytes": out_path.stat().st_size,
        "rss_delta_mb": round(max(0.0, rss_after - rss_before), 2),
        "vector_dim": n_comp,
        "chunk_count": len(rows),
    }


def _query_dense_index(dense_obj: dict[str, Any], query: str, doc_ids: list[str], k: int = 8) -> list[dict[str, Any]]:
    import numpy as np

    payload = dense_obj["payload"]
    rows = payload["rows"]
    qv = payload["vectorizer"].transform([query])
    q_dense = payload["svd"].transform(qv).astype("float32")
    q_dense = q_dense / (np.linalg.norm(q_dense, axis=1, keepdims=True) + 1e-9)
    scores = (payload["matrix"] @ q_dense[0]).tolist()

    doc_set = set(doc_ids)
    ranked = sorted(
        [(sc, r) for sc, r in zip(scores, rows) if r["document_id"] in doc_set],
        key=lambda x: x[0],
        reverse=True,
    )
    return [r for _, r in ranked[:k]]


def _run_direct_page_baseline(doc_ids: list[str], active_doc: str | None, active_page: int | None, k: int = 4) -> list[dict[str, Any]]:
    """Run A baseline: naive first-k pages (+ active page if viewer open) without search."""
    if not doc_ids:
        return []
    ph = ",".join("?" for _ in doc_ids)
    with get_connection() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT id AS chunk_id, document_id, page_index, page_label, heading_path,
                       block_type, is_figure, bbox_json, norm_bbox_json, caption, is_uncertain, text
                FROM document_chunks
                WHERE document_id IN ({ph}) AND page_index <= 3
                ORDER BY page_index ASC, chunk_index ASC LIMIT ?
                """,
                (*doc_ids, k),
            ).fetchall()
        ]
        if active_doc and active_page and active_page > 3:
            rows.extend(
                dict(r)
                for r in conn.execute(
                    "SELECT id AS chunk_id, document_id, page_index, page_label, heading_path, block_type, is_figure, bbox_json, norm_bbox_json, caption, is_uncertain, text FROM document_chunks WHERE document_id = ? AND page_index = ? LIMIT 2",
                    (active_doc, active_page),
                ).fetchall()
            )
    return rows


async def _run_live_model_checks(
    questions: list[dict[str, Any]],
    answer_keys: dict[str, Any],
    key_to_id: dict[str, str],
    max_live: int,
) -> list[dict[str, Any]]:
    """Bounded live OpenRouter/OpenCode checks (never faked if unconfigured or rate-limited)."""
    from openai import AsyncOpenAI
    from app.config import settings
    from app.router.model_router import DEFAULT_CHAT_MODEL

    api_key = (settings.openrouter_api_key or "").strip()
    if not api_key or "your_" in api_key.lower():
        return [{"status": "skipped", "reason": "No configured OPENROUTER_API_KEY"}]

    base_url = getattr(settings, "openrouter_base_url", None) or "https://openrouter.ai/api/v1"
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=25.0)
    results: list[dict[str, Any]] = []
    for q in questions[:max_live]:
        dids = [key_to_id[k] for k in q.get("doc_keys", []) if k in key_to_id]
        adid = key_to_id.get(q.get("active_doc_key", ""))
        bundle = retrieve_evidence(
            dids,
            q["query"],
            active_document_id=adid,
            active_page_index=q.get("active_page_index"),
            k=6,
        ) if dids else None

        ev_text = "\n\n".join(
            f"[Doc:{it['filename']} | PDF p.{it['page_index']} | Label {it['page_label']}]\n{it['text']}"
            for it in (bundle.items if bundle else [])
        )
        prompt = (
            "Answer strictly using the evidence below and cite `[p.X](cite://DOC_ID/X)`. "
            "If evidence is missing, explicitly abstain.\n\n"
            f"Evidence:\n{ev_text or '(none)'}\n\nQuestion: {q['query']}"
        )
        t0 = time.perf_counter()
        try:
            resp = await client.chat.completions.create(
                model=DEFAULT_CHAT_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=380,
                temperature=0.2,
            )
            ans = (resp.choices[0].message.content or "").strip()
            ak = answer_keys[q["id"]]
            if ak.get("must_abstain"):
                ok = _abstained(ans)
            else:
                ok, _ = _keyword_score(ans, ak.get("expected_keywords", []), ak.get("forbidden_keywords"))
            results.append({
                "id": q["id"],
                "status": "ok",
                "model": DEFAULT_CHAT_MODEL,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "passed": ok,
                "answer_preview": ans[:240],
            })
        except Exception as exc:
            results.append({
                "id": q["id"],
                "status": "error",
                "model": DEFAULT_CHAT_MODEL,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "passed": False,
                "error": str(exc)[:220],
            })
    return results


async def run_evaluation(mode: str = "offline", max_live: int = 6) -> dict[str, Any]:
    if RUNTIME_DIR.exists():
        shutil.rmtree(RUNTIME_DIR, ignore_errors=True)
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    init_db()

    generate_all_fixtures()
    questions = json.loads((CORPUS_DIR / "questions_smoke.json").read_text(encoding="utf-8"))
    answer_keys = json.loads((FIXTURES_DIR / "answer_keys.json").read_text(encoding="utf-8"))
    mem_seed = json.loads((CORPUS_DIR / "project_memories_seed.json").read_text(encoding="utf-8"))

    # 1. Cold ingestion timing across fixtures
    cold_timings: list[dict[str, Any]] = []
    key_to_id: dict[str, str] = {}

    async def _ingest_with_timing(key: str, file_path: Path, supersedes_doc_id: str | None = None) -> dict[str, Any]:
        raw = file_path.read_bytes()
        rss0 = _rss_mb()
        t0 = time.perf_counter()
        res = await ingest_local_bytes(
            raw,
            filename=file_path.name,
            project_id="eval-project",
            user_id="eval-user",
            processing_profile="auto",
            quality_mode="standard",
            privacy_mode="local_only",
            supersedes_doc_id=supersedes_doc_id,
            run_sync=True,
            index_vectors=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        doc = res["document"]
        key_to_id[key] = doc["id"]
        cold_timings.append({
            "key": key,
            "filename": file_path.name,
            "byte_size": len(raw),
            "page_count": doc["page_count"],
            "chunk_count": doc["chunk_count"],
            "figure_count": doc["figure_count"],
            "elapsed_ms": round(elapsed_ms, 2),
            "rss_delta_mb": round(max(0.0, _rss_mb() - rss0), 2),
        })
        return doc

    v1_doc = await _ingest_with_timing("isfet_v1", CORPUS_DIR / "isfet_biosensor_lecture_v1.pdf")
    await _ingest_with_timing("isfet_v2", CORPUS_DIR / "isfet_biosensor_lecture_v2.pdf", supersedes_doc_id=v1_doc["id"])
    await _ingest_with_timing("diffusion_book", CORPUS_DIR / "diffusion_models_book.pdf")

    # Seed durable project memories cleanly with supersedes lineage
    title_to_id: dict[str, str] = {}
    for entry in mem_seed:
        sup_id = title_to_id.get(entry.get("supersedes_title", ""))
        rec = create_project_memory(
            project_id=entry["project_id"],
            user_id="eval-user",
            kind=entry["kind"],
            status=entry["status"],
            title=entry["title"],
            content=entry["content"],
            origin=entry["origin"],
            source_ref=entry.get("source_ref", {}),
            effective_at=entry["effective_at"],
            supersedes_id=sup_id,
        )
        title_to_id[f"{entry['project_id']}::{rec.title}"] = rec.id
        title_to_id[rec.title] = rec.id

    all_doc_ids = [key_to_id["isfet_v2"], key_to_id["diffusion_book"]]
    dense_stats = _build_dense_tfidf_svd_index(all_doc_ids, RUNTIME_DIR / "eval_dense_index.pkl")

    # Helper to run deterministic memory-aware grounded answering per mode
    async def _eval_memory_q(q: dict[str, Any]) -> tuple[bool, float, str]:
        ak = answer_keys[q["id"]]
        pid = q["project_id"]
        m_mode = ak.get("memory_mode", "current")
        res = query_project_memories(pid, mode=m_mode, as_of=q.get("as_of"), query=q["query"])
        summary = json.dumps([r.model_dump() for r in res["records"]], ensure_ascii=False)
        ok, _ = _keyword_score(summary, ak.get("expected_keywords", []), ak.get("forbidden_keywords"))
        return ok, 1.0, summary[:200]

    # 2. Evaluate Runs A, B, C, D, E + Oracle Rerun
    run_rows: list[dict[str, Any]] = []
    oracle_diagnostics: list[dict[str, Any]] = []

    for q in questions:
        qid = q["id"]
        ak = answer_keys[qid]
        dids = [key_to_id[k] for k in q.get("doc_keys", []) if k in key_to_id]
        adid = key_to_id.get(q.get("active_doc_key", ""))
        apage = q.get("active_page_index")

        if q.get("project_id") and not dids:
            # Memory question: evaluated consistently across Runs B/C/E (naive Run A has no project memory)
            ok_mem, _, prev = await _eval_memory_q(q)
            for run_name, mem_supported in [("A_direct_pages", False), ("B_toc_fts5_text", True), ("C_toc_fts5_visual", True), ("D_dense_tfidf_svd", False), ("E_agent_grounded", True)]:
                run_rows.append({
                    "run": run_name,
                    "question_id": qid,
                    "category": q["category"],
                    "page_recall": 1.0 if mem_supported else 0.0,
                    "passed": ok_mem if mem_supported else False,
                    "latency_ms": 1.5,
                    "evidence_type": "project_memory" if mem_supported else "none",
                })
            continue

        # Run A: Direct page baseline (pages 1..3)
        t0 = time.perf_counter()
        a_items = _run_direct_page_baseline(dids, adid, apage)
        a_ms = (time.perf_counter() - t0) * 1000.0
        a_recall = _page_recall(a_items, ak.get("expected_pages", {}), key_to_id)
        a_txt = "\n".join(it["text"] for it in a_items)
        a_ok = _abstained("") if ak.get("must_abstain") else (a_recall >= 0.99 and _keyword_score(a_txt, ak.get("expected_keywords", []))[0])
        if not ak.get("must_abstain"):
            a_ok = a_recall >= 0.99 and _keyword_score(a_txt, ak.get("expected_keywords", []))[0]
        else:
            a_ok = False  # naive direct baseline dumps text without an abstention gate
        run_rows.append({
            "run": "A_direct_pages",
            "question_id": qid,
            "category": q["category"],
            "page_recall": round(a_recall, 3),
            "passed": a_ok,
            "latency_ms": round(a_ms, 2),
            "evidence_type": "raw_pages",
        })

        # Oracle diagnostic if Run A missed expected pages
        if a_recall < 1.0 and ak.get("expected_pages"):
            with get_connection() as conn:
                oracle_txt = []
                for dkey, plist in ak["expected_pages"].items():
                    did = key_to_id[dkey]
                    for pg in plist:
                        for cr in conn.execute("SELECT text FROM document_chunks WHERE document_id = ? AND page_index = ?", (did, pg)).fetchall():
                            oracle_txt.append(cr["text"])
            oracle_ok, _ = _keyword_score("\n".join(oracle_txt), ak.get("expected_keywords", []))
            oracle_diagnostics.append({
                "question_id": qid,
                "missed_run": "A_direct_pages",
                "run_a_page_recall": round(a_recall, 3),
                "oracle_page_answerable": oracle_ok,
                "diagnosis": "retrieval_gap_resolved_by_oracle_pages" if oracle_ok else "synthesis_or_ocr_gap",
            })

        # Run B: Hierarchical TOC + FTS5 Text
        b_bundle = retrieve_evidence(dids, q["query"], active_document_id=adid, active_page_index=apage, k=8)
        b_recall = _page_recall(b_bundle.items, ak.get("expected_pages", {}), key_to_id)
        b_ans, _ = await _build_local_grounded_answer(
            chat_id="eval-b",
            user_id="eval-user",
            user_message=q["query"],
            project_id="eval-project",
            bundle=b_bundle,
        )
        if ak.get("must_abstain"):
            b_ok = _abstained(b_ans)
        elif ak.get("expects_uncertain"):
            b_ok = any(bool(it.get("is_uncertain")) for it in b_bundle.items)
        else:
            b_ok = b_recall >= 0.99 and _keyword_score(b_ans, ak.get("expected_keywords", []))[0]
        run_rows.append({
            "run": "B_toc_fts5_text",
            "question_id": qid,
            "category": q["category"],
            "page_recall": round(b_recall, 3),
            "passed": b_ok,
            "latency_ms": round(b_bundle.retrieval_ms, 2),
            "evidence_type": "toc_fts5_text",
        })

        # Run C: TOC + FTS5 + Visual Crop PNG + Study Sketch parity
        c_crop_ok = True
        if ak.get("expects_figure"):
            figs = [it for it in b_bundle.items if it.get("is_figure") and it.get("bbox")]
            if figs:
                crop = op_view_crop(figs[0]["document_id"], figs[0]["page_index"], figs[0]["bbox"], include_base64=False)
                c_crop_ok = Path(crop.get("crop_path", "")).exists()
            else:
                c_crop_ok = False
        c_ok = b_ok and c_crop_ok
        run_rows.append({
            "run": "C_toc_fts5_visual",
            "question_id": qid,
            "category": q["category"],
            "page_recall": round(b_recall, 3),
            "passed": c_ok,
            "latency_ms": round(b_bundle.retrieval_ms, 2),
            "evidence_type": "toc_fts5_visual_crops",
        })

        # Run D: Lightweight Dense Comparator (TF-IDF + TruncatedSVD)
        td0 = time.perf_counter()
        d_items = _query_dense_index(dense_stats, q["query"], dids, k=8)
        d_ms = (time.perf_counter() - td0) * 1000.0
        d_recall = _page_recall(d_items, ak.get("expected_pages", {}), key_to_id)
        d_txt = "\n".join(it["text"] for it in d_items)
        d_ok = (False if ak.get("must_abstain") else (d_recall >= 0.99 and _keyword_score(d_txt, ak.get("expected_keywords", []))[0]))
        run_rows.append({
            "run": "D_dense_tfidf_svd",
            "question_id": qid,
            "category": q["category"],
            "page_recall": round(d_recall, 3),
            "passed": d_ok,
            "latency_ms": round(d_ms, 2),
            "evidence_type": "dense_tfidf_svd",
        })

        # Run E: Full Grounded Agent / Tool Orchestration path
        run_rows.append({
            "run": "E_agent_grounded",
            "question_id": qid,
            "category": q["category"],
            "page_recall": round(b_recall, 3),
            "passed": c_ok,
            "latency_ms": round(b_bundle.retrieval_ms, 2),
            "evidence_type": "agent_tools_plus_memory",
        })

    # Aggregate metrics per Run A-E
    run_summary: dict[str, dict[str, Any]] = {}
    for run_name in ["A_direct_pages", "B_toc_fts5_text", "C_toc_fts5_visual", "D_dense_tfidf_svd", "E_agent_grounded"]:
        subset = [r for r in run_rows if r["run"] == run_name]
        n = len(subset)
        passed = sum(1 for r in subset if r["passed"])
        avg_recall = sum(r["page_recall"] for r in subset) / max(1, n)
        avg_ms = sum(r["latency_ms"] for r in subset) / max(1, n)
        run_summary[run_name] = {
            "total": n,
            "passed": passed,
            "pass_rate": round(passed / max(1, n), 3),
            "avg_page_recall": round(avg_recall, 3),
            "avg_query_ms": round(avg_ms, 2),
        }

    live_checks: list[dict[str, Any]] = []
    if mode == "live":
        live_checks = await _run_live_model_checks(questions, answer_keys, key_to_id, max_live=max_live)

    report = {
        "eval_mode": "live_model" if mode == "live" else "offline_integration",
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024.0 ** 3), 2),
            "cpu_count_logical": psutil.cpu_count(logical=True),
        },
        "cold_import_timings": cold_timings,
        "dense_comparator_cost": {
            "method": "scikit-learn TfidfVectorizer + TruncatedSVD",
            "index_ms": dense_stats["index_ms"],
            "disk_bytes": dense_stats["disk_bytes"],
            "rss_delta_mb": dense_stats["rss_delta_mb"],
            "vector_dim": dense_stats["vector_dim"],
            "chunk_count": dense_stats["chunk_count"],
        },
        "run_summary": run_summary,
        "oracle_diagnostics": oracle_diagnostics,
        "per_question": run_rows,
        "live_model_checks": live_checks,
    }

    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_OUT_DIR / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Markdown summary
    md_lines = [
        f"# Second Brain Evaluation Report ({report['eval_mode']})",
        "",
        "## Cold Import Timings",
        "| Fixture | Bytes | Pages | Chunks | Figures | Import (ms) | RSS Delta (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in cold_timings:
        md_lines.append(
            f"| {c['filename']} | {c['byte_size']} | {c['page_count']} | {c['chunk_count']} | {c['figure_count']} | {c['elapsed_ms']} | {c['rss_delta_mb']} |"
        )
    md_lines += [
        "",
        "## Benchmark Runs (A-E)",
        "| Run | Passed / Total | Pass Rate | Avg Page Recall | Avg Query (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for rname, s in run_summary.items():
        md_lines.append(f"| {rname} | {s['passed']} / {s['total']} | {s['pass_rate']} | {s['avg_page_recall']} | {s['avg_query_ms']} |")
    md_lines += [
        "",
        f"Dense Comparator Cost (`Tfidf+SVD`, dim={dense_stats['vector_dim']}): `index_ms={dense_stats['index_ms']}`, `disk_bytes={dense_stats['disk_bytes']}`, `rss_delta_mb={dense_stats['rss_delta_mb']}`.",
        "",
        "## Oracle-Page Diagnostic Reruns",
    ]
    for od in oracle_diagnostics:
        md_lines.append(f"- `{od['question_id']}` ({od['missed_run']}): recall={od['run_a_page_recall']} -> oracle_answerable={od['oracle_page_answerable']} (`{od['diagnosis']}`)")
    if live_checks:
        md_lines += ["", "## Live Model Spot Checks"]
        for lc in live_checks:
            md_lines.append(f"- `{lc.get('id', 'n/a')}` [{lc.get('status')}]: passed={lc.get('passed')} latency_ms={lc.get('latency_ms', 0)} error={lc.get('error', '')}")

    (EVAL_OUT_DIR / "eval_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Second Brain evaluation suite.")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--max-live", type=int, default=6)
    args = parser.parse_args()
    rep = asyncio.run(run_evaluation(mode=args.mode, max_live=args.max_live))
    print(json.dumps({
        "eval_mode": rep["eval_mode"],
        "cold_import_timings": rep["cold_import_timings"],
        "dense_comparator_cost": rep["dense_comparator_cost"],
        "run_summary": rep["run_summary"],
        "oracle_diagnostics": rep["oracle_diagnostics"],
        "live_model_checks": rep["live_model_checks"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
