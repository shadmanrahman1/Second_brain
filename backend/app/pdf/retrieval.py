"""Unified hierarchical, cross-chapter, and Bangla-English retrieval.

Used identically by the live chat endpoints, typed agent tools, and the
evaluation runner so benchmark numbers measure the real application reader.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from app.storage.sqlite_store import get_connection

_BANGLA_RE = re.compile(r"[\u0980-\u09FF]")
_BANGLA_SUFFIX_RE = re.compile(
    r"^([A-Za-z0-9_\-]+?)(?:-?(?:এ|তে|য়|য়ের|ের|র|টা|টি|গুলো|গুলি|কে|ও))+$"
)
_ENGLISH_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-\.]*")
_WORD_RE = re.compile(r"[\w\u0980-\u09FF]+")

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "and",
    "or", "but", "not", "this", "that", "these", "those", "what", "which",
    "where", "when", "how", "why", "who", "whom", "do", "does", "did", "can",
    "could", "should", "would", "will", "about", "into", "between", "show",
    "explain", "tell", "me", "give", "find", "page", "slide", "please",
    "কোনটা", "কোনটি", "কী", "কি", "কীভাবে", "কোথায়", "কোথায়", "কেন", "এই",
    "ওই", "আর", "এবং", "বা", "থেকে", "দিয়ে", "দিয়ে", "করে", "হয়", "হয়", "হবে",
    "আছে", "নেই", "দেখাও", "বলো", "বোঝাও", "আঁকব", "আঁকা", "লিখব", "জন্য",
}

_BANGLA_TECH_GLOSSARY: dict[str, list[str]] = {
    "ইলেকট্রোড": ["electrode"],
    "তড়িৎদ্বার": ["electrode"],
    "তড়িৎদ্বার": ["electrode"],
    "রেফারেন্স": ["reference"],
    "চিত্র": ["figure", "diagram"],
    "ছবি": ["figure", "image", "diagram"],
    "ফিগার": ["figure", "diagram"],
    "স্লাইড": ["slide", "page"],
    "আঁকব": ["draw", "sketch", "diagram", "schematic"],
    "আঁকা": ["draw", "sketch", "diagram"],
    "সমীকরণ": ["equation", "formula"],
    "সূত্র": ["equation", "formula"],
    "অধ্যায়": ["chapter"],
    "অধ্যায়": ["chapter"],
    "পৃষ্ঠা": ["page"],
    "পেজ": ["page"],
    "সংজ্ঞা": ["definition"],
    "তুলনা": ["compare", "comparison", "difference"],
    "পার্থক্য": ["difference", "compare"],
    "ব্যাপন": ["diffusion"],
    "ডিফিউশন": ["diffusion"],
    "স্যাম্পলিং": ["sampling"],
    "সেন্সর": ["sensor", "biosensor"],
    "বায়োসেন্সর": ["biosensor"],
    "বায়োসেন্সর": ["biosensor"],
    "গেট": ["gate"],
    "ইন্সুলেটর": ["insulator"],
    "ইনসুলেটর": ["insulator"],
    "মেমব্রেন": ["membrane"],
    "সিদ্ধান্ত": ["decision"],
    "সবচেয়ে": ["recent", "latest"],
    "সাম্প্রতিক": ["recent", "latest"],
}

_DEICTIC_CUES = ("এই", "this", "here", "shown", "displayed", "open slide", "current page", "figure-এ", "slide-এ")
_FIGURE_CUES = (
    "figure", "fig", "diagram", "schematic", "graph", "chart", "plot",
    "sketch", "draw", "আঁকব", "আঁকা", "চিত্র", "ছবি", "ফিগার",
)
_CONNECT_CUES = ("connect", "connects", "connection", "relate", "relates", "between", "compare", "vs", "versus", "যুক্ত", "সম্পর্ক")


@dataclass
class QueryAnalysis:
    raw_query: str
    has_bangla: bool
    english_terms: list[str]
    expanded_terms: list[str]
    all_terms: list[str]
    sub_queries: list[str]
    requested_page: int | None
    requested_page_label: str | None
    figure_intent: bool
    deictic_intent: bool
    cross_chapter_intent: bool


@dataclass
class RetrievalBundle:
    query: str
    analysis: QueryAnalysis
    items: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    toc_hits: list[dict[str, Any]] = field(default_factory=list)
    chapters_covered: list[str] = field(default_factory=list)
    queries_run: list[str] = field(default_factory=list)
    evidence_sufficient: bool = True
    insufficiency_reason: str = ""
    retrieval_ms: float = 0.0
    used_embeddings: bool = False


def _strip_bangla_suffix(token: str) -> str:
    m = _BANGLA_SUFFIX_RE.match(token.strip())
    if m:
        return m.group(1)
    return token


def analyze_query(query: str, enable_query_expansion: bool = True) -> QueryAnalysis:
    raw = (query or "").strip()
    has_bangla = bool(_BANGLA_RE.search(raw))

    # Extract English tokens + strip Bangla suffixes attached to English tokens (e.g. "figure-এ" -> "figure")
    raw_parts = re.split(r"[\s,;?।!\"'()\[\]{}]+", raw)
    english_terms: list[str] = []
    seen_en: set[str] = set()
    expanded_terms: list[str] = []
    seen_exp: set[str] = set()

    for part in raw_parts:
        if not part:
            continue
        stripped = _strip_bangla_suffix(part)
        for cand in _ENGLISH_TOKEN_RE.findall(stripped):
            low = cand.lower()
            if len(low) >= 2 and low not in _STOPWORDS and low not in seen_en:
                seen_en.add(low)
                english_terms.append(cand)
        if enable_query_expansion:
            clean_bn = re.sub(r"[-–—]", "", part)
            for bn_key, en_list in _BANGLA_TECH_GLOSSARY.items():
                if bn_key in clean_bn:
                    for en_w in en_list:
                        if en_w not in seen_exp and en_w not in seen_en:
                            seen_exp.add(en_w)
                            expanded_terms.append(en_w)

    all_terms = english_terms + expanded_terms

    low_raw = raw.lower()
    requested_page: int | None = None
    requested_page_label: str | None = None
    m_page = re.search(r"(?:page|p\.?|পৃষ্ঠা)\s*(\d{1,4})\b", low_raw)
    if m_page:
        requested_page = int(m_page.group(1))
        requested_page_label = str(requested_page)
    else:
        m_roman = re.search(r"(?:page|p\.?)\s+([ivxlcdm]{1,6})\b", low_raw)
        if m_roman:
            requested_page_label = m_roman.group(1).lower()

    figure_intent = any(c in low_raw for c in _FIGURE_CUES)
    deictic_intent = any(c in low_raw for c in _DEICTIC_CUES)
    cross_chapter_intent = any(c in low_raw for c in _CONNECT_CUES)

    # Split multi-concept queries so cross-chapter concepts get searched independently
    sub_queries: list[str] = []
    if all_terms:
        sub_queries.append(" ".join(all_terms[:10]))
    if cross_chapter_intent:
        split_parts = re.split(
            r"\b(?:connects?\s+to|relates?\s+to|and|with|vs\.?|versus)\b|সাথে|ও",
            raw,
            flags=re.IGNORECASE,
        )
        for sp in split_parts:
            sp_terms = [
                _strip_bangla_suffix(w)
                for w in _ENGLISH_TOKEN_RE.findall(sp)
                if len(w) >= 2 and w.lower() not in _STOPWORDS
            ]
            if sp_terms:
                sq = " ".join(sp_terms[:6])
                if sq not in sub_queries:
                    sub_queries.append(sq)
    if not sub_queries and raw:
        sub_queries.append(raw[:100])

    return QueryAnalysis(
        raw_query=raw,
        has_bangla=has_bangla,
        english_terms=english_terms,
        expanded_terms=expanded_terms,
        all_terms=all_terms,
        sub_queries=sub_queries,
        requested_page=requested_page,
        requested_page_label=requested_page_label,
        figure_intent=figure_intent,
        deictic_intent=deictic_intent,
        cross_chapter_intent=cross_chapter_intent,
    )


def _safe_fts_query(terms: list[str]) -> str:
    cleaned: list[str] = []
    for t in terms:
        safe = re.sub(r"[^A-Za-z0-9_\u0980-\u09FF]", "", t).strip()
        if len(safe) >= 2 and safe.lower() not in _STOPWORDS:
            cleaned.append(f'"{safe}"')
    # Deduplicate preserving order
    uniq = list(dict.fromkeys(cleaned))[:12]
    return " OR ".join(uniq)


def _load_doc_meta_map(conn, document_ids: list[str]) -> dict[str, dict[str, Any]]:
    if not document_ids:
        return {}
    ph = ",".join("?" for _ in document_ids)
    rows = conn.execute(
        f"SELECT id, filename, version_num, stable_doc_id, content_hash, page_count FROM documents WHERE id IN ({ph})",
        tuple(document_ids),
    ).fetchall()
    return {r["id"]: dict(r) for r in rows}


def _row_to_item(row: Any, doc_meta: dict[str, dict[str, Any]], score: float, match_reason: str) -> dict[str, Any]:
    d = dict(row)
    did = d["document_id"]
    meta = doc_meta.get(did, {})
    try:
        bbox = json.loads(d.get("bbox_json") or "[]")
    except Exception:
        bbox = []
    try:
        norm_bbox = json.loads(d.get("norm_bbox_json") or "[]")
    except Exception:
        norm_bbox = []
    return {
        "chunk_id": d["id"],
        "document_id": did,
        "filename": meta.get("filename", did),
        "version_num": int(meta.get("version_num", 1) or 1),
        "stable_doc_id": meta.get("stable_doc_id", did),
        "chunk_index": int(d["chunk_index"]),
        "page_index": int(d["page_index"]),
        "page_label": str(d.get("page_label") or d["page_index"]),
        "block_type": str(d.get("block_type") or "paragraph"),
        "heading_path": str(d.get("heading_path") or ""),
        "caption": str(d.get("caption") or ""),
        "nearby_text": str(d.get("nearby_text") or ""),
        "text": str(d.get("text") or ""),
        "bbox": bbox if isinstance(bbox, list) else [],
        "norm_bbox": norm_bbox if isinstance(norm_bbox, list) else [],
        "figure_path": str(d.get("figure_path") or ""),
        "is_figure": bool(d.get("is_figure")),
        "is_uncertain": bool(d.get("is_uncertain")),
        "source_layer": str(d.get("source_layer") or "native"),
        "score": round(float(score), 4),
        "match_reason": match_reason,
    }


def _build_citation(item: dict[str, Any], index: int) -> dict[str, Any]:
    did = item["document_id"]
    pidx = item["page_index"]
    bbox = item.get("bbox") or []
    crop_url = ""
    if len(bbox) == 4:
        bb_str = ",".join(f"{float(v):.2f}" for v in bbox)
        crop_url = f"/pdf/documents/{did}/crop?page={pidx}&bbox={bb_str}"
    return {
        "index": index,
        "source_type": "document",
        "document_id": did,
        "filename": item.get("filename", did),
        "version_num": item.get("version_num", 1),
        "page_index": pidx,
        "page_label": item.get("page_label", str(pidx)),
        "heading_path": item.get("heading_path", ""),
        "kind": "figure" if item.get("is_figure") else item.get("block_type", "paragraph"),
        "caption": item.get("caption", ""),
        "bbox": bbox,
        "norm_bbox": item.get("norm_bbox", []),
        "crop_url": crop_url,
        "page_image_url": f"/pdf/documents/{did}/page/{pidx}/image",
        "is_uncertain": bool(item.get("is_uncertain")),
        "excerpt": (item.get("text") or "")[:360],
    }


def _top_chapter(heading_path: str) -> str:
    hp = (heading_path or "").strip()
    if not hp:
        return "General"
    return hp.split(">")[0].strip()


def retrieve_evidence(
    document_ids: list[str],
    query: str,
    *,
    active_document_id: str | None = None,
    active_page_index: int | None = None,
    k: int = 8,
    enable_query_expansion: bool = True,
    use_embeddings: bool = False,
    privacy_mode: str = "local_default",
) -> RetrievalBundle:
    """Retrieve grounded evidence chunks + citations from selected local documents."""
    t0 = time.perf_counter()
    clean_ids = list(dict.fromkeys(d.strip() for d in document_ids if d and d.strip()))
    analysis = analyze_query(query, enable_query_expansion=enable_query_expansion)

    if not clean_ids:
        return RetrievalBundle(
            query=query,
            analysis=analysis,
            evidence_sufficient=False,
            insufficiency_reason="No documents are currently selected in scope.",
            retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    candidates: dict[str, dict[str, Any]] = {}
    queries_run: list[str] = []
    toc_hits: list[dict[str, Any]] = []

    with get_connection() as conn:
        doc_meta = _load_doc_meta_map(conn, clean_ids)
        ph = ",".join("?" for _ in clean_ids)

        # 1. Active viewer page / figure priority (when user asks about the displayed slide)
        if active_document_id and active_document_id in clean_ids and active_page_index:
            rows = conn.execute(
                f"""
                SELECT * FROM document_chunks
                WHERE document_id = ? AND page_index = ?
                ORDER BY is_figure DESC, chunk_index ASC
                """,
                (active_document_id, int(active_page_index)),
            ).fetchall()
            boost = 12.0 if (analysis.deictic_intent or analysis.figure_intent) else 4.0
            for r in rows:
                item = _row_to_item(r, doc_meta, score=boost + (3.0 if r["is_figure"] else 0.0), match_reason="active_viewer_page")
                candidates[item["chunk_id"]] = item
            queries_run.append(f"active_page:{active_document_id}#p{active_page_index}")

        # 2. Explicit page number / printed page label request
        if analysis.requested_page is not None or analysis.requested_page_label:
            p_rows = conn.execute(
                f"""
                SELECT * FROM document_chunks
                WHERE document_id IN ({ph}) AND (page_index = ? OR LOWER(page_label) = ?)
                ORDER BY is_figure DESC, chunk_index ASC
                """,
                (*clean_ids, analysis.requested_page or -1, (analysis.requested_page_label or "").lower()),
            ).fetchall()
            for r in p_rows:
                item = _row_to_item(r, doc_meta, score=10.0, match_reason="explicit_page")
                if item["chunk_id"] not in candidates or item["score"] > candidates[item["chunk_id"]]["score"]:
                    candidates[item["chunk_id"]] = item
            queries_run.append(f"page_filter:{analysis.requested_page_label or analysis.requested_page}")

        # 3. TOC / heading match (especially important for long books)
        toc_rows = conn.execute(
            f"SELECT document_id, level, title, page_index, page_label FROM document_toc WHERE document_id IN ({ph})",
            tuple(clean_ids),
        ).fetchall()
        term_lows = [t.lower() for t in analysis.all_terms if len(t) >= 2]
        for tr in toc_rows:
            title_low = tr["title"].lower()
            overlap = sum(1 for t in term_lows if t in title_low)
            if overlap > 0:
                toc_dict = dict(tr)
                toc_dict["filename"] = doc_meta.get(tr["document_id"], {}).get("filename", "")
                toc_hits.append(toc_dict)
                # Pull top chunks on the TOC-matched page
                p_chunks = conn.execute(
                    """
                    SELECT * FROM document_chunks
                    WHERE document_id = ? AND page_index = ?
                    ORDER BY chunk_index ASC LIMIT 4
                    """,
                    (tr["document_id"], int(tr["page_index"])),
                ).fetchall()
                for r in p_chunks:
                    sc = 5.5 + overlap * 1.5
                    item = _row_to_item(r, doc_meta, score=sc, match_reason="toc_heading")
                    prev = candidates.get(item["chunk_id"])
                    if prev is None or sc > prev["score"]:
                        candidates[item["chunk_id"]] = item

        # 4. FTS5 lexical search across sub-queries (ensures cross-chapter terms all get searched)
        for sq in analysis.sub_queries:
            sq_tokens = sq.split()
            fts_q = _safe_fts_query(sq_tokens)
            if not fts_q:
                continue
            queries_run.append(f"fts:{fts_q}")
            try:
                fts_rows = conn.execute(
                    f"""
                    SELECT c.*, (-bm25(document_chunks_fts, 0.0, 0.0, 2.0, 2.5, 1.0)) AS fts_score
                    FROM document_chunks_fts f
                    JOIN document_chunks c ON c.id = f.chunk_id
                    WHERE f.document_id IN ({ph}) AND document_chunks_fts MATCH ?
                    ORDER BY bm25(document_chunks_fts, 0.0, 0.0, 2.0, 2.5, 1.0)
                    LIMIT ?
                    """,
                    (*clean_ids, fts_q, max(k * 3, 18)),
                ).fetchall()
            except Exception:
                fts_rows = []

            for rank, r in enumerate(fts_rows):
                base_sc = max(1.0, float(r["fts_score"] or 0.5)) + max(0.0, 4.0 - rank * 0.25)
                if analysis.figure_intent and r["is_figure"]:
                    base_sc += 3.5
                if r["block_type"] == "equation":
                    base_sc += 1.25
                # Exact term density boost
                txt_low = (r["text"] or "").lower()
                sq_hits = sum(1 for t in sq_tokens if t.lower() in txt_low)
                base_sc += sq_hits * 1.5
                item = _row_to_item(r, doc_meta, score=base_sc, match_reason=f"fts:{sq[:30]}")
                prev = candidates.get(item["chunk_id"])
                if prev is None:
                    candidates[item["chunk_id"]] = item
                else:
                    prev["score"] = max(prev["score"], item["score"]) + 1.0

        # 5. Optional dense embedding fusion (Run D comparator / hybrid upgrade)
        used_embeddings = False
        if use_embeddings and privacy_mode != "local_only":
            try:
                from app.pdf.service import _embed_texts
                from app.pdf.vector_store import search_qdrant

                q_vec = _embed_texts([query])[0].tolist()
                q_hits = search_qdrant(q_vec, clean_ids, k=max(k, 8))
                used_embeddings = True
                queries_run.append("qdrant_dense")
                for rank, qh in enumerate(q_hits):
                    cid = f"{qh['document_id']}:c{qh['chunk_index']}"
                    rrf_bonus = 6.0 / (rank + 2)
                    if cid in candidates:
                        candidates[cid]["score"] += rrf_bonus
                        candidates[cid]["match_reason"] += "+dense"
                    else:
                        row = conn.execute("SELECT * FROM document_chunks WHERE id = ?", (cid,)).fetchone()
                        if row:
                            candidates[cid] = _row_to_item(row, doc_meta, score=rrf_bonus, match_reason="qdrant_dense")
            except Exception:
                used_embeddings = False

        # 6. Rank & enforce chapter diversity for cross-chapter / multi-concept queries
        ranked = sorted(candidates.values(), key=lambda x: x["score"], reverse=True)
        selected: list[dict[str, Any]] = []
        selected_ids: set[str] = set()

        if analysis.cross_chapter_intent and len(ranked) > 1:
            by_chapter: dict[str, list[dict[str, Any]]] = {}
            for item in ranked:
                ch = _top_chapter(item.get("heading_path", ""))
                by_chapter.setdefault(ch, []).append(item)
            # Round-robin across chapters first so Chapter 2 and Chapter 5 both land in context
            while len(selected) < k:
                progressed = False
                for ch_items in by_chapter.values():
                    while ch_items and ch_items[0]["chunk_id"] in selected_ids:
                        ch_items.pop(0)
                    if ch_items:
                        pick = ch_items.pop(0)
                        selected.append(pick)
                        selected_ids.add(pick["chunk_id"])
                        progressed = True
                        if len(selected) >= k:
                            break
                if not progressed:
                    break
        else:
            for item in ranked[:k]:
                selected.append(item)
                selected_ids.add(item["chunk_id"])

        # 7. Inspect neighbors (adjacent chunk_index ± 1 on same page for context continuity)
        neighbor_additions: list[dict[str, Any]] = []
        for item in selected[:3]:
            for delta in (-1, 1):
                nb_idx = item["chunk_index"] + delta
                if nb_idx < 0:
                    continue
                nb_row = conn.execute(
                    """
                    SELECT * FROM document_chunks
                    WHERE document_id = ? AND page_index = ? AND chunk_index = ?
                    """,
                    (item["document_id"], item["page_index"], nb_idx),
                ).fetchone()
                if nb_row and nb_row["id"] not in selected_ids:
                    nb_item = _row_to_item(nb_row, doc_meta, score=item["score"] * 0.75, match_reason="neighbor")
                    neighbor_additions.append(nb_item)
                    selected_ids.add(nb_row["id"])
        selected.extend(neighbor_additions[:3])

        # 8. Abstention / evidence-sufficiency gate
        evidence_sufficient = True
        insufficiency_reason = ""
        if not selected:
            evidence_sufficient = False
            insufficiency_reason = "No matching passages found in the selected documents."
        elif not (analysis.deictic_intent and active_page_index):
            # Verify at least one meaningful non-stopword query concept appears in retrieved chunks
            check_terms = [t.lower() for t in analysis.all_terms if len(t) >= 3]
            if check_terms:
                combined_corpus = " ".join(
                    (it["text"] + " " + it.get("heading_path", "") + " " + it.get("caption", "")).lower()
                    for it in selected
                )
                matched_terms = [t for t in check_terms if t in combined_corpus]
                if len(matched_terms) == 0:
                    evidence_sufficient = False
                    insufficiency_reason = (
                        f"Selected documents do not contain evidence for query terms: {', '.join(check_terms[:5])}."
                    )

        citations = [_build_citation(item, idx + 1) for idx, item in enumerate(selected)]
        chapters_covered = list(
            dict.fromkeys(_top_chapter(it.get("heading_path", "")) for it in selected if it.get("heading_path"))
        )

    return RetrievalBundle(
        query=query,
        analysis=analysis,
        items=selected,
        citations=citations,
        toc_hits=toc_hits[:6],
        chapters_covered=chapters_covered,
        queries_run=queries_run,
        evidence_sufficient=evidence_sufficient,
        insufficiency_reason=insufficiency_reason,
        retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        used_embeddings=used_embeddings,
    )


def format_evidence_for_prompt(bundle: RetrievalBundle) -> str:
    """Format retrieved chunks into a clean, citation-ready context block."""
    if not bundle.items:
        return ""
    blocks: list[str] = []
    if bundle.toc_hits:
        toc_lines = [
            f"- {t['title']} ({t.get('filename', '')}, PDF p.{t['page_index']} / Printed p.{t.get('page_label', t['page_index'])})"
            for t in bundle.toc_hits[:4]
        ]
        blocks.append("[MATCHING HEADINGS / TOC]\n" + "\n".join(toc_lines))

    for idx, it in enumerate(bundle.items, start=1):
        tag_parts = [
            f"[{idx}]",
            it.get("filename", it["document_id"]),
            f"v{it.get('version_num', 1)}",
            f"PDF p.{it['page_index']}",
        ]
        if str(it.get("page_label", "")) != str(it["page_index"]):
            tag_parts.append(f"Printed p.{it['page_label']}")
        if it.get("heading_path"):
            tag_parts.append(it["heading_path"])
        if it.get("is_figure"):
            tag_parts.append("ORIGINAL_FIGURE")
        if it.get("is_uncertain"):
            tag_parts.append("UNCERTAIN_OCR")
        header = " | ".join(tag_parts)
        cite_uri = f"cite://{it['document_id']}/{it['page_index']}"
        blocks.append(f"{header}\nCitation link: [p.{it['page_index']}]({cite_uri})\n{it['text']}")

    if not bundle.evidence_sufficient and bundle.insufficiency_reason:
        blocks.append(f"[EVIDENCE_INSUFFICIENT] {bundle.insufficiency_reason}")

    return "\n\n---\n\n".join(blocks)
