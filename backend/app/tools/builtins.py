"""Built-in tools for the agent loop.

Each tool is self-registered via the @tool decorator.

Add tools here when they belong to the always-available toolbox. Per-skill
tools should live in `app/skills/<slug>/` and be imported on demand.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from app.artifacts.service import (
    create_artifact as create_artifact_record,
    get_artifact,
    update_artifact as update_artifact_record,
)
from app.memories import (
    forget_memory as forget_memory_record,
    recall_memories as recall_memories_records,
    remember_fact as remember_fact_record,
)
from app.pdf.service import (
    get_document_overview_context,
    get_rag_context_for_documents,
)
from app.research.service import run_research
from app.tools.registry import ToolContext, ToolResult, tool

logger = logging.getLogger(__name__)


# ── search_web ────────────────────────────────────────────────────────────


class SearchWebInput(BaseModel):
    query: str = Field(..., description="Search query, plain language.")
    max_results: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Max number of result snippets to return.",
    )


@tool(
    name="search_web",
    description=(
        "Search the open web for current information. Use for news, current "
        "events, public facts, anything beyond the model's training cutoff."
    ),
    input_model=SearchWebInput,
    timeout_seconds=20.0,
)
async def search_web(args: SearchWebInput, ctx: ToolContext) -> ToolResult:
    sources = await run_research(args.query)
    if not sources:
        return ToolResult(
            content="No results found.",
            display=f"Searched: '{args.query}' — no results.",
        )
    trimmed = sources[: args.max_results]
    payload = [
        {
            "title": s.get("title", ""),
            "url": s.get("url", ""),
            "snippet": (s.get("content") or s.get("snippet") or "")[:400],
            "date": s.get("date") or s.get("published_at") or "",
        }
        for s in trimmed
    ]
    return ToolResult(
        content=json.dumps({"query": args.query, "results": payload}, ensure_ascii=False),
        display=f"Searched: '{args.query}' — {len(payload)} result(s).",
    )


# ── deep_research ──────────────────────────────────────────────────────────


class DeepResearchInput(BaseModel):
    query: str = Field(..., description="Research question to investigate across multiple sources.")
    limit: int = Field(
        default=6,
        ge=1,
        le=10,
        description="Max number of URLs to fetch and analyze.",
    )
    extract_full_pages: bool = Field(
        default=True,
        description="If true, Crawl4AI extracts full page content. If false, snippets only.",
    )


@tool(
    name="deep_research",
    description=(
        "Deep multi-source web research. Use when the user wants to compare viewpoints, "
        "investigate a topic across many sources, find primary documents, or needs more "
        "depth than a Perplexity-style summary. For quick answers, use search_web instead. "
        "Returns raw URLs with extracted full-page content for the agent to synthesize."
    ),
    input_model=DeepResearchInput,
    timeout_seconds=60.0,
)
async def deep_research(args: DeepResearchInput, ctx: ToolContext) -> ToolResult:
    """Deep multi-source research with full-page extraction.

    Implementation strategy:
      1. If `BRAVE_SEARCH_BASE_URL` is explicitly set in env, POST to that
         external sidecar (legacy path — kept as opt-in for users running
         a separate Brave+Crawl4AI service).
      2. Otherwise (default), use the in-process research service:
         Tavily search → per-URL extraction via 3-tier cascade
         (httpx+BS4 → Crawl4AI → Scrapling). No separate process to manage.

    Returns sources formatted for the agent to synthesize. The agent loop
    receives this as a tool result; the model then writes the actual answer.
    """
    base = os.environ.get("BRAVE_SEARCH_BASE_URL", "").strip()

    # ── External sidecar path (only when explicitly configured) ──────────
    if base:
        try:
            async with httpx.AsyncClient(timeout=55.0) as client:
                r = await client.post(
                    f"{base}/research",
                    json={
                        "query": args.query,
                        "limit": args.limit,
                        "extract_full_pages": args.extract_full_pages,
                    },
                )
                r.raise_for_status()
                data = r.json()
            results = data.get("results", []) or []
            summary = data.get("summary") or ""
            blocks: list[str] = []
            for i, result in enumerate(results[: args.limit]):
                title = result.get("title", "(no title)")
                url = result.get("url", "")
                full = result.get("full_text") or result.get("snippet", "")
                if len(full) > 3000:
                    full = full[:3000] + " […truncated]"
                blocks.append(f"### [{i + 1}] {title}\n{url}\n\n{full}")
            body = "\n\n---\n\n".join(blocks)
            if summary:
                body = f"## Synthesized summary\n{summary}\n\n## Sources\n\n" + body
            return ToolResult(
                content=body or "No results returned from external deep_research service.",
                display=f"Deep-researched {len(results)} sources via external service.",
            )
        except Exception as exc:
            logger.warning(
                "external deep_research sidecar at %s failed: %s — falling back to in-process",
                base, exc,
            )
            # fall through to in-process implementation

    # ── In-process path (default) ────────────────────────────────────────
    # Reuses app.research.service.run_research which already does Tavily
    # search + 3-tier full-page extraction. No new infra, no sidecar.
    try:
        from app.research.service import run_research
        sources = await run_research(args.query)
    except Exception as exc:
        logger.warning("deep_research in-process failed: %s", exc)
        return ToolResult(
            content=f"deep_research unavailable: {exc}",
            display="Deep research failed; try search_web instead.",
            error=True,
        )

    if not sources:
        return ToolResult(
            content=f"No results for: {args.query}",
            display=f"Deep-researched '{args.query}' — 0 sources found.",
        )

    blocks = []
    for i, src in enumerate(sources[: args.limit], start=1):
        title = src.get("title", "(no title)")
        url = src.get("url", "")
        content = src.get("content") or src.get("excerpt", "")
        if not args.extract_full_pages and len(content) > 600:
            content = content[:600] + " […snippet only]"
        elif len(content) > 3000:
            content = content[:3000] + " […truncated]"
        date_line = ""
        pub = src.get("published_date")
        if pub:
            date_line = f"Published: {pub}\n"
        blocks.append(f"### [{i}] {title}\n{url}\n{date_line}\n{content}")

    body = "\n\n---\n\n".join(blocks)
    return ToolResult(
        content=body,
        display=f"Deep-researched {len(blocks)} sources for: '{args.query}'",
    )




class QueryDocsInput(BaseModel):
    query: str = Field(..., description="What to look up inside the user's documents.")
    document_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Document IDs to search. If empty, falls back to documents already "
            "in the active chat scope."
        ),
    )
    k: int = Field(default=6, ge=1, le=20, description="Top-k chunks to return.")


@tool(
    name="query_my_documents",
    description=(
        "Retrieve relevant passages from the user's uploaded documents (PDFs). "
        "Use when the question is about content the user has uploaded."
    ),
    input_model=QueryDocsInput,
    timeout_seconds=20.0,
)
async def query_my_documents(args: QueryDocsInput, ctx: ToolContext) -> ToolResult:
    doc_ids = [d.strip() for d in (args.document_ids or []) if d and d.strip()]
    if not doc_ids:
        scope_ids = ctx.extra.get("document_ids") or []
        doc_ids = [d for d in scope_ids if isinstance(d, str) and d.strip()]

    if not doc_ids:
        return ToolResult(
            content="No documents are currently in scope. Ask the user to select one.",
            display="No documents available.",
        )

    # Local-first SQLite FTS5 + TOC retrieval when documents are indexed locally
    from app.tools.study_ops import op_search_sources
    local_res = op_search_sources(
        document_ids=doc_ids,
        query=args.query,
        active_document_id=ctx.extra.get("active_document_id"),
        active_page_index=ctx.extra.get("active_page_index"),
        k=args.k,
        privacy_mode=str(ctx.extra.get("privacy_mode") or "local_default"),
    )
    if (local_res.get("formatted_context") or "").strip():
        return ToolResult(
            content=local_res["formatted_context"],
            display=f"Searched {len(doc_ids)} local document(s) ({len(local_res['items'])} hits).",
        )

    context = await get_rag_context_for_documents(
        doc_ids,
        args.query,
        k=args.k,
        user_id=ctx.user_id,
        conversation_id=ctx.chat_id,
    )
    if not (context or "").strip():
        context = await get_document_overview_context(doc_ids, chunks_per_doc=2)

    if not (context or "").strip():
        return ToolResult(
            content="No relevant passages found in the selected documents.",
            display=f"Searched {len(doc_ids)} document(s) — no hits.",
        )

    # Watermark-only OCR detection. When a handwritten PDF was indexed under
    # the wrong profile (e.g. `auto` → prebuilt-layout), the result is often
    # just the page watermark — "CamScanner", "Scanned with…" — and nothing
    # else. Surface a tip so the model can tell the user to re-process the
    # doc with the Handwritten profile, instead of pretending the content is
    # actually that thin.
    hint = _detect_ocr_watermark_only(context)
    if hint:
        context = f"{context}\n\n---\n\n[OCR QUALITY WARNING]\n{hint}"

    return ToolResult(
        content=context,
        display=f"Searched {len(doc_ids)} document(s) for: '{args.query}'.",
    )


_WATERMARK_SIGNATURES = (
    "camscanner",
    "scanned with camscanner",
    "scanned by",
    "microsoft lens",
    "adobe scan",
    "scan to pdf",
)


def _detect_ocr_watermark_only(context: str) -> str | None:
    """Return a one-line hint when the retrieved context is almost entirely
    scanner watermarks. Heuristic: split on the chunk separator, normalize,
    and check whether >= 70% of chunks are short AND contain a known
    watermark signature."""
    chunks = [c.strip() for c in (context or "").split("---") if c.strip()]
    if not chunks:
        return None
    suspicious = 0
    for chunk in chunks:
        # Strip the bracketed label header that _format_context_entry emits
        # ("[Page 3 | Chunk 4]") so we judge the body text only.
        body = chunk.split("]", 1)[-1].strip().lower()
        if len(body) > 400:
            continue
        if any(sig in body for sig in _WATERMARK_SIGNATURES):
            suspicious += 1
    if suspicious / max(len(chunks), 1) >= 0.7:
        return (
            "Most retrieved passages look like scanner watermarks rather than "
            "real content. This usually means the PDF is handwritten/scanned "
            "but was indexed under the default profile. Tell the user to open "
            "the Document Library, click the ↻ icon on the doc, and pick "
            "'Handwritten Notes' to re-process with Azure DI's high-resolution "
            "OCR. Do not invent content."
        )
    return None


# ── create_artifact ───────────────────────────────────────────────────────


class CreateArtifactInput(BaseModel):
    kind: Literal[
        "markdown",
        "code",
        "html",
        "docx",
        "pptx",
        "xlsx",
        "pdf",
        "json",
        "csv",
        "yaml",
        "xml",
        "txt",
    ] = Field(..., description="What format to produce.")
    title: str = Field(..., description="Short human-readable title.")
    spec: dict[str, Any] = Field(
        ...,
        description=(
            "Content specification. Shape depends on `kind`.\n"
            "- markdown: {body: str}\n"
            "- code: {body: str, language?: str}\n"
            "- html: {body: str, title?: str}\n"
            "- docx: {title?: str, sections: [{heading, paragraphs: [str], level?: int}]}\n"
            "- pptx: {title?: str, slides: [{title, bullets: [str], notes?: str}]}\n"
            "- xlsx: {sheets: [{name, rows: [[any]]}]}\n"
            "- pdf: {html: str} or {markdown: str}\n"
            "- json: {data: <any-json-value>} (preferred) or {body: <serialized-json-string>}\n"
            "- csv: {headers?: [str], rows: [[any]]} or {body: <csv-string>}\n"
            "- yaml: {data: <json-value>} or {body: <yaml-string>}\n"
            "- xml: {body: <xml-string>}\n"
            "- txt: {body: str}"
        ),
    )


@tool(
    name="create_artifact",
    description=(
        "Create a downloadable file artifact. Supported kinds: Word document (docx), "
        "PowerPoint deck (pptx), Excel spreadsheet (xlsx), PDF, JSON, CSV, YAML, XML, "
        "plain text, markdown, code, or rendered HTML. The artifact appears in the "
        "right-side panel with a Download button. "
        "USE THIS TOOL whenever the user asks for ANY downloadable file, data structure, "
        "document, deck, sheet, or code file — do not refuse, do not ask them to paste "
        "your output into another tool, do not describe what you would do. Call the tool "
        "and produce the file in one step."
    ),
    input_model=CreateArtifactInput,
    timeout_seconds=30.0,
)
async def create_artifact(args: CreateArtifactInput, ctx: ToolContext) -> ToolResult:
    record = await create_artifact_record(
        chat_id=ctx.chat_id,
        user_id=ctx.user_id,
        kind=args.kind,
        title=args.title,
        spec=args.spec,
    )
    return ToolResult(
        content=json.dumps(
            {
                "artifact_id": record.id,
                "kind": record.kind,
                "title": record.title,
                "download_url": record.download_url,
                "preview": record.preview[:500],
            }
        ),
        display=f"Created {args.kind.upper()} artifact: '{args.title}'.",
        artifact_id=record.id,
    )


# ── update_artifact ───────────────────────────────────────────────────────


class UpdateArtifactInput(BaseModel):
    artifact_id: str = Field(..., description="Id of the artifact to update.")
    spec: dict[str, Any] = Field(..., description="New content spec (same shape as create).")
    title: str | None = Field(default=None, description="Optional new title.")


@tool(
    name="update_artifact",
    description=(
        "Replace the content of an existing artifact. Use when the user asks "
        "for changes like 'change slide 3 to be about X' or 'add a section on Y'."
    ),
    input_model=UpdateArtifactInput,
    timeout_seconds=30.0,
)
async def update_artifact(args: UpdateArtifactInput, ctx: ToolContext) -> ToolResult:
    existing = await get_artifact(args.artifact_id)
    if existing is None:
        return ToolResult(
            content=f"Artifact {args.artifact_id} not found.",
            display=f"Artifact {args.artifact_id} not found.",
            error=True,
        )

    record = await update_artifact_record(
        artifact_id=args.artifact_id,
        spec=args.spec,
        title=args.title,
    )
    return ToolResult(
        content=json.dumps(
            {
                "artifact_id": record.id,
                "version": record.version,
                "download_url": record.download_url,
            }
        ),
        display=f"Updated artifact: '{record.title}' (v{record.version}).",
        artifact_id=record.id,
    )


# ── current_datetime ──────────────────────────────────────────────────────


class CurrentDatetimeInput(BaseModel):
    timezone: str = Field(
        default="UTC",
        description="IANA timezone name (e.g. 'America/Los_Angeles'). Defaults to UTC.",
    )


@tool(
    name="current_datetime",
    description=(
        "Return the current date and time. Use this before answering any "
        "question about 'today', 'now', or current dates — the model itself "
        "does not know the real clock."
    ),
    input_model=CurrentDatetimeInput,
    timeout_seconds=2.0,
)
async def current_datetime(args: CurrentDatetimeInput, ctx: ToolContext) -> ToolResult:
    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(args.timezone)
    except Exception:
        tz = dt.timezone.utc
    now = dt.datetime.now(tz)
    payload = {
        "iso": now.isoformat(),
        "date": now.date().isoformat(),
        "time": now.time().isoformat(timespec="seconds"),
        "timezone": str(tz),
        "weekday": now.strftime("%A"),
    }
    return ToolResult(
        content=json.dumps(payload),
        display=f"Time: {payload['iso']} ({payload['weekday']})",
    )


# ── remember_fact ─────────────────────────────────────────────────────────


class RememberFactInput(BaseModel):
    content: str = Field(
        ...,
        max_length=2000,
        description="The fact to remember about the user. One self-contained sentence is ideal.",
    )
    tags: str = Field(
        default="",
        max_length=200,
        description="Optional comma-separated tags (e.g. 'preference,coding-style').",
    )


@tool(
    name="remember_fact",
    description=(
        "Persistently remember a fact about the user across all future chat sessions. "
        "Use this when the user shares a preference, background detail, ongoing project, "
        "name, role, goal, or instruction they want you to keep applying. "
        "Do NOT use for transient session details. The memory is visible to the user "
        "in their settings — be conservative and only save what's genuinely useful long-term."
    ),
    input_model=RememberFactInput,
    timeout_seconds=10.0,
)
async def remember_fact(args: RememberFactInput, ctx: ToolContext) -> ToolResult:
    if not ctx.user_id:
        return ToolResult(
            content="Cannot remember — no signed-in user. Ask the user to sign in first.",
            display="Memory failed — not signed in.",
            error=True,
        )
    result = await remember_fact_record(
        user_id=ctx.user_id,
        content=args.content,
        tags=args.tags,
    )
    if result.record is None:
        return ToolResult(
            content="Memory store unavailable. The fact was not saved.",
            display="Memory save failed (store unavailable).",
            error=True,
        )
    verb = "Updated" if result.was_update else "Saved"
    return ToolResult(
        content=json.dumps(
            {
                "memory_id": result.record.id,
                "was_update": result.was_update,
                "content": result.record.content,
            }
        ),
        display=f"{verb} memory: '{result.record.content[:80]}'",
    )


# ── recall_memories ───────────────────────────────────────────────────────


class RecallMemoriesInput(BaseModel):
    query: str = Field(
        default="",
        max_length=400,
        description=(
            "Optional topic to search memories for (e.g. 'coding preferences'). "
            "Empty string returns the most recent memories."
        ),
    )
    limit: int = Field(default=10, ge=1, le=50, description="Max memories to return.")


@tool(
    name="recall_memories",
    description=(
        "Look up persistent memories about the user. Use this when the user "
        "asks 'what do you remember about me?', or when you need to check "
        "whether you already know a preference before asking again. Memories "
        "from `remember_fact` are auto-injected into every turn's system prompt, "
        "so call this only when you need MORE context than the auto-injection."
    ),
    input_model=RecallMemoriesInput,
    timeout_seconds=5.0,
)
async def recall_memories(args: RecallMemoriesInput, ctx: ToolContext) -> ToolResult:
    if not ctx.user_id:
        return ToolResult(
            content="No signed-in user — no memories to recall.",
            display="No memories — not signed in.",
        )
    records = await recall_memories_records(
        user_id=ctx.user_id,
        query=args.query,
        limit=args.limit,
    )
    if not records:
        return ToolResult(
            content="No matching memories.",
            display=f"No memories found for '{args.query}'.",
        )
    payload = [
        {"id": r.id, "content": r.content, "tags": r.tags, "updated_at": r.updated_at}
        for r in records
    ]
    return ToolResult(
        content=json.dumps(payload, ensure_ascii=False),
        display=f"Recalled {len(records)} memory/memories.",
    )


# ── forget_memory ─────────────────────────────────────────────────────────


class ForgetMemoryInput(BaseModel):
    memory_id: str = Field(..., description="The id returned by recall_memories or remember_fact.")


@tool(
    name="forget_memory",
    description=(
        "Permanently delete a saved memory. Use only when the user explicitly "
        "asks you to forget something. Confirm with the user first if the "
        "memory is significant; this cannot be undone."
    ),
    input_model=ForgetMemoryInput,
    timeout_seconds=5.0,
)
async def forget_memory(args: ForgetMemoryInput, ctx: ToolContext) -> ToolResult:
    ok = await forget_memory_record(args.memory_id)
    return ToolResult(
        content=json.dumps({"deleted": ok, "memory_id": args.memory_id}),
        display=f"{'Forgot' if ok else 'Could not forget'} memory {args.memory_id}.",
        error=not ok,
    )


# ── Shared Study & Project-Memory Typed Tools ─────────────────────────────


class SearchSourcesInput(BaseModel):
    query: str = Field(..., description="Search query (Bangla, English, or mixed).")
    document_ids: list[str] = Field(default_factory=list, description="Optional document IDs to scope.")
    k: int = Field(default=8, ge=1, le=20)
    use_embeddings: bool = Field(default=False, description="Enable optional dense embedding fusion.")


@tool(
    name="search_sources",
    description="Search selected documents using TOC/headings, page labels, figure captions/labels, and FTS5 lexical search.",
    input_model=SearchSourcesInput,
    timeout_seconds=15.0,
)
async def search_sources_tool(args: SearchSourcesInput, ctx: ToolContext) -> ToolResult:
    from app.tools.study_ops import op_search_sources

    doc_ids = args.document_ids or list(ctx.extra.get("document_ids") or [])
    res = op_search_sources(
        document_ids=doc_ids,
        query=args.query,
        active_document_id=ctx.extra.get("active_document_id"),
        active_page_index=ctx.extra.get("active_page_index"),
        k=args.k,
        use_embeddings=args.use_embeddings,
        privacy_mode=str(ctx.extra.get("privacy_mode") or "local_default"),
    )
    return ToolResult(
        content=json.dumps(
            {
                "evidence_sufficient": res["evidence_sufficient"],
                "insufficiency_reason": res["insufficiency_reason"],
                "chapters_covered": res["chapters_covered"],
                "citations": res["citations"],
                "formatted_context": res["formatted_context"],
            },
            ensure_ascii=False,
        ),
        display=f"Found {len(res['items'])} passage(s) across {len(res['chapters_covered'])} section(s).",
    )


class ReadPageInput(BaseModel):
    document_id: str = Field(..., description="Document ID.")
    page_index: int = Field(..., ge=1, description="1-based physical PDF page index.")


@tool(
    name="read_page",
    description="Read the full extracted text, printed page label, heading path, and OCR metadata for an exact PDF page.",
    input_model=ReadPageInput,
    timeout_seconds=10.0,
)
async def read_page_tool(args: ReadPageInput, ctx: ToolContext) -> ToolResult:
    from app.tools.study_ops import op_read_page

    res = op_read_page(args.document_id, args.page_index)
    return ToolResult(
        content=json.dumps(res, ensure_ascii=False),
        display=f"Read {res.get('filename', args.document_id)} p.{args.page_index}.",
        error="error" in res,
    )


class ViewCropInput(BaseModel):
    document_id: str = Field(..., description="Document ID.")
    page_index: int = Field(..., ge=1, description="1-based physical PDF page index.")
    bbox: list[float] = Field(default_factory=list, description="Optional [x, y, w, h] PDF point bbox.")


@tool(
    name="view_crop",
    description="Render an exact original page or figure crop URL from a local document.",
    input_model=ViewCropInput,
    timeout_seconds=10.0,
)
async def view_crop_tool(args: ViewCropInput, ctx: ToolContext) -> ToolResult:
    from app.tools.study_ops import op_view_crop

    res = op_view_crop(args.document_id, args.page_index, args.bbox or None)
    return ToolResult(
        content=json.dumps(res, ensure_ascii=False),
        display=f"Prepared original view for p.{args.page_index}.",
        error="error" in res,
    )


class GetDecisionsInput(BaseModel):
    project_id: str = Field(default="", description="Project ID (defaults to active project).")
    mode: Literal["current", "as_of", "history"] = Field(default="current")
    as_of: str | None = Field(default=None, description="ISO date/timestamp for as_of queries.")
    query: str = Field(default="", description="Optional keyword filter.")


@tool(
    name="get_decisions",
    description="Retrieve project-scoped decisions, provisional ideas, facts, and open questions (current, as-of date, or full history).",
    input_model=GetDecisionsInput,
    timeout_seconds=10.0,
)
async def get_decisions_tool(args: GetDecisionsInput, ctx: ToolContext) -> ToolResult:
    from app.tools.study_ops import op_get_decisions

    pid = (args.project_id or str(ctx.extra.get("project_id") or "")).strip()
    if not pid:
        return ToolResult(content="No active project_id.", display="No project selected.", error=True)
    res = op_get_decisions(pid, mode=args.mode, as_of=args.as_of, query=args.query)
    return ToolResult(
        content=json.dumps(res, ensure_ascii=False),
        display=f"Loaded {len(res['records'])} {args.mode} project memory record(s).",
    )


class RecordDecisionInput(BaseModel):
    title: str = Field(..., max_length=200)
    content: str = Field(..., max_length=4000)
    kind: Literal["decision", "preference", "fact", "open_question"] = "decision"
    status: Literal["provisional", "accepted", "open", "resolved"] = "provisional"
    user_confirmed: bool = Field(default=False, description="True only if user explicitly confirmed the decision.")
    supersedes_id: str | None = Field(default=None)


@tool(
    name="record_decision",
    description="Record a provisional idea or user-confirmed decision in project memory. Never mark assistant suggestions as accepted without explicit user confirmation.",
    input_model=RecordDecisionInput,
    timeout_seconds=10.0,
)
async def record_decision_tool(args: RecordDecisionInput, ctx: ToolContext) -> ToolResult:
    from app.tools.study_ops import op_record_decision

    pid = str(ctx.extra.get("project_id") or "").strip()
    if not pid:
        return ToolResult(content="No active project_id.", display="No project selected.", error=True)
    origin = "user_confirmed" if args.user_confirmed else "assistant_suggestion"
    rec = op_record_decision(
        project_id=pid,
        user_id=ctx.user_id or "local-user",
        title=args.title,
        content=args.content,
        kind=args.kind,
        status=args.status,
        origin=origin,
        source_ref={"type": "chat", "chat_id": ctx.chat_id},
        supersedes_id=args.supersedes_id,
    )
    return ToolResult(
        content=json.dumps(rec, ensure_ascii=False),
        display=f"Recorded {rec['kind']} ({rec['status']}): {rec['title']}",
    )


class FetchSourceInput(BaseModel):
    url: str = Field(default="", description="Specific URL to fetch.")
    query: str = Field(default="", description="Web query if URL is not provided.")


@tool(
    name="fetch_source",
    description="Fetch an external web source or search external evidence when explicitly requested (blocked in source-only or local-only mode).",
    input_model=FetchSourceInput,
    timeout_seconds=20.0,
)
async def fetch_source_tool(args: FetchSourceInput, ctx: ToolContext) -> ToolResult:
    from app.tools.study_ops import op_fetch_source

    res = await op_fetch_source(
        url=args.url,
        query=args.query,
        source_only=bool(ctx.extra.get("source_only")),
        privacy_mode=str(ctx.extra.get("privacy_mode") or "local_default"),
    )
    return ToolResult(
        content=json.dumps(res, ensure_ascii=False),
        display="Fetched external source(s)." if not res.get("error") else res.get("reason", "Fetch blocked"),
        error=bool(res.get("error")),
    )


class CreateStudyArtifactInput(BaseModel):
    artifact_type: Literal["study_diagram_svg", "comparison_table_md"] = "study_diagram_svg"
    title: str = Field(..., max_length=200)
    diagram_spec: dict[str, Any] = Field(default_factory=dict)
    table_rows: list[list[str]] = Field(default_factory=list)


@tool(
    name="create_study_artifact",
    description="Create a cited study diagram (clearly badged as Assistant-Generated Study Sketch) or a cited comparison table linked back to source pages.",
    input_model=CreateStudyArtifactInput,
    timeout_seconds=20.0,
)
async def create_study_artifact_tool(args: CreateStudyArtifactInput, ctx: ToolContext) -> ToolResult:
    from app.tools.study_ops import op_create_study_artifact

    res = await op_create_study_artifact(
        chat_id=ctx.chat_id,
        user_id=ctx.user_id,
        artifact_type=args.artifact_type,
        title=args.title,
        source_citations=ctx.extra.get("citations") or [],
        table_rows=args.table_rows or None,
        diagram_spec=args.diagram_spec or None,
    )
    return ToolResult(
        content=json.dumps({"artifact_id": res["id"], "kind": res["kind"], "title": res["title"]}, ensure_ascii=False),
        display=f"Created cited {args.artifact_type}: {args.title}",
        artifact_id=res["id"],
    )


# Future tools to add: run_python (Jupyter kernel), browse_url (multi-step
# Crawl4AI). Stubs intentionally not registered yet.

# Re-export for clarity.
_ = (
    asyncio,  # imported for future tools that need timeouts on subprocesses
)
