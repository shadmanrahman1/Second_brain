from fastapi import APIRouter

from app.config import settings
from app.research.schemas import (
    ResearchSearchRequest,
    ResearchSearchResponse,
    SourceItem,
)
from app.research.service import (
    run_research,
    build_research_context,
    is_latest_news_query,
    has_recent_sources,
    build_latest_news_digest,
)
from app.router.model_router import OR_CHAT_MODELS, OR_FALLBACK_MODEL, choose_model

router = APIRouter()


def _openrouter_retry_order(primary_model_id: str) -> list[str]:
    candidates: list[str] = []

    for item in OR_CHAT_MODELS:
        model_id = str(item.get("id", "")).strip()
        if model_id:
            candidates.append(model_id)

    if OR_FALLBACK_MODEL and OR_FALLBACK_MODEL not in candidates:
        candidates.append(OR_FALLBACK_MODEL)

    if OR_FALLBACK_MODEL in candidates:
        candidates = [m for m in candidates if m != OR_FALLBACK_MODEL] + [
            OR_FALLBACK_MODEL
        ]

    ordered = [primary_model_id] + [m for m in candidates if m != primary_model_id]

    seen: set[str] = set()
    deduped: list[str] = []
    for model_id in ordered:
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        deduped.append(model_id)

    return deduped


@router.post("/search", response_model=ResearchSearchResponse)
async def search(req: ResearchSearchRequest):
    """
    Run web research: Tavily search → fetch sources → synthesis.
    For latest/current-news queries, return a deterministic source-grounded digest
    to avoid stale/fabricated match details.
    """
    sources = await run_research(req.query)
    source_items = [
        SourceItem(**{k: v for k, v in s.items() if k != "content"}) for s in sources
    ]

    if not sources:
        return ResearchSearchResponse(
            answer=(
                "I could not retrieve live web sources for this query right now, so I cannot verify a latest update safely. "
                "Please retry in a moment or refine the query with team + competition + date."
            ),
            sources=[],
            model="system/guidance",
        )

    if is_latest_news_query(req.query):
        if not has_recent_sources(sources, settings.tavily_news_days):
            return ResearchSearchResponse(
                answer=(
                    "I found web sources, but none were clearly recent enough to verify the latest update with confidence. "
                    "I can summarize available sources, but I should not assert a latest match result yet."
                ),
                sources=source_items,
                model="system/guidance",
            )

        return ResearchSearchResponse(
            answer=build_latest_news_digest(sources),
            sources=source_items,
            model="system/guidance",
        )

    context = build_research_context(sources)

    from openai import AsyncOpenAI
    from app.chat.prompts import build_system_prompt

    client = AsyncOpenAI(
        api_key=settings.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
    )
    system_prompt = build_system_prompt("research", context)

    provider, primary_model_id = choose_model("research")
    model_id = primary_model_id
    response = None
    last_error: Exception | None = None

    for candidate_model_id in _openrouter_retry_order(primary_model_id):
        try:
            response = await client.chat.completions.create(
                model=candidate_model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": req.query},
                ],
                max_tokens=4096,
                # OpenRouter returns the real charged cost in usage.cost when
                # this flag is set. The billing logger reads it instead of
                # computing from a static price table.
                extra_body={"usage": {"include": True}},
            )
            model_id = candidate_model_id
            break
        except Exception as exc:
            last_error = exc

    if response is None:
        if last_error is not None:
            raise last_error
        raise RuntimeError("No OpenRouter model candidates available.")

    # Best-effort cost log; never fails research even if billing is down.
    try:
        from app.billing.logger import schedule_log_openrouter_response
        schedule_log_openrouter_response(
            response=response,
            user_id=getattr(req, "user_id", None),
            model_id=model_id,
            task_type="research",
            conversation_id=getattr(req, "chat_id", None),
        )
    except Exception:
        pass

    answer = response.choices[0].message.content or ""

    return ResearchSearchResponse(
        answer=answer,
        sources=source_items,
        model=f"{provider}/{model_id}",
    )
