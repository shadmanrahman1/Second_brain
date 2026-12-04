"""
Research / Fetch service — tiered web scraping + Tavily search.

Tier 1: httpx + BeautifulSoup  → fast static HTML pages
Tier 2: Crawl4AI               → JS-heavy modern sites
Tier 3: Scrapling               → anti-bot / Cloudflare sites

Flow:
  1. Tavily search(query) → list of {url, title, content}
  2. For each URL where content is thin: escalate through tiers
  3. Return structured list of sources with full content
"""

import re
from datetime import datetime, timedelta, timezone

import httpx
from bs4 import BeautifulSoup
from tavily import TavilyClient

from app.config import settings

_MIN_CONTENT_LENGTH = (
    settings.min_content_length
)  # chars below this → escalate to next tier
_MAX_CONTENT_LENGTH = settings.max_content_length


def is_latest_news_query(query: str) -> bool:
    text = (query or "").strip().lower()
    if not text:
        return False

    latest_markers = [
        "latest",
        "today",
        "recent",
        "currently",
        "current",
        "now",
        "breaking",
        "update",
        "news",
        "this week",
        "last night",
        "yesterday",
    ]
    return any(marker in text for marker in latest_markers)


def _parse_published_datetime(value: str | None) -> datetime | None:
    if not value:
        return None

    text = str(value).strip()
    if not text:
        return None

    # Normalize trailing Z for fromisoformat compatibility.
    text = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            dt = datetime.strptime(text[:10], fmt)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue

    return None


def has_recent_sources(sources: list[dict], days: int = 7) -> bool:
    if not sources:
        return False

    threshold = datetime.now(timezone.utc) - timedelta(days=max(days, 1))

    for src in sources:
        dt = _parse_published_datetime(src.get("published_date"))
        if dt and dt >= threshold:
            return True

    # Fallback heuristic: accept explicit current-year mentions in snippets/content when publish date is absent.
    current_year = str(datetime.now(timezone.utc).year)
    for src in sources:
        blob = " ".join(
            [
                str(src.get("title", "")),
                str(src.get("excerpt", "")),
                str(src.get("content", ""))[:1000],
            ]
        )
        if re.search(rf"\b{re.escape(current_year)}\b", blob):
            return True

    return False


def build_latest_news_digest(sources: list[dict], max_sources: int = 4) -> str:
    """Build a non-generative digest from retrieved sources for latest-news queries."""
    if not sources:
        return "I could not retrieve live sources right now, so I cannot verify the latest update safely."

    lines = [
        "Latest news digest from retrieved live sources (no inferred details):",
        "",
    ]

    for src in sources[: max(max_sources, 1)]:
        title = str(src.get("title", "Untitled source")).strip() or "Untitled source"
        url = str(src.get("url", "")).strip()
        date = str(src.get("published_date", "")).strip()
        excerpt = str(src.get("excerpt", "")).strip()
        if len(excerpt) > 260:
            excerpt = excerpt[:257].rstrip() + "..."

        lines.append(f"[{src.get('citation_index', '?')}] {title}")
        if date:
            lines.append(f"Date: {date}")
        if excerpt:
            lines.append(f"Excerpt: {excerpt}")
        if url:
            lines.append(f"URL: {url}")
        lines.append("")

    lines.append(
        "If you want, I can open one of these sources and extract only the confirmed match score, scorers, and date."
    )

    return "\n".join(lines).strip()


def _search_tavily(tavily: TavilyClient, query: str) -> dict:
    base_kwargs = {
        "max_results": settings.tavily_max_results,
        "include_answer": False,
    }
    preferred_kwargs = {
        **base_kwargs,
        "search_depth": "advanced",
    }

    if is_latest_news_query(query):
        preferred_kwargs.update(
            {
                "topic": "news",
                "days": settings.tavily_news_days,
            }
        )

    # Try richer parameters first. If unsupported by SDK/API version, gracefully fallback.
    try:
        return tavily.search(query, **preferred_kwargs)
    except TypeError:
        pass
    except Exception:
        try:
            return tavily.search(query, **base_kwargs)
        except Exception:
            raise

    try:
        return tavily.search(query, **base_kwargs)
    except TypeError:
        return tavily.search(query, max_results=settings.tavily_max_results)


async def _fetch_tier1(url: str) -> str:
    """Simple httpx + BeautifulSoup. Works on static pages."""
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            resp = await client.get(url, headers={"User-Agent": "StudyMindBot/1.0"})
            resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        # Remove nav, footer, scripts
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)[:_MAX_CONTENT_LENGTH]
    except Exception as e:
        print(f"⚠️  Tier 1 fetch failed for {url}: {str(e)}")
        return ""


async def _fetch_tier2(url: str) -> str:
    """Crawl4AI — handles JS-heavy sites, returns LLM-ready markdown."""
    try:
        from crawl4ai import AsyncWebCrawler

        async with AsyncWebCrawler(verbose=False) as crawler:
            result = await crawler.arun(url=url)
            return result.markdown[:_MAX_CONTENT_LENGTH] if result.success else ""
    except Exception as e:
        print(f"⚠️  Tier 2 fetch failed for {url}: {str(e)}")
        return ""


async def _fetch_tier3(url: str) -> str:
    """Scrapling — stealth mode for Cloudflare-protected sites."""
    try:
        from scrapling import Fetcher

        fetcher = Fetcher(auto_match=False)
        page = fetcher.get(url, stealthy_headers=True)
        return page.get_all_text(ignore_tags=["script", "style"])[:_MAX_CONTENT_LENGTH]
    except Exception as e:
        print(f"⚠️  Tier 3 fetch failed for {url}: {str(e)}")
        return ""


async def fetch_url(url: str) -> str:
    """Smart router — tries fastest tier first, escalates only if needed."""
    content = await _fetch_tier1(url)
    if len(content) >= _MIN_CONTENT_LENGTH:
        return content

    content = await _fetch_tier2(url)
    if len(content) >= _MIN_CONTENT_LENGTH:
        return content

    return await _fetch_tier3(url)


async def run_research(query: str) -> list[dict]:
    """
    Run Tavily search + fetch full content for each source.
    Returns list of {title, url, content, excerpt}.
    """
    tavily = TavilyClient(api_key=settings.tavily_api_key)

    # Tavily returns pre-extracted content snippets too
    try:
        results = _search_tavily(tavily, query)
        sources = results.get("results", [])
    except Exception as e:
        print(f"❌ Tavily search failed: {str(e)}")
        return []

    enriched = []
    for i, src in enumerate(sources):
        url = src.get("url", "")
        title = src.get("title", f"Source {i + 1}")
        tavily_snippet = src.get("content", "")
        published_date = (
            src.get("published_date")
            or src.get("published_datetime")
            or src.get("published_time")
            or src.get("date")
        )

        # Use Tavily's own excerpt if good enough; otherwise fetch full page
        if len(tavily_snippet) >= _MIN_CONTENT_LENGTH:
            full_content = tavily_snippet
        else:
            full_content = await fetch_url(url)

        enriched.append(
            {
                "title": title,
                "url": url,
                "content": full_content or tavily_snippet,
                "excerpt": (full_content or tavily_snippet)[:300],
                "citation_index": i + 1,
                "published_date": published_date,
            }
        )

    return enriched


def build_research_context(sources: list[dict]) -> str:
    """Format sources into a single context string for the AI prompt."""
    parts = []
    for src in sources:
        date_line = (
            f"Date: {src.get('published_date')}\n" if src.get("published_date") else ""
        )
        parts.append(
            f"[{src['citation_index']}] {src['title']}\nURL: {src['url']}\n{date_line}\n{src['content']}"
        )
    return "\n\n---\n\n".join(parts)
