"""High-level memory operations.

Wraps `appwrite_sync` with async dispatch + dedupe and exposes a relevance
ranker so the agent loop can inject the top-N most relevant memories into
the per-turn system prompt without spending tokens on irrelevant ones.

Dedup: when remembering a new fact, if any existing memory shares >=80% of
its tokens with the new content we update that one instead of appending —
prevents the memory store from accumulating "I'm a CS student" 14 times.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import re
from dataclasses import dataclass

from app.memories import appwrite_sync
from app.memories.schemas import MemoryRecord


@dataclass
class _RememberResult:
    record: MemoryRecord | None
    was_update: bool


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 2}


def _similarity(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(len(ta | tb), 1)


# ── Async public API ──────────────────────────────────────────────────────


async def list_memories(user_id: str, limit: int = 200) -> list[MemoryRecord]:
    return await asyncio.to_thread(appwrite_sync.list_for_user_sync, user_id, limit)


async def remember_fact(
    *,
    user_id: str,
    content: str,
    tags: str = "",
) -> _RememberResult:
    """Save a fact about the user. Dedupes against existing memories."""
    content = content.strip()
    if not content:
        return _RememberResult(record=None, was_update=False)

    # Dedupe pass — pull existing then check similarity. Cheap at the user
    # scale we're targeting (a few hundred memories max).
    existing = await list_memories(user_id, limit=500)
    for mem in existing:
        if _similarity(content, mem.content) >= 0.8:
            now = _now()
            updated = await asyncio.to_thread(
                appwrite_sync.update_sync,
                memory_id=mem.id,
                content=content,
                tags=tags or mem.tags,
                updated_at=now,
            )
            return _RememberResult(record=updated, was_update=True)

    now = _now()
    record = await asyncio.to_thread(
        appwrite_sync.create_sync,
        user_id=user_id,
        content=content,
        tags=tags,
        created_at=now,
        updated_at=now,
    )
    return _RememberResult(record=record, was_update=False)


async def recall_memories(
    user_id: str,
    query: str = "",
    limit: int = 10,
) -> list[MemoryRecord]:
    """Return memories most relevant to `query`. If `query` is empty,
    returns most-recently-updated memories instead."""
    all_mems = await list_memories(user_id, limit=200)
    if not all_mems:
        return []
    if not query.strip():
        return all_mems[:limit]

    scored = [(_similarity(query, m.content), m) for m in all_mems]
    scored.sort(key=lambda x: x[0], reverse=True)
    # Always return at least one match if anything has nonzero overlap; if
    # nothing matches, fall back to recency so the user still sees something.
    matched = [m for score, m in scored if score > 0.05]
    if matched:
        return matched[:limit]
    return all_mems[:limit]


async def forget_memory(memory_id: str) -> bool:
    return await asyncio.to_thread(appwrite_sync.delete_sync, memory_id)


async def get_memory(memory_id: str) -> MemoryRecord | None:
    return await asyncio.to_thread(appwrite_sync.get_sync, memory_id)
