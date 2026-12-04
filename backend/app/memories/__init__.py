"""Persistent cross-session memory for the assistant.

This is the "what I know about you" layer that mirrors ChatGPT/Claude's
memory feature. The agent loop injects the user's saved memories into every
turn's system prompt, and exposes three tools (`remember_fact`,
`recall_memories`, `forget_memory`) so the model can manage them.

Storage: Appwrite `memories` table, one row per fact, partitioned by user_id.
File blobs not relevant here — memories are short strings.
"""

from app.memories.service import (
    list_memories,
    recall_memories,
    remember_fact,
    forget_memory,
)

__all__ = ["list_memories", "recall_memories", "remember_fact", "forget_memory"]
