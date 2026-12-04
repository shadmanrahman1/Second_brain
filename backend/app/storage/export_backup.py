"""Simple storage boundary for local project export/backup."""

from __future__ import annotations

import json
from typing import Any

from app.storage.sqlite_store import get_connection, now_iso


def export_project_bundle(project_id: str) -> dict[str, Any]:
    """Export project metadata, chats, messages, documents (metadata + pages + TOC),
    and project memory lineage as a portable JSON bundle."""
    with get_connection() as conn:
        proj_row = conn.execute(
            "SELECT * FROM projects WHERE id = ?", (project_id,)
        ).fetchone()
        chats = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM chats WHERE project_id = ? ORDER BY created_at ASC",
                (project_id,),
            ).fetchall()
        ]
        chat_ids = [c["id"] for c in chats]
        messages: list[dict[str, Any]] = []
        if chat_ids:
            placeholders = ",".join("?" for _ in chat_ids)
            messages = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM chat_messages WHERE chat_id IN ({placeholders}) ORDER BY created_at ASC",
                    tuple(chat_ids),
                ).fetchall()
            ]
        docs = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM documents WHERE project_id = ? ORDER BY created_at ASC",
                (project_id,),
            ).fetchall()
        ]
        memories = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM project_memories WHERE project_id = ? ORDER BY recorded_at ASC",
                (project_id,),
            ).fetchall()
        ]

    return {
        "schema_version": 1,
        "exported_at": now_iso(),
        "project": dict(proj_row) if proj_row else {"id": project_id},
        "chats": chats,
        "messages": messages,
        "documents": docs,
        "project_memories": memories,
    }


def export_project_json(project_id: str) -> str:
    return json.dumps(export_project_bundle(project_id), ensure_ascii=False, indent=2)
