"""Skills registry — loads, indexes, and matches SKILL.md files.

Layout on disk (relative to repo root):

    skills/
      <slug>/
        SKILL.md       # YAML frontmatter + body (the system prompt)

SKILL.md frontmatter shape:

    ---
    name: Research Paper Deep Dive
    description: Read a PDF research paper end-to-end and produce a structured critique
    triggers:
      - summarize this paper
      - deep dive on this PDF
      - critique this research
    tools_required:
      - query_my_documents
      - create_artifact
    default_model: anthropic/claude-sonnet-4-5
    ---

    [system prompt body]

Match strategy: bag-of-words overlap between the user message and each
skill's (description + triggers). Cheap, deterministic, no extra embedding
calls. Returns the top match if it crosses MATCH_THRESHOLD.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

_SKILLS_DIR = Path(__file__).resolve().parents[2].parent / "skills"
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.S)
MATCH_THRESHOLD = 0.18  # token-overlap ratio


@dataclass
class Skill:
    slug: str
    name: str
    description: str
    triggers: list[str] = field(default_factory=list)
    tools_required: list[str] = field(default_factory=list)
    default_model: str | None = None
    body: str = ""

    @property
    def search_text(self) -> str:
        return " ".join([self.name, self.description, *self.triggers])


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2}


def _parse_frontmatter(raw: str) -> tuple[dict[str, object], str]:
    """Very small YAML-ish frontmatter parser. Supports str values and lists
    of strings expressed as `- item` blocks. We intentionally don't pull in
    PyYAML to keep the dependency surface tight."""
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        return {}, raw

    fm_block, body = match.group(1), match.group(2)
    data: dict[str, object] = {}
    current_list_key: str | None = None
    current_list: list[str] = []

    for line in fm_block.splitlines():
        if not line.strip():
            if current_list_key is not None:
                data[current_list_key] = current_list
                current_list_key = None
                current_list = []
            continue

        list_item = re.match(r"^\s*-\s*(.+?)\s*$", line)
        if list_item and current_list_key is not None:
            current_list.append(list_item.group(1).strip("\"'"))
            continue

        kv = re.match(r"^([a-zA-Z_][\w-]*):\s*(.*)$", line)
        if not kv:
            continue
        if current_list_key is not None:
            data[current_list_key] = current_list
            current_list_key = None
            current_list = []

        key, value = kv.group(1).strip(), kv.group(2).strip()
        if not value:
            current_list_key = key
            current_list = []
            continue
        data[key] = value.strip("\"'")

    if current_list_key is not None:
        data[current_list_key] = current_list

    return data, body.strip()


def _load_skill(skill_md_path: Path) -> Skill | None:
    try:
        raw = skill_md_path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning("failed to read skill %s: %s", skill_md_path, exc)
        return None

    fm, body = _parse_frontmatter(raw)
    slug = skill_md_path.parent.name
    name = str(fm.get("name") or slug)
    description = str(fm.get("description") or "")
    triggers = fm.get("triggers") or []
    tools_required = fm.get("tools_required") or []
    default_model = fm.get("default_model")

    if not isinstance(triggers, list):
        triggers = []
    if not isinstance(tools_required, list):
        tools_required = []

    return Skill(
        slug=slug,
        name=name,
        description=description,
        triggers=[str(t) for t in triggers],
        tools_required=[str(t) for t in tools_required],
        default_model=str(default_model) if default_model else None,
        body=body,
    )


class SkillsRegistry:
    def __init__(self, base_dir: Path = _SKILLS_DIR) -> None:
        self._base_dir = base_dir
        self._skills: dict[str, Skill] = {}
        self._lock = threading.Lock()
        self._loaded_at: float | None = None

    def _scan_sync(self) -> dict[str, Skill]:
        results: dict[str, Skill] = {}
        if not self._base_dir.exists():
            return results
        for skill_dir in sorted(self._base_dir.iterdir()):
            if not skill_dir.is_dir():
                continue
            skill_md = skill_dir / "SKILL.md"
            if not skill_md.exists():
                continue
            skill = _load_skill(skill_md)
            if skill is None:
                continue
            results[skill.slug] = skill
        return results

    def reload_sync(self) -> int:
        loaded = self._scan_sync()
        # Validate each skill's default_model against ALLOWED_CHAT_MODELS so
        # typos surface in startup logs instead of silently falling back to
        # DEFAULT_CHAT_MODEL at runtime. Import inside the function to avoid
        # a hard module-load cycle (registry → router → registry).
        try:
            from app.router.model_router import ALLOWED_CHAT_MODELS
            for slug, skill in loaded.items():
                if skill.default_model and skill.default_model not in ALLOWED_CHAT_MODELS:
                    logger.warning(
                        "Skill %r declares default_model=%r which is NOT in "
                        "ALLOWED_CHAT_MODELS. At runtime the agent will fall "
                        "back to DEFAULT_CHAT_MODEL. Fix the SKILL.md frontmatter.",
                        slug, skill.default_model,
                    )
        except Exception as exc:
            logger.debug("Skill default_model validation skipped: %s", exc)

        with self._lock:
            self._skills = loaded
        return len(loaded)

    async def reload(self) -> int:
        return await asyncio.to_thread(self.reload_sync)

    def list(self) -> list[Skill]:
        if not self._skills:
            self.reload_sync()
        return list(self._skills.values())

    async def match(self, user_message: str) -> Skill | None:
        if not self._skills:
            await self.reload()
        if not self._skills:
            return None

        message_tokens = _tokenize(user_message)
        if not message_tokens:
            return None

        best_skill: Skill | None = None
        best_score = 0.0
        for skill in self._skills.values():
            skill_tokens = _tokenize(skill.search_text)
            if not skill_tokens:
                continue
            overlap = message_tokens & skill_tokens
            if not overlap:
                continue
            score = len(overlap) / max(len(skill_tokens), 1)
            # Boost score when an entire trigger phrase appears.
            for trigger in skill.triggers:
                if trigger.lower() in user_message.lower():
                    score += 0.5
                    break
            if score > best_score:
                best_score = score
                best_skill = skill

        if best_skill is None or best_score < MATCH_THRESHOLD:
            return None
        return best_skill


skills_registry = SkillsRegistry()
