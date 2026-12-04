"""Dispatch table for artifact generation.

Each generator returns `(body: bytes, preview: str)`. The preview is a short
plain-text fragment shown in the chat-message inline card; the full content
lives in the artifact panel + download.
"""

from __future__ import annotations

from typing import Any, Callable

from app.artifacts.schemas import ArtifactKind


def build_artifact_bytes(kind: ArtifactKind, spec: dict[str, Any]) -> tuple[bytes, str]:
    if kind == "markdown":
        from app.artifacts.generators.text import build_markdown

        return build_markdown(spec)
    if kind == "code":
        from app.artifacts.generators.text import build_code

        return build_code(spec)
    if kind == "html":
        from app.artifacts.generators.text import build_html

        return build_html(spec)
    if kind == "docx":
        from app.artifacts.generators.office import build_docx

        return build_docx(spec)
    if kind == "pptx":
        from app.artifacts.generators.office import build_pptx

        return build_pptx(spec)
    if kind == "xlsx":
        from app.artifacts.generators.office import build_xlsx

        return build_xlsx(spec)
    if kind == "pdf":
        from app.artifacts.generators.office import build_pdf

        return build_pdf(spec)
    if kind == "json":
        from app.artifacts.generators.text import build_json

        return build_json(spec)
    if kind == "csv":
        from app.artifacts.generators.text import build_csv

        return build_csv(spec)
    if kind == "yaml":
        from app.artifacts.generators.text import build_yaml

        return build_yaml(spec)
    if kind == "xml":
        from app.artifacts.generators.text import build_xml

        return build_xml(spec)
    if kind == "txt":
        from app.artifacts.generators.text import build_txt

        return build_txt(spec)
    raise ValueError(f"Unknown artifact kind: {kind}")


_ = Callable  # silence unused-import warning when type hints are minimal
