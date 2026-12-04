"""Generators turn a {kind, spec} pair into bytes + a short preview string.

Office generators (docx/pptx/xlsx/pdf) lazily import their heavy dependencies
so the backend can start even when those libs are not installed yet.
"""

from app.artifacts.generators.dispatch import build_artifact_bytes

__all__ = ["build_artifact_bytes"]
