"""Text-format artifact generators (markdown, code, html, json, csv, yaml, xml, txt).

These are intentionally trivial — the model is responsible for the body;
we just serialize, validate, and tag with the right encoding.
"""

from __future__ import annotations

import csv as csv_lib
import html as html_lib
import io
import json
from typing import Any


def _preview(text: str, limit: int = 300) -> str:
    return text[:limit].rstrip()


def build_markdown(spec: dict[str, Any]) -> tuple[bytes, str]:
    body = str(spec.get("body") or spec.get("markdown") or "").strip()
    if not body:
        raise ValueError("markdown artifact requires `spec.body` (or `spec.markdown`).")
    return body.encode("utf-8"), _preview(body)


def build_code(spec: dict[str, Any]) -> tuple[bytes, str]:
    body = str(spec.get("body") or spec.get("code") or "").strip()
    if not body:
        raise ValueError("code artifact requires `spec.body` (or `spec.code`).")
    language = str(spec.get("language") or "").strip()
    if language:
        # Prefix a shebang-style hint so downloads + cat opens reveal language.
        header = f"# language: {language}\n"
        body = header + body
    return body.encode("utf-8"), _preview(body)


_BARE_HTML_WRAPPER = (
    "<!doctype html>\n"
    "<html><head><meta charset='utf-8'><title>{title}</title>"
    "<style>body{{font-family:system-ui,sans-serif;max-width:780px;margin:2rem auto;"
    "padding:0 1rem;color:#222;line-height:1.6}}"
    "pre{{background:#f4f4f4;padding:1rem;border-radius:6px;overflow-x:auto}}"
    "code{{font-family:Menlo,Consolas,monospace}}</style></head>"
    "<body>\n{body}\n</body></html>"
)


def build_html(spec: dict[str, Any]) -> tuple[bytes, str]:
    body = str(spec.get("body") or spec.get("html") or "").strip()
    if not body:
        raise ValueError("html artifact requires `spec.body`.")
    title = str(spec.get("title") or "Artifact").strip() or "Artifact"

    if "<html" not in body.lower():
        # Wrap fragment HTML in a basic skeleton so the file is openable standalone.
        body = _BARE_HTML_WRAPPER.format(
            title=html_lib.escape(title),
            body=body,
        )
    return body.encode("utf-8"), _preview(_strip_tags(body))


def _strip_tags(html_text: str) -> str:
    """Cheap tag stripper for preview text. Not security-relevant."""
    import re

    text = re.sub(r"<script.*?</script>", "", html_text, flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", "", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_lib.unescape(text)
    return " ".join(text.split())


# ── JSON ──────────────────────────────────────────────────────────────────
#
# Accepts either:
#   {"data": {...}}                    — preferred, validated as JSON
#   {"body": "<already-serialized>"}   — passthrough escape hatch


def build_json(spec: dict[str, Any]) -> tuple[bytes, str]:
    if "data" in spec:
        try:
            body = json.dumps(spec["data"], indent=2, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"json artifact `spec.data` is not serializable: {exc}") from exc
    elif "body" in spec:
        body = str(spec["body"]).strip()
        # Validate that the body actually parses; refuse to ship invalid JSON.
        try:
            json.loads(body)
        except json.JSONDecodeError as exc:
            raise ValueError(f"json artifact `spec.body` is not valid JSON: {exc}") from exc
    else:
        raise ValueError("json artifact requires `spec.data` or `spec.body`.")
    return body.encode("utf-8"), _preview(body)


# ── CSV ───────────────────────────────────────────────────────────────────
#
# Accepts either:
#   {"rows": [[...], [...]]}              — list of rows
#   {"headers": [...], "rows": [[...]]}   — explicit headers + rows
#   {"body": "<already-serialized>"}      — passthrough


def build_csv(spec: dict[str, Any]) -> tuple[bytes, str]:
    body = spec.get("body")
    if isinstance(body, str) and body.strip():
        return body.encode("utf-8"), _preview(body)

    rows = spec.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("csv artifact requires `spec.rows` (list of lists) or `spec.body`.")

    headers = spec.get("headers")
    buf = io.StringIO()
    writer = csv_lib.writer(buf, quoting=csv_lib.QUOTE_MINIMAL, lineterminator="\n")
    if isinstance(headers, list) and headers:
        writer.writerow([str(h) for h in headers])
    for row in rows:
        if not isinstance(row, list):
            continue
        writer.writerow([_csv_cell(c) for c in row])

    text = buf.getvalue()
    return text.encode("utf-8"), _preview(text)


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (int, float, str, bool)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


# ── YAML ──────────────────────────────────────────────────────────────────
#
# We don't pull in PyYAML — that adds an install step. Instead, the model is
# expected to send a YAML string in `spec.body`. If they send `spec.data`, we
# emit a JSON-compatible YAML subset (which is valid YAML).


def build_yaml(spec: dict[str, Any]) -> tuple[bytes, str]:
    body = spec.get("body")
    if isinstance(body, str) and body.strip():
        return body.encode("utf-8"), _preview(body)

    if "data" in spec:
        # Every valid JSON is valid YAML. This is the minimum-dependency path.
        rendered = json.dumps(spec["data"], indent=2, ensure_ascii=False)
        return rendered.encode("utf-8"), _preview(rendered)

    raise ValueError("yaml artifact requires `spec.body` (yaml string) or `spec.data` (json-compatible).")


# ── XML ───────────────────────────────────────────────────────────────────


def build_xml(spec: dict[str, Any]) -> tuple[bytes, str]:
    body = str(spec.get("body") or "").strip()
    if not body:
        raise ValueError("xml artifact requires `spec.body` (xml string).")
    if not body.lstrip().startswith("<?xml"):
        # Prepend a standard XML declaration so the file opens cleanly in editors.
        body = '<?xml version="1.0" encoding="UTF-8"?>\n' + body
    return body.encode("utf-8"), _preview(_strip_tags(body))


# ── plain TXT ─────────────────────────────────────────────────────────────


def build_txt(spec: dict[str, Any]) -> tuple[bytes, str]:
    body = str(spec.get("body") or "").rstrip()
    if not body:
        raise ValueError("txt artifact requires `spec.body`.")
    return body.encode("utf-8"), _preview(body)
