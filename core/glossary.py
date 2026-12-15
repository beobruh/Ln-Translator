"""Glossary matching and HTML highlighting helpers.

Supports dynamic glossary filtering (to keep AI translation prompts small and
accurate) and XSS-safe HTML highlighting for Japanese source paragraphs.
"""

from __future__ import annotations

import html
import re
from typing import Any, Mapping, Sequence


def _compile_glossary(
    glossary_terms: Sequence[Mapping[str, Any]],
) -> tuple[re.Pattern[str] | None, dict[str, Mapping[str, Any]]]:
    """Build a longest-first regex pattern and lookup map from glossary rows."""
    term_map: dict[str, Mapping[str, Any]] = {}
    for entry in glossary_terms:
        jp = str(entry.get("term_jp", "")).strip()
        if jp and jp not in term_map:
            term_map[jp] = entry

    if not term_map:
        return None, {}

    ordered_terms = sorted(term_map.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(t) for t in ordered_terms))
    return pattern, term_map


def find_terms_in_text(
    text_jp: str,
    glossary_terms: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return unique glossary entries that appear in `text_jp`, longest match first."""
    if not text_jp:
        return []
    pattern, term_map = _compile_glossary(glossary_terms)
    if pattern is None:
        return []

    seen: set[str] = set()
    matched: list[dict[str, Any]] = []
    for match in pattern.finditer(text_jp):
        key = match.group(0)
        if key not in seen:
            seen.add(key)
            matched.append(dict(term_map[key]))
    return matched


def find_terms_in_batch(
    texts_jp: Sequence[str],
    glossary_terms: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return deduplicated glossary entries matched across a batch of paragraphs."""
    combined = "\n".join(t for t in texts_jp if t)
    return find_terms_in_text(combined, glossary_terms)


def highlight_terms_html(
    text_jp: str,
    glossary_terms: Sequence[Mapping[str, Any]],
) -> str:
    """Return XSS-safe HTML with matched glossary terms wrapped in `<mark>` tags."""
    if not text_jp:
        return ""
    pattern, term_map = _compile_glossary(glossary_terms)
    if pattern is None:
        return html.escape(text_jp)

    parts: list[str] = []
    cursor = 0
    for match in pattern.finditer(text_jp):
        start, end = match.span()
        if start > cursor:
            parts.append(html.escape(text_jp[cursor:start]))

        matched_jp = match.group(0)
        entry = term_map[matched_jp]
        tooltip_parts = [str(entry.get("term_vi", "")).strip()]
        note = str(entry.get("note", "")).strip()
        if note:
            tooltip_parts.append(note)
        tooltip = html.escape(" — ".join(p for p in tooltip_parts if p), quote=True)

        parts.append(f'<mark title="{tooltip}">{html.escape(matched_jp)}</mark>')
        cursor = end

    if cursor < len(text_jp):
        parts.append(html.escape(text_jp[cursor:]))

    return "".join(parts)
