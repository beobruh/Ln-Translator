"""EPUB parser for Japanese light novels.

Extracts book metadata, ordered chapters (following the OPF spine and TOC),
and clean paragraph lists with `<rt>`/`<rp>` furigana tags stripped so raw
Japanese text is ready for translation and glossary matching.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import ebooklib
from bs4 import BeautifulSoup, Tag
from ebooklib import epub

from core.database import (
    create_chapter,
    create_series,
    init_db,
    insert_paragraphs,
)

_WHITESPACE_RE = re.compile(r"[ \t\r\n]+")
_BLOCK_SELECTOR = "h1, h2, h3, h4, h5, h6, p, blockquote, li"


@dataclass(frozen=True)
class ParsedChapter:
    """Single chapter extracted from an EPUB document."""

    order: int
    title_jp: str
    paragraphs: list[str]


@dataclass(frozen=True)
class ParsedBook:
    """Parsed EPUB metadata and ordered chapters."""

    title_jp: str
    author: str
    chapters: list[ParsedChapter]


def _normalize_href(href: str) -> str:
    """Strip URL fragments and normalize POSIX paths for TOC-to-spine matching."""
    base = href.split("#", 1)[0].strip()
    if not base:
        return ""
    return posixpath.normpath(base).lstrip("./")


def _build_toc_map(toc: Any) -> dict[str, str]:
    """Flatten nested EbookLib TOC entries into `{normalized_href: title}`."""
    mapping: dict[str, str] = {}

    def walk(entries: Any) -> None:
        if not entries:
            return
        if isinstance(entries, (list, tuple)):
            # EbookLib represents nested TOC sections as `(Section, [children...])`.
            if (
                len(entries) == 2
                and isinstance(entries[0], epub.Section)
                and isinstance(entries[1], (list, tuple))
            ):
                section, children = entries
                href = _normalize_href(getattr(section, "href", "") or "")
                title = (getattr(section, "title", "") or "").strip()
                if href and title and href not in mapping:
                    mapping[href] = title
                walk(children)
                return

            for entry in entries:
                walk(entry)
            return

        if isinstance(entries, epub.Link):
            href = _normalize_href(entries.href or "")
            title = (entries.title or "").strip()
            if href and title and href not in mapping:
                mapping[href] = title

    walk(toc)
    return mapping


def _first_metadata(book: epub.EpubBook, name: str, default: str = "") -> str:
    """Return the first Dublin Core metadata value for `name`."""
    values = book.get_metadata("DC", name)
    if not values:
        return default
    raw_value = values[0][0]
    return str(raw_value).strip() if raw_value else default


def _clean_text(raw: str) -> str:
    """Collapse internal line breaks/tabs while preserving Japanese punctuation."""
    return _WHITESPACE_RE.sub(" ", raw).strip()


def _extract_image_marker(tag: Tag) -> str | None:
    """Build `[IMAGE: filename]` marker from an `<img>` or SVG `<image>` tag."""
    src = tag.get("src") or tag.get("xlink:href") or tag.get("href") or ""
    src = str(src).strip()
    if not src:
        return None
    filename = PurePosixPath(src).name or src
    return f"[IMAGE: {filename}]"


def _extract_paragraphs(html_bytes: bytes) -> tuple[str, list[str]]:
    """Extract `(heading_fallback, paragraphs)` from one XHTML spine item."""
    soup = BeautifulSoup(html_bytes, "xml")

    # Strip furigana annotations (`<rt>`, `<rp>`), navigation blocks, and non-content tags first.
    for tag in soup.find_all(["rt", "rp", "nav", "script", "style", "noscript"]):
        tag.decompose()

    heading_fallback = ""
    title_tag = soup.find("title")
    if title_tag:
        heading_fallback = _clean_text(title_tag.get_text(" ", strip=True))

    root: Tag = soup.body if soup.body else soup
    paragraphs: list[str] = []

    # Track elements already consumed so nested tags aren't emitted twice.
    seen_ids: set[int] = set()

    for el in root.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote", "li", "img", "image"]):
        if id(el) in seen_ids:
            continue

        if el.name in ("img", "image"):
            # Skip images that sit inside an already-captured block or will be captured inside one.
            if el.find_parent(["p", "blockquote", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
                continue
            marker = _extract_image_marker(el)
            if marker:
                paragraphs.append(marker)
            continue

        # Avoid double-counting nested blocks (e.g., `<p>` inside `<blockquote>` or `<li>`).
        if el.find_parent(["blockquote", "li"]):
            continue
        for descendant in el.find_all(_BLOCK_SELECTOR):
            seen_ids.add(id(descendant))

        text = _clean_text(el.get_text("", strip=False))
        if text:
            if not heading_fallback and el.name in ("h1", "h2", "h3"):
                heading_fallback = text
            paragraphs.append(text)
            continue

        # Block contains no text, check if it wraps an illustration image (common in `<p><img .../></p>`).
        img = el.find(["img", "image"])
        if img:
            marker = _extract_image_marker(img)
            if marker:
                paragraphs.append(marker)

    return heading_fallback, paragraphs


def parse_epub(epub_path: Path | str) -> ParsedBook:
    """Parse an EPUB file into ordered chapters and cleaned Japanese paragraphs."""
    path = Path(epub_path)
    if not path.is_file():
        raise FileNotFoundError(f"EPUB file not found: {path}")

    book = epub.read_epub(str(path), options={"ignore_ncx": True})
    title_jp = _first_metadata(book, "title", default=path.stem)
    author = _first_metadata(book, "creator", default="")
    toc_map = _build_toc_map(book.toc)

    chapters: list[ParsedChapter] = []
    chapter_order = 1

    for spine_entry in book.spine:
        item_id = spine_entry[0] if isinstance(spine_entry, (tuple, list)) else spine_entry
        item = book.get_item_with_id(item_id)
        if item is None or item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue

        # Skip EPUB3 navigation documents (ebooklib may drop `properties` on read_epub).
        properties = getattr(item, "properties", []) or []
        item_name = PurePosixPath(item.get_name() or "").name.lower()
        if (
            isinstance(item, epub.EpubNav)
            or "nav" in properties
            or item.get_id() == "nav"
            or item_name in {"nav.xhtml", "toc.xhtml"}
        ):
            continue

        heading_fallback, paragraphs = _extract_paragraphs(item.get_content())
        if not paragraphs:
            continue

        item_href = _normalize_href(item.get_name() or "")
        chapter_title = toc_map.get(item_href) or heading_fallback or f"Chapter {chapter_order}"

        chapters.append(
            ParsedChapter(
                order=chapter_order,
                title_jp=chapter_title,
                paragraphs=paragraphs,
            )
        )
        chapter_order += 1

    return ParsedBook(title_jp=title_jp, author=author, chapters=chapters)


def import_epub_to_db(
    epub_path: Path | str,
    *,
    title_vi: str = "",
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Parse an EPUB file and persist its series, chapters, and paragraphs to SQLite."""
    parsed = parse_epub(epub_path)
    init_db(db_path)

    series_id = create_series(
        title_jp=parsed.title_jp,
        title_vi=title_vi,
        author=parsed.author,
        db_path=db_path,
    )

    total_paragraphs = 0
    for ch in parsed.chapters:
        chapter_id = create_chapter(
            series_id=series_id,
            chapter_order=ch.order,
            title_jp=ch.title_jp,
            status="raw",
            db_path=db_path,
        )
        total_paragraphs += insert_paragraphs(chapter_id, ch.paragraphs, db_path=db_path)

    return {
        "series_id": series_id,
        "title_jp": parsed.title_jp,
        "author": parsed.author,
        "chapters_imported": len(parsed.chapters),
        "paragraphs_imported": total_paragraphs,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m core.epub_parser <path-to-book.epub>")
        raise SystemExit(1)

    summary = import_epub_to_db(sys.argv[1])
    print("Imported EPUB successfully:", summary)
