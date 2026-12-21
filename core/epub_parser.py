"""EPUB parser for Japanese light novels.

Extracts book metadata, ordered chapters (following the OPF spine and TOC),
and clean paragraph lists with `<rt>`/`<rp>` furigana tags stripped so raw
Japanese text is ready for translation and glossary matching.
"""

from __future__ import annotations

import io
import posixpath
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

import ebooklib
from bs4 import BeautifulSoup, Tag
from ebooklib import epub
from PIL import Image

from core.database import (
    create_chapter,
    create_series,
    get_connection,
    get_paragraphs,
    get_series,
    init_db,
    insert_paragraphs,
    list_chapters,
    save_paragraphs_batch,
    series_images_dir,
    update_chapter,
)

_WHITESPACE_RE = re.compile(r"[ \t\r\n]+")
_BLOCK_SELECTOR = "h1, h2, h3, h4, h5, h6, p, blockquote, li"
_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"})
_DOC_EXTENSIONS = frozenset({".xhtml", ".html", ".htm"})
_DOC_MEDIA_TYPES = frozenset({"application/xhtml+xml", "text/html"})
_TOC_HEADER_RE = re.compile(
    r"^(?:contents|table of contents|tableofcontents|index|目次|もくじ|mục lục|phụ lục)$",
    re.IGNORECASE,
)
_TOC_PAGE_SUFFIX_RE = re.compile(
    r"[\s.…・─―\-　\t]+(?:p\.?\s*)?\d+\s*(?:p|P|頁|ページ)?$"
)
_BOILERPLATE_TOC_TITLES = frozenset({"cover", "start", "title", "titlepage", "表紙", "カバー"})
_AFTERWORD_RE = re.compile(
    r"^(?:あとがき|解説|lời bạt|hậu ký|afterword)(?:[\s　:：\-–—].*)?$",
    re.IGNORECASE,
)
_CHAPTER_HEADING_RE = re.compile(
    r"^(?:"
    r"序章|序幕|プロローグ|"
    r"第[一二三四五六七八九十百千0-9０-９]+[章話幕節回編](?:[\s　:：・\-–—].*)?|"
    r"[一二三四五六七八九十0-9０-９]+章(?:[\s　:：・\-–—].*)?|"
    r"終章|続[・･]?終章|新[・･]?終章|エピローグ|"
    r"幕間(?:[\s　:：・\-–—0-9０-９一-十].*)?|インターミッション|"
    r"mở đầu|bắt đầu|lời mở đầu|kết thúc|"
    r"(?:chương|hồi|màn|ảo cảnh|phần|tập)\s+(?:\d+|[IVXLCDM]+)(?:[\s:：\-–—].*)?|"
    r"(?:prologue|epilogue|interlude|afterword)(?:[\s:：\-–—].*)?|"
    r"(?:chapter|part|act)\s+(?:\d+|[IVXLCDM]+)(?:[\s:：\-–—].*)?"
    r")$",
    re.IGNORECASE,
)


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
    illustrator: str = ""
    release_date: str = ""


def _normalize_href(href: str) -> str:
    """Strip URL fragments and normalize POSIX paths for TOC-to-spine matching."""
    base = href.split("#", 1)[0].strip()
    if not base:
        return ""
    return posixpath.normpath(base).lstrip("./")


def _build_toc_map(toc: Any) -> dict[str, str]:
    """Flatten nested EbookLib TOC entries into `{normalized_href: title}`."""
    mapping: dict[str, str] = {}
    for href_no_frag, _frag, title in _collect_toc_entries(toc):
        if href_no_frag and title and href_no_frag not in mapping:
            mapping[href_no_frag] = title
    return mapping


def _collect_toc_entries(toc: Any) -> list[tuple[str, str, str]]:
    """Flatten nested EbookLib TOC entries into `[(doc_href, fragment_id, title)]` in reading order."""
    entries_out: list[tuple[str, str, str]] = []

    def add_raw(raw_href: str, raw_title: str) -> None:
        title = (raw_title or "").strip()
        href_str = (raw_href or "").strip()
        if not href_str or not title:
            return
        base, _, frag = href_str.partition("#")
        doc_href = _normalize_href(base)
        if doc_href:
            entries_out.append((doc_href, frag.strip(), title))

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
                add_raw(getattr(section, "href", "") or "", getattr(section, "title", "") or "")
                walk(children)
                return

            for entry in entries:
                walk(entry)
            return

        if isinstance(entries, epub.Link):
            add_raw(entries.href or "", entries.title or "")

    walk(toc)
    return entries_out


def _read_ncx_toc_entries(book: epub.EpubBook) -> list[tuple[str, str, str]]:
    """Read TOC `<navPoint>` entries from `toc.ncx` when `ignore_ncx=True` left `book.toc` empty."""
    ncx_item = None
    for item in book.get_items():
        name = PurePosixPath(item.get_name() or "").name.lower()
        if item.get_type() == ebooklib.ITEM_NAVIGATION or name.endswith(".ncx"):
            ncx_item = item
            break
    if ncx_item is None:
        return []

    ncx_dir = posixpath.dirname(_normalize_href(ncx_item.get_name() or ""))
    soup = BeautifulSoup(ncx_item.get_content(), "xml")
    entries: list[tuple[str, str, str]] = []
    for nav_pt in soup.find_all("navPoint"):
        label_el = nav_pt.find("navLabel")
        content_el = nav_pt.find("content")
        if label_el is None or content_el is None:
            continue
        title = _WHITESPACE_RE.sub(" ", label_el.get_text(" ", strip=True)).strip()
        src = str(content_el.get("src") or "").strip()
        if not title or not src:
            continue
        base, _, frag = src.partition("#")
        joined = posixpath.join(ncx_dir, base) if ncx_dir else base
        doc_href = _normalize_href(joined)
        if doc_href:
            entries.append((doc_href, frag.strip(), title))
    return entries


def _first_metadata(book: epub.EpubBook, name: str, default: str = "") -> str:
    """Return the first Dublin Core metadata value for `name`."""
    values = book.get_metadata("DC", name)
    if not values:
        return default
    raw_value = values[0][0]
    return str(raw_value).strip() if raw_value else default


def _extract_creators_and_date(book: epub.EpubBook) -> tuple[str, str, str]:
    """Extract `(author, illustrator, release_date)` from EPUB Dublin Core / OPF metadata."""
    # EPUB3 `<meta property="role" refines="#id">ill</meta>` map
    role_by_id: dict[str, str] = {}
    for _val, attrs in book.get_metadata("OPF", "meta"):
        if not isinstance(attrs, dict):
            continue
        if attrs.get("property") == "role" and attrs.get("refines") and _val:
            ref_id = str(attrs["refines"]).lstrip("#").strip()
            if ref_id:
                role_by_id[ref_id] = str(_val).strip().lower()

    authors: list[str] = []
    illustrators: list[str] = []
    fallback_creators: list[str] = []

    for field in ("creator", "contributor"):
        for raw_name, attrs in book.get_metadata("DC", field):
            name = str(raw_name).strip() if raw_name else ""
            if not name:
                continue
            attrs_dict = attrs if isinstance(attrs, dict) else {}
            role = ""
            for ak, av in attrs_dict.items():
                if str(ak).lower().endswith("role") and av:
                    role = str(av).strip().lower()
                    break
            if not role and attrs_dict.get("id"):
                role = role_by_id.get(str(attrs_dict["id"]).strip(), "")

            if role in ("ill", "illustrator", "art", "artist"):
                if name not in illustrators:
                    illustrators.append(name)
            elif role in ("aut", "author"):
                if name not in authors:
                    authors.append(name)
            elif field == "creator" and name not in fallback_creators:
                fallback_creators.append(name)

    author = ", ".join(authors) if authors else ", ".join(fallback_creators)
    illustrator = ", ".join(illustrators)

    raw_date = _first_metadata(book, "date")
    release_date = ""
    if raw_date:
        m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", raw_date)
        release_date = f"{m.group(3)}.{m.group(2)}.{m.group(1)}" if m else raw_date

    return author, illustrator, release_date


@dataclass
class _ImageMetrics:
    """Visual dimensions and whitespace profile used to recognize chapter title divider graphics."""

    width: int
    height: int
    white_ratio: float

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height if self.height else 1.0

    @property
    def is_banner(self) -> bool:
        return (
            min(self.width, self.height) >= 80
            and max(self.width, self.height) >= 300
            and (self.aspect_ratio <= 0.45 or self.aspect_ratio >= 2.2)
        )

    @property
    def is_sparse_card(self) -> bool:
        return min(self.width, self.height) >= 200 and self.white_ratio >= 0.78


@dataclass
class _StreamEvent:
    """Single paragraph or illustration marker extracted in reading spine order."""

    doc_href: str
    doc_idx: int
    doc_title: str
    kind: str  # "text" | "image"
    text: str
    image_href: str = ""
    image_basename: str = ""
    tag_name: str = ""
    element_ids: set[str] = field(default_factory=set)
    links: list[tuple[str, str]] = field(default_factory=list)


def _clean_text(raw: str) -> str:
    """Collapse internal line breaks/tabs while preserving Japanese punctuation."""
    return _WHITESPACE_RE.sub(" ", raw).strip()


def _extract_image_ref(tag: Tag, doc_href: str) -> tuple[str, str, str] | None:
    """Build `(marker, resolved_href, basename)` from an `<img>` or SVG `<image>` tag."""
    src = tag.get("src") or tag.get("xlink:href") or tag.get("href") or ""
    src = str(src).strip()
    if not src:
        return None
    base_no_frag = src.split("#", 1)[0].strip()
    doc_dir = posixpath.dirname(doc_href)
    joined = posixpath.join(doc_dir, base_no_frag) if doc_dir else base_no_frag
    resolved_href = _normalize_href(joined)
    filename = PurePosixPath(base_no_frag).name or base_no_frag
    return f"[IMAGE: {filename}]", resolved_href, filename


def _extract_image_marker(tag: Tag) -> str | None:
    """Build `[IMAGE: filename]` marker from an `<img>` or SVG `<image>` tag."""
    ref = _extract_image_ref(tag, "")
    return ref[0] if ref else None


def _collect_element_ids(el: Tag) -> set[str]:
    """Collect HTML `id` attributes on `el` and its inline children (`<span id>`, `<a id>`)."""
    ids: set[str] = set()
    own_id = str(el.get("id") or "").strip()
    if own_id:
        ids.add(own_id)
    for child in el.find_all(id=True):
        cid = str(child.get("id") or "").strip()
        if cid:
            ids.add(cid)
    return ids


def _extract_doc_events(html_bytes: bytes, doc_href: str, doc_idx: int) -> tuple[str, list[_StreamEvent]]:
    """Extract `(heading_fallback, stream_events)` from one XHTML spine item."""
    soup = BeautifulSoup(html_bytes, "xml")

    # Strip furigana annotations (`<rt>`, `<rp>`), navigation blocks, and non-content tags first.
    for tag in soup.find_all(["rt", "rp", "nav", "script", "style", "noscript"]):
        tag.decompose()

    heading_fallback = ""
    title_tag = soup.find("title")
    if title_tag:
        raw_title = _clean_text(title_tag.get_text(" ", strip=True))
        if raw_title and raw_title.lower() not in {"unknown", "untitled", "index"}:
            heading_fallback = raw_title

    root: Tag = soup.body if soup.body else soup
    events: list[_StreamEvent] = []
    seen_ids: set[int] = set()

    for el in root.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote", "li", "img", "image"]):
        if id(el) in seen_ids:
            continue

        if el.name in ("img", "image"):
            if el.find_parent(["p", "blockquote", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
                continue
            ref = _extract_image_ref(el, doc_href)
            if ref:
                marker, resolved_href, fname = ref
                events.append(
                    _StreamEvent(
                        doc_href=doc_href,
                        doc_idx=doc_idx,
                        doc_title=heading_fallback,
                        kind="image",
                        text=marker,
                        image_href=resolved_href,
                        image_basename=fname,
                        tag_name=el.name,
                        element_ids=_collect_element_ids(el),
                    )
                )
            continue

        if el.find_parent(["blockquote", "li"]):
            continue
        for descendant in el.find_all(_BLOCK_SELECTOR):
            seen_ids.add(id(descendant))

        raw_el_text = el.get_text("", strip=False).replace("\xa0", " ")
        text = _clean_text(raw_el_text)
        links = [
            (str(a.get("href") or "").strip(), _clean_text(a.get_text(" ", strip=True)))
            for a in el.find_all("a")
        ]
        el_ids = _collect_element_ids(el)

        if text:
            if not heading_fallback and el.name in ("h1", "h2", "h3"):
                heading_fallback = text
            events.append(
                _StreamEvent(
                    doc_href=doc_href,
                    doc_idx=doc_idx,
                    doc_title=heading_fallback,
                    kind="text",
                    text=text,
                    tag_name=el.name,
                    element_ids=el_ids,
                    links=links,
                )
            )
            continue

        img = el.find(["img", "image"])
        if img:
            ref = _extract_image_ref(img, doc_href)
            if ref:
                marker, resolved_href, fname = ref
                events.append(
                    _StreamEvent(
                        doc_href=doc_href,
                        doc_idx=doc_idx,
                        doc_title=heading_fallback,
                        kind="image",
                        text=marker,
                        image_href=resolved_href,
                        image_basename=fname,
                        tag_name=el.name,
                        element_ids=el_ids,
                    )
                )

    return heading_fallback, events


def _extract_paragraphs(html_bytes: bytes) -> tuple[str, list[str]]:
    """Extract `(heading_fallback, paragraphs)` from one XHTML spine item."""
    heading_fallback, events = _extract_doc_events(html_bytes, "", 0)
    return heading_fallback, [ev.text for ev in events]


def _collect_image_metrics(book: epub.EpubBook) -> tuple[dict[str, _ImageMetrics], dict[str, _ImageMetrics]]:
    """Analyze image dimensions & background whiteness once per asset in the EPUB."""
    by_href: dict[str, _ImageMetrics] = {}
    by_basename: dict[str, _ImageMetrics] = {}
    for item in book.get_items():
        raw_name = item.get_name() or ""
        suffix = PurePosixPath(raw_name).suffix.lower()
        if item.get_type() != ebooklib.ITEM_IMAGE and suffix not in _IMAGE_EXTENSIONS:
            continue
        content = item.get_content()
        if not content:
            continue
        try:
            with Image.open(io.BytesIO(content)) as im:
                w, h = im.size
                thumb = im.convert("L")
                thumb.thumbnail((256, 256))
                hist = thumb.histogram()
                total_px = sum(hist) or 1
                white_ratio = sum(hist[245:]) / total_px
        except Exception:
            continue
        metrics = _ImageMetrics(width=int(w), height=int(h), white_ratio=float(white_ratio))
        norm_href = _normalize_href(raw_name)
        by_href[norm_href] = metrics
        by_basename[PurePosixPath(norm_href).name.lower()] = metrics
    return by_href, by_basename


def _lookup_image_metrics(
    ev: _StreamEvent,
    by_href: dict[str, _ImageMetrics],
    by_basename: dict[str, _ImageMetrics],
) -> _ImageMetrics | None:
    if ev.image_href in by_href:
        return by_href[ev.image_href]
    return by_basename.get(ev.image_basename.lower())


_JP_KANJI_NUMERALS = str.maketrans("〇一二三四五六七八九", "0123456789")


def _normalize_chapter_label(text: str) -> str:
    """Normalize chapter labels for resilient TOC-to-heading matching."""
    nfkc = unicodedata.normalize("NFKC", text or "").strip()
    nfkc = _TOC_PAGE_SUFFIX_RE.sub("", nfkc).strip()
    cleaned = re.sub(r"[\s:：\-–—・.。]+", "", nfkc)
    return cleaned.lower()


def _normalize_numeral_label(norm_text: str) -> str:
    """Normalize Japanese kanji chapter numbers (`第一章` / `一章` -> `1章`) for fuzzy OCR/TOC alignment."""
    s = re.sub(r"^第(?=[一二三四五六七八九十0-9])", "", norm_text)
    s = re.sub(
        r"([一二三四五六七八九]?十[一二三四五六七八九]?|[一二三四五六七八九])(?=[章話幕節部回編]|$)",
        lambda m: (
            str(
                (10 if "十" in m.group(0) else 0)
                + (int(m.group(0).split("十")[0].translate(_JP_KANJI_NUMERALS)) * 10 - 10 if "十" in m.group(0) and m.group(0).split("十")[0] else 0)
                + (int(m.group(0).split("十")[1].translate(_JP_KANJI_NUMERALS)) if "十" in m.group(0) and len(m.group(0).split("十")) > 1 and m.group(0).split("十")[1] else 0)
                if "十" in m.group(0)
                else int(m.group(0).translate(_JP_KANJI_NUMERALS))
            )
        ),
        s,
    )
    return s


def _chapter_titles_match(ev: _StreamEvent, toc_title: str) -> bool:
    """Return True when a body text event corresponds to a TOC chapter title (exact, numeral, or fuzzy heading match)."""
    raw = ev.text.strip()
    if not raw or len(raw) > 95 or raw.startswith(("「", "『", '"')):
        return False
    norm_ev = _normalize_chapter_label(raw)
    t_norm = _normalize_chapter_label(toc_title)
    if not norm_ev or not t_norm:
        return False
    if norm_ev == t_norm:
        return True

    num_ev = _normalize_numeral_label(norm_ev)
    num_t = _normalize_numeral_label(t_norm)
    if num_ev and num_ev == num_t:
        return True

    # Guard against accidental substring hits inside narrative sentences.
    is_prose_sentence = raw.endswith("。") and ev.tag_name not in ("h1", "h2", "h3")
    if is_prose_sentence:
        return False
    if len(t_norm) >= 3 and len(raw) <= 75:
        if t_norm in norm_ev or (ev.tag_name in ("h1", "h2") and norm_ev in t_norm):
            return True
    if len(t_norm) >= 4 and len(norm_ev) >= 4 and abs(len(num_ev) - len(num_t)) <= 4:
        return SequenceMatcher(None, num_ev, num_t).ratio() >= 0.78
    return False


def _clean_toc_line(text: str) -> str:
    """Strip trailing page numbers (`4p`, `... 12`) from an in-book TOC entry."""
    nfkc = unicodedata.normalize("NFKC", text or "").strip()
    return _TOC_PAGE_SUFFIX_RE.sub("", nfkc).strip()


def _is_toc_header(text: str) -> bool:
    norm = unicodedata.normalize("NFKC", text or "").strip()
    norm = re.sub(r"[:：\-–—─・\s]+", " ", norm).strip().lower()
    return bool(_TOC_HEADER_RE.match(norm) or _TOC_HEADER_RE.match(norm.replace(" ", "")))


def _detect_inbook_toc(events: list[_StreamEvent]) -> tuple[int, int, list[str]] | None:
    """Detect an in-book `CONTENTS` / `目次` block in the opening section and extract chapter titles."""
    scan_limit = min(len(events), 250)

    for idx in range(scan_limit):
        ev = events[idx]
        if ev.kind != "text" or not _is_toc_header(ev.text):
            continue

        titles: list[str] = []
        last_idx = idx
        non_toc_gap = 0
        for j in range(idx + 1, min(len(events), idx + 80)):
            nxt = events[j]
            if nxt.kind == "image":
                if len(titles) >= 2:
                    break
                non_toc_gap += 1
                if non_toc_gap > 1:
                    break
                continue

            t = _clean_toc_line(nxt.text)
            if not t:
                continue
            looks_like_dialogue = t.startswith(("「", "『")) or t.endswith(("」", "』"))
            looks_like_prose = len(t) > 85 or (t.endswith("。") and len(t) > 25)
            if looks_like_dialogue or looks_like_prose:
                break

            titles.append(t)
            last_idx = j
            non_toc_gap = 0
            if len(titles) >= 60:
                break

        if len(titles) >= 2:
            return idx, last_idx, titles

    # Fallback: consecutive `<a href>` link list in the front matter even without a `CONTENTS` header.
    link_run: list[tuple[int, str]] = []
    for idx in range(min(len(events), 120)):
        ev = events[idx]
        if ev.kind == "text" and ev.links and len(ev.text) <= 75 and not ev.text.startswith(("「", "『")):
            title = _clean_toc_line(ev.text)
            if title and not _is_toc_header(title):
                link_run.append((idx, title))
                continue
        if len(link_run) >= 3:
            return link_run[0][0], link_run[-1][0], [t for _, t in link_run]
        link_run = []

    if len(link_run) >= 3:
        return link_run[0][0], link_run[-1][0], [t for _, t in link_run]
    return None


def _looks_like_story_heading(ev: _StreamEvent) -> bool:
    """Return True if a standalone text event matches an explicit LN chapter heading."""
    if ev.kind != "text":
        return False
    t = ev.text.strip()
    if not t or len(t) > 75:
        return False
    if t.startswith(("「", "『", '"')) or t.endswith(("」", "』", "。", ",", ";", "、")):
        if ev.tag_name not in ("h1", "h2"):
            return False
    if _CHAPTER_HEADING_RE.match(t):
        return True
    return False


def _detect_tail_afterword(
    events: list[_StreamEvent],
    min_idx: int,
    toc_titles: list[str],
) -> int | None:
    """Find standalone `あとがき` / `Lời bạt` / `Afterword` near the book tail if not already in TOC."""
    toc_norms = {_normalize_chapter_label(t) for t in toc_titles}
    if any(w in toc_norms for w in ("あとがき", "lờibạt", "afterword", "hậuký", "解説")):
        return None
    tail_floor = max(min_idx + 1, len(events) - max(40, int(len(events) * 0.18)))
    for i in range(tail_floor, len(events)):
        ev = events[i]
        if ev.kind == "text" and len(ev.text) <= 35 and _AFTERWORD_RE.match(ev.text.strip()):
            return i
    return None


def _parse_via_rich_toc(
    events: list[_StreamEvent],
    toc_entries: list[tuple[str, str, str]],
) -> list[ParsedChapter] | None:
    """Split `events` cleanly using validated OPF `nav.xhtml` / `toc.ncx` chapter anchors."""
    if not toc_entries:
        return None

    first_by_doc: dict[str, int] = {}
    for i, ev in enumerate(events):
        if ev.doc_href not in first_by_doc:
            first_by_doc[ev.doc_href] = i

    # Filter out generic cover/start points only if real chapter points follow.
    filtered = [
        e for e in toc_entries if _normalize_chapter_label(e[2]) not in _BOILERPLATE_TOC_TITLES
    ]
    effective = filtered if filtered else toc_entries

    resolved: list[tuple[int, str]] = []
    seen_pos: set[int] = set()
    for doc_href, frag, title in effective:
        pos: int | None = None
        if frag:
            for i, ev in enumerate(events):
                if ev.doc_href == doc_href and frag in ev.element_ids:
                    pos = i
                    break
        if pos is None:
            pos = first_by_doc.get(doc_href)
        if pos is None or pos in seen_pos:
            continue
        if resolved and pos < resolved[-1][0]:
            continue
        seen_pos.add(pos)
        resolved.append((pos, title))

    if not resolved:
        return None

    # Validate TOC coverage: if spine has many events/documents but TOC only has 1 generic/short point,
    # let the Light Novel structural splitter take over.
    distinct_docs = len({ev.doc_href for ev in events})
    if len(resolved) == 1:
        doc_events = sum(1 for ev in events if ev.doc_href == events[resolved[0][0]].doc_href)
        is_boilerplate = _normalize_chapter_label(resolved[0][1]) in _BOILERPLATE_TOC_TITLES
        if doc_events == 0 or (is_boilerplate and len(events) > 5) or (distinct_docs >= 3 and len(events) > 30):
            return None

    chapters: list[ParsedChapter] = []
    order = 1
    first_pos = resolved[0][0]
    if first_pos > 0:
        front_paras = [ev.text for ev in events[:first_pos] if ev.text]
        if front_paras:
            chapters.append(ParsedChapter(order=order, title_jp="口絵・目次", paragraphs=front_paras))
            order += 1

    for idx, (start_pos, title) in enumerate(resolved):
        end_pos = resolved[idx + 1][0] if idx + 1 < len(resolved) else len(events)
        paras = [ev.text for ev in events[start_pos:end_pos] if ev.text]
        if paras:
            chapters.append(ParsedChapter(order=order, title_jp=title, paragraphs=paras))
            order += 1

    return chapters if chapters else None


def _filter_non_prose_front_cards(
    indices: list[int],
    events: list[_StreamEvent],
    body_end: int,
    min_prose: int,
) -> list[int]:
    """Keep divider images followed by at least `min_prose` narrative lines before the next candidate."""
    kept: list[int] = []
    for idx_s, pos in enumerate(indices):
        next_pos = indices[idx_s + 1] if idx_s + 1 < len(indices) else body_end
        prose_after = sum(
            1 for j in range(pos + 1, next_pos) if events[j].kind == "text" and len(events[j].text) > 10
        )
        if prose_after >= min_prose:
            kept.append(pos)
    return kept


def _select_divider_image_indices(
    events: list[_StreamEvent],
    body_start: int,
    body_end: int,
    img_by_href: dict[str, _ImageMetrics],
    img_by_base: dict[str, _ImageMetrics],
    expected_count: int | None,
) -> list[int]:
    """Identify recurring chapter-title divider images while excluding in-story B&W illustrations."""
    body_imgs: list[tuple[int, _ImageMetrics]] = []
    for i in range(body_start, body_end):
        ev = events[i]
        if ev.kind != "image":
            continue
        m = _lookup_image_metrics(ev, img_by_href, img_by_base)
        if m is not None:
            body_imgs.append((i, m))

    if not body_imgs:
        return []

    def _resolve_group(indices: list[int], min_prose: int) -> list[int]:
        if expected_count is None:
            kept = _filter_non_prose_front_cards(indices, events, body_end, min_prose)
            return kept if len(kept) >= 2 else []
        if len(indices) > expected_count:
            trimmed = _filter_non_prose_front_cards(indices, events, body_end, min_prose)
            if len(trimmed) == expected_count:
                return trimmed
        return indices

    # Group 1: Narrow vertical strips (e.g. 367x2048) or wide chapter banners.
    banners = [i for i, m in body_imgs if m.is_banner]
    if len(banners) >= 2:
        return _resolve_group(banners, min_prose=2)

    # Group 2: Sparse white title cards (`white_ratio >= 0.78`), distinct from full-bleed B&W illustrations.
    sparse = [i for i, m in body_imgs if m.is_sparse_card]
    dense_count = sum(1 for _, m in body_imgs if m.white_ratio < 0.70)
    if len(sparse) >= 2 and (dense_count >= 1 or (expected_count and abs(len(sparse) - expected_count) <= 1)):
        return _resolve_group(sparse, min_prose=3)

    return []


def _merge_nearby_markers(markers: list[tuple[int, str, str]]) -> list[tuple[int, str, str]]:
    """Collapse a divider image and an adjacent text title within <= 2 events into one start point."""
    if not markers:
        return []
    ordered = sorted(markers, key=lambda x: x[0])
    merged: list[tuple[int, str, str]] = [ordered[0]]
    for pos, title, kind in ordered[1:]:
        prev_pos, prev_title, prev_kind = merged[-1]
        if pos - prev_pos <= 2 and kind != prev_kind:
            chosen_title = prev_title or title
            merged[-1] = (prev_pos, chosen_title, "merged")
        elif pos != prev_pos:
            merged.append((pos, title, kind))
    return merged


def _split_light_novel_chapters(
    events: list[_StreamEvent],
    img_by_href: dict[str, _ImageMetrics],
    img_by_base: dict[str, _ImageMetrics],
    default_title: str,
    *,
    explicit_toc_titles: Sequence[str] | None = None,
    toc_image_name: str = "",
) -> list[ParsedChapter]:
    """Split flattened spine events into true Light Novel chapters using TOC, headings, and divider images."""
    if not events:
        return []

    explicit_list = [str(t).strip() for t in (explicit_toc_titles or ()) if str(t).strip()]
    inbook_toc = _detect_inbook_toc(events)
    if explicit_list:
        toc_titles = explicit_list
        body_start = inbook_toc[1] + 1 if inbook_toc is not None else 0
        if toc_image_name:
            target_base = PurePosixPath(toc_image_name).name.lower()
            for i in range(min(len(events), 250)):
                ev = events[i]
                if ev.kind == "image" and ev.image_basename.lower() == target_base:
                    body_start = max(body_start, i + 1)
                    break
    elif inbook_toc is not None:
        _, toc_end_idx, toc_titles = inbook_toc
        body_start = toc_end_idx + 1
    else:
        toc_titles = []
        # Advance past leading front-matter images until the first chapter heading / divider or prose block.
        body_start = 0
        prose_streak = 0
        for i, ev in enumerate(events[: min(len(events), 80)]):
            if ev.kind == "text" and len(ev.text) > 20 and not _is_toc_header(ev.text):
                prose_streak += 1
                if prose_streak >= 1 and i > 0:
                    # Back up slightly to include an immediately preceding divider image if present.
                    body_start = i - 1 if events[i - 1].kind == "image" else i
                    break
            else:
                prose_streak = 0

    afterword_idx = _detect_tail_afterword(events, body_start, toc_titles)
    body_end = afterword_idx if afterword_idx is not None else len(events)

    divider_img_indices = _select_divider_image_indices(
        events,
        body_start,
        body_end,
        img_by_href,
        img_by_base,
        len(toc_titles) if toc_titles else None,
    )

    # Collect text headings matching `toc_titles` in order (if TOC found) and/or standard chapter heading patterns.
    text_markers: list[tuple[int, str, str]] = []
    if toc_titles:
        search_cursor = 0
        for i in range(body_start, body_end):
            ev = events[i]
            if ev.kind != "text":
                continue
            for offset in range(search_cursor, len(toc_titles)):
                orig_title = toc_titles[offset]
                if _chapter_titles_match(ev, orig_title):
                    text_markers.append((i, orig_title, "text"))
                    search_cursor = offset + 1
                    break

    regex_markers: list[tuple[int, str, str]] = []
    for i in range(body_start, body_end):
        ev = events[i]
        if _looks_like_story_heading(ev):
            regex_markers.append((i, ev.text.strip(), "text"))

    img_markers = [(i, "", "image") for i in divider_img_indices]

    # Choose the strongest marker set cleanly.
    chosen: list[tuple[int, str, str]] = []
    if toc_titles:
        if len(img_markers) == len(toc_titles) and not text_markers:
            chosen = [(pos, toc_titles[k], "image") for k, (pos, _, _) in enumerate(img_markers)]
        else:
            combined = _merge_nearby_markers((text_markers or regex_markers) + img_markers)
            if len(combined) == len(toc_titles):
                chosen = [
                    (pos, title or toc_titles[k], kind)
                    for k, (pos, title, kind) in enumerate(combined)
                ]
            elif len(text_markers) == len(toc_titles):
                chosen = text_markers
            elif len(img_markers) == len(toc_titles):
                chosen = [(pos, toc_titles[k], "image") for k, (pos, _, _) in enumerate(img_markers)]
            elif len(combined) >= 2:
                chosen = [
                    (pos, title or (toc_titles[k] if k < len(toc_titles) else f"Chapter {k + 1}"), kind)
                    for k, (pos, title, kind) in enumerate(combined)
                ]
            elif len(regex_markers) >= 2:
                chosen = regex_markers
    else:
        combined = _merge_nearby_markers(regex_markers + img_markers)
        if len(combined) >= 2:
            chosen = [
                (pos, title or f"Chapter {k + 1}", kind)
                for k, (pos, title, kind) in enumerate(combined)
            ]

    # If structural detection found no chapter divisions across a multi-file EPUB, group by spine docs
    # while keeping standalone illustration spine files merged inside the active chapter.
    if len(chosen) < 2 and afterword_idx is None:
        by_doc: list[tuple[int, str, list[str]]] = []
        for ev in events:
            if not by_doc or by_doc[-1][0] != ev.doc_idx:
                by_doc.append((ev.doc_idx, ev.doc_title, [ev.text]))
            else:
                by_doc[-1][2].append(ev.text)

        merged_docs: list[tuple[str, list[str]]] = []
        for _didx, dtitle, dparas in by_doc:
            has_text = any(not (p.startswith("[IMAGE:") and p.endswith("]")) for p in dparas)
            if not has_text and merged_docs:
                merged_docs[-1][1].extend(dparas)
            else:
                merged_docs.append((dtitle or f"Chapter {len(merged_docs) + 1}", list(dparas)))
        return [
            ParsedChapter(order=idx + 1, title_jp=title, paragraphs=paras)
            for idx, (title, paras) in enumerate(merged_docs)
            if paras
        ]

    # Fallback edge case: book had afterword marker + 1 main body block before it.
    if not chosen:
        chosen = [(body_start if body_start < body_end else 0, toc_titles[0] if toc_titles else (default_title or "Chapter 1"), "body")]

    chapters: list[ParsedChapter] = []
    order = 1

    first_start = chosen[0][0]
    if first_start > 0:
        front_paras = [ev.text for ev in events[:first_start] if ev.text]
        if front_paras:
            chapters.append(ParsedChapter(order=order, title_jp="口絵・目次", paragraphs=front_paras))
            order += 1

    for idx, (start_pos, title, _kind) in enumerate(chosen):
        end_pos = chosen[idx + 1][0] if idx + 1 < len(chosen) else body_end
        paras = [ev.text for ev in events[start_pos:end_pos] if ev.text]
        if paras:
            chapters.append(ParsedChapter(order=order, title_jp=title or f"Chapter {order}", paragraphs=paras))
            order += 1

    if afterword_idx is not None and afterword_idx < len(events):
        tail_paras = [ev.text for ev in events[afterword_idx:] if ev.text]
        if tail_paras:
            chapters.append(ParsedChapter(order=order, title_jp="あとがき", paragraphs=tail_paras))

    return chapters


def _is_document_item(item: Any) -> bool:
    """Return True if an EPUB spine item holds HTML/XHTML document content (handles `.html` `text/html` EPUBs)."""
    if item is None:
        return False
    if item.get_type() == ebooklib.ITEM_DOCUMENT:
        return True
    mt = str(getattr(item, "media_type", "") or "").strip().lower()
    suffix = PurePosixPath(item.get_name() or "").suffix.lower()
    return mt in _DOC_MEDIA_TYPES or (item.get_type() == ebooklib.ITEM_UNKNOWN and suffix in _DOC_EXTENSIONS)


def _load_epub_events(book: epub.EpubBook) -> list[_StreamEvent]:
    """Extract flattened spine events across all non-navigation HTML/XHTML documents."""
    events: list[_StreamEvent] = []
    doc_counter = 0
    for spine_entry in book.spine:
        item_id = spine_entry[0] if isinstance(spine_entry, (tuple, list)) else spine_entry
        item = book.get_item_with_id(item_id)
        if not _is_document_item(item):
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

        doc_href = _normalize_href(item.get_name() or "")
        _fallback_title, doc_events = _extract_doc_events(item.get_content(), doc_href, doc_counter)
        if not doc_events:
            continue
        events.extend(doc_events)
        doc_counter += 1
    return events


def inspect_epub_toc_status(epub_path: Path | str, *, max_front_images: int = 8) -> dict[str, Any]:
    """Inspect whether an EPUB already has a text/OPF TOC and collect front candidate TOC images if not."""
    path = Path(epub_path)
    if not path.is_file():
        raise FileNotFoundError(f"EPUB file not found: {path}")

    book = epub.read_epub(str(path), options={"ignore_ncx": True})
    toc_entries = _collect_toc_entries(book.toc) or _read_ncx_toc_entries(book)
    events = _load_epub_events(book)

    has_rich_toc = _parse_via_rich_toc(events, toc_entries) is not None
    has_text_toc = _detect_inbook_toc(events) is not None
    needs_image_toc = (not has_rich_toc) and (not has_text_toc)

    img_by_href, img_by_base = _collect_image_metrics(book)
    img_bytes_by_href: dict[str, bytes] = {}
    img_bytes_by_base: dict[str, bytes] = {}
    for item in book.get_items():
        raw_name = item.get_name() or ""
        suffix = PurePosixPath(raw_name).suffix.lower()
        if item.get_type() == ebooklib.ITEM_IMAGE or suffix in _IMAGE_EXTENSIONS:
            payload = item.get_content()
            if payload:
                norm_href = _normalize_href(raw_name)
                img_bytes_by_href[norm_href] = payload
                img_bytes_by_base[PurePosixPath(norm_href).name.lower()] = payload

    front_images: list[tuple[str, bytes]] = []
    seen_basenames: set[str] = set()
    narrative_paras = 0
    for ev in events[: min(len(events), 260)]:
        if ev.kind == "text":
            if len(ev.text) > 25 and not _is_toc_header(ev.text):
                narrative_paras += 1
                if narrative_paras >= 25:
                    break
            continue

        metrics = _lookup_image_metrics(ev, img_by_href, img_by_base)
        # Skip tall narrow vertical chapter banners (e.g. 367x2048) and tiny logos.
        if metrics is not None and ((metrics.aspect_ratio < 0.45 and metrics.height >= 300) or max(metrics.width, metrics.height) < 150):
            continue
        bname = ev.image_basename
        low_bname = bname.lower()
        if low_bname in seen_basenames:
            continue
        payload = img_bytes_by_href.get(ev.image_href) or img_bytes_by_base.get(low_bname)
        if payload:
            front_images.append((bname, payload))
            seen_basenames.add(low_bname)
            if len(front_images) >= max_front_images:
                break

    return {
        "has_rich_toc": has_rich_toc,
        "has_text_toc": has_text_toc,
        "needs_image_toc": needs_image_toc,
        "front_images": front_images,
    }


def parse_epub(
    epub_path: Path | str,
    *,
    toc_titles: Sequence[str] | None = None,
    toc_image_name: str = "",
) -> ParsedBook:
    """Parse an EPUB file into ordered chapters and cleaned Japanese paragraphs."""
    path = Path(epub_path)
    if not path.is_file():
        raise FileNotFoundError(f"EPUB file not found: {path}")

    book = epub.read_epub(str(path), options={"ignore_ncx": True})
    title_jp = _first_metadata(book, "title", default=path.stem)
    author, illustrator, release_date = _extract_creators_and_date(book)
    toc_entries = _collect_toc_entries(book.toc) or _read_ncx_toc_entries(book)
    events = _load_epub_events(book)

    explicit_list = [str(t).strip() for t in (toc_titles or ()) if str(t).strip()]
    chapters = None if explicit_list else _parse_via_rich_toc(events, toc_entries)
    if chapters is None:
        img_by_href, img_by_base = _collect_image_metrics(book)
        chapters = _split_light_novel_chapters(
            events,
            img_by_href,
            img_by_base,
            default_title=title_jp,
            explicit_toc_titles=explicit_list,
            toc_image_name=toc_image_name,
        )

    return ParsedBook(
        title_jp=title_jp,
        author=author,
        chapters=chapters,
        illustrator=illustrator,
        release_date=release_date,
    )


def extract_epub_images(epub_path: Path | str, dest_dir: Path | str) -> list[Path]:
    """Extract all image assets from `epub_path` into `dest_dir` by basename."""
    path = Path(epub_path)
    if not path.is_file():
        raise FileNotFoundError(f"EPUB file not found: {path}")

    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    book = epub.read_epub(str(path), options={"ignore_ncx": True})
    saved: list[Path] = []
    seen_names: set[str] = set()
    for item in book.get_items():
        raw_name = item.get_name() or ""
        suffix = PurePosixPath(raw_name).suffix.lower()
        is_image_item = item.get_type() == ebooklib.ITEM_IMAGE or suffix in _IMAGE_EXTENSIONS
        if not is_image_item:
            continue
        filename = PurePosixPath(raw_name).name
        if not filename or filename in (".", "..") or filename in seen_names:
            continue
        content = item.get_content()
        if not content:
            continue
        target = out_dir / filename
        target.write_bytes(content)
        saved.append(target)
        seen_names.add(filename)
    return saved


def import_epub_to_db(
    epub_path: Path | str,
    *,
    title_vi: str = "",
    author: str = "",
    illustrator: str = "",
    release_date: str = "",
    shelf_date: str = "",
    toc_titles: Sequence[str] | None = None,
    toc_image_name: str = "",
    extract_images: bool = True,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Parse an EPUB file and persist its series, chapters, paragraphs, and images to SQLite."""
    resolved_epub = Path(epub_path)
    parsed = parse_epub(resolved_epub, toc_titles=toc_titles, toc_image_name=toc_image_name)
    init_db(db_path)

    resolved_author = author.strip() or parsed.author
    resolved_illustrator = illustrator.strip() or parsed.illustrator
    resolved_release_date = release_date.strip() or parsed.release_date
    resolved_shelf_date = shelf_date.strip() or datetime.now().strftime("%d.%m.%Y")

    series_id = create_series(
        title_jp=parsed.title_jp,
        title_vi=title_vi,
        author=resolved_author,
        illustrator=resolved_illustrator,
        release_date=resolved_release_date,
        shelf_date=resolved_shelf_date,
        source_epub_path=str(resolved_epub),
        db_path=db_path,
    )

    extracted_images = (
        extract_epub_images(resolved_epub, series_images_dir(series_id, db_path=db_path))
        if extract_images
        else []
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
        "author": resolved_author,
        "illustrator": resolved_illustrator,
        "release_date": resolved_release_date,
        "shelf_date": resolved_shelf_date,
        "chapters_imported": len(parsed.chapters),
        "paragraphs_imported": total_paragraphs,
        "images_extracted": len(extracted_images),
    }


def resplit_series_from_epub(
    series_id: int,
    *,
    toc_titles: Sequence[str] | None = None,
    toc_image_name: str = "",
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Re-parse chapters from the linked source EPUB while preserving series metadata, glossary, and existing translations."""
    init_db(db_path)
    series = get_series(series_id, db_path=db_path)
    if series is None:
        raise ValueError(f"Series {series_id} not found")

    src_str = (series.get("source_epub_path") or "").strip()
    if not src_str or not Path(src_str).is_file():
        raise FileNotFoundError("Không tìm thấy file EPUB gốc liên kết với bộ truyện này.")

    parsed = parse_epub(src_str, toc_titles=toc_titles, toc_image_name=toc_image_name)
    extract_epub_images(src_str, series_images_dir(series_id, db_path=db_path))

    # Snapshot any existing translations, notes, and chapter titles before replacing chapter rows.
    old_ch_meta: dict[str, tuple[str, str]] = {}
    old_para_trans: dict[str, tuple[str, str]] = {}
    for ch in list_chapters(series_id, db_path=db_path):
        ch_jp = (ch.get("title_jp") or "").strip()
        ch_vi = (ch.get("title_vi") or "").strip()
        if ch_jp and (ch_vi or ch.get("status") == "done"):
            old_ch_meta[ch_jp] = (ch_vi, str(ch.get("status") or "raw"))
        for row in get_paragraphs(int(ch["id"]), db_path=db_path):
            raw = (row.get("raw_text") or "").strip()
            vi = (row.get("translated_text") or "").strip()
            note = (row.get("note") or "").strip()
            if raw and (vi or note):
                old_para_trans[raw] = (vi, note)

    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM chapters WHERE series_id = ?", (series_id,))

    total_paragraphs = 0
    restored_translations = 0
    for ch in parsed.chapters:
        ch_vi, old_status = old_ch_meta.get(ch.title_jp.strip(), ("", "raw"))
        ch_id = create_chapter(
            series_id=series_id,
            chapter_order=ch.order,
            title_jp=ch.title_jp,
            title_vi=ch_vi,
            status=old_status if old_status in ("raw", "translating", "done") else "raw",
            db_path=db_path,
        )
        total_paragraphs += insert_paragraphs(ch_id, ch.paragraphs, db_path=db_path)

        if old_para_trans:
            updates: list[tuple[int, str, str | None]] = []
            for p_row in get_paragraphs(ch_id, db_path=db_path):
                hit = old_para_trans.get(str(p_row["raw_text"]).strip())
                if hit:
                    vi_txt, note_txt = hit
                    raw_s = str(p_row["raw_text"])
                    vi_val = vi_txt or (raw_s if raw_s.strip().startswith("[IMAGE:") else "")
                    updates.append((int(p_row["id"]), vi_val, note_txt or None))
            if updates:
                save_paragraphs_batch(updates, db_path=db_path)
                restored_translations += len(updates)

    return {
        "series_id": series_id,
        "chapters_count": len(parsed.chapters),
        "paragraphs_count": total_paragraphs,
        "restored_count": restored_translations,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m core.epub_parser <path-to-book.epub>")
        raise SystemExit(1)

    summary = import_epub_to_db(sys.argv[1])
    print("Imported EPUB successfully:", summary)
