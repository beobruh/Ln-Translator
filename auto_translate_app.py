"""Standalone one-click full-book EPUB auto-translator for LN Translator Local.

Runs completely independently from `app_local.py` using its own SQLite database
and export folder under `data/auto_books/`, reusing the core modules without
modifying any core or main workbench files.
"""

from __future__ import annotations

import csv
import html
import io
import json
import mimetypes
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import streamlit as st
from ebooklib import epub

from core.ai_helper import (
    DEFAULT_QUOTE_STYLE,
    DEFAULT_TERM_MODE,
    DEFAULT_THINKING_LEVEL,
    PROVIDERS,
    QUOTE_STYLES,
    TERM_MODES,
    THINKING_LEVELS,
    detect_toc_titles_from_images,
    extract_glossary_with_ai,
    get_configured_api_keys,
    is_passthru_line,
    list_ollama_models,
    list_ollama_vision_models,
    prefilter_paragraphs,
    recommended_batch_limits,
    resolve_base_url,
    resolve_model_name,
    resolve_optional_api_key,
    split_adaptive_batches,
    translate_image_text,
    translate_paragraphs_batch,
    translate_titles_batch,
)
from core.database import (
    extract_image_filename,
    get_paragraphs,
    get_series,
    init_db,
    list_chapters,
    list_glossary,
    list_series,
    lookup_translation_memory,
    resolve_series_image_path,
    save_paragraphs_batch,
    update_chapter,
    update_series,
    update_series_character_sheet,
    upsert_glossary_term,
    delete_series,
)
from core.dataset_exporter import export_series_training_jsonl
from core.epub_exporter import _format_image_note, _safe_filename, export_series_to_epub
from core.epub_parser import import_epub_to_db, inspect_epub_toc_status

_PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_AUTO_DIR = _PROJECT_ROOT / "data" / "auto_books"

DATASET_FORMAT_OPTIONS: dict[str, tuple[str, str, str]] = {
    "jp_vi_jsonl": ("JSONL đơn giản (1 câu Nhật → 1 câu Việt: {'jp', 'vi'})", "_pairs.jsonl", "application/jsonl"),
    "csv_pairs": ("CSV (jp, vi — mở bằng Excel / Google Sheets)", "_pairs.csv", "text/csv"),
    "alpaca_jsonl": ("JSONL Prompt ngắn (Alpaca: instruction / input / output)", "_alpaca.jsonl", "application/jsonl"),
    "chatml_jsonl": ("ChatML JSONL (kèm Glossary & ngữ cảnh cho LLM app)", "_train.jsonl", "application/jsonl"),
}

_BILINGUAL_CSS = """
body {
    font-family: Georgia, "Times New Roman", serif;
    line-height: 1.75;
    margin: 1em;
}
h1, h2 {
    line-height: 1.35;
    margin-bottom: 1em;
}
p.jp-orig {
    margin: 0.7em 0 0.15em;
    color: #4b5563;
    font-size: 0.92em;
}
p.vi-trans {
    margin: 0.1em 0 0.8em;
    text-indent: 1.2em;
}
p.illust-marker {
    text-indent: 0;
    text-align: center;
    color: #666;
    font-style: italic;
}
p.illust-img {
    text-indent: 0;
    text-align: center;
    margin: 1em 0 0.35em;
}
p.illust-img img {
    max-width: 100%;
    height: auto;
}
p.illust-note {
    text-indent: 0;
    text-align: center;
    color: #4b5563;
    font-size: 0.92em;
    font-style: italic;
    margin: 0.25em 1.2em 1em;
}
""".strip()


def resolve_auto_db_path() -> Path:
    """Resolve isolated SQLite DB path for standalone full-book jobs."""
    env_path = os.environ.get("LN_AUTO_TRANSLATOR_DB", "").strip()
    if env_path:
        return Path(env_path)
    return DEFAULT_AUTO_DIR / "auto_novel.db"


def ensure_auto_storage(db_path: Path | str) -> Path:
    """Initialize isolated SQLite schema with WAL mode enabled for lock-free UI polling."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    init_db(target)
    conn = sqlite3.connect(target, timeout=15.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        conn.commit()
    finally:
        conn.close()
    return target


@dataclass(frozen=True)
class AutoRunConfig:
    """AI, pipeline, resilience, and export settings for one full-book translation run."""

    provider: str = "ollama"
    api_key: str = ""
    model: str = "qwen2.5:7b"
    base_url: str = "http://127.0.0.1:11434"
    thinking_level: str = DEFAULT_THINKING_LEVEL
    quote_style: str = DEFAULT_QUOTE_STYLE
    term_mode: str = DEFAULT_TERM_MODE
    vision_provider: str = ""
    vision_api_key: str = ""
    vision_model: str = ""
    vision_base_url: str = ""
    auto_glossary: bool = True
    auto_titles: bool = True
    scan_illustrations: bool = False
    only_empty: bool = True
    stop_on_error: bool = False
    export_bilingual: bool = False
    export_jsonl: bool = True
    dataset_format: str = "jp_vi_jsonl"

    def text_call_kwargs(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "api_key": self.api_key or None,
            "model": self.model,
            "base_url": self.base_url or None,
            "thinking_level": self.thinking_level,
        }

    def vision_call_kwargs(self) -> dict[str, Any]:
        v_provider = (self.vision_provider or "").strip() or self.provider
        if v_provider == self.provider:
            v_key = self.api_key or None
            v_url = self.base_url or None
            v_model = (self.vision_model or "").strip() or self.model
        else:
            v_key = self.vision_api_key or None
            v_url = self.vision_base_url or None
            v_model = (self.vision_model or "").strip() or resolve_model_name("", provider=v_provider)
        return {
            "provider": v_provider,
            "api_key": v_key,
            "model": v_model,
            "base_url": v_url or None,
            "thinking_level": self.thinking_level,
        }


@dataclass
class AutoJobState:
    """Thread-safe live snapshot for background full-book translation jobs."""

    series_id: int
    title_label: str
    status: str = "idle"  # idle | running | paused | completed | failed
    stage: str = "Chờ bắt đầu"
    total_chapters: int = 0
    done_chapters: int = 0
    current_chapter_label: str = ""
    total_paragraphs: int = 0
    done_paragraphs: int = 0
    total_images: int = 0
    done_images: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    local_reused_count: int = 0
    last_error: str = ""
    exported_vi_path: str = ""
    exported_bi_path: str = ""
    exported_jsonl_path: str = ""
    exported_jsonl_count: int = 0
    logs: list[str] = field(default_factory=list)
    failed_items: list[dict[str, Any]] = field(default_factory=list)
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def log(self, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        with self.lock:
            self.logs.append(f"[{stamp}] {message}")
            if len(self.logs) > 200:
                del self.logs[:-200]

    def update(self, **kwargs: Any) -> None:
        with self.lock:
            for k, v in kwargs.items():
                setattr(self, k, v)

    def add_tokens(self, in_tok: int, out_tok: int) -> None:
        with self.lock:
            self.input_tokens += int(in_tok or 0)
            self.output_tokens += int(out_tok or 0)

    def add_local_reused(self, count: int) -> None:
        if count:
            with self.lock:
                self.local_reused_count += int(count)

    def add_failed_item(self, item: dict[str, Any]) -> None:
        with self.lock:
            self.failed_items.append(item)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "series_id": self.series_id,
                "title_label": self.title_label,
                "status": self.status,
                "stage": self.stage,
                "total_chapters": self.total_chapters,
                "done_chapters": self.done_chapters,
                "current_chapter_label": self.current_chapter_label,
                "total_paragraphs": self.total_paragraphs,
                "done_paragraphs": self.done_paragraphs,
                "total_images": self.total_images,
                "done_images": self.done_images,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "local_reused_count": self.local_reused_count,
                "last_error": self.last_error,
                "exported_vi_path": self.exported_vi_path,
                "exported_bi_path": self.exported_bi_path,
                "exported_jsonl_path": self.exported_jsonl_path,
                "exported_jsonl_count": self.exported_jsonl_count,
                "logs": list(self.logs),
                "failed_items": list(self.failed_items),
            }


@st.cache_resource
def _get_job_registry() -> dict[str, Any]:
    """Process-scoped store holding background threads & active job snapshots across UI reruns."""
    return {
        "lock": threading.Lock(),
        "jobs": {},
        "active_series_id": None,
    }


def _is_retryable_auto_error(exc: Exception) -> bool:
    """Identify transient HTTP/rate-limit/stream/timeout errors worth backing off and retrying."""
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "429",
            "RATE LIMIT",
            "TOO MANY REQUESTS",
            "QUOTA",
            "RESOURCE_EXHAUSTED",
            "502",
            "503",
            "504",
            "520",
            "521",
            "522",
            "524",
            "BAD GATEWAY",
            "DEADLINE_EXCEEDED",
            "UNAVAILABLE",
            "TIMEOUT",
            "TIMED OUT",
            "READTIMEOUT",
            "CONNECTION",
            "BỊ NGẮT GIỮA CHỪNG",
        )
    )


def _run_with_backoff(
    fn: Callable[[], Any],
    *,
    stop_event: threading.Event,
    state: AutoJobState,
    label: str,
    max_attempts: int = 3,
) -> Any:
    """Run an AI call with cooperative cancellation and exponential backoff on transient failures."""
    delays = (2.0, 6.0)
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        if stop_event.is_set():
            raise InterruptedError("Đã tạm dừng theo yêu cầu.")
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max_attempts or not _is_retryable_auto_error(exc):
                raise
            wait_sec = delays[min(attempt, len(delays) - 1)]
            if any(k in str(exc).upper() for k in ("429", "RATE LIMIT", "TOO MANY REQUESTS", "RESOURCE_EXHAUSTED")):
                wait_sec = max(wait_sec, 6.0 * (attempt + 1))
            state.log(f"⚠️ {label} gặp lỗi tạm thời ({exc}). Thử lại sau {wait_sec:.0f}s...")
            if stop_event.wait(wait_sec):
                raise InterruptedError("Đã tạm dừng theo yêu cầu.")
    assert last_exc is not None
    raise last_exc


def export_bilingual_epub(
    series_id: int,
    output_path: Path | str | None = None,
    *,
    include_untranslated: bool = True,
    db_path: Path | str | None = None,
) -> Path:
    """Bundle bilingual Japanese-top / Vietnamese-bottom EPUB alongside illustrations."""
    series = get_series(series_id, db_path=db_path)
    if series is None:
        raise ValueError(f"Series {series_id} not found")

    chapters = list_chapters(series_id, db_path=db_path)
    if not chapters:
        raise ValueError("No chapters available to export")

    book = epub.EpubBook()
    title_vi = (series.get("title_vi") or "").strip()
    title_jp = (series.get("title_jp") or "").strip()
    book_title = f"{title_vi or title_jp or f'Series {series_id}'} (Song ngữ)"
    book.set_identifier(f"ln-auto-bilingual-{series_id}")
    book.set_title(book_title)
    book.set_language("vi")
    if series.get("author"):
        book.add_author(series["author"])

    style_item = epub.EpubItem(
        uid="style_bilingual",
        file_name="styles/bilingual.css",
        media_type="text/css",
        content=_BILINGUAL_CSS.encode("utf-8"),
    )
    book.add_item(style_item)

    embedded_images: dict[str, epub.EpubImage] = {}
    chapter_items: list[epub.EpubHtml] = []

    for idx, ch in enumerate(chapters, start=1):
        rows = get_paragraphs(ch["id"], db_path=db_path)
        body_parts: list[str] = []
        ch_jp = (ch.get("title_jp") or "").strip()
        ch_vi = (ch.get("title_vi") or "").strip()
        heading_text = ch_vi if (ch_vi and ch_vi != ch_jp) else (ch_jp or f"Chương {ch['chapter_order']}")
        body_parts.append(f"<h1>{html.escape(heading_text)}</h1>")
        if ch_vi and ch_jp and ch_vi != ch_jp:
            body_parts.append(f'<p class="jp-orig">{html.escape(ch_jp)}</p>')

        has_content = False
        for row in rows:
            raw_txt = (row.get("raw_text") or "").strip()
            vi_txt = (row.get("translated_text") or "").strip()
            note_txt = (row.get("note") or "").strip()

            img_filename = extract_image_filename(raw_txt) or extract_image_filename(vi_txt)
            if img_filename:
                local_img = resolve_series_image_path(series_id, img_filename, db_path=db_path)
                if local_img is not None:
                    asset_rel = f"images/{local_img.name}"
                    if asset_rel not in embedded_images:
                        mime, _ = mimetypes.guess_type(local_img.name)
                        img_item = epub.EpubImage(
                            uid=f"img_{len(embedded_images) + 1}",
                            file_name=asset_rel,
                            media_type=mime or "image/jpeg",
                            content=local_img.read_bytes(),
                        )
                        book.add_item(img_item)
                        embedded_images[asset_rel] = img_item
                    alt = _format_image_note(note_txt) or local_img.name
                    body_parts.append(
                        f'<p class="illust-img"><img src="{html.escape(asset_rel, quote=True)}" '
                        f'alt="{html.escape(alt, quote=True)}" /></p>'
                    )
                else:
                    body_parts.append(f'<p class="illust-marker">{html.escape(f"[IMAGE: {img_filename}]")}</p>')
                if note_txt:
                    body_parts.append(f'<p class="illust-note">{html.escape(_format_image_note(note_txt))}</p>')
                has_content = True
                continue

            if is_passthru_line(raw_txt):
                if raw_txt:
                    body_parts.append(f'<p class="vi-trans">{html.escape(vi_txt or raw_txt)}</p>')
                    has_content = True
                continue

            if vi_txt:
                body_parts.append(f'<p class="jp-orig">{html.escape(raw_txt)}</p>')
                body_parts.append(f'<p class="vi-trans">{html.escape(vi_txt)}</p>')
                has_content = True
            elif include_untranslated and raw_txt:
                body_parts.append(f'<p class="jp-orig">{html.escape(raw_txt)}</p>')
                has_content = True

        if not has_content:
            continue

        item = epub.EpubHtml(
            title=heading_text,
            file_name=f"ch_{idx:03d}.xhtml",
            lang="vi",
        )
        item.content = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml" lang="vi">'
            f"<head><title>{html.escape(heading_text)}</title>"
            '<link rel="stylesheet" type="text/css" href="styles/bilingual.css" /></head>'
            f"<body>{''.join(body_parts)}</body></html>"
        )
        item.add_item(style_item)
        book.add_item(item)
        chapter_items.append(item)

    if not chapter_items:
        raise ValueError("No content available to export")

    book.toc = tuple(chapter_items)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *chapter_items]

    resolved_dir = resolve_auto_db_path().parent / "exported_epubs" if db_path is None else Path(db_path).parent / "exported_epubs"
    dest = (
        Path(output_path)
        if output_path is not None
        else resolved_dir / f"{_safe_filename(title_vi or title_jp or f'series_{series_id}')} (Song ngu).epub"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    epub.write_epub(str(dest), book)
    return dest


def export_series_jsonl_dataset(
    series_id: int,
    book_name: str,
    *,
    dataset_format: str = "jp_vi_jsonl",
    db_path: Path | str,
) -> tuple[Path, int]:
    """Export all translated JP -> VI pairs for `series_id` in the chosen format under `exported_datasets/`."""
    resolved_db = Path(db_path)
    fmt = dataset_format if dataset_format in DATASET_FORMAT_OPTIONS else "jp_vi_jsonl"
    _, suffix, _ = DATASET_FORMAT_OPTIONS[fmt]
    ds_dir = resolved_db.parent / "exported_datasets"
    dest = ds_dir / f"{_safe_filename(book_name)}{suffix}"

    if fmt == "chatml_jsonl":
        return export_series_training_jsonl(
            series_id,
            output_path=dest,
            only_done_chapters=False,
            db_path=resolved_db,
        )

    chapters = list_chapters(series_id, db_path=resolved_db)
    if not chapters:
        raise ValueError("Chưa có chương phù hợp để xuất dữ liệu.")

    pairs: list[tuple[str, str]] = []
    for ch in chapters:
        for row in get_paragraphs(int(ch["id"]), db_path=resolved_db):
            raw = str(row.get("raw_text") or "").strip()
            vi = str(row.get("translated_text") or "").strip()
            if raw and vi and not is_passthru_line(raw):
                pairs.append((raw, vi))

    if not pairs:
        raise ValueError("Chưa có cặp câu Nhật–Việt nào để xuất.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "csv_pairs":
        with dest.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["jp", "vi"])
            writer.writerows(pairs)
    elif fmt == "alpaca_jsonl":
        with dest.open("w", encoding="utf-8") as fh:
            for raw, vi in pairs:
                fh.write(
                    json.dumps(
                        {
                            "instruction": "Dịch đoạn Light Novel sau từ tiếng Nhật sang tiếng Việt tự nhiên:",
                            "input": raw,
                            "output": vi,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    else:
        with dest.open("w", encoding="utf-8") as fh:
            for raw, vi in pairs:
                fh.write(json.dumps({"jp": raw, "vi": vi}, ensure_ascii=False) + "\n")

    return dest, len(pairs)


def _collect_seed_paragraphs_for_glossary(
    chapters: Sequence[Mapping[str, Any]],
    *,
    db_path: Path | str,
) -> list[dict[str, Any]]:
    """Gather opening substantive paragraphs across prose chapters for Glossary extraction."""
    per_chapter_rows: list[list[dict[str, Any]]] = []
    for ch in chapters:
        rows = get_paragraphs(int(ch["id"]), db_path=db_path)
        text_rows = [
            r
            for r in rows
            if str(r.get("raw_text") or "").strip()
            and not extract_image_filename(str(r.get("raw_text") or ""))
            and not is_passthru_line(str(r.get("raw_text") or ""))
        ]
        if text_rows:
            per_chapter_rows.append(text_rows)

    has_substantive_chapter = any(len(group) >= 4 for group in per_chapter_rows)
    samples: list[dict[str, Any]] = []
    char_total = 0
    for text_rows in per_chapter_rows:
        if has_substantive_chapter and len(text_rows) < 4:
            continue
        for row in text_rows:
            raw = str(row["raw_text"]).strip()
            samples.append(row)
            char_total += len(raw)
            if len(samples) >= 35 or char_total >= 4200:
                return samples
    return samples


def _auto_extract_glossary_stage(
    series: Mapping[str, Any],
    chapters: Sequence[Mapping[str, Any]],
    config: AutoRunConfig,
    *,
    db_path: Path | str,
    state: AutoJobState,
    stop_event: threading.Event,
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract initial Glossary & Character Sheet if missing; keep run resilient if skipped/empty."""
    sid = int(series["id"])
    sheet = str(series.get("character_sheet") or "").strip()
    glossary_terms = list_glossary(sid, db_path=db_path)
    if not config.auto_glossary or (sheet and len(glossary_terms) >= 3):
        return sheet, glossary_terms

    seed_rows = _collect_seed_paragraphs_for_glossary(chapters, db_path=db_path)
    if not seed_rows:
        return sheet, glossary_terms

    state.update(stage="Đang tự phân tích Glossary & Character Sheet từ các chương đầu...")
    state.log("🔎 Đang trích xuất Glossary & quy tắc xưng hô nhân vật từ chương đầu...")
    try:
        extracted = _run_with_backoff(
            lambda: extract_glossary_with_ai(
                seed_rows,
                existing_glossary=glossary_terms,
                existing_character_sheet=sheet,
                client=client,
                http_post=http_post,
                **config.text_call_kwargs(),
            ),
            stop_event=stop_event,
            state=state,
            label="Quét Glossary tự động",
        )
        state.add_tokens(extracted["input_tokens"], extracted["output_tokens"])
        added = 0
        for term in extracted.get("terms") or []:
            upsert_glossary_term(
                sid,
                term["term_jp"],
                term["term_vi"],
                category=term.get("category", "other"),
                note=term.get("note", ""),
                db_path=db_path,
            )
            added += 1
        new_sheet = str(extracted.get("character_sheet") or "").strip()
        if new_sheet and not sheet:
            update_series_character_sheet(sid, new_sheet, db_path=db_path)
            sheet = new_sheet
        glossary_terms = list_glossary(sid, db_path=db_path)
        state.log(f"✅ Đã nạp tự động {added} mục Glossary" + (" và Character Sheet." if new_sheet else "."))
    except InterruptedError:
        raise
    except Exception as exc:
        state.log(f"⚠️ Bỏ qua bước tự trích Glossary ({exc}) — tiếp tục dịch trực tiếp.")
    return sheet, glossary_terms


def _auto_translate_titles_stage(
    series: Mapping[str, Any],
    chapters: Sequence[Mapping[str, Any]],
    glossary_terms: Sequence[Mapping[str, Any]],
    character_sheet: str,
    config: AutoRunConfig,
    *,
    db_path: Path | str,
    state: AutoJobState,
    stop_event: threading.Event,
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
) -> tuple[str, dict[int, str]]:
    """Translate book title and missing chapter titles in batches with per-item fallback."""
    sid = int(series["id"])
    book_vi = str(series.get("title_vi") or "").strip()
    ch_vi_map = {int(c["id"]): str(c.get("title_vi") or "").strip() for c in chapters}
    if not config.auto_titles:
        return book_vi, ch_vi_map

    pending_items: list[tuple[str, str]] = []
    if not book_vi and str(series.get("title_jp") or "").strip():
        pending_items.append(("series", str(series["title_jp"]).strip()))
    for ch in chapters:
        cid = int(ch["id"])
        if not ch_vi_map[cid] and str(ch.get("title_jp") or "").strip():
            pending_items.append((f"ch_{cid}", str(ch["title_jp"]).strip()))

    if not pending_items:
        return book_vi, ch_vi_map

    state.update(stage=f"Đang dịch tên sách & {len(pending_items)} tiêu đề chương...")
    state.log(f"🏷️ Đang dịch tên sách & {len(pending_items)} tiêu đề chương...")
    chunk_size = 12

    def _apply_title_results(results_map: Mapping[str, str]) -> None:
        nonlocal book_vi
        if "series" in results_map and results_map["series"].strip():
            book_vi = results_map["series"].strip()
            update_series(
                sid,
                str(series["title_jp"]),
                book_vi,
                str(series.get("author") or ""),
                db_path=db_path,
            )
            state.update(title_label=book_vi)
        for key, val in results_map.items():
            if key.startswith("ch_") and val.strip():
                cid = int(key[3:])
                ch_vi_map[cid] = val.strip()
                update_chapter(cid, title_vi=ch_vi_map[cid], db_path=db_path)

    for start in range(0, len(pending_items), chunk_size):
        chunk = pending_items[start : start + chunk_size]
        try:
            res = _run_with_backoff(
                lambda c=chunk: translate_titles_batch(
                    c,
                    glossary_terms,
                    character_sheet=character_sheet,
                    client=client,
                    http_post=http_post,
                    **config.text_call_kwargs(),
                ),
                stop_event=stop_event,
                state=state,
                label="Dịch tiêu đề",
            )
            state.add_tokens(res.input_tokens, res.output_tokens)
            _apply_title_results(res.translations)
        except InterruptedError:
            raise
        except Exception as batch_exc:
            if len(chunk) > 1:
                state.log(f"⚠️ Lỗi dịch cụm tiêu đề ({batch_exc}) — thử dịch lẻ từng tiêu đề...")
                for single in chunk:
                    try:
                        single_res = _run_with_backoff(
                            lambda s=single: translate_titles_batch(
                                [s],
                                glossary_terms,
                                character_sheet=character_sheet,
                                client=client,
                                http_post=http_post,
                                **config.text_call_kwargs(),
                            ),
                            stop_event=stop_event,
                            state=state,
                            label=f"Tiêu đề {single[0]}",
                        )
                        state.add_tokens(single_res.input_tokens, single_res.output_tokens)
                        _apply_title_results(single_res.translations)
                    except InterruptedError:
                        raise
                    except Exception as item_exc:
                        state.log(f"⚠️ Không dịch được tiêu đề `{single[1]}`: {item_exc}")
            else:
                state.log(f"⚠️ Không dịch được tiêu đề `{chunk[0][1]}`: {batch_exc}")

    return book_vi, ch_vi_map


def _translate_batch_resiliently(
    batch: Sequence[Mapping[str, Any]],
    *,
    ch_label: str,
    glossary_terms: Sequence[Mapping[str, Any]],
    running_context: list[dict[str, Any]],
    all_ch_full: Sequence[Mapping[str, Any]],
    character_sheet: str,
    style_examples: str,
    translation_memory: dict[str, str],
    config: AutoRunConfig,
    db_path: Path | str,
    state: AutoJobState,
    stop_event: threading.Event,
    saved_ids: set[int],
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Translate one batch; split into singletons and record errors if a batch fails persistently."""
    if not batch:
        return running_context

    last_order = int(batch[-1]["para_order"])
    lookahead = [
        p
        for p in all_ch_full
        if int(p["para_order"]) > last_order and not is_passthru_line(str(p["raw_text"]))
    ][:3]

    def _run_batch_chunk(sub_batch: Sequence[Mapping[str, Any]], sub_lookahead: Sequence[Mapping[str, Any]]) -> dict[int, str]:
        saved_texts_local: dict[int, str] = {}

        def _on_para(pid: int, txt: str) -> None:
            save_paragraphs_batch([(pid, txt, None)], db_path=db_path)
            saved_texts_local[pid] = txt
            if pid not in saved_ids:
                saved_ids.add(pid)
                state.update(done_paragraphs=len(saved_ids))

        res = _run_with_backoff(
            lambda: translate_paragraphs_batch(
                sub_batch,
                glossary_terms,
                context_paragraphs=running_context,
                lookahead_paragraphs=sub_lookahead,
                character_sheet=character_sheet,
                style_examples=style_examples,
                translation_memory=translation_memory,
                quote_style=config.quote_style,
                term_mode=config.term_mode,
                stream=True,
                on_paragraph=_on_para,
                client=client,
                http_post=http_post,
                **config.text_call_kwargs(),
            ),
            stop_event=stop_event,
            state=state,
            label=f"{ch_label} (cụm {len(sub_batch)} đoạn)",
        )
        state.add_tokens(res.input_tokens, res.output_tokens)
        state.add_local_reused(res.local_reused_count)

        sync_rows = [
            (pid, txt, None)
            for pid, txt in res.translations.items()
            if txt and saved_texts_local.get(pid) != txt
        ]
        if sync_rows:
            save_paragraphs_batch(sync_rows, db_path=db_path)
            for pid, txt, _ in sync_rows:
                saved_texts_local[pid] = txt
                if pid not in saved_ids:
                    saved_ids.add(pid)
            state.update(done_paragraphs=len(saved_ids))

        raw_by_id = {int(row["id"]): str(row["raw_text"]).strip() for row in sub_batch}
        for pid, txt in res.translations.items():
            raw_k = raw_by_id.get(pid, "")
            if raw_k and txt:
                translation_memory[raw_k] = txt

        return res.translations

    try:
        translations = _run_batch_chunk(batch, lookahead)
        updated_ctx = running_context + [
            {"raw_text": p["raw_text"], "translated_text": translations[int(p["id"])]}
            for p in batch
            if int(p["id"]) in translations
        ]
        return updated_ctx[-5:]
    except InterruptedError:
        raise
    except Exception as batch_exc:
        if len(batch) == 1:
            p = batch[0]
            msg = f"{ch_label} · Đoạn #{p.get('para_order')}: {batch_exc}"
            if config.stop_on_error:
                raise RuntimeError(msg) from batch_exc
            state.log(f"⚠️ {msg} (giữ nguyên gốc để dịch tiếp)")
            state.add_failed_item(
                {
                    "chapter": ch_label,
                    "para_order": p.get("para_order"),
                    "raw_text": str(p.get("raw_text") or "")[:120],
                    "error": str(batch_exc),
                }
            )
            return running_context

        state.log(f"⚠️ Lỗi cụm {len(batch)} đoạn ở {ch_label} ({batch_exc}) — đang tách lẻ từng đoạn...")
        cur_ctx = list(running_context)
        for p in batch:
            if stop_event.is_set():
                raise InterruptedError("Đã tạm dừng theo yêu cầu.")
            p_order = int(p["para_order"])
            single_lookahead = [
                row
                for row in all_ch_full
                if int(row["para_order"]) > p_order and not is_passthru_line(str(row["raw_text"]))
            ][:3]
            try:
                cur_translations = _run_batch_chunk([p], single_lookahead)
                pid = int(p["id"])
                if pid in cur_translations:
                    translation_memory[str(p["raw_text"]).strip()] = cur_translations[pid]
                    cur_ctx = (cur_ctx + [{"raw_text": p["raw_text"], "translated_text": cur_translations[pid]}])[-5:]
            except InterruptedError:
                raise
            except Exception as single_exc:
                msg = f"{ch_label} · Đoạn #{p_order}: {single_exc}"
                if config.stop_on_error:
                    raise RuntimeError(msg) from single_exc
                state.log(f"⚠️ {msg} (giữ nguyên gốc để dịch tiếp)")
                state.add_failed_item(
                    {
                        "chapter": ch_label,
                        "para_order": p_order,
                        "raw_text": str(p.get("raw_text") or "")[:120],
                        "error": str(single_exc),
                    }
                )
        return cur_ctx


def run_full_book_job(
    series_id: int,
    config: AutoRunConfig,
    *,
    db_path: Path | str,
    state: AutoJobState,
    stop_event: threading.Event | None = None,
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
    http_get: Callable[..., Any] | None = None,
) -> AutoJobState:
    """Execute end-to-end automated translation and EPUB export for one book."""
    evt = stop_event or state.stop_event
    resolved_db = ensure_auto_storage(db_path)

    series = get_series(series_id, db_path=resolved_db)
    if series is None:
        raise ValueError(f"Không tìm thấy bộ truyện ID={series_id} trong auto DB.")
    chapters = list_chapters(series_id, db_path=resolved_db)
    if not chapters:
        raise ValueError("Bộ truyện không có chương nào để dịch.")

    all_initial_rows: list[dict[str, Any]] = []
    for ch in chapters:
        all_initial_rows.extend(get_paragraphs(int(ch["id"]), db_path=resolved_db))

    already_done_ids = {
        int(r["id"]) for r in all_initial_rows if str(r.get("translated_text") or "").strip()
    }
    image_rows_all = [r for r in all_initial_rows if extract_image_filename(str(r.get("raw_text") or ""))]

    state.update(
        status="running",
        title_label=str(series.get("title_vi") or series.get("title_jp") or f"Series {series_id}"),
        total_chapters=len(chapters),
        done_chapters=sum(1 for c in chapters if c.get("status") == "done"),
        total_paragraphs=len(all_initial_rows),
        done_paragraphs=len(already_done_ids),
        total_images=len(image_rows_all) if config.scan_illustrations else 0,
        done_images=0,
        last_error="",
        stage="Đang khởi động quy trình tự động...",
    )
    state.log(f"🚀 Bắt đầu dịch tự động trọn bộ ({len(chapters)} chương, {len(all_initial_rows)} đoạn)...")

    try:
        character_sheet, glossary_terms = _auto_extract_glossary_stage(
            series,
            chapters,
            config,
            db_path=resolved_db,
            state=state,
            stop_event=evt,
            client=client,
            http_post=http_post,
        )

        # Reload refreshed series in case character_sheet or title changed.
        series = get_series(series_id, db_path=resolved_db) or series
        style_examples = str(series.get("style_examples") or "").strip()

        _auto_translate_titles_stage(
            series,
            chapters,
            glossary_terms,
            character_sheet,
            config,
            db_path=resolved_db,
            state=state,
            stop_event=evt,
            client=client,
            http_post=http_post,
        )

        # Re-read chapters so title_vi updates are reflected cleanly.
        chapters = list_chapters(series_id, db_path=resolved_db)
        translation_memory = lookup_translation_memory(series_id, db_path=resolved_db)
        done_images_count = 0

        for ch_idx, ch in enumerate(chapters, start=1):
            if evt.is_set():
                raise InterruptedError("Đã tạm dừng theo yêu cầu.")

            cid = int(ch["id"])
            ch_label = f"Chương #{ch['chapter_order']}: {ch.get('title_vi') or ch.get('title_jp') or ''}".strip(": ")
            state.update(
                current_chapter_label=ch_label,
                stage=f"Đang dịch {ch_label} ({ch_idx}/{len(chapters)})",
            )

            all_ch_full = get_paragraphs(cid, db_path=resolved_db)
            targets = (
                [p for p in all_ch_full if not str(p.get("translated_text") or "").strip()]
                if config.only_empty
                else list(all_ch_full)
            )

            if targets:
                local_resolved, ai_targets, passthru_cnt, tm_cnt = prefilter_paragraphs(
                    targets,
                    translation_memory=translation_memory,
                )
                if local_resolved:
                    save_paragraphs_batch([(pid, txt, None) for pid, txt in local_resolved.items()], db_path=resolved_db)
                    for pid in local_resolved:
                        already_done_ids.add(pid)
                    state.add_local_reused(passthru_cnt + tm_cnt)
                    state.update(done_paragraphs=len(already_done_ids))

                max_chars, max_items = recommended_batch_limits(config.provider, config.model)
                batches = split_adaptive_batches(ai_targets, max_chars=max_chars, max_items=max_items)
                first_target_order = int(ai_targets[0]["para_order"]) if ai_targets else 1
                running_context = [
                    {"raw_text": p["raw_text"], "translated_text": p["translated_text"]}
                    for p in all_ch_full
                    if int(p["para_order"]) < first_target_order
                    and str(p.get("translated_text") or "").strip()
                    and not is_passthru_line(str(p.get("raw_text") or ""))
                ][-5:]

                for b in batches:
                    if evt.is_set():
                        raise InterruptedError("Đã tạm dừng theo yêu cầu.")
                    running_context = _translate_batch_resiliently(
                        b,
                        ch_label=ch_label,
                        glossary_terms=glossary_terms,
                        running_context=running_context,
                        all_ch_full=all_ch_full,
                        character_sheet=character_sheet,
                        style_examples=style_examples,
                        translation_memory=translation_memory,
                        config=config,
                        db_path=resolved_db,
                        state=state,
                        stop_event=evt,
                        saved_ids=already_done_ids,
                        client=client,
                        http_post=http_post,
                    )

            if config.scan_illustrations:
                ch_img_rows = [
                    r for r in all_ch_full
                    if extract_image_filename(str(r.get("raw_text") or ""))
                ]
                for img_row in ch_img_rows:
                    if evt.is_set():
                        raise InterruptedError("Đã tạm dừng theo yêu cầu.")
                    if config.only_empty and str(img_row.get("note") or "").strip():
                        done_images_count += 1
                        state.update(done_images=done_images_count)
                        continue
                    fname = extract_image_filename(str(img_row["raw_text"]))
                    img_path = resolve_series_image_path(series_id, fname, db_path=resolved_db) if fname else None
                    if img_path is None:
                        done_images_count += 1
                        state.update(done_images=done_images_count)
                        continue
                    state.update(stage=f"Đang đọc chữ trên ảnh `{img_path.name}` ({ch_label})")
                    surrounding = [
                        row
                        for row in get_paragraphs(cid, db_path=resolved_db)
                        if abs(int(row["para_order"]) - int(img_row["para_order"])) <= 4
                        and not extract_image_filename(str(row["raw_text"]))
                        and str(row.get("translated_text") or "").strip()
                    ]
                    try:
                        img_res = _run_with_backoff(
                            lambda p=img_path, s=surrounding: translate_image_text(
                                p,
                                filename=p.name,
                                glossary_terms=glossary_terms,
                                surrounding_context=s,
                                character_sheet=character_sheet,
                                quote_style=config.quote_style,
                                term_mode=config.term_mode,
                                client=client,
                                http_post=http_post,
                                http_get=http_get,
                                **config.vision_call_kwargs(),
                            ),
                            stop_event=evt,
                            state=state,
                            label=f"Đọc ảnh {img_path.name}",
                        )
                        state.add_tokens(img_res["input_tokens"], img_res["output_tokens"])
                        if img_res["has_text"]:
                            save_paragraphs_batch(
                                [(int(img_row["id"]), str(img_row["raw_text"]), img_res["caption_vi"])],
                                db_path=resolved_db,
                            )
                            state.log(f"🖼️ Đã lưu chú thích chữ trên ảnh `{img_path.name}`.")
                    except InterruptedError:
                        raise
                    except Exception as img_exc:
                        if config.stop_on_error:
                            raise RuntimeError(f"{ch_label} · Ảnh `{img_path.name}`: {img_exc}") from img_exc
                        state.log(f"⚠️ Bỏ qua ảnh `{img_path.name}`: {img_exc}")
                    done_images_count += 1
                    state.update(done_images=done_images_count)

            # Mark chapter done if every paragraph now has translated_text.
            refreshed_rows = get_paragraphs(cid, db_path=resolved_db)
            all_filled = all(str(r.get("translated_text") or "").strip() for r in refreshed_rows)
            update_chapter(cid, status="done" if all_filled else "translating", db_path=resolved_db)
            completed_ch_count = sum(1 for c in list_chapters(series_id, db_path=resolved_db) if c.get("status") == "done")
            state.update(done_chapters=completed_ch_count)
            state.log(f"✅ Xong {ch_label} ({ch_idx}/{len(chapters)})")

        # Stage 4: Auto-export final EPUB(s)
        state.update(stage="Đang đóng gói file EPUB thành phẩm...")
        latest_series = get_series(series_id, db_path=resolved_db) or series
        book_name = str(latest_series.get("title_vi") or latest_series.get("title_jp") or f"series_{series_id}").strip()
        export_dir = resolved_db.parent / "exported_epubs"
        vi_out = export_series_to_epub(
            series_id,
            output_path=export_dir / f"{_safe_filename(book_name)}.epub",
            include_untranslated=True,
            only_done_chapters=False,
            db_path=resolved_db,
        )
        bi_out_str = ""
        if config.export_bilingual:
            bi_out = export_bilingual_epub(
                series_id,
                output_path=export_dir / f"{_safe_filename(book_name)} (Song ngu).epub",
                include_untranslated=True,
                db_path=resolved_db,
            )
            bi_out_str = str(bi_out)

        jsonl_out_str = ""
        jsonl_count = 0
        if config.export_jsonl:
            try:
                ds_path, jsonl_count = export_series_jsonl_dataset(
                    series_id,
                    book_name,
                    dataset_format=config.dataset_format,
                    db_path=resolved_db,
                )
                jsonl_out_str = str(ds_path)
                state.log(f"🧾 Đã lưu {jsonl_count:,} mẫu train (`{ds_path.name}`)")
            except ValueError as ds_exc:
                state.log(f"⚠️ Chưa tạo được file train ({ds_exc})")

        state.update(
            status="completed",
            stage="Hoàn tất! Sách đã sẵn sàng để tải về.",
            exported_vi_path=str(vi_out),
            exported_bi_path=bi_out_str,
            exported_jsonl_path=jsonl_out_str,
            exported_jsonl_count=jsonl_count,
        )
        state.log(f"🎉 Hoàn tất dịch & xuất EPUB: `{vi_out.name}`")
    except InterruptedError as stop_msg:
        state.update(status="paused", stage="Đã tạm dừng (tiến độ đã lưu an toàn).")
        state.log(f"⏸️ {stop_msg}")
    except Exception as exc:
        state.update(status="failed", stage="Tạm dừng do gặp lỗi.", last_error=str(exc))
        state.log(f"❌ Lỗi dừng job: {exc}")
    return state


def _start_background_job(
    series_id: int,
    config: AutoRunConfig,
    *,
    db_path: Path,
) -> AutoJobState:
    """Spawn one daemon background thread running `run_full_book_job` if none is active for `series_id`."""
    registry = _get_job_registry()
    with registry["lock"]:
        existing: AutoJobState | None = registry["jobs"].get(series_id)
        if existing is not None and existing.status == "running" and existing.thread and existing.thread.is_alive():
            return existing

        series = get_series(series_id, db_path=db_path)
        label = str((series or {}).get("title_vi") or (series or {}).get("title_jp") or f"Series {series_id}")
        state = AutoJobState(series_id=series_id, title_label=label, status="running", stage="Đang khởi chạy...")
        worker = threading.Thread(
            target=run_full_book_job,
            args=(series_id, config),
            kwargs={"db_path": db_path, "state": state},
            daemon=True,
        )
        state.thread = worker
        registry["jobs"][series_id] = state
        registry["active_series_id"] = series_id
        worker.start()
        return state


def _import_glossary_csv_to_series(series_id: int, raw_bytes: bytes, *, db_path: Path) -> int:
    text = raw_bytes.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    count = 0
    for row in reader:
        jp = (row.get("term_jp") or "").strip()
        vi = (row.get("term_vi") or "").strip()
        if not jp or not vi:
            continue
        upsert_glossary_term(
            series_id,
            jp,
            vi,
            category=(row.get("category") or "other").strip(),
            note=(row.get("note") or "").strip(),
            db_path=db_path,
        )
        count += 1
    return count


def _parse_manual_toc(raw_text: str) -> list[str]:
    return [line.strip() for line in (raw_text or "").splitlines() if line.strip()]


def _model_candidates(pid: str, *, is_vision: bool = False) -> list[str]:
    spec = PROVIDERS[pid]
    pool: list[str] = []
    if is_vision and pid == "ollama":
        pool.extend(st.session_state.get("auto_ollama_vision_models") or [])
        pool.extend(st.session_state.get("auto_ollama_models") or [])
        pool.extend(["qwen2.5vl:7b", "qwen3-vl", "translategemma:4b"])
    elif pid == "ollama":
        pool.extend(st.session_state.get("auto_ollama_models") or [])
        pool.extend(spec.suggested_models)
    else:
        env_m = resolve_model_name("", provider=pid)
        if env_m:
            pool.append(env_m)
        pool.extend(spec.suggested_models)
    return list(dict.fromkeys(m for m in pool if m))


def _render_sidebar_settings() -> AutoRunConfig:
    st.sidebar.title("🚀 Dịch Trọn Cuốn (Độc lập)")
    st.sidebar.caption("Tách biệt hoàn toàn khỏi app dịch tay chính (`data/auto_books/`).")

    env_keys = get_configured_api_keys()
    found_env = [f"`{PROVIDERS[pid].env_key}`" for pid in ("gemini", "openai", "openai_compatible") if env_keys.get(pid)]
    if found_env:
        st.sidebar.caption("🔐 Key sẵn trong `.env`: " + ", ".join(found_env))

    provider_ids = list(PROVIDERS.keys())
    provider = st.sidebar.selectbox(
        "AI chính (Dịch toàn cuốn)",
        options=provider_ids,
        index=0,
        format_func=lambda pid: PROVIDERS[pid].label,
        key="auto_provider",
    )
    spec = PROVIDERS[provider]

    if st.session_state.get("_prev_auto_provider") != provider:
        st.session_state["auto_model_name"] = resolve_model_name("", provider=provider)
        st.session_state["auto_base_url"] = resolve_base_url("", provider=provider)
        st.session_state.pop("auto_model_picker", None)
        st.session_state.pop("_prev_auto_model_picker", None)
        st.session_state["_prev_auto_provider"] = provider

    explicit_key = ""
    if spec.id != "ollama":
        has_env = bool(env_keys.get(spec.id))
        explicit_key = st.sidebar.text_input(
            f"API Key ({'đã có `.env`' if has_env else spec.env_key})",
            type="password",
            key=f"auto_key_{provider}",
            placeholder="Tự lấy từ .env ✓" if has_env else "",
        )
    base_url = ""
    if spec.id != "gemini":
        if spec.id == "ollama" and st.session_state.get("auto_base_url") == "http://localhost:11434":
            st.session_state["auto_base_url"] = spec.default_base_url
        base_url = st.sidebar.text_input("Base URL", key="auto_base_url")

    if spec.id == "ollama" and st.sidebar.button("🔄 Quét model trên Ollama", use_container_width=True):
        try:
            url = base_url or spec.default_base_url
            found = list_ollama_models(url)
            st.session_state["auto_ollama_models"] = found
            st.session_state["auto_ollama_vision_models"] = list_ollama_vision_models(url, installed_models=found)
        except Exception as exc:
            st.sidebar.error(str(exc))

    candidates = _model_candidates(spec.id, is_vision=False)
    cur_m = str(st.session_state.get("auto_model_name") or "").strip() or resolve_model_name("", provider=spec.id)
    if cur_m and cur_m not in candidates:
        candidates.insert(0, cur_m)
    m_options = [*candidates, "__custom__"]
    if st.session_state.get("auto_model_picker") not in m_options:
        st.session_state["auto_model_picker"] = cur_m if cur_m in candidates else "__custom__"
        st.session_state["_prev_auto_model_picker"] = st.session_state["auto_model_picker"]

    picked_m = st.sidebar.selectbox(
        "Model dịch văn bản",
        options=m_options,
        key="auto_model_picker",
        format_func=lambda m: "✍️ Nhập model khác..." if m == "__custom__" else m,
    )
    if picked_m != "__custom__" and picked_m != st.session_state.get("_prev_auto_model_picker"):
        st.session_state["auto_model_name"] = picked_m
    st.session_state["_prev_auto_model_picker"] = picked_m

    model_name = st.sidebar.text_input("Model đang dùng", key="auto_model_name").strip() or resolve_model_name("", provider=spec.id)

    thinking_level = DEFAULT_THINKING_LEVEL
    if spec.id == "gemini":
        if st.session_state.get("auto_thinking") not in THINKING_LEVELS:
            st.session_state["auto_thinking"] = DEFAULT_THINKING_LEVEL
        thinking_level = st.sidebar.selectbox("Thinking", options=THINKING_LEVELS, key="auto_thinking")

    st.sidebar.divider()
    with st.sidebar.expander("🖼️ AI đọc ảnh (Mục lục & Minh họa)", expanded=False):
        vis_prov = st.selectbox(
            "Nhà cung cấp đọc ảnh",
            options=["", *provider_ids],
            format_func=lambda p: "Theo AI chính ở trên" if not p else PROVIDERS[p].label,
            key="auto_vision_provider",
        )
        eff_v_prov = vis_prov or spec.id
        v_candidates = _model_candidates(eff_v_prov, is_vision=True)
        v_pick_opts = ["", *v_candidates, "__custom__"]
        if st.session_state.get("auto_vision_picker") not in v_pick_opts:
            st.session_state["auto_vision_picker"] = ""
        v_picked = st.selectbox(
            "Model đọc ảnh",
            options=v_pick_opts,
            key="auto_vision_picker",
            format_func=lambda m: "🔄 Tự động / Theo AI chính" if m == "" else ("✍️ Nhập tên..." if m == "__custom__" else m),
        )
        v_model = ""
        if v_picked == "__custom__":
            v_model = st.text_input("Tên model Vision", key="auto_vision_custom").strip()
        else:
            v_model = v_picked
        v_explicit_key = st.text_input(
            "API Key đọc ảnh riêng (tùy chọn)",
            type="password",
            key=f"auto_v_key_{eff_v_prov}",
            placeholder="Tự lấy từ .env ✓" if env_keys.get(eff_v_prov) else "",
        ) if eff_v_prov != "ollama" else ""

    st.sidebar.divider()
    quote_style = st.sidebar.selectbox(
        "Kiểu ngoặc thoại",
        options=list(QUOTE_STYLES.keys()),
        format_func=lambda q: QUOTE_STYLES[q][0],
        key="auto_quote_style",
    )
    term_mode = st.sidebar.selectbox(
        "Xử lý thuật ngữ",
        options=list(TERM_MODES.keys()),
        format_func=lambda t: TERM_MODES[t],
        key="auto_term_mode",
    )

    resolved_key = resolve_optional_api_key(explicit_key, provider=spec.id) if spec.id != "ollama" else ""
    resolved_url = resolve_base_url(base_url, provider=spec.id)
    eff_v_pid = vis_prov or spec.id
    resolved_v_key = resolve_optional_api_key(v_explicit_key or (explicit_key if eff_v_pid == spec.id else ""), provider=eff_v_pid) if eff_v_pid != "ollama" else ""
    resolved_v_url = resolved_url if eff_v_pid == spec.id else resolve_base_url("", provider=eff_v_pid)

    return AutoRunConfig(
        provider=spec.id,
        api_key=resolved_key,
        model=model_name,
        base_url=resolved_url,
        thinking_level=thinking_level,
        quote_style=quote_style,
        term_mode=term_mode,
        vision_provider=vis_prov,
        vision_api_key=resolved_v_key,
        vision_model=v_model,
        vision_base_url=resolved_v_url,
    )


def _render_live_job_panel(db_path: Path, config: AutoRunConfig) -> None:
    registry = _get_job_registry()
    active_sid = registry.get("active_series_id")
    jobs: dict[int, AutoJobState] = registry.get("jobs", {})
    active_state: AutoJobState | None = jobs.get(active_sid) if active_sid is not None else None
    if active_state is None:
        return

    @st.fragment(run_every=2 if active_state.status == "running" else None)
    def _live_panel() -> None:
        snap = active_state.snapshot()
        status = snap["status"]
        total_p = max(1, snap["total_paragraphs"])
        pct = min(1.0, snap["done_paragraphs"] / total_p)

        with st.container(border=True):
            h_col, btn_col = st.columns([3, 1])
            h_col.subheader(f"⚙️ Tiến trình: {snap['title_label']}")
            if status == "running":
                if btn_col.button("⏸️ Tạm dừng an toàn", key=f"pause_auto_{snap['series_id']}", use_container_width=True):
                    active_state.stop_event.set()
                    st.toast("Đang đợi hoàn tất cụm hiện tại để lưu và dừng...")
            elif status in ("paused", "failed"):
                if btn_col.button("▶️ Dịch tiếp từ chỗ dừng", key=f"resume_auto_{snap['series_id']}", type="primary", use_container_width=True):
                    _start_background_job(snap["series_id"], config, db_path=db_path)
                    st.rerun()

            st.progress(
                pct,
                text=(
                    f"{snap['stage']} · {snap['done_paragraphs']}/{snap['total_paragraphs']} đoạn ({pct:.0%}) "
                    f"· Chương xong: {snap['done_chapters']}/{snap['total_chapters']}"
                ),
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Trạng thái", {"running": "Đang chạy", "paused": "Đã tạm dừng", "completed": "Hoàn tất", "failed": "Gặp lỗi"}.get(status, status))
            m2.metric("Tokens đã dùng", f"{snap['input_tokens'] + snap['output_tokens']:,}")
            m3.metric("Tái sử dụng 0đ (TM/Ảnh)", f"{snap['local_reused_count']:,}")

            if snap["last_error"]:
                st.error(snap["last_error"])

            if snap["logs"]:
                with st.container(height=180):
                    st.code("\n".join(snap["logs"][-25:]), language=None)

            if snap["failed_items"]:
                with st.expander(f"⚠️ Có {len(snap['failed_items'])} đoạn bị lỗi được giữ nguyên tiếng Nhật"):
                    for item in snap["failed_items"]:
                        st.caption(f"**{item['chapter']} · Đoạn #{item['para_order']}**: `{item['raw_text']}` — {item['error']}")

            if status == "completed" and snap["exported_vi_path"]:
                vi_p = Path(snap["exported_vi_path"])
                if vi_p.is_file():
                    st.success(f"Đã xuất xong file EPUB tại `{vi_p}`")
                    dl_cols = st.columns(3)
                    dl_cols[0].download_button(
                        "⬇️ Tải EPUB tiếng Việt",
                        data=vi_p.read_bytes(),
                        file_name=vi_p.name,
                        mime="application/epub+zip",
                        type="primary",
                        use_container_width=True,
                        key=f"dl_vi_live_{snap['series_id']}",
                    )
                    bi_str = snap.get("exported_bi_path") or ""
                    if bi_str and Path(bi_str).is_file():
                        bi_p = Path(bi_str)
                        dl_cols[1].download_button(
                            "⬇️ Tải EPUB Song ngữ",
                            data=bi_p.read_bytes(),
                            file_name=bi_p.name,
                            mime="application/epub+zip",
                            use_container_width=True,
                            key=f"dl_bi_live_{snap['series_id']}",
                        )
                    jsonl_str = snap.get("exported_jsonl_path") or ""
                    if jsonl_str and Path(jsonl_str).is_file():
                        jsonl_p = Path(jsonl_str)
                        ds_mime = "text/csv" if jsonl_p.suffix.lower() == ".csv" else "application/jsonl"
                        dl_cols[2].download_button(
                            f"⬇️ Tải file Train ({snap.get('exported_jsonl_count', 0):,} mẫu)",
                            data=jsonl_p.read_bytes(),
                            file_name=jsonl_p.name,
                            mime=ds_mime,
                            use_container_width=True,
                            key=f"dl_jsonl_live_{snap['series_id']}",
                        )

    _live_panel()


def main() -> None:
    st.set_page_config(page_title="Dịch Trọn Cuốn EPUB Tự Động", page_icon="🚀", layout="wide")
    db_path = ensure_auto_storage(resolve_auto_db_path())
    base_config = _render_sidebar_settings()

    st.title("🚀 Dịch Tự Động Trọn Cuốn Light Novel (Độc lập)")
    st.caption(
        f"Chế độ 1-click tách riêng khỏi app dịch tay chính · AI đang chọn: "
        f"**{PROVIDERS[base_config.provider].label}** (`{base_config.model}`) · Lưu tại `{db_path}`"
    )

    with st.container(border=True):
        st.subheader("1️⃣ Chọn file EPUB & Tùy chọn chạy tự động")
        uploaded_epub = st.file_uploader("Tải lên file `.epub` tiếng Nhật", type=["epub"], key="auto_upload_epub")

        c_opt1, c_opt2, c_opt3 = st.columns(3)
        auto_glossary = c_opt1.checkbox("Tự quét Glossary & Character Sheet ở chương đầu", value=True)
        scan_toc_img = c_opt1.checkbox("Tự quét ảnh Mục lục nếu thiếu mục lục chữ", value=True)
        scan_illust = c_opt2.checkbox("Đọc & dịch chữ trên ảnh minh họa", value=False)
        export_bi = c_opt2.checkbox("Xuất thêm file EPUB Song ngữ Nhật–Việt", value=False)
        export_jsonl = c_opt3.checkbox("Tự xuất file dữ liệu train (JP → VI)", value=True)
        stop_on_err = c_opt3.checkbox("Dừng ngay nếu có đoạn kẹt sau khi tách nhỏ", value=False)

        t_col1, t_col2 = st.columns([1.2, 2])
        auto_titles = t_col1.checkbox("Tự dịch tên sách & tiêu đề các chương", value=True)
        dataset_format = t_col2.selectbox(
            "Định dạng file dữ liệu train",
            options=list(DATASET_FORMAT_OPTIONS.keys()),
            format_func=lambda k: DATASET_FORMAT_OPTIONS[k][0],
            key="auto_dataset_format",
        )

        with st.expander("📝 Tùy chọn nhập sẵn trước khi chạy (không bắt buộc)", expanded=False):
            m1, m2 = st.columns(2)
            custom_book_vi = m1.text_input("Tên sách tiếng Việt (để trống để AI tự dịch)")
            glossary_csv_up = m2.file_uploader("Nạp sẵn Glossary CSV (tùy chọn)", type=["csv"], key="auto_glossary_csv")
            custom_sheet = st.text_area("Character Sheet sẵn có (nếu có)", height=70)
            custom_style = st.text_area("Văn phong mẫu (Style Examples, nếu có)", height=70)
            custom_toc_raw = st.text_area("Danh sách tên chương tùy chỉnh (mỗi dòng 1 tên, nếu muốn ép chia chương)", height=70)

        run_cfg = AutoRunConfig(
            provider=base_config.provider,
            api_key=base_config.api_key,
            model=base_config.model,
            base_url=base_config.base_url,
            thinking_level=base_config.thinking_level,
            quote_style=base_config.quote_style,
            term_mode=base_config.term_mode,
            vision_provider=base_config.vision_provider,
            vision_api_key=base_config.vision_api_key,
            vision_model=base_config.vision_model,
            vision_base_url=base_config.vision_base_url,
            auto_glossary=auto_glossary,
            auto_titles=auto_titles,
            scan_illustrations=scan_illust,
            only_empty=True,
            stop_on_error=stop_on_err,
            export_bilingual=export_bi,
            export_jsonl=export_jsonl,
            dataset_format=dataset_format,
        )

        if st.button("🚀 Nhập sách & Dịch trọn cuốn ngay", type="primary", use_container_width=True):
            if uploaded_epub is None:
                st.warning("Vui lòng chọn một file `.epub` trước.")
            else:
                try:
                    raw_dir = db_path.parent / "raw_epubs"
                    raw_dir.mkdir(parents=True, exist_ok=True)
                    dest_epub = raw_dir / Path(uploaded_epub.name).name
                    dest_epub.write_bytes(uploaded_epub.getvalue())

                    manual_toc = _parse_manual_toc(custom_toc_raw)
                    toc_img_name = ""
                    if not manual_toc and scan_toc_img:
                        toc_info = inspect_epub_toc_status(dest_epub)
                        if toc_info["needs_image_toc"] and toc_info["front_images"]:
                            with st.spinner("EPUB thiếu mục lục chữ — đang quét ảnh Mục lục..."):
                                try:
                                    scan_res = detect_toc_titles_from_images(
                                        toc_info["front_images"],
                                        **run_cfg.vision_call_kwargs(),
                                    )
                                    if scan_res["found"]:
                                        manual_toc = scan_res["titles"]
                                        toc_img_name = scan_res["matched_filename"]
                                        st.info(f"Đã nhận diện Mục lục từ `{toc_img_name}` ({len(manual_toc)} chương).")
                                except Exception as toc_exc:
                                    st.warning(f"Chưa quét được ảnh Mục lục ({toc_exc}) — sẽ chia chương tự động từ cấu trúc EPUB.")

                    with st.spinner("Đang phân tích EPUB và chuẩn bị dữ liệu..."):
                        summary = import_epub_to_db(
                            dest_epub,
                            title_vi=custom_book_vi,
                            toc_titles=manual_toc or None,
                            toc_image_name=toc_img_name,
                            db_path=db_path,
                        )
                    sid = int(summary["series_id"])
                    if custom_sheet.strip() or custom_style.strip():
                        update_series(
                            sid,
                            summary["title_jp"],
                            custom_book_vi,
                            summary["author"],
                            character_sheet=custom_sheet or None,
                            style_examples=custom_style or None,
                            db_path=db_path,
                        )
                    if glossary_csv_up is not None:
                        _import_glossary_csv_to_series(sid, glossary_csv_up.getvalue(), db_path=db_path)

                    _start_background_job(sid, run_cfg, db_path=db_path)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Không thể khởi chạy dịch trọn cuốn: {exc}")

    _render_live_job_panel(db_path, run_cfg)

    st.divider()
    st.subheader("📚 Danh sách sách trong hàng đợi Tự động")
    auto_series = list_series(db_path=db_path)
    if not auto_series:
        st.info("Chưa có cuốn nào trong khu vực dịch tự động.")
        return

    registry = _get_job_registry()
    jobs_map: dict[int, AutoJobState] = registry.get("jobs", {})
    export_dir = db_path.parent / "exported_epubs"

    for s in auto_series:
        sid = int(s["id"])
        total_p = s["paragraph_count"] or 0
        done_p = s["translated_count"] or 0
        pct = (done_p / total_p) if total_p else 0.0
        name = s["title_vi"] or s["title_jp"]
        job = jobs_map.get(sid)
        is_running = bool(job and job.status == "running" and job.thread and job.thread.is_alive())

        with st.container(border=True):
            c_left, c_actions = st.columns([3, 1.5])
            c_left.markdown(f"**{name}**" + (f" · `{s['title_jp']}`" if s["title_vi"] else ""))
            c_left.progress(pct, text=f"{s['chapter_count']} chương · {done_p}/{total_p} đoạn ({pct:.0%})")

            with c_actions:
                r1c1, r1c2 = st.columns(2)
                if not is_running and r1c1.button("▶️ Tiếp tục", key=f"cont_s_{sid}", use_container_width=True):
                    _start_background_job(sid, run_cfg, db_path=db_path)
                    st.rerun()
                if r1c2.button("📦 Xuất EPUB", key=f"exp_s_{sid}", use_container_width=True):
                    try:
                        out_vi = export_series_to_epub(
                            sid,
                            output_path=export_dir / f"{_safe_filename(name)}.epub",
                            include_untranslated=True,
                            only_done_chapters=False,
                            db_path=db_path,
                        )
                        st.session_state[f"auto_exp_vi_{sid}"] = str(out_vi)
                        if export_bi:
                            out_bi = export_bilingual_epub(
                                sid,
                                output_path=export_dir / f"{_safe_filename(name)} (Song ngu).epub",
                                include_untranslated=True,
                                db_path=db_path,
                            )
                            st.session_state[f"auto_exp_bi_{sid}"] = str(out_bi)
                        st.success(f"Đã xuất `{out_vi.name}`")
                    except Exception as exc:
                        st.error(str(exc))

                r2c1, r2c2 = st.columns(2)
                if r2c1.button("🧾 Xuất file Train", key=f"exp_ds_{sid}", help="Xuất các cặp JP -> VI theo định dạng đã chọn ở trên (0 token)", use_container_width=True):
                    try:
                        ds_path, ds_count = export_series_jsonl_dataset(
                            sid,
                            name,
                            dataset_format=dataset_format,
                            db_path=db_path,
                        )
                        st.session_state[f"auto_exp_jsonl_{sid}"] = str(ds_path)
                        st.success(f"Đã xuất {ds_count:,} mẫu `{ds_path.name}`")
                    except Exception as exc:
                        st.error(str(exc))
                if not is_running and r2c2.button("🗑️ Xóa", key=f"del_auto_{sid}", use_container_width=True):
                    delete_series(sid, db_path=db_path)
                    st.rerun()

                exp_vi_path = Path(st.session_state.get(f"auto_exp_vi_{sid}") or (export_dir / f"{_safe_filename(name)}.epub"))
                if exp_vi_path.is_file():
                    st.download_button(
                        "⬇️ Tải EPUB tiếng Việt",
                        data=exp_vi_path.read_bytes(),
                        file_name=exp_vi_path.name,
                        mime="application/epub+zip",
                        use_container_width=True,
                        key=f"dl_hist_vi_{sid}",
                    )
                exp_bi_path = Path(
                    st.session_state.get(f"auto_exp_bi_{sid}") or (export_dir / f"{_safe_filename(name)} (Song ngu).epub")
                )
                if exp_bi_path.is_file():
                    st.download_button(
                        "⬇️ Tải EPUB Song ngữ",
                        data=exp_bi_path.read_bytes(),
                        file_name=exp_bi_path.name,
                        mime="application/epub+zip",
                        use_container_width=True,
                        key=f"dl_hist_bi_{sid}",
                    )
                _, cur_ds_suffix, cur_ds_mime = DATASET_FORMAT_OPTIONS[dataset_format]
                ds_default_path = Path(db_path).parent / "exported_datasets" / f"{_safe_filename(name)}{cur_ds_suffix}"
                exp_ds_path = ds_default_path if ds_default_path.is_file() else Path(st.session_state.get(f"auto_exp_jsonl_{sid}") or ds_default_path)
                if exp_ds_path.is_file():
                    actual_mime = "text/csv" if exp_ds_path.suffix.lower() == ".csv" else cur_ds_mime
                    st.download_button(
                        f"⬇️ Tải {exp_ds_path.name}",
                        data=exp_ds_path.read_bytes(),
                        file_name=exp_ds_path.name,
                        mime=actual_mime,
                        use_container_width=True,
                        key=f"dl_hist_jsonl_{sid}",
                    )


if __name__ == "__main__":
    main()
