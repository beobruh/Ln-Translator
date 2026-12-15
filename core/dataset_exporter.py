"""Export cleaned bilingual pairs from SQLite to ChatML JSONL for Stage-2 QLoRA fine-tuning."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from core.ai_helper import _SYSTEM_INSTRUCTION_TAGGED, build_translation_prompt, is_passthru_line
from core.database import get_paragraphs, get_series, list_chapters, list_glossary
from core.glossary import find_terms_in_batch

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "data" / "exported_datasets"
_INVALID_FILENAME_RE = re.compile(r'[\\/:*?"<>|]+')


def _safe_stem(name: str) -> str:
    cleaned = _INVALID_FILENAME_RE.sub("_", name).strip(" .")
    return cleaned or "ln_dataset"


def export_series_training_jsonl(
    series_id: int,
    output_path: Path | str | None = None,
    *,
    only_done_chapters: bool = True,
    context_window: int = 2,
    db_path: Path | str | None = None,
) -> tuple[Path, int]:
    """Export human-reviewed `(JP -> VI)` pairs as ChatML JSONL samples.

    Each line includes the series Character Sheet, dynamically matched Glossary
    terms, and up to `context_window` preceding translated pairs, matching the
    exact `<<<1>>>` prompt format used at inference time.
    """
    series = get_series(series_id, db_path=db_path)
    if series is None:
        raise ValueError(f"Series {series_id} not found")

    chapters = list_chapters(series_id, db_path=db_path)
    if only_done_chapters:
        chapters = [ch for ch in chapters if ch["status"] == "done"]
    if not chapters:
        raise ValueError("Chưa có chương phù hợp để xuất dataset (hãy đánh dấu 'done' hoặc bỏ lọc).")

    glossary_terms = list_glossary(series_id, db_path=db_path)
    character_sheet = series.get("character_sheet", "")
    samples: list[dict[str, Any]] = []

    for ch in chapters:
        rows = get_paragraphs(ch["id"], db_path=db_path)
        prev_pairs: list[tuple[str, str]] = []

        for row in rows:
            raw = (row["raw_text"] or "").strip()
            vi = (row["translated_text"] or "").strip()
            if not raw or not vi or is_passthru_line(raw):
                continue

            matched = find_terms_in_batch([raw], glossary_terms)
            user_prompt = build_translation_prompt(
                [("1", raw)],
                matched,
                prev_pairs[-context_window:] if context_window > 0 else (),
                character_sheet=character_sheet,
            )
            assistant_reply = f"<<<1>>>\n{vi}"
            samples.append(
                {
                    "messages": [
                        {"role": "system", "content": _SYSTEM_INSTRUCTION_TAGGED},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": assistant_reply},
                    ]
                }
            )
            prev_pairs.append((raw, vi))

    if not samples:
        raise ValueError("Chưa có cặp đoạn văn Nhật–Việt hợp lệ để xuất dataset.")

    book_title = (series["title_vi"] or series["title_jp"] or f"series_{series_id}").strip()
    dest = (
        Path(output_path)
        if output_path is not None
        else DEFAULT_DATASET_DIR / f"{_safe_stem(book_title)}_train.jsonl"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        for item in samples:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    return dest, len(samples)
