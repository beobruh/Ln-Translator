"""SQLite persistence layer for the Light Novel translation workbench.

Designed as a pure-Python core module with no UI dependencies so it can back
a local Streamlit workbench now and a FastAPI/Django web backend later.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Sequence

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "novel.db"
VALID_CHAPTER_STATUSES = frozenset({"raw", "translating", "done"})

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS series (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    title_jp        TEXT NOT NULL,
    title_vi        TEXT NOT NULL DEFAULT '',
    author          TEXT NOT NULL DEFAULT '',
    illustrator     TEXT NOT NULL DEFAULT '',
    release_date    TEXT NOT NULL DEFAULT '',
    shelf_date      TEXT NOT NULL DEFAULT '',
    character_sheet TEXT NOT NULL DEFAULT '',
    style_examples  TEXT NOT NULL DEFAULT '',
    source_epub_path TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS chapters (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id     INTEGER NOT NULL REFERENCES series(id) ON DELETE CASCADE,
    chapter_order INTEGER NOT NULL,
    title_jp      TEXT NOT NULL DEFAULT '',
    title_vi      TEXT NOT NULL DEFAULT '',
    status        TEXT NOT NULL DEFAULT 'raw' CHECK (status IN ('raw', 'translating', 'done')),
    UNIQUE (series_id, chapter_order)
);

CREATE TABLE IF NOT EXISTS paragraphs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    chapter_id      INTEGER NOT NULL REFERENCES chapters(id) ON DELETE CASCADE,
    para_order      INTEGER NOT NULL,
    raw_text        TEXT NOT NULL,
    translated_text TEXT NOT NULL DEFAULT '',
    note            TEXT NOT NULL DEFAULT '',
    UNIQUE (chapter_id, para_order)
);

CREATE TABLE IF NOT EXISTS glossary (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id   INTEGER NOT NULL REFERENCES series(id) ON DELETE CASCADE,
    term_jp     TEXT NOT NULL,
    term_vi     TEXT NOT NULL,
    category    TEXT NOT NULL DEFAULT 'other',
    note        TEXT NOT NULL DEFAULT '',
    UNIQUE (series_id, term_jp)
);

CREATE INDEX IF NOT EXISTS idx_chapters_series_order
    ON chapters (series_id, chapter_order);

CREATE INDEX IF NOT EXISTS idx_paragraphs_chapter_order
    ON paragraphs (chapter_id, para_order);

CREATE INDEX IF NOT EXISTS idx_glossary_series
    ON glossary (series_id);
"""


def resolve_db_path(db_path: Path | str | None = None) -> Path:
    """Resolve the active SQLite path from explicit arg, env var, or default."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.environ.get("LN_TRANSLATOR_DB", "").strip()
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def series_images_dir(series_id: int, db_path: Path | str | None = None) -> Path:
    """Return directory storing extracted original EPUB illustrations for `series_id`."""
    return resolve_db_path(db_path).parent / "series_images" / str(int(series_id))


def extract_image_filename(raw_text: str) -> str | None:
    """Return the image filename from an `[IMAGE: filename]` marker, or None."""
    s = (raw_text or "").strip()
    if s.startswith("[IMAGE:") and s.endswith("]"):
        name = Path(s[7:-1].strip()).name
        return name or None
    return None


def resolve_series_image_path(
    series_id: int,
    filename: str,
    db_path: Path | str | None = None,
) -> Path | None:
    """Return existing local image path for `filename` inside `series_images_dir`, or None."""
    safe_name = Path((filename or "").strip()).name
    if not safe_name:
        return None
    img_dir = series_images_dir(series_id, db_path=db_path)
    exact = img_dir / safe_name
    if exact.is_file():
        return exact
    if img_dir.is_dir():
        target_low = safe_name.lower()
        for candidate in img_dir.iterdir():
            if candidate.is_file() and candidate.name.lower() == target_low:
                return candidate
    return None


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Yield an open SQLite connection with foreign keys enabled and auto-commit."""
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _rows_to_dicts(rows: Sequence[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


def init_db(db_path: Path | str | None = None) -> None:
    """Create database tables and indexes if they do not exist yet, and migrate columns."""
    with get_connection(db_path) as conn:
        conn.executescript(_SCHEMA_SQL)
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(series)").fetchall()}
        if "illustrator" not in cols:
            conn.execute("ALTER TABLE series ADD COLUMN illustrator TEXT NOT NULL DEFAULT ''")
        if "release_date" not in cols:
            conn.execute("ALTER TABLE series ADD COLUMN release_date TEXT NOT NULL DEFAULT ''")
        if "shelf_date" not in cols:
            conn.execute("ALTER TABLE series ADD COLUMN shelf_date TEXT NOT NULL DEFAULT ''")
            conn.execute(
                """
                UPDATE series
                SET shelf_date = substr(created_at, 9, 2) || '.' || substr(created_at, 6, 2) || '.' || substr(created_at, 1, 4)
                WHERE length(created_at) >= 10
                  AND substr(created_at, 5, 1) = '-'
                  AND substr(created_at, 8, 1) = '-'
                """
            )
        if "character_sheet" not in cols:
            conn.execute("ALTER TABLE series ADD COLUMN character_sheet TEXT NOT NULL DEFAULT ''")
        if "style_examples" not in cols:
            conn.execute("ALTER TABLE series ADD COLUMN style_examples TEXT NOT NULL DEFAULT ''")
        if "source_epub_path" not in cols:
            conn.execute("ALTER TABLE series ADD COLUMN source_epub_path TEXT NOT NULL DEFAULT ''")


# ---------------------------------------------------------------------------
# Series CRUD
# ---------------------------------------------------------------------------

def create_series(
    title_jp: str,
    title_vi: str = "",
    author: str = "",
    illustrator: str = "",
    release_date: str = "",
    shelf_date: str = "",
    character_sheet: str = "",
    style_examples: str = "",
    source_epub_path: str = "",
    db_path: Path | str | None = None,
) -> int:
    """Insert a new series and return its generated id."""
    resolved_shelf = shelf_date.strip() or datetime.now().strftime("%d.%m.%Y")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO series (
                title_jp, title_vi, author, illustrator, release_date, shelf_date,
                character_sheet, style_examples, source_epub_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                title_jp.strip(),
                title_vi.strip(),
                author.strip(),
                illustrator.strip(),
                release_date.strip(),
                resolved_shelf,
                character_sheet.strip(),
                style_examples.strip(),
                source_epub_path.strip(),
            ),
        )
        return int(cur.lastrowid)


def list_series(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return all series along with chapter and translation progress counts."""
    sql = """
    SELECT
        s.*,
        COUNT(DISTINCT c.id) AS chapter_count,
        COUNT(p.id) AS paragraph_count,
        SUM(CASE WHEN TRIM(p.translated_text) <> '' THEN 1 ELSE 0 END) AS translated_count
    FROM series s
    LEFT JOIN chapters c ON c.series_id = s.id
    LEFT JOIN paragraphs p ON p.chapter_id = c.id
    GROUP BY s.id
    ORDER BY s.id DESC
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(sql).fetchall()
    result = _rows_to_dicts(rows)
    for item in result:
        item["translated_count"] = item["translated_count"] or 0
    return result


def get_series(series_id: int, db_path: Path | str | None = None) -> dict[str, Any] | None:
    """Return one series record by id, or None if not found."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM series WHERE id = ?", (series_id,)).fetchone()
    return dict(row) if row else None


def update_series(
    series_id: int,
    title_jp: str,
    title_vi: str,
    author: str,
    character_sheet: str | None = None,
    illustrator: str | None = None,
    release_date: str | None = None,
    shelf_date: str | None = None,
    style_examples: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Update metadata (and optionally illustrator, release/shelf date, character sheet, style examples) for an existing series."""
    fields = ["title_jp = ?", "title_vi = ?", "author = ?"]
    params: list[Any] = [title_jp.strip(), title_vi.strip(), author.strip()]
    if illustrator is not None:
        fields.append("illustrator = ?")
        params.append(illustrator.strip())
    if release_date is not None:
        fields.append("release_date = ?")
        params.append(release_date.strip())
    if shelf_date is not None:
        fields.append("shelf_date = ?")
        params.append(shelf_date.strip())
    if character_sheet is not None:
        fields.append("character_sheet = ?")
        params.append(character_sheet.strip())
    if style_examples is not None:
        fields.append("style_examples = ?")
        params.append(style_examples.strip())
    params.append(series_id)
    with get_connection(db_path) as conn:
        cur = conn.execute(f"UPDATE series SET {', '.join(fields)} WHERE id = ?", params)
        return cur.rowcount > 0


def _update_series_text_column(
    series_id: int,
    column: str,
    value: str,
    db_path: Path | str | None = None,
) -> bool:
    """Update one validated text metadata column on `series`."""
    if column not in ("character_sheet", "style_examples", "source_epub_path"):
        raise ValueError(f"Unsupported series column: {column!r}")
    with get_connection(db_path) as conn:
        cur = conn.execute(f"UPDATE series SET {column} = ? WHERE id = ?", (value.strip(), series_id))
        return cur.rowcount > 0


def update_series_character_sheet(
    series_id: int,
    character_sheet: str,
    db_path: Path | str | None = None,
) -> bool:
    """Update only the character sheet / pronoun rules for a series."""
    return _update_series_text_column(series_id, "character_sheet", character_sheet, db_path=db_path)


def update_series_style_examples(
    series_id: int,
    style_examples: str,
    db_path: Path | str | None = None,
) -> bool:
    """Update only the few-shot style examples / tone guide for a series."""
    return _update_series_text_column(series_id, "style_examples", style_examples, db_path=db_path)


def update_series_source_epub(
    series_id: int,
    source_epub_path: str,
    db_path: Path | str | None = None,
) -> bool:
    """Update the linked source `.epub` file path for a series."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE series SET source_epub_path = ? WHERE id = ?",
            (source_epub_path.strip(), series_id),
        )
        return cur.rowcount > 0


def delete_series(series_id: int, db_path: Path | str | None = None) -> bool:
    """Delete a series and cascade-delete its chapters, paragraphs, and glossary."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM series WHERE id = ?", (series_id,))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Chapters CRUD
# ---------------------------------------------------------------------------

def create_chapter(
    series_id: int,
    chapter_order: int,
    title_jp: str = "",
    title_vi: str = "",
    status: str = "raw",
    db_path: Path | str | None = None,
) -> int:
    """Insert a chapter belonging to `series_id` and return its id."""
    if status not in VALID_CHAPTER_STATUSES:
        raise ValueError(f"Invalid chapter status: {status!r}")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO chapters (series_id, chapter_order, title_jp, title_vi, status)
            VALUES (?, ?, ?, ?, ?)
            """,
            (series_id, chapter_order, title_jp.strip(), title_vi.strip(), status),
        )
        return int(cur.lastrowid)


def list_chapters(series_id: int, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return ordered chapters for a series with paragraph translation counts."""
    sql = """
    SELECT
        c.*,
        COUNT(p.id) AS paragraph_count,
        SUM(CASE WHEN TRIM(p.translated_text) <> '' THEN 1 ELSE 0 END) AS translated_count
    FROM chapters c
    LEFT JOIN paragraphs p ON p.chapter_id = c.id
    WHERE c.series_id = ?
    GROUP BY c.id
    ORDER BY c.chapter_order ASC
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(sql, (series_id,)).fetchall()
    result = _rows_to_dicts(rows)
    for item in result:
        item["translated_count"] = item["translated_count"] or 0
    return result


def get_chapter(chapter_id: int, db_path: Path | str | None = None) -> dict[str, Any] | None:
    """Return one chapter by id, or None if missing."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM chapters WHERE id = ?", (chapter_id,)).fetchone()
    return dict(row) if row else None


def update_chapter(
    chapter_id: int,
    *,
    title_vi: str | None = None,
    status: str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Update chapter Vietnamese title and/or status."""
    if status is not None and status not in VALID_CHAPTER_STATUSES:
        raise ValueError(f"Invalid chapter status: {status!r}")

    updates: list[str] = []
    params: list[Any] = []
    if title_vi is not None:
        updates.append("title_vi = ?")
        params.append(title_vi.strip())
    if status is not None:
        updates.append("status = ?")
        params.append(status)

    if not updates:
        return False

    params.append(chapter_id)
    with get_connection(db_path) as conn:
        cur = conn.execute(f"UPDATE chapters SET {', '.join(updates)} WHERE id = ?", params)
        return cur.rowcount > 0


def update_chapters_titles(
    updates: Sequence[tuple[int, str]],
    db_path: Path | str | None = None,
) -> int:
    """Batch-update `(chapter_id, title_vi)` pairs in a single transaction."""
    if not updates:
        return 0
    rows = [(title_vi.strip(), chapter_id) for chapter_id, title_vi in updates]
    with get_connection(db_path) as conn:
        conn.executemany("UPDATE chapters SET title_vi = ? WHERE id = ?", rows)
    return len(rows)


# ---------------------------------------------------------------------------
# Paragraphs CRUD
# ---------------------------------------------------------------------------

def insert_paragraphs(
    chapter_id: int,
    raw_texts: Sequence[str],
    db_path: Path | str | None = None,
) -> int:
    """Insert ordered raw paragraphs into a chapter. Returns number inserted."""
    rows = [(chapter_id, idx, text) for idx, text in enumerate(raw_texts, start=1)]
    if not rows:
        return 0
    with get_connection(db_path) as conn:
        conn.executemany(
            "INSERT INTO paragraphs (chapter_id, para_order, raw_text) VALUES (?, ?, ?)",
            rows,
        )
    return len(rows)


def get_paragraphs(
    chapter_id: int,
    *,
    only_untranslated: bool = False,
    limit: int | None = None,
    offset: int = 0,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Fetch ordered paragraphs for a chapter, optionally filtered and paginated."""
    clauses = ["chapter_id = ?"]
    params: list[Any] = [chapter_id]

    if only_untranslated:
        clauses.append("TRIM(translated_text) = ''")

    sql = f"SELECT * FROM paragraphs WHERE {' AND '.join(clauses)} ORDER BY para_order ASC"
    if limit is not None:
        sql += " LIMIT ? OFFSET ?"
        params.extend([limit, max(0, offset)])

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return _rows_to_dicts(rows)


def save_paragraphs_batch(
    updates: Sequence[tuple[int, str, str | None]],
    db_path: Path | str | None = None,
) -> int:
    """Save multiple `(paragraph_id, translated_text, note_or_none)` updates in one transaction.

    Automatically promotes parent chapters from 'raw' to 'translating' when
    non-empty translations are saved.
    """
    if not updates:
        return 0

    with get_connection(db_path) as conn:
        touched_non_empty_ids: list[int] = []
        for para_id, translated_text, note in updates:
            if note is None:
                conn.execute(
                    "UPDATE paragraphs SET translated_text = ? WHERE id = ?",
                    (translated_text, para_id),
                )
            else:
                conn.execute(
                    "UPDATE paragraphs SET translated_text = ?, note = ? WHERE id = ?",
                    (translated_text, note, para_id),
                )
            if translated_text.strip():
                touched_non_empty_ids.append(para_id)

        if touched_non_empty_ids:
            placeholders = ",".join("?" for _ in touched_non_empty_ids)
            conn.execute(
                f"""
                UPDATE chapters
                SET status = 'translating'
                WHERE status = 'raw'
                  AND id IN (SELECT DISTINCT chapter_id FROM paragraphs WHERE id IN ({placeholders}))
                """,
                touched_non_empty_ids,
            )

    return len(updates)


def save_paragraph_translation(
    paragraph_id: int,
    translated_text: str,
    note: str | None = None,
    db_path: Path | str | None = None,
) -> None:
    """Save translation (and optional note) for a single paragraph."""
    save_paragraphs_batch([(paragraph_id, translated_text, note)], db_path=db_path)


# ---------------------------------------------------------------------------
# Glossary CRUD
# ---------------------------------------------------------------------------

def upsert_glossary_term(
    series_id: int,
    term_jp: str,
    term_vi: str,
    category: str = "other",
    note: str = "",
    db_path: Path | str | None = None,
) -> int:
    """Insert or update a glossary entry keyed by `(series_id, term_jp)`."""
    clean_jp = term_jp.strip()
    if not clean_jp:
        raise ValueError("term_jp must not be empty")

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO glossary (series_id, term_jp, term_vi, category, note)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(series_id, term_jp) DO UPDATE SET
                term_vi  = excluded.term_vi,
                category = excluded.category,
                note     = excluded.note
            """,
            (series_id, clean_jp, term_vi.strip(), category.strip() or "other", note.strip()),
        )
        row = conn.execute(
            "SELECT id FROM glossary WHERE series_id = ? AND term_jp = ?",
            (series_id, clean_jp),
        ).fetchone()
        return int(row["id"])


def list_glossary(series_id: int, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return all glossary terms for a series ordered longest Japanese term first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM glossary WHERE series_id = ? ORDER BY LENGTH(term_jp) DESC, id ASC",
            (series_id,),
        ).fetchall()
    return _rows_to_dicts(rows)


def delete_glossary_term(term_id: int, db_path: Path | str | None = None) -> bool:
    """Delete a glossary entry by id."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM glossary WHERE id = ?", (term_id,))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Local Translation Memory (0-token exact reuse)
# ---------------------------------------------------------------------------

def lookup_translation_memory(
    series_id: int,
    *,
    min_paragraph_len: int = 12,
    db_path: Path | str | None = None,
) -> dict[str, str]:
    """Return `{raw_jp: translated_vi}` from existing series/chapter titles and non-short paragraphs."""
    tm: dict[str, str] = {}
    with get_connection(db_path) as conn:
        # 1. Exact paragraph translations (skip short ambiguous lines like 「はい」)
        para_rows = conn.execute(
            """
            SELECT p.raw_text, p.translated_text
            FROM paragraphs p
            JOIN chapters c ON c.id = p.chapter_id
            WHERE c.series_id = ?
              AND TRIM(p.translated_text) <> ''
              AND LENGTH(TRIM(p.raw_text)) >= ?
            ORDER BY p.id ASC
            """,
            (series_id, min_paragraph_len),
        ).fetchall()
        for row in para_rows:
            raw = row["raw_text"].strip()
            vi = row["translated_text"].strip()
            if raw and vi and raw not in tm:
                tm[raw] = vi

        # 2. Translated chapter titles (any length: avoids re-translating heading paragraph #1)
        ch_rows = conn.execute(
            """
            SELECT title_jp, title_vi
            FROM chapters
            WHERE series_id = ? AND TRIM(title_jp) <> '' AND TRIM(title_vi) <> ''
            """,
            (series_id,),
        ).fetchall()
        for row in ch_rows:
            jp = row["title_jp"].strip()
            vi = row["title_vi"].strip()
            if jp and vi and jp not in tm:
                tm[jp] = vi

        # 3. Translated series title
        s_row = conn.execute(
            "SELECT title_jp, title_vi FROM series WHERE id = ?",
            (series_id,),
        ).fetchone()
        if s_row:
            jp = (s_row["title_jp"] or "").strip()
            vi = (s_row["title_vi"] or "").strip()
            if jp and vi and jp not in tm:
                tm[jp] = vi

    return tm
