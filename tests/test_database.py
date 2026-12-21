"""Built-in unit tests for `core.database` (runs with standard library `unittest`)."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from core.database import (
    create_chapter,
    create_series,
    delete_glossary_term,
    delete_series,
    get_chapter,
    get_paragraphs,
    get_series,
    init_db,
    insert_paragraphs,
    list_chapters,
    list_glossary,
    list_series,
    lookup_translation_memory,
    save_paragraph_translation,
    update_chapter,
    update_chapters_titles,
    update_series,
    update_series_character_sheet,
    update_series_style_examples,
    upsert_glossary_term,
)


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_novel.db"
        init_db(self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_series_chapter_paragraph_lifecycle(self) -> None:
        sid = create_series(
            "俺のライトノベル",
            "Light Novel Của Tôi",
            "Tác giả A",
            illustrator="Họa sĩ B",
            release_date="30.01.2026",
            shelf_date="05.02.2026",
            db_path=self.db_path,
        )
        s = get_series(sid, db_path=self.db_path)
        self.assertIsNotNone(s)
        self.assertEqual(s["illustrator"], "Họa sĩ B")
        self.assertEqual(s["release_date"], "30.01.2026")
        self.assertEqual(s["shelf_date"], "05.02.2026")
        update_series(
            sid,
            "俺のライトノベル",
            "Light Novel Của Tôi",
            "Tác giả A2",
            illustrator="Họa sĩ B2",
            release_date="05.02.2026",
            shelf_date="10.02.2026",
            db_path=self.db_path,
        )
        s_upd = get_series(sid, db_path=self.db_path)
        self.assertEqual(s_upd["author"], "Tác giả A2")
        self.assertEqual(s_upd["illustrator"], "Họa sĩ B2")
        self.assertEqual(s_upd["release_date"], "05.02.2026")
        self.assertEqual(s_upd["shelf_date"], "10.02.2026")

        cid = create_chapter(sid, 1, "第一章", "Chương 1", db_path=self.db_path)
        inserted = insert_paragraphs(
            cid,
            ["「おはよう」と彼女は言った。", "空は青かった。"],
            db_path=self.db_path,
        )
        self.assertEqual(inserted, 2)

        paras = get_paragraphs(cid, db_path=self.db_path)
        self.assertEqual(len(paras), 2)
        self.assertEqual(paras[0]["para_order"], 1)

        save_paragraph_translation(paras[0]["id"], '"Chào buổi sáng," cô nói.', db_path=self.db_path)
        chapter = get_chapter(cid, db_path=self.db_path)
        self.assertEqual(chapter["status"], "translating")

        untranslated = get_paragraphs(cid, only_untranslated=True, db_path=self.db_path)
        self.assertEqual(len(untranslated), 1)
        self.assertEqual(untranslated[0]["para_order"], 2)

        series_rows = list_series(db_path=self.db_path)
        self.assertEqual(series_rows[0]["chapter_count"], 1)
        self.assertEqual(series_rows[0]["paragraph_count"], 2)
        self.assertEqual(series_rows[0]["translated_count"], 1)

        update_chapter(cid, status="done", db_path=self.db_path)
        self.assertEqual(list_chapters(sid, db_path=self.db_path)[0]["status"], "done")

        updated = update_chapters_titles([(cid, "Chương 1: Đã đổi tên")], db_path=self.db_path)
        self.assertEqual(updated, 1)
        self.assertEqual(list_chapters(sid, db_path=self.db_path)[0]["title_vi"], "Chương 1: Đã đổi tên")

        update_series_character_sheet(sid, "Nam chính xưng tôi.", db_path=self.db_path)
        self.assertEqual(get_series(sid, db_path=self.db_path)["character_sheet"], "Nam chính xưng tôi.")

        update_series_style_examples(sid, "JP: おはよう\nVI: Chào buổi sáng!", db_path=self.db_path)
        self.assertEqual(get_series(sid, db_path=self.db_path)["style_examples"], "JP: おはよう\nVI: Chào buổi sáng!")

        tm = lookup_translation_memory(sid, db_path=self.db_path)
        self.assertEqual(tm["第一章"], "Chương 1: Đã đổi tên")
        self.assertEqual(tm["「おはよう」と彼女は言った。"], '"Chào buổi sáng," cô nói.')

        default_sid = create_series("デフォルト", db_path=self.db_path)
        self.assertEqual(
            get_series(default_sid, db_path=self.db_path)["shelf_date"],
            datetime.now().strftime("%d.%m.%Y"),
        )

    def test_glossary_upsert_and_cascade_delete(self) -> None:
        sid = create_series("テスト作品", db_path=self.db_path)
        tid = upsert_glossary_term(sid, "葵", "Aoi", "character", "Nữ chính", db_path=self.db_path)
        upsert_glossary_term(sid, "葵", "Aoi-chan", "character", "Cập nhật", db_path=self.db_path)

        terms = list_glossary(sid, db_path=self.db_path)
        self.assertEqual(len(terms), 1)
        self.assertEqual(terms[0]["id"], tid)
        self.assertEqual(terms[0]["term_vi"], "Aoi-chan")

        self.assertTrue(delete_glossary_term(tid, db_path=self.db_path))
        self.assertEqual(list_glossary(sid, db_path=self.db_path), [])

        cid = create_chapter(sid, 1, "Ch1", db_path=self.db_path)
        insert_paragraphs(cid, ["テスト"], db_path=self.db_path)
        self.assertTrue(delete_series(sid, db_path=self.db_path))
        self.assertEqual(list_chapters(sid, db_path=self.db_path), [])
        self.assertEqual(get_paragraphs(cid, db_path=self.db_path), [])

    def test_legacy_series_migration_backfills_shelf_date_from_created_at(self) -> None:
        legacy_db = Path(self._tmp.name) / "legacy.db"
        conn = sqlite3.connect(legacy_db)
        conn.execute(
            """
            CREATE TABLE series (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title_jp TEXT NOT NULL,
                title_vi TEXT NOT NULL DEFAULT '',
                author TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO series (title_jp, title_vi, author, created_at) VALUES (?, ?, ?, ?)",
            ("旧作", "Sách cũ", "Tác giả cũ", "2026-12-16 01:36:37"),
        )
        conn.commit()
        conn.close()

        init_db(legacy_db)
        migrated = get_series(1, db_path=legacy_db)
        self.assertIsNotNone(migrated)
        self.assertEqual(migrated["illustrator"], "")
        self.assertEqual(migrated["release_date"], "")
        self.assertEqual(migrated["shelf_date"], "16.12.2026")
        self.assertEqual(migrated["style_examples"], "")


if __name__ == "__main__":
    unittest.main()
