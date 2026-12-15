"""Built-in unit tests for `core.database` (runs with standard library `unittest`)."""

from __future__ import annotations

import tempfile
import unittest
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
    update_series_character_sheet,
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
        sid = create_series("俺のライトノベル", "Light Novel Của Tôi", "Tác giả A", db_path=self.db_path)
        self.assertIsNotNone(get_series(sid, db_path=self.db_path))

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

        tm = lookup_translation_memory(sid, db_path=self.db_path)
        self.assertEqual(tm["第一章"], "Chương 1: Đã đổi tên")
        self.assertEqual(tm["「おはよう」と彼女は言った。"], '"Chào buổi sáng," cô nói.')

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


if __name__ == "__main__":
    unittest.main()
