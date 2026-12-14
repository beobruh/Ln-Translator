"""Unit tests for `core.epub_exporter` including round-trip parsing verification."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.database import (
    create_chapter,
    create_series,
    init_db,
    insert_paragraphs,
    save_paragraph_translation,
    update_chapter,
)
from core.epub_exporter import export_series_to_epub
from core.epub_parser import parse_epub


class EpubExporterTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "novel.db"
        init_db(self.db_path)

        self.series_id = create_series(
            "テスト小説",
            "Tiểu Thuyết Thử Nghiệm",
            "Tác giả X",
            db_path=self.db_path,
        )
        c1 = create_chapter(self.series_id, 1, "第一章", "Chương 1: Khởi đầu", db_path=self.db_path)
        insert_paragraphs(c1, ["原文1", "原文2", "[IMAGE: illust01.jpg]"], db_path=self.db_path)

        from core.database import get_paragraphs

        p1, _p2, p3 = get_paragraphs(c1, db_path=self.db_path)
        save_paragraph_translation(p1["id"], "Đoạn dịch đầu tiên.", db_path=self.db_path)
        save_paragraph_translation(p3["id"], "[IMAGE: illust01.jpg]", db_path=self.db_path)
        update_chapter(c1, status="done", db_path=self.db_path)

        c2 = create_chapter(self.series_id, 2, "第二章", "Chương 2: Nháp", db_path=self.db_path)
        insert_paragraphs(c2, ["未翻訳"], db_path=self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_export_round_trip_and_filters(self) -> None:
        out_path = self.tmp_dir / "out.epub"
        exported = export_series_to_epub(
            self.series_id,
            out_path,
            include_untranslated=False,
            only_done_chapters=True,
            db_path=self.db_path,
        )
        self.assertTrue(exported.is_file())

        parsed_back = parse_epub(exported)
        self.assertEqual(parsed_back.title_jp, "Tiểu Thuyết Thử Nghiệm")
        self.assertEqual(parsed_back.author, "Tác giả X")
        self.assertEqual(len(parsed_back.chapters), 1)
        ch1 = parsed_back.chapters[0]
        self.assertEqual(ch1.title_jp, "Chương 1: Khởi đầu")
        self.assertEqual(
            ch1.paragraphs,
            ["Chương 1: Khởi đầu", "Đoạn dịch đầu tiên.", "[IMAGE: illust01.jpg]"],
        )


if __name__ == "__main__":
    unittest.main()
