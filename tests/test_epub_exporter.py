"""Unit tests for `core.epub_exporter` including round-trip parsing verification."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ebooklib import epub
import ebooklib

from core.database import (
    create_chapter,
    create_series,
    init_db,
    insert_paragraphs,
    list_chapters,
    save_paragraph_translation,
    series_images_dir,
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

    def test_export_embeds_image_file_and_separate_note_caption(self) -> None:
        img_bytes = b"\x89PNG\r\n\x1a\nfake-image-payload"
        img_dir = series_images_dir(self.series_id, db_path=self.db_path)
        img_dir.mkdir(parents=True, exist_ok=True)
        (img_dir / "illust01.jpg").write_bytes(img_bytes)

        ch1_id = list_chapters(self.series_id, db_path=self.db_path)[0]["id"]
        from core.database import get_paragraphs

        p3 = get_paragraphs(ch1_id, db_path=self.db_path)[2]
        save_paragraph_translation(
            p3["id"],
            "[IMAGE: illust01.jpg]",
            note="Bảng hiệu: Cổng học viện Aoba",
            db_path=self.db_path,
        )

        out_path = self.tmp_dir / "with_img.epub"
        export_series_to_epub(
            self.series_id,
            out_path,
            only_done_chapters=True,
            db_path=self.db_path,
        )

        book = epub.read_epub(str(out_path), options={"ignore_ncx": True})
        imgs = [i for i in book.get_items_of_type(ebooklib.ITEM_IMAGE)]
        self.assertEqual(len(imgs), 1)
        self.assertEqual(imgs[0].get_content(), img_bytes)

        docs = [d.get_content().decode("utf-8") for d in book.get_items_of_type(ebooklib.ITEM_DOCUMENT)]
        ch_html = "\n".join(docs)
        self.assertIn('src="images/illust01.jpg"', ch_html)
        self.assertIn('<p class="illust-note">[Chú thích ảnh]: Bảng hiệu: Cổng học viện Aoba</p>', ch_html)


if __name__ == "__main__":
    unittest.main()
