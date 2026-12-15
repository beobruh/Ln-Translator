"""Unit tests for `core.epub_parser` using a synthetic Japanese EPUB."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ebooklib import epub

from core.database import get_paragraphs, get_series, list_chapters
from core.epub_parser import import_epub_to_db, parse_epub


def _build_sample_japanese_epub(dest: Path) -> None:
    book = epub.EpubBook()
    book.set_identifier("test-jp-ln-001")
    book.set_title("青空のテスト小説")
    book.set_language("ja")
    book.add_author("テスト作家")

    # Add dummy image asset
    img = epub.EpubItem(
        uid="img_01",
        file_name="images/illust01.jpg",
        media_type="image/jpeg",
        content=b"\xff\xd8\xff\xe0dummy",
    )
    book.add_item(img)

    c1 = epub.EpubHtml(title="第一章", file_name="text/ch01.xhtml", lang="ja")
    c1.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        "<h1>第一章　始まり</h1>"
        "<p><ruby>彼女<rt>かのじょ</rt></ruby>は<ruby>空<rp>(</rp><rt>そら</rt><rp>)</rp></ruby>を<ruby>見上<rt>みあ</rt></ruby>げた。</p>"
        '<p><img src="../images/illust01.jpg" alt="" /></p>'
        "</body></html>"
    )

    c2 = epub.EpubHtml(title="第二章", file_name="text/ch02.xhtml", lang="ja")
    c2.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:xlink="http://www.w3.org/1999/xlink"><body>'
        "<p>二番目の章の本文です。</p>"
        '<svg viewBox="0 0 800 1200"><image xlink:href="../images/illust02.jpg" width="800" height="1200"/></svg>'
        "</body></html>"
    )

    book.add_item(c1)
    book.add_item(c2)
    book.toc = (
        epub.Link("text/ch01.xhtml", "第一章　出会い", "ch01"),
        epub.Link("text/ch02.xhtml", "第二章　旅立ち", "ch02"),
    )
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", c1, c2]

    epub.write_epub(str(dest), book)


class EpubParserTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.epub_path = self.tmp_dir / "sample.epub"
        self.db_path = self.tmp_dir / "novel.db"
        _build_sample_japanese_epub(self.epub_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_parse_strips_furigana_and_follows_spine(self) -> None:
        parsed = parse_epub(self.epub_path)
        self.assertEqual(parsed.title_jp, "青空のテスト小説")
        self.assertEqual(parsed.author, "テスト作家")
        self.assertEqual(len(parsed.chapters), 2)

        ch1, ch2 = parsed.chapters
        self.assertEqual(ch1.title_jp, "第一章　出会い")
        self.assertEqual(ch1.paragraphs[0], "第一章　始まり")
        self.assertEqual(ch1.paragraphs[1], "彼女は空を見上げた。")
        self.assertEqual(ch1.paragraphs[2], "[IMAGE: illust01.jpg]")

        self.assertEqual(ch2.title_jp, "第二章　旅立ち")
        self.assertEqual(ch2.paragraphs, ["二番目の章の本文です。", "[IMAGE: illust02.jpg]"])

    def test_import_epub_to_db_persists_all_records(self) -> None:
        summary = import_epub_to_db(self.epub_path, title_vi="Tiểu thuyết thử nghiệm", db_path=self.db_path)
        self.assertEqual(summary["chapters_imported"], 2)
        self.assertEqual(summary["paragraphs_imported"], 5)

        series = get_series(summary["series_id"], db_path=self.db_path)
        self.assertIsNotNone(series)
        self.assertEqual(series["title_vi"], "Tiểu thuyết thử nghiệm")

        chapters = list_chapters(summary["series_id"], db_path=self.db_path)
        self.assertEqual([c["chapter_order"] for c in chapters], [1, 2])

        paras_ch1 = get_paragraphs(chapters[0]["id"], db_path=self.db_path)
        self.assertEqual(len(paras_ch1), 3)
        self.assertEqual(paras_ch1[1]["raw_text"], "彼女は空を見上げた。")


if __name__ == "__main__":
    unittest.main()
