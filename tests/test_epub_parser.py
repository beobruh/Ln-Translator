"""Unit tests for `core.epub_parser` using a synthetic Japanese EPUB."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

from ebooklib import epub
from PIL import Image

from core.database import (
    create_chapter,
    get_paragraphs,
    get_series,
    insert_paragraphs,
    list_chapters,
    resolve_series_image_path,
    save_paragraph_translation,
)
from core.epub_parser import import_epub_to_db, inspect_epub_toc_status, parse_epub, resplit_series_from_epub


def _build_sample_japanese_epub(dest: Path) -> None:
    book = epub.EpubBook()
    book.set_identifier("test-jp-ln-001")
    book.set_title("青空のテスト小説")
    book.set_language("ja")
    book.add_author("テスト作家", uid="aut1", role="aut")
    book.add_author("イラスト担当", uid="ill1", role="ill")
    book.add_metadata("DC", "date", "2026-01-30T00:00:00+09:00")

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
        self.assertEqual(parsed.illustrator, "イラスト担当")
        self.assertEqual(parsed.release_date, "30.01.2026")
        self.assertEqual(len(parsed.chapters), 2)

        ch1, ch2 = parsed.chapters
        self.assertEqual(ch1.title_jp, "第一章　出会い")
        self.assertEqual(ch1.paragraphs[0], "第一章　始まり")
        self.assertEqual(ch1.paragraphs[1], "彼女は空を見上げた。")
        self.assertEqual(ch1.paragraphs[2], "[IMAGE: illust01.jpg]")

        self.assertEqual(ch2.title_jp, "第二章　旅立ち")
        self.assertEqual(ch2.paragraphs, ["二番目の章の本文です。", "[IMAGE: illust02.jpg]"])

    def test_import_epub_to_db_persists_all_records(self) -> None:
        summary = import_epub_to_db(
            self.epub_path,
            title_vi="Tiểu thuyết thử nghiệm",
            shelf_date="05.02.2026",
            db_path=self.db_path,
        )
        self.assertEqual(summary["chapters_imported"], 2)
        self.assertEqual(summary["paragraphs_imported"], 5)
        self.assertEqual(summary["images_extracted"], 1)
        self.assertEqual(summary["shelf_date"], "05.02.2026")

        series = get_series(summary["series_id"], db_path=self.db_path)
        self.assertIsNotNone(series)
        self.assertEqual(series["title_vi"], "Tiểu thuyết thử nghiệm")
        self.assertEqual(series["author"], "テスト作家")
        self.assertEqual(series["illustrator"], "イラスト担当")
        self.assertEqual(series["release_date"], "30.01.2026")
        self.assertEqual(series["shelf_date"], "05.02.2026")
        self.assertEqual(Path(series["source_epub_path"]), self.epub_path)

        extracted_img = resolve_series_image_path(summary["series_id"], "illust01.jpg", db_path=self.db_path)
        self.assertIsNotNone(extracted_img)
        self.assertTrue(extracted_img.is_file())

        chapters = list_chapters(summary["series_id"], db_path=self.db_path)
        self.assertEqual([c["chapter_order"] for c in chapters], [1, 2])

        paras_ch1 = get_paragraphs(chapters[0]["id"], db_path=self.db_path)
        self.assertEqual(len(paras_ch1), 3)
        self.assertEqual(paras_ch1[1]["raw_text"], "彼女は空を見上げた。")

    @staticmethod
    def _png_bytes(width: int, height: int, color: tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
        return buf.getvalue()

    def test_calibre_split_ln_with_contents_banners_illustrations_and_resplit(self) -> None:
        calibre_epub = self.tmp_dir / "calibre_ln.epub"
        book = epub.EpubBook()
        book.set_identifier("calibre-ln-001")
        book.set_title("Test LN Title")
        book.set_language("ja")

        # Color art (dark landscape), B&W TOC illustration, narrow chapter banners (white), B&W story illustration (dark portrait)
        assets = [
            ("images/color1.png", self._png_bytes(600, 400, (30, 50, 90))),
            ("images/toc_art.png", self._png_bytes(800, 550, (80, 80, 80))),
            ("images/div_0.png", self._png_bytes(160, 800, (255, 255, 255))),
            ("images/div_1.png", self._png_bytes(160, 800, (255, 255, 255))),
            ("images/illust_mid.png", self._png_bytes(600, 850, (40, 40, 40))),
            ("images/div_2.png", self._png_bytes(160, 800, (255, 255, 255))),
            ("images/div_3.png", self._png_bytes(160, 800, (255, 255, 255))),
            ("images/div_4.png", self._png_bytes(160, 800, (255, 255, 255))),
        ]
        for idx, (fname, data) in enumerate(assets):
            book.add_item(epub.EpubItem(uid=f"img_{idx}", file_name=fname, media_type="image/png", content=data))

        s0 = epub.EpubHtml(title="Unknown", file_name="split_000.html", lang="ja")
        s0.content = (
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            '<p><img src="images/color1.png" /></p>'
            "<p>Lời giới thiệu ngắn trước mục lục.</p>"
            '<p><img src="images/toc_art.png" /></p>'
            "<p>CONTENTS</p>"
            "<p>Bắt đầu 4p</p>"
            "<p>Chương 1: Cạm bẫy 10p</p>"
            "<p>Màn 2: Ảo cảnh 25p</p>"
            "<p>Ae game thủ bắt đầu hành trình 40p</p>"
            "<p>Kết thúc 60p</p>"
            '<p><img src="images/div_0.png" /></p>'
            "<p>Đoạn mở đầu thứ nhất.</p>"
            '<p><img src="images/div_1.png" /></p>'
            "<p>Đoạn đầu chương 1.</p>"
            "</body></html>"
        )
        # Standalone B&W illustration file right in the middle of Chương 1 (must NOT start a chapter!)
        s1 = epub.EpubHtml(title="Unknown", file_name="split_001.html", lang="ja")
        s1.content = '<html xmlns="http://www.w3.org/1999/xhtml"><body><p><img src="images/illust_mid.png" /></p></body></html>'

        s2 = epub.EpubHtml(title="Unknown", file_name="split_002.html", lang="ja")
        s2.content = (
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            "<p>Đoạn tiếp theo của chương 1 sau tranh minh họa.</p>"
            '<p><img src="images/div_2.png" /></p>'
            "<p>Nội dung màn 2.</p>"
            '<p><img src="images/div_3.png" /></p>'
            "<p>Nội dung riêng có tên không chứa chữ Chương.</p>"
            '<p><img src="images/div_4.png" /></p>'
            "<p>Nội dung kết thúc.</p>"
            "<p>あとがき</p>"
            "<p>Lời cảm ơn của tác giả.</p>"
            "</body></html>"
        )
        for doc in (s0, s1, s2):
            book.add_item(doc)
        # Broken Calibre-style single-entry TOC pointing to cover/start
        book.toc = (epub.Link("split_000.html", "Start", "start"),)
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())
        book.spine = ["nav", s0, s1, s2]
        epub.write_epub(str(calibre_epub), book)

        parsed = parse_epub(calibre_epub)
        self.assertEqual(
            [c.title_jp for c in parsed.chapters],
            [
                "口絵・目次",
                "Bắt đầu",
                "Chương 1: Cạm bẫy",
                "Màn 2: Ảo cảnh",
                "Ae game thủ bắt đầu hành trình",
                "Kết thúc",
                "あとがき",
            ],
        )
        # B&W illustration `illust_mid.png` stays inside `Chương 1: Cạm bẫy`, not a separate chapter.
        ch1_c1 = parsed.chapters[2]
        self.assertIn("[IMAGE: illust_mid.png]", ch1_c1.paragraphs)
        self.assertIn("Đoạn tiếp theo của chương 1 sau tranh minh họa.", ch1_c1.paragraphs)

        # Verify `resplit_series_from_epub` preserves series metadata and existing translations.
        imported = import_epub_to_db(calibre_epub, title_vi="Tên Việt Tùy Chỉnh", db_path=self.db_path)
        sid = imported["series_id"]
        first_ch = list_chapters(sid, db_path=self.db_path)[2]
        target_p = next(p for p in get_paragraphs(first_ch["id"], db_path=self.db_path) if p["raw_text"] == "Đoạn đầu chương 1.")
        save_paragraph_translation(target_p["id"], "Bản dịch chương 1 đã lưu.", db_path=self.db_path)

        resplit_summary = resplit_series_from_epub(sid, db_path=self.db_path)
        self.assertEqual(resplit_summary["chapters_count"], 7)
        self.assertEqual(resplit_summary["restored_count"], 1)
        self.assertEqual(get_series(sid, db_path=self.db_path)["title_vi"], "Tên Việt Tùy Chỉnh")

    def test_rich_toc_splits_fragments_within_single_xhtml(self) -> None:
        frag_epub = self.tmp_dir / "fragment_toc.epub"
        book = epub.EpubBook()
        book.set_identifier("frag-001")
        book.set_title("Fragment Test")
        book.set_language("ja")

        doc = epub.EpubHtml(title="Body", file_name="text/all.xhtml", lang="ja")
        doc.content = (
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            '<h1 id="c1">序章</h1><p>Nội dung 1.</p>'
            '<h1 id="c2">第一章</h1><p>Nội dung 2.</p>'
            "</body></html>"
        )
        book.add_item(doc)
        book.toc = (
            epub.Link("text/all.xhtml#c1", "序章", "t1"),
            epub.Link("text/all.xhtml#c2", "第一章", "t2"),
        )
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())
        book.spine = ["nav", doc]
        epub.write_epub(str(frag_epub), book)

        parsed = parse_epub(frag_epub)
        self.assertEqual([(c.title_jp, c.paragraphs) for c in parsed.chapters], [
            ("序章", ["序章", "Nội dung 1."]),
            ("第一章", ["第一章", "Nội dung 2."]),
        ])

    def test_image_only_toc_candidate_detection_and_explicit_titles_alignment(self) -> None:
        img_toc_epub = self.tmp_dir / "image_toc_only.epub"
        book = epub.EpubBook()
        book.set_identifier("img-toc-001")
        book.set_title("Image TOC Book")
        book.set_language("ja")

        assets = [
            ("images/cover.png", self._png_bytes(600, 850, (30, 50, 90))),
            ("images/toc_only.png", self._png_bytes(800, 550, (255, 255, 255))),
            ("images/story_bw.png", self._png_bytes(600, 850, (50, 50, 50))),
        ]
        for idx, (fname, data) in enumerate(assets):
            book.add_item(epub.EpubItem(uid=f"im_{idx}", file_name=fname, media_type="image/png", content=data))

        # No text CONTENTS anywhere; only intro text + TOC image + plain custom chapter titles in body.
        d0 = epub.EpubHtml(title="Unknown", file_name="split_000.html", lang="ja")
        d0.content = (
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            '<p><img src="images/cover.png" /></p>'
            "<p>Trang dẫn nhập ngắn giới thiệu thế giới.</p>"
            '<p><img src="images/toc_only.png" /></p>'
            "<p>Bắt đầu</p>"
            "<p>Mở đầu câu chuyện ngắn gọn.</p>"
            "<p>一章</p>"
            "<p>Đoạn đầu chương một.</p>"
            '<p><img src="images/story_bw.png" /></p>'
            "<p>Ae game thủ bắt đầu hành trình</p>"
            "<p>Tiếp nối hành trình sau ảnh minh họa.</p>"
            "<p>Kết thúc</p>"
            "<p>Đoạn kết toàn bộ tập truyện.</p>"
            "</body></html>"
        )
        book.add_item(d0)
        book.toc = (epub.Link("split_000.html", "Start", "start"),)
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())
        book.spine = ["nav", d0]
        epub.write_epub(str(img_toc_epub), book)

        status = inspect_epub_toc_status(img_toc_epub)
        self.assertTrue(status["needs_image_toc"])
        self.assertEqual([name for name, _ in status["front_images"]], ["cover.png", "toc_only.png", "story_bw.png"][:len(status["front_images"])])
        self.assertIn("toc_only.png", [name for name, _ in status["front_images"]])

        # Simulate OCR returning `第1章` instead of `一章` plus plain custom title `Ae game thủ bắt đầu hành trình`.
        parsed = parse_epub(
            img_toc_epub,
            toc_titles=["Bắt đầu", "第1章", "Ae game thủ bắt đầu hành trình", "Kết thúc"],
            toc_image_name="toc_only.png",
        )
        self.assertEqual(
            [c.title_jp for c in parsed.chapters],
            ["口絵・目次", "Bắt đầu", "第1章", "Ae game thủ bắt đầu hành trình", "Kết thúc"],
        )
        self.assertIn("[IMAGE: toc_only.png]", parsed.chapters[0].paragraphs)
        self.assertIn("[IMAGE: story_bw.png]", parsed.chapters[2].paragraphs)


if __name__ == "__main__":
    unittest.main()
