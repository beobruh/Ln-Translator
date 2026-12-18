"""Smoke tests for `app_local.py` using Streamlit's `AppTest`."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from core.ai_helper import TranslationResult
from core.database import (
    create_chapter,
    create_series,
    get_paragraphs,
    init_db,
    insert_paragraphs,
    series_images_dir,
    upsert_glossary_term,
)


class AppSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "smoke.db"
        init_db(self.db_path)

        self.sid = create_series(
            "テスト",
            "Tiểu thuyết Smoke Test",
            "Tác giả",
            illustrator="Họa sĩ Y",
            release_date="30.01.2026",
            shelf_date="05.02.2026",
            db_path=self.db_path,
        )
        self.cid1 = create_chapter(self.sid, 1, "第一章", "Chương 1", db_path=self.db_path)
        insert_paragraphs(self.cid1, ["葵は走った。", "空は青い。"], db_path=self.db_path)
        self.cid2 = create_chapter(self.sid, 2, "第二章", "Chương 2", db_path=self.db_path)
        insert_paragraphs(self.cid2, [f"「台詞{i}」" for i in range(1, 16)], db_path=self.db_path)
        upsert_glossary_term(self.sid, "葵", "Aoi", "character", "Nữ chính", db_path=self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_all_three_pages_render_without_exceptions(self) -> None:
        app_file = Path(__file__).resolve().parent.parent / "app_local.py"
        with patch.dict(os.environ, {"LN_TRANSLATOR_DB": str(self.db_path)}):
            at = AppTest.from_file(str(app_file)).run()
            self.assertFalse(at.exception, f"Library page raised: {at.exception}")
            rendered_md = "\n".join(m.value for m in at.markdown)
            self.assertIn("Tác giả", rendered_md)
            self.assertIn("Minh họa", rendered_md)
            self.assertIn("Họa sĩ Y", rendered_md)
            self.assertIn("Phát hành", rendered_md)
            self.assertIn("30.01.2026", rendered_md)
            self.assertIn("Lên kệ", rendered_md)
            self.assertIn("05.02.2026", rendered_md)

            # Switch AI provider in sidebar to OpenAI and ensure UI updates cleanly
            at.sidebar.selectbox(key="ai_provider").set_value("openai").run()
            self.assertFalse(at.exception, f"Switching AI provider raised: {at.exception}")
            self.assertEqual(at.sidebar.text_input(key="ai_model_name").value, "gpt-4o-mini")

            open_btns = [b for b in at.button if b.label == "Mở dịch"]
            self.assertTrue(open_btns)
            at = open_btns[0].click().run()
            self.assertFalse(at.exception, f"Translate page raised: {at.exception}")

            at.sidebar.radio[0].set_value("📘 Glossary & Xuất EPUB").run()
            self.assertFalse(at.exception, f"Glossary/Export page raised: {at.exception}")

    def test_chapter_and_page_stay_selected_after_save_and_ai_translate(self) -> None:
        app_file = Path(__file__).resolve().parent.parent / "app_local.py"

        def fake_translate(batch, _glossary, **_kwargs):
            on_para = _kwargs.get("on_paragraph")
            translations = {}
            for p in batch:
                txt = f"「Thoại {p['id']}」"
                translations[int(p["id"])] = txt
                if on_para:
                    on_para(int(p["id"]), txt)
            return TranslationResult(
                translations=translations,
                matched_glossary_count=0,
                input_tokens=10,
                output_tokens=10,
                model="qwen2.5:7b",
                provider="ollama",
            )

        with patch.dict(os.environ, {"LN_TRANSLATOR_DB": str(self.db_path)}):
            at = AppTest.from_file(str(app_file)).run()
            at = [b for b in at.button if b.label == "Mở dịch"][0].click().run()

            ch_key = f"selected_ch_s_{self.sid}_r0"
            page_key = f"page_ch_{self.cid2}"
            un_key = f"only_untranslated_s_{self.sid}"
            at = at.sidebar.selectbox(key=ch_key).set_value(self.cid2).run()
            self.assertEqual(at.sidebar.selectbox(key=ch_key).value, self.cid2)

            at = at.number_input(key=page_key).set_value(2).run()
            self.assertEqual(at.number_input(key=page_key).value, 2)

            # Edit first paragraph on page 2 with mismatched single quotes and save manually -> must stay on Ch2, Page 2
            ta_page2 = [t for t in at.text_area if t.key and t.key.startswith("vi_") and t.key.endswith("_r0")]
            self.assertTrue(ta_page2)
            first_vi_key = ta_page2[0].key
            first_pid = int(first_vi_key.split("_")[1])
            at.text_area(key=first_vi_key).set_value("'Thử nháy đơn'")
            save_btns = [b for b in at.button if "Lưu bản dịch trang này" in b.label]
            at = save_btns[0].click().run()
            self.assertFalse(at.exception, f"Save raised: {at.exception}")
            self.assertEqual(at.sidebar.selectbox(key=ch_key).value, self.cid2)
            self.assertEqual(at.number_input(key=page_key).value, 2)

            # Sync dialogue quotes -> stays on Ch2, Page 2 AND bumps revision key so browser shows updated 「...」
            at = [b for b in at.button if "Đồng bộ dấu ngoặc chương này" in b.label][0].click().run()
            self.assertFalse(at.exception, f"Quote sync raised: {at.exception}")
            self.assertEqual(at.sidebar.selectbox(key=ch_key).value, self.cid2)
            self.assertEqual(at.number_input(key=page_key).value, 2)
            self.assertEqual(at.text_area(key=f"vi_{first_pid}_r1").value, "「Thử nháy đơn」")

            # Toggle "Chỉ hiện đoạn chưa dịch" ON then OFF -> stays on Ch2 and restores Page 2
            at = at.sidebar.checkbox(key=un_key).set_value(True).run()
            self.assertEqual(at.sidebar.selectbox(key=ch_key).value, self.cid2)
            at = at.sidebar.checkbox(key=un_key).set_value(False).run()
            self.assertEqual(at.sidebar.selectbox(key=ch_key).value, self.cid2)
            self.assertEqual(at.number_input(key=page_key).value, 2)

            # AI draft translate page 2 -> stays on Ch2, Page 2 AND renders updated text in fresh _r1 textareas
            with patch("core.ai_helper.translate_paragraphs_batch", side_effect=fake_translate):
                ai_btn = [b for b in at.button if "AI dịch nháp trang này" in b.label][0]
                at = ai_btn.click().run(timeout=10)
            self.assertFalse(at.exception, f"AI translate raised: {at.exception}")
            self.assertEqual(at.sidebar.selectbox(key=ch_key).value, self.cid2)
            self.assertEqual(at.number_input(key=page_key).value, 2)
            second_pid = int(ta_page2[1].key.split("_")[1])
            self.assertEqual(at.text_area(key=f"vi_{second_pid}_r1").value, f"「Thoại {second_pid}」")

            # Switching to another nav tab and returning preserves Ch2, Page 2
            at = at.sidebar.radio[0].set_value("📘 Glossary & Xuất EPUB").run()
            at = at.sidebar.radio[0].set_value("✍️ Dịch Song Ngữ").run()
            self.assertEqual(at.sidebar.selectbox(key=ch_key).value, self.cid2)
            self.assertEqual(at.number_input(key=page_key).value, 2)

    def test_image_paragraph_renders_image_note_and_ai_caption_flow(self) -> None:
        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (4, 4), color=(10, 20, 30)).save(buf, format="PNG")
        tiny_png = buf.getvalue()

        sid_img = create_series("画像小説", "Truyện có ảnh minh họa", "Tác giả", db_path=self.db_path)
        cid_img = create_chapter(sid_img, 1, "第一章", "Chương 1", db_path=self.db_path)
        insert_paragraphs(cid_img, ["本文テスト。", "[IMAGE: illust01.png]"], db_path=self.db_path)
        img_dir = series_images_dir(sid_img, db_path=self.db_path)
        img_dir.mkdir(parents=True, exist_ok=True)
        (img_dir / "illust01.png").write_bytes(tiny_png)

        img_pid = get_paragraphs(cid_img, db_path=self.db_path)[1]["id"]
        app_file = Path(__file__).resolve().parent.parent / "app_local.py"

        with patch.dict(os.environ, {"LN_TRANSLATOR_DB": str(self.db_path)}):
            at = AppTest.from_file(str(app_file)).run(timeout=10)
            at = at.sidebar.selectbox(key="selected_series_id").set_value(sid_img).run(timeout=10)
            at = at.sidebar.radio[0].set_value("✍️ Dịch Song Ngữ").run(timeout=10)
            self.assertFalse(at.exception, f"Translate page with image raised: {at.exception}")

            note_key = f"img_note_{img_pid}_r0"
            self.assertEqual(at.text_area(key=note_key).value, "")

            # Click per-image Vision OCR button
            with patch(
                "core.ai_helper.translate_image_text",
                return_value={
                    "has_text": True,
                    "extracted_jp": "青葉駅",
                    "caption_vi": "Biển nhà ga: Ga Aoba",
                    "input_tokens": 120,
                    "output_tokens": 20,
                    "model": "gemini-3.8-flash",
                    "provider": "gemini",
                },
            ):
                img_btn = [b for b in at.button if "AI đọc & dịch chữ ảnh" in b.label][0]
                at = img_btn.click().run(timeout=10)

            self.assertFalse(at.exception, f"Image OCR click raised: {at.exception}")
            self.assertEqual(at.text_area(key=f"img_note_{img_pid}_r1").value, "Biển nhà ga: Ga Aoba")
            saved_row = [p for p in get_paragraphs(cid_img, db_path=self.db_path) if p["id"] == img_pid][0]
            self.assertEqual(saved_row["raw_text"], "[IMAGE: illust01.png]")
            self.assertEqual(saved_row["translated_text"], "[IMAGE: illust01.png]")
            self.assertEqual(saved_row["note"], "Biển nhà ga: Ga Aoba")


if __name__ == "__main__":
    unittest.main()
