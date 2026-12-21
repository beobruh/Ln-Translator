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
    save_paragraph_translation,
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

            # Default starts on local Ollama (`qwen2.5:7b`) with automatic Vision selection.
            self.assertEqual(at.sidebar.selectbox(key="ai_provider").value, "ollama")
            self.assertEqual(at.sidebar.text_input(key="ai_model_name").value, "qwen2.5:7b")
            self.assertEqual(at.sidebar.selectbox(key="ollama_vision_picker").value, "")

            # Switch AI provider in sidebar to OpenAI and ensure model updates cleanly.
            at = at.sidebar.selectbox(key="ai_provider").set_value("openai").run()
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

            # Polish pass on page 2 -> passes lookahead/scene context, updates text to _r2, preserves Ch2 & Page 2
            polish_seen_kwargs: list[dict] = []

            def fake_polish(batch, _glossary, **kwargs):
                polish_seen_kwargs.append(kwargs)
                on_para = kwargs.get("on_paragraph")
                translations = {}
                for p in batch:
                    txt = f"「Chuốt mượt {p['id']}」"
                    translations[int(p["id"])] = txt
                    if on_para:
                        on_para(int(p["id"]), txt)
                return TranslationResult(
                    translations=translations,
                    matched_glossary_count=0,
                    input_tokens=15,
                    output_tokens=15,
                    model="gemini-3.8-flash",
                    provider="gemini",
                )

            # Seed one translated paragraph at the end of Page 1 so Polish on Page 2 receives preceding context.
            page1_last = get_paragraphs(self.cid2, db_path=self.db_path)[9]
            save_paragraph_translation(page1_last["id"], "「Ngữ cảnh trước」", db_path=self.db_path)

            at = at.text_input(key=f"scene_ctx_ch_{self.cid2}").set_value("Cảnh hội thoại buổi chiều.").run()
            with patch("core.ai_helper.polish_paragraphs_batch", side_effect=fake_polish):
                polish_btn = [b for b in at.button if "AI chuốt văn trang này" in b.label][0]
                at = polish_btn.click().run(timeout=10)
            self.assertFalse(at.exception, f"AI polish raised: {at.exception}")
            self.assertEqual(at.sidebar.selectbox(key=ch_key).value, self.cid2)
            self.assertEqual(at.number_input(key=page_key).value, 2)
            self.assertEqual(at.text_area(key=f"vi_{second_pid}_r2").value, f"「Chuốt mượt {second_pid}」")
            self.assertEqual(polish_seen_kwargs[0]["scene_context"], "Cảnh hội thoại buổi chiều.")
            self.assertTrue(len(polish_seen_kwargs[0]["context_paragraphs"]) >= 1)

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

    def test_per_paragraph_ai_override_and_dotenv_loading(self) -> None:
        app_file = Path(__file__).resolve().parent.parent / "app_local.py"
        env_root = Path(self._tmp.name) / "env_root"
        env_root.mkdir(parents=True, exist_ok=True)
        (env_root / ".env").write_text(
            "GEMINI_API_KEY=AIza-dotenv-test\n"
            "OPENAI_API_KEY=sk-dotenv-test\n"
            "CUSTOM_AI_API_KEY=sk-tsr-dotenv\n"
            "CUSTOM_AI_BASE_URL=https://proxy.example/v1\n"
            "CUSTOM_AI_MODEL=gpt-6.2-sol\n",
            encoding="utf-8",
        )

        draft_calls: list[dict] = []
        polish_calls: list[dict] = []

        def fake_draft(batch, _glossary, **kwargs):
            draft_calls.append({"ids": [int(p["id"]) for p in batch], **kwargs})
            on_para = kwargs.get("on_paragraph")
            translations = {}
            for p in batch:
                pid = int(p["id"])
                txt = f"「Dịch {pid} ({kwargs['provider']}:{kwargs['model']})」"
                translations[pid] = txt
                if on_para:
                    on_para(pid, txt)
            return TranslationResult(
                translations=translations,
                matched_glossary_count=1,
                input_tokens=11,
                output_tokens=7,
                model=kwargs["model"],
                provider=kwargs["provider"],
            )

        def fake_polish(batch, _glossary, **kwargs):
            polish_calls.append({"ids": [int(p["id"]) for p in batch], "draft": batch[0]["translated_text"], **kwargs})
            on_para = kwargs.get("on_paragraph")
            translations = {}
            for p in batch:
                pid = int(p["id"])
                txt = f"「Sửa {pid} ({kwargs['provider']}:{kwargs['model']})」"
                translations[pid] = txt
                if on_para:
                    on_para(pid, txt)
            return TranslationResult(
                translations=translations,
                matched_glossary_count=1,
                input_tokens=14,
                output_tokens=9,
                model=kwargs["model"],
                provider=kwargs["provider"],
            )

        with (
            patch("core.ai_helper._PROJECT_ROOT", env_root),
            patch.dict(os.environ, {"LN_TRANSLATOR_DB": str(self.db_path)}, clear=False),
        ):
            at = AppTest.from_file(str(app_file)).run(timeout=10)
            self.assertFalse(at.exception)
            self.assertEqual(at.sidebar.selectbox(key="ai_provider").value, "ollama")
            self.assertTrue(any("GEMINI_API_KEY" in c.value for c in at.sidebar.caption))

            # Scanning Ollama models populates both text and Vision pickers cleanly.
            with (
                patch("core.ai_helper.list_ollama_models", return_value=["qwen2.5:7b", "qwen3:8b", "qwen2.5vl:7b"]),
                patch("core.ai_helper.list_ollama_vision_models", return_value=["qwen2.5vl:7b"]),
            ):
                scan_btn = [b for b in at.sidebar.button if "Lấy danh sách model trên Ollama" in b.label][0]
                at = scan_btn.click().run(timeout=10)
            self.assertFalse(at.exception)
            at = at.sidebar.selectbox(key="ai_model_picker").set_value("qwen3:8b").run(timeout=10)
            self.assertEqual(at.sidebar.text_input(key="ai_model_name").value, "qwen3:8b")

            # Library tab ("Thư viện & Nhập EPUB") also has per-item AI/model selection with all Custom portal models.
            at = at.selectbox(key=f"ai_ovr_lib_titles_{self.sid}").set_value("openai_compatible").run(timeout=10)
            lib_model_opts = at.selectbox(key=f"ai_mdl_pick_lib_titles_{self.sid}").options
            for m_expected in ("gpt-5.6-luna", "gpt-6-luna", "gpt-6-sol", "gpt-6.2-sol", "gpt-6.3-astra"):
                self.assertIn(m_expected, lib_model_opts)
            at = at.selectbox(key=f"ai_mdl_pick_lib_titles_{self.sid}").set_value("gpt-6-sol").run(timeout=10)
            self.assertEqual(at.selectbox(key=f"ai_mdl_pick_lib_titles_{self.sid}").value, "gpt-6-sol")

            # Navigate to Translate page Ch2 Page 2 -> uses Ollama (`qwen3:8b`) for single draft.
            at = [b for b in at.button if b.label == "Mở dịch"][0].click().run(timeout=10)
            ch_key = f"selected_ch_s_{self.sid}_r0"
            page_key = f"page_ch_{self.cid2}"
            at = at.sidebar.selectbox(key=ch_key).set_value(self.cid2).run(timeout=10)
            at = at.number_input(key=page_key).set_value(2).run(timeout=10)

            first_vi_key = [t.key for t in at.text_area if t.key and t.key.startswith("vi_") and t.key.endswith("_r0")][0]
            first_pid = int(first_vi_key.split("_")[1])
            first_order = [p["para_order"] for p in get_paragraphs(self.cid2, db_path=self.db_path) if p["id"] == first_pid][0]

            with patch("core.ai_helper.translate_paragraphs_batch", side_effect=fake_draft):
                btn = [b for b in at.button if b.label == f"✨ AI dịch đoạn #{first_order}"][0]
                at = btn.click().run(timeout=10)
            self.assertFalse(at.exception)
            self.assertEqual(draft_calls[-1]["provider"], "ollama")
            self.assertEqual(draft_calls[-1]["model"], "qwen3:8b")
            self.assertEqual(at.text_area(key=f"vi_{first_pid}_r1").value, f"「Dịch {first_pid} (ollama:qwen3:8b)」")

            # Switching main sidebar AI to `openai_compatible` updates ALL page/polish/translate calls automatically.
            at = at.sidebar.selectbox(key="ai_provider").set_value("openai_compatible").run(timeout=10)
            self.assertEqual(at.sidebar.text_input(key="ai_base_url").value, "https://proxy.example/v1")
            self.assertEqual(at.sidebar.text_input(key="ai_model_name").value, "gpt-6.2-sol")

            with patch("core.ai_helper.polish_paragraphs_batch", side_effect=fake_polish):
                page_polish_btn = [b for b in at.button if "AI chuốt văn trang này" in b.label][0]
                at = page_polish_btn.click().run(timeout=10)
            self.assertFalse(at.exception)
            self.assertEqual(polish_calls[-1]["provider"], "openai_compatible")
            self.assertEqual(polish_calls[-1]["model"], "gpt-6.2-sol")
            self.assertEqual(polish_calls[-1]["api_key"], "sk-tsr-dotenv")
            self.assertEqual(polish_calls[-1]["base_url"], "https://proxy.example/v1")

            # Switch sidebar back to Ollama, then customize ONLY paragraph #11 via its own expander (`gemini` + `gemini-2.5-flash`).
            at = at.sidebar.selectbox(key="ai_provider").set_value("ollama").run(timeout=10)
            at.selectbox(key=f"ai_ovr_para_{first_pid}").set_value("gemini")
            at.text_input(key=f"ai_mdl_para_{first_pid}").set_value("gemini-2.5-flash")
            with patch("core.ai_helper.polish_paragraphs_batch", side_effect=fake_polish):
                edit_btn = [b for b in at.button if b.label == f"🪄 AI sửa đoạn #{first_order}"][0]
                at = edit_btn.click().run(timeout=10)
            self.assertFalse(at.exception)
            self.assertEqual(polish_calls[-1]["provider"], "gemini")
            self.assertEqual(polish_calls[-1]["model"], "gemini-2.5-flash")
            self.assertEqual(polish_calls[-1]["api_key"], "AIza-dotenv-test")
            self.assertEqual(at.sidebar.selectbox(key=ch_key).value, self.cid2)
            self.assertEqual(at.number_input(key=page_key).value, 2)
            self.assertEqual(at.text_area(key=f"vi_{first_pid}_r3").value, f"「Sửa {first_pid} (gemini:gemini-2.5-flash)」")

            # Sidebar Style-3 AI Assistant inherits sidebar AI (`ollama:qwen3:8b`) and supports custom AI/model override.
            asst_calls: list[dict] = []

            def fake_assistant(question, **kwargs):
                asst_calls.append({"question": question, **kwargs})
                return {
                    "answer": f"Trả lời bằng {kwargs['provider']}:{kwargs['model']}",
                    "input_tokens": 42,
                    "output_tokens": 16,
                    "model": kwargs["model"],
                    "provider": kwargs["provider"],
                }

            self.assertEqual(at.sidebar.selectbox(key="ai_ovr_sidebar_assistant").value, "")
            with patch("core.ai_helper.ask_translation_assistant", side_effect=fake_assistant):
                at.sidebar.text_input(key="sidebar_assistant_question").set_value("Đoạn đang dịch nghĩa là gì?")
                send_btn = [b for b in at.sidebar.button if "Gửi câu hỏi" in b.label][0]
                at = send_btn.click().run(timeout=10)
            self.assertFalse(at.exception)
            self.assertEqual(asst_calls[-1]["provider"], "ollama")
            self.assertEqual(asst_calls[-1]["model"], "qwen2.5:7b")
            self.assertTrue(len(asst_calls[-1]["context_paragraphs"]) >= 1)

            # Switch assistant AI independently to `openai_compatible` + `gpt-6-sol` without touching main translation AI.
            at = at.sidebar.selectbox(key="ai_ovr_sidebar_assistant").set_value("openai_compatible").run(timeout=10)
            at = at.sidebar.selectbox(key="ai_mdl_pick_sidebar_assistant").set_value("gpt-6-sol").run(timeout=10)
            self.assertEqual(at.sidebar.selectbox(key="ai_provider").value, "ollama")
            with patch("core.ai_helper.ask_translation_assistant", side_effect=fake_assistant):
                at.sidebar.text_input(key="sidebar_assistant_question").set_value("Gợi ý cách sửa lỗi?")
                send_btn = [b for b in at.sidebar.button if "Gửi câu hỏi" in b.label][0]
                at = send_btn.click().run(timeout=10)
            self.assertFalse(at.exception)
            self.assertEqual(asst_calls[-1]["provider"], "openai_compatible")
            self.assertEqual(asst_calls[-1]["model"], "gpt-6-sol")
            self.assertEqual(asst_calls[-1]["api_key"], "sk-tsr-dotenv")
            self.assertEqual(at.sidebar.selectbox(key=ch_key).value, self.cid2)
            self.assertEqual(at.number_input(key=page_key).value, 2)

            # Clear assistant history cleanly.
            clear_btn = [b for b in at.sidebar.button if "Xóa lịch sử chat" in b.label][0]
            at = clear_btn.click().run(timeout=10)
            self.assertFalse(at.exception)
            self.assertEqual([b for b in at.sidebar.button if "Xóa lịch sử chat" in b.label], [])


if __name__ == "__main__":
    unittest.main()
