"""Tests for standalone full-book auto-translator (`auto_translate_app.py`)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ebooklib import epub
from PIL import Image
from streamlit.testing.v1 import AppTest

from auto_translate_app import (
    AutoJobState,
    AutoRunConfig,
    ensure_auto_storage,
    export_bilingual_epub,
    run_full_book_job,
)
from core.database import get_paragraphs, list_chapters, list_glossary, series_images_dir
from core.epub_parser import import_epub_to_db


def _build_sample_jp_epub(dest: Path) -> Path:
    book = epub.EpubBook()
    book.set_identifier("auto-test-ln")
    book.set_title("星空のルカ")
    book.set_language("ja")
    book.add_author("山田太郎")

    buf = io.BytesIO()
    Image.new("RGB", (10, 10), color=(30, 60, 90)).save(buf, format="PNG")
    img_item = epub.EpubItem(
        uid="img_01",
        file_name="images/p01.png",
        media_type="image/png",
        content=buf.getvalue(),
    )
    book.add_item(img_item)

    ch1 = epub.EpubHtml(title="口絵", file_name="ch1.xhtml", lang="ja")
    ch1.content = '<html><body><h1>口絵</h1><img src="images/p01.png" /><p>本電子書籍は縦書きです。</p></body></html>'

    ch2 = epub.EpubHtml(title="第一章　出会い", file_name="ch2.xhtml", lang="ja")
    ch2.content = (
        "<html><body><h1>第一章　出会い</h1>"
        "<p>ルカは空を見上げた。</p>"
        "<p>「おはよう、湊！」</p>"
        "<p>二人は駅へ向かった。</p>"
        "<p>風が心地よく吹いていた。</p>"
        "</body></html>"
    )
    book.add_item(ch1)
    book.add_item(ch2)
    book.toc = (ch1, ch2)
    book.spine = ["nav", ch1, ch2]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    epub.write_epub(str(dest), book)
    return dest


class AutoTranslateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.auto_db = self.tmp_dir / "auto_books" / "auto_novel.db"
        self.main_db = self.tmp_dir / "main_novel.db"
        ensure_auto_storage(self.auto_db)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_full_book_pipeline_extracts_glossary_translates_resumes_and_exports_isolated(self) -> None:
        epub_path = _build_sample_jp_epub(self.tmp_dir / "sample.epub")
        summary = import_epub_to_db(epub_path, db_path=self.auto_db)
        sid = int(summary["series_id"])

        post_calls: list[dict] = []
        fail_first_batch = True

        def fake_post(url, headers=None, json=None, timeout=None, stream=False):
            payload = dict(json or {})
            post_calls.append({"url": url, "model": payload.get("model"), "messages": payload.get("messages", [])})
            if url.endswith("/api/show"):
                caps = ["completion", "vision"] if payload.get("model") == "qwen2.5vl:7b" else ["completion"]
                return SimpleNamespace(status_code=200, text="", json=lambda: {"capabilities": caps})

            prompt_txt = str((payload.get("messages") or [{}])[-1].get("content") or "")
            if "Quét Glossary" in prompt_txt or "phân tích tên nhân vật" in prompt_txt:
                content = json_module_dumps(
                    {
                        "terms": [{"term_jp": "ルカ", "term_vi": "Ruka", "category": "character", "note": "Nữ chính"}],
                        "character_sheet": "- Ruka: xưng tôi/em.",
                    }
                )
            elif "tiêu đề sách" in prompt_txt:
                content = json_module_dumps({"series": "Ruka dưới bầu trời sao", "ch_1": "Minh họa màu", "ch_2": "Chương 1: Gặp gỡ"})
            elif payload.get("messages") and "images" in (payload["messages"][-1] or {}):
                content = json_module_dumps(
                    {"has_text": True, "extracted_jp": "星空", "caption_vi": "Tiêu đề tranh: Bầu trời sao"}
                )
            else:
                nonlocal fail_first_batch
                if fail_first_batch and "「おはよう、湊！」" in prompt_txt:
                    fail_first_batch = False
                    # Force single-paragraph recovery path by leaking Chinese on the batch first time.
                    content = (
                        "<<<1>>>\nRuka ngước nhìn bầu trời.\n"
                        "<<<2>>>\n早上好，凑！\n"
                        "<<<3>>>\nHai người đi về phía nhà ga.\n"
                        "<<<4>>>\nCơn gió thổi thật dễ chịu."
                    )
                elif "<<<2>>>" in prompt_txt and "<<<3>>>" not in prompt_txt:
                    content = "<<<2>>>\n「Chào buổi sáng, Minato!」"
                elif "<<<1>>>" in prompt_txt and "本電子書籍は縦書きです。" in prompt_txt:
                    content = "<<<1>>>\nCuốn sách điện tử này trình bày theo khổ dọc."
                else:
                    # Extract single key when retried individually after batch failure.
                    content = (
                        "<<<1>>>\nRuka ngước nhìn bầu trời."
                        if "ルカは空を見上げた。" in prompt_txt
                        else (
                            "<<<3>>>\nHai người đi về phía nhà ga."
                            if "二人は駅へ向かった。" in prompt_txt
                            else "<<<4>>>\nCơn gió thổi thật dễ chịu."
                        )
                    )

            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda c=content: {"message": {"role": "assistant", "content": c}, "prompt_eval_count": 20, "eval_count": 10},
            )

        def json_module_dumps(obj: dict) -> str:
            return json.dumps(obj, ensure_ascii=False)

        def fake_get(_url, timeout=None):
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {"models": [{"name": "qwen2.5:7b"}, {"name": "qwen2.5vl:7b"}]},
            )

        cfg = AutoRunConfig(
            provider="ollama",
            model="qwen2.5:7b",
            auto_glossary=True,
            auto_titles=True,
            scan_illustrations=True,
            export_bilingual=True,
            stop_on_error=False,
        )
        state = AutoJobState(series_id=sid, title_label="test")
        # Pass empty main_db env to verify auto runner strictly writes only to self.auto_db.
        with patch.dict(os.environ, {"LN_TRANSLATOR_DB": str(self.main_db)}):
            run_full_book_job(
                sid,
                cfg,
                db_path=self.auto_db,
                state=state,
                http_post=fake_post,
                http_get=fake_get,
            )

        snap = state.snapshot()
        self.assertEqual(snap["status"], "completed")
        self.assertTrue(Path(snap["exported_vi_path"]).is_file())
        self.assertTrue(Path(snap["exported_bi_path"]).is_file())
        jsonl_path = Path(snap["exported_jsonl_path"])
        self.assertTrue(jsonl_path.is_file())
        self.assertGreaterEqual(snap["exported_jsonl_count"], 5)
        samples = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        # Default export format is compact 1-line `{"jp": ..., "vi": ...}` pairs.
        self.assertEqual(set(samples[0].keys()), {"jp", "vi"})
        self.assertTrue(any(s["vi"] == "「Chào buổi sáng, Minato!」" for s in samples))
        self.assertFalse(self.main_db.exists())

        chapters = list_chapters(sid, db_path=self.auto_db)
        self.assertTrue(all(ch["status"] == "done" for ch in chapters))
        self.assertEqual(len(list_glossary(sid, db_path=self.auto_db)), 1)

        ch1_rows = get_paragraphs(chapters[0]["id"], db_path=self.auto_db)
        img_rows = [r for r in ch1_rows if r["raw_text"] == "[IMAGE: p01.png]"]
        self.assertEqual(len(img_rows), 1)
        self.assertEqual(img_rows[0]["note"], "Tiêu đề tranh: Bầu trời sao")
        ch2_rows = get_paragraphs(chapters[1]["id"], db_path=self.auto_db)
        self.assertIn("「Chào buổi sáng, Minato!」", [r["translated_text"] for r in ch2_rows])

        # Verify pause/resume stops cleanly before translating chapters when stop_event is set.
        epub_path2 = _build_sample_jp_epub(self.tmp_dir / "sample2.epub")
        sid2 = int(import_epub_to_db(epub_path2, db_path=self.auto_db)["series_id"])
        stop_evt = threading.Event()
        stop_evt.set()
        paused_state = AutoJobState(series_id=sid2, title_label="paused", stop_event=stop_evt)
        run_full_book_job(sid2, cfg, db_path=self.auto_db, state=paused_state, stop_event=stop_evt)
        self.assertEqual(paused_state.snapshot()["status"], "paused")

        # Verify standalone bilingual export also works directly on populated series.
        bi_direct = export_bilingual_epub(sid, output_path=self.tmp_dir / "direct_bi.epub", db_path=self.auto_db)
        self.assertTrue(bi_direct.is_file())
        self.assertTrue(series_images_dir(sid, db_path=self.auto_db).is_dir())

    def test_auto_translate_app_renders_cleanly(self) -> None:
        from core.database import create_chapter, create_series, insert_paragraphs, save_paragraphs_batch

        app_file = Path(__file__).resolve().parent.parent / "auto_translate_app.py"
        # Seed an already-translated series so we verify instant JSONL export works without re-translating.
        done_sid = create_series("既訳の物語", "Truyện đã dịch sẵn", "Tác giả", db_path=self.auto_db)
        done_cid = create_chapter(done_sid, 1, "第一章", "Chương 1", status="done", db_path=self.auto_db)
        insert_paragraphs(done_cid, ["テスト文です。"], db_path=self.auto_db)
        pid = get_paragraphs(done_cid, db_path=self.auto_db)[0]["id"]
        save_paragraphs_batch([(pid, "Đây là câu thử nghiệm.", None)], db_path=self.auto_db)

        with patch.dict(os.environ, {"LN_AUTO_TRANSLATOR_DB": str(self.auto_db)}):
            at = AppTest.from_file(str(app_file)).run(timeout=10)
            self.assertFalse(at.exception, f"Auto app raised: {at.exception}")
            self.assertEqual(at.sidebar.selectbox(key="auto_provider").value, "ollama")
            at = at.sidebar.selectbox(key="auto_provider").set_value("openai_compatible").run(timeout=10)
            self.assertFalse(at.exception)
            self.assertIn("gpt-6-sol", at.sidebar.selectbox(key="auto_model_picker").options)

            # Test exporting simple JSONL pairs, CSV, Alpaca, and ChatML directly from the UI on an existing book.
            exp_ds_btn = [b for b in at.button if "Xuất file Train" in b.label][0]
            at = exp_ds_btn.click().run(timeout=10)
            self.assertFalse(at.exception, f"Simple JSONL export raised: {at.exception}")
            pairs_jsonl = self.auto_db.parent / "exported_datasets" / "Truyện đã dịch sẵn_pairs.jsonl"
            self.assertTrue(pairs_jsonl.is_file())
            pair_row = json.loads(pairs_jsonl.read_text(encoding="utf-8").strip())
            self.assertEqual(pair_row, {"jp": "テスト文です。", "vi": "Đây là câu thử nghiệm."})

            at = at.selectbox(key="auto_dataset_format").set_value("csv_pairs").run(timeout=10)
            at = [b for b in at.button if "Xuất file Train" in b.label][0].click().run(timeout=10)
            self.assertFalse(at.exception, f"CSV export raised: {at.exception}")
            pairs_csv = self.auto_db.parent / "exported_datasets" / "Truyện đã dịch sẵn_pairs.csv"
            self.assertTrue(pairs_csv.is_file())
            self.assertIn("jp,vi", pairs_csv.read_text(encoding="utf-8-sig"))
            self.assertIn("Đây là câu thử nghiệm.", pairs_csv.read_text(encoding="utf-8-sig"))

            at = at.selectbox(key="auto_dataset_format").set_value("alpaca_jsonl").run(timeout=10)
            at = [b for b in at.button if "Xuất file Train" in b.label][0].click().run(timeout=10)
            self.assertFalse(at.exception)
            alpaca_jsonl = self.auto_db.parent / "exported_datasets" / "Truyện đã dịch sẵn_alpaca.jsonl"
            alpaca_row = json.loads(alpaca_jsonl.read_text(encoding="utf-8").strip())
            self.assertEqual(alpaca_row["input"], "テスト文です。")
            self.assertEqual(alpaca_row["output"], "Đây là câu thử nghiệm.")

            at = at.selectbox(key="auto_dataset_format").set_value("chatml_jsonl").run(timeout=10)
            at = [b for b in at.button if "Xuất file Train" in b.label][0].click().run(timeout=10)
            self.assertFalse(at.exception)
            chatml_jsonl = self.auto_db.parent / "exported_datasets" / "Truyện đã dịch sẵn_train.jsonl"
            chatml_row = json.loads(chatml_jsonl.read_text(encoding="utf-8").strip())
            self.assertEqual(chatml_row["messages"][0]["role"], "system")


if __name__ == "__main__":
    unittest.main()
