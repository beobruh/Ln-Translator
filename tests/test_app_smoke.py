"""Smoke tests for `app_local.py` using Streamlit's `AppTest`."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from core.database import create_chapter, create_series, init_db, insert_paragraphs, upsert_glossary_term


class AppSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "smoke.db"
        init_db(self.db_path)

        sid = create_series("テスト", "Tiểu thuyết Smoke Test", "Tác giả", db_path=self.db_path)
        cid = create_chapter(sid, 1, "第一章", "Chương 1", db_path=self.db_path)
        insert_paragraphs(cid, ["葵は走った。", "空は青い。"], db_path=self.db_path)
        upsert_glossary_term(sid, "葵", "Aoi", "character", "Nữ chính", db_path=self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_all_three_pages_render_without_exceptions(self) -> None:
        app_file = Path(__file__).resolve().parent.parent / "app_local.py"
        with patch.dict(os.environ, {"LN_TRANSLATOR_DB": str(self.db_path)}):
            at = AppTest.from_file(str(app_file)).run()
            self.assertFalse(at.exception, f"Library page raised: {at.exception}")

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


if __name__ == "__main__":
    unittest.main()
