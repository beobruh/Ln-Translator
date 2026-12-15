"""Unit tests for `core.dataset_exporter`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from core.database import (
    create_chapter,
    create_series,
    get_paragraphs,
    init_db,
    insert_paragraphs,
    save_paragraph_translation,
    update_chapter,
    upsert_glossary_term,
)
from core.dataset_exporter import export_series_training_jsonl


class DatasetExporterTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "novel.db"
        init_db(self.db_path)

        self.sid = create_series(
            "テスト小説",
            "Tiểu Thuyết Mẫu",
            "Tác giả",
            character_sheet="Nam chính xưng tôi.",
            db_path=self.db_path,
        )
        upsert_glossary_term(self.sid, "葵", "Aoi", "character", db_path=self.db_path)

        c1 = create_chapter(self.sid, 1, "第一章", "Chương 1", db_path=self.db_path)
        insert_paragraphs(c1, ["葵は笑った。", "***", "空が青い。"], db_path=self.db_path)
        p1, p2, p3 = get_paragraphs(c1, db_path=self.db_path)
        save_paragraph_translation(p1["id"], "Aoi mỉm cười.", db_path=self.db_path)
        save_paragraph_translation(p2["id"], "***", db_path=self.db_path)
        save_paragraph_translation(p3["id"], "Bầu trời trong xanh.", db_path=self.db_path)
        update_chapter(c1, status="done", db_path=self.db_path)

        c2 = create_chapter(self.sid, 2, "第二章", "Chương 2", db_path=self.db_path)
        insert_paragraphs(c2, ["まだ翻訳中。"], db_path=self.db_path)
        p4 = get_paragraphs(c2, db_path=self.db_path)[0]
        save_paragraph_translation(p4["id"], "Vẫn đang dịch.", db_path=self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_exports_only_done_chapters_and_skips_passthru(self) -> None:
        out_path = self.tmp_dir / "train.jsonl"
        dest, count = export_series_training_jsonl(
            self.sid,
            out_path,
            only_done_chapters=True,
            db_path=self.db_path,
        )
        self.assertEqual(dest, out_path)
        self.assertEqual(count, 2)

        lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertIn("葵 => Aoi", lines[0]["messages"][1]["content"])
        self.assertIn("Nam chính xưng tôi.", lines[0]["messages"][1]["content"])
        self.assertEqual(lines[0]["messages"][2]["content"], "<<<1>>>\nAoi mỉm cười.")
        self.assertIn("JP: 葵は笑った。", lines[1]["messages"][1]["content"])
        self.assertEqual(lines[1]["messages"][2]["content"], "<<<1>>>\nBầu trời trong xanh.")


if __name__ == "__main__":
    unittest.main()
