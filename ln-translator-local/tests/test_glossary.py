"""Unit tests for `core.glossary`."""

from __future__ import annotations

import unittest

from core.glossary import find_terms_in_batch, find_terms_in_text, highlight_terms_html


class GlossaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.terms = [
            {"term_jp": "田中", "term_vi": "Tanaka", "note": "Họ"},
            {"term_jp": "田中太郎", "term_vi": "Tanaka Taro", "note": "Nhân vật chính"},
            {"term_jp": "魔法学園", "term_vi": "Học viện Ma pháp", "note": ""},
        ]

    def test_longest_match_first_and_batch_dedup(self) -> None:
        matched = find_terms_in_text("田中太郎は魔法学園に通う。", self.terms)
        self.assertEqual([t["term_jp"] for t in matched], ["田中太郎", "魔法学園"])

        batch_matched = find_terms_in_batch(
            ["田中太郎は学生だ。", "田中もそこにいた。", "魔法学園は大きい。"],
            self.terms,
        )
        self.assertEqual([t["term_jp"] for t in batch_matched], ["田中太郎", "田中", "魔法学園"])

    def test_highlight_escapes_html_and_wraps_marks(self) -> None:
        source = '<script>alert(1)</script>田中太郎と"魔法"'
        rendered = highlight_terms_html(source, self.terms)
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        self.assertIn('<mark title="Tanaka Taro — Nhân vật chính">田中太郎</mark>', rendered)


if __name__ == "__main__":
    unittest.main()
