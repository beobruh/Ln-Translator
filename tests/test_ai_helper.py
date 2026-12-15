"""Unit tests for `core.ai_helper` using a mocked Gemini client."""

from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from core.ai_helper import (
    PROVIDERS,
    build_translation_prompt,
    is_passthru_line,
    list_ollama_models,
    parse_tagged_translations,
    parse_translation_json,
    prefilter_paragraphs,
    recommended_batch_limits,
    resolve_api_key,
    resolve_base_url,
    split_adaptive_batches,
    translate_paragraphs_batch,
    translate_titles_batch,
)


class _FakeModels:
    def __init__(self, response_text: str) -> None:
        self.calls: list[dict] = []
        self._response_text = response_text

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            text=self._response_text,
            usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=45),
        )


class _FakeClient:
    def __init__(self, response_text: str) -> None:
        self.models = _FakeModels(response_text)


class AiHelperTests(unittest.TestCase):
    def test_build_prompt_filters_only_matched_glossary_and_context(self) -> None:
        prompt = build_translation_prompt(
            [("1", "葵は笑った。")],
            [{"term_jp": "葵", "term_vi": "Aoi", "note": "Nữ chính"}],
            [("おはよう。", "Chào buổi sáng.")],
            character_sheet="Aoi gọi nam chính là 'cậu'.",
        )
        self.assertIn("Aoi gọi nam chính là 'cậu'.", prompt)
        self.assertIn("葵 => Aoi (Nữ chính)", prompt)
        self.assertIn("JP: おはよう。", prompt)
        self.assertIn("<<<1>>>\n葵は笑った。", prompt)

    def test_prefilter_and_adaptive_batching(self) -> None:
        self.assertTrue(is_passthru_line("***"))
        self.assertTrue(is_passthru_line("─────"))
        self.assertTrue(is_passthru_line("[IMAGE: a.jpg]"))
        self.assertFalse(is_passthru_line("「はい」"))

        paras = [
            {"id": 1, "raw_text": "第一章　始まり"},
            {"id": 2, "raw_text": "───"},
            {"id": 3, "raw_text": "あ" * 1500},
            {"id": 4, "raw_text": "い" * 1500},
            {"id": 5, "raw_text": "う" * 100},
        ]
        resolved, remaining, pass_cnt, tm_cnt = prefilter_paragraphs(
            paras,
            translation_memory={"第一章　始まり": "Chương 1: Khởi đầu"},
        )
        self.assertEqual(resolved, {1: "Chương 1: Khởi đầu", 2: "───"})
        self.assertEqual(pass_cnt, 1)
        self.assertEqual(tm_cnt, 1)
        self.assertEqual([p["id"] for p in remaining], [3, 4, 5])

        batches = split_adaptive_batches(remaining, max_chars=2500, max_items=20)
        self.assertEqual([[p["id"] for p in b] for b in batches], [[3], [4, 5]])

    def test_parse_tagged_translations_and_json_fallback(self) -> None:
        tagged = "<<<1>>>\nDòng một.\n<<<2>>>\nDòng hai."
        self.assertEqual(parse_tagged_translations(tagged, ["1", "2"]), {"1": "Dòng một.", "2": "Dòng hai."})
        self.assertEqual(parse_tagged_translations('{"1": "Một"}', ["1"]), {"1": "Một"})

    def test_gemini_streaming_emits_items_incrementally(self) -> None:
        class _StreamModels:
            def generate_content_stream(self, **_kwargs):
                yield SimpleNamespace(text="<<<1>>>\nXin ", usage_metadata=None)
                yield SimpleNamespace(text="chào.\n<<<", usage_metadata=None)
                yield SimpleNamespace(
                    text="2>>>\nTạm biệt.",
                    usage_metadata=SimpleNamespace(prompt_token_count=90, candidates_token_count=20),
                )

        stream_client = SimpleNamespace(models=_StreamModels())
        emitted: list[tuple[int, str]] = []
        res = translate_paragraphs_batch(
            [{"id": 10, "raw_text": "こんにちは。"}, {"id": 11, "raw_text": "さようなら。"}],
            [],
            on_paragraph=lambda pid, txt: emitted.append((pid, txt)),
            client=stream_client,
        )
        self.assertEqual(emitted, [(10, "Xin chào."), (11, "Tạm biệt.")])
        self.assertEqual(res.translations, {10: "Xin chào.", 11: "Tạm biệt."})
        self.assertEqual(res.input_tokens, 90)
        self.assertEqual(res.output_tokens, 20)

    def test_openai_sse_streaming_parses_deltas(self) -> None:
        sse_lines = [
            'data: {"choices": [{"delta": {"content": "<<<1>>>\\n"}}]}',
            'data: {"choices": [{"delta": {"content": "Chào buổi sáng."}}]}',
            'data: {"choices": [{"delta": {"content": ""}}], "usage": {"prompt_tokens": 55, "completion_tokens": 14}}',
            "data: [DONE]",
        ]

        def fake_post(url, headers=None, json=None, timeout=None, stream=False):
            self.assertTrue(stream)
            self.assertTrue(json["stream"])
            return SimpleNamespace(status_code=200, text="", iter_lines=lambda decode_unicode=True: iter(sse_lines))

        emitted: list[tuple[int, str]] = []
        res = translate_paragraphs_batch(
            [{"id": 7, "raw_text": "おはよう。"}],
            [],
            provider="openai",
            api_key="sk-test",
            on_paragraph=lambda pid, txt: emitted.append((pid, txt)),
            http_post=fake_post,
        )
        self.assertEqual(emitted, [(7, "Chào buổi sáng.")])
        self.assertEqual(res.input_tokens, 55)
        self.assertEqual(res.output_tokens, 14)

    def test_parse_translation_json_handles_markdown_fences(self) -> None:
        raw = '```json\n{"1": "Aoi mỉm cười.", "2": "Bầu trời xanh."}\n```'
        parsed = parse_translation_json(raw, ["1", "2"])
        self.assertEqual(parsed, {"1": "Aoi mỉm cười.", "2": "Bầu trời xanh."})

    def test_parse_translation_json_rejects_empty_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "rỗng"):
            parse_translation_json('{"1": "OK", "2": "   "}', ["1", "2"])

    def test_blocked_empty_response_raises_clear_error(self) -> None:
        class _BlockedModels:
            def generate_content(self, **_kwargs):
                return SimpleNamespace(
                    text="",
                    candidates=[SimpleNamespace(finish_reason="SAFETY")],
                    prompt_feedback=None,
                )

        blocked_client = SimpleNamespace(models=_BlockedModels())
        with self.assertRaisesRegex(RuntimeError, "finish_reason=SAFETY"):
            translate_paragraphs_batch(
                [{"id": 1, "raw_text": "あなたが死ぬと"}],
                [],
                client=blocked_client,
            )

    def test_translate_paragraphs_batch_skips_images_and_uses_dynamic_glossary(self) -> None:
        paragraphs = [
            {"id": 10, "raw_text": "葵は学校へ向かった。"},
            {"id": 11, "raw_text": "[IMAGE: illust01.jpg]"},
            {"id": 12, "raw_text": "「待って！」"},
        ]
        glossary = [
            {"term_jp": "葵", "term_vi": "Aoi", "note": ""},
            {"term_jp": "魔王", "term_vi": "Ma Vương", "note": "Không xuất hiện trong batch"},
        ]
        context = [
            {"raw_text": "朝になった。", "translated_text": "Trời đã sáng."},
        ]
        fake_client = _FakeClient(json.dumps({"1": "Aoi đi đến trường.", "2": '"Đợi đã!"'}))

        result = translate_paragraphs_batch(
            paragraphs,
            glossary,
            context_paragraphs=context,
            client=fake_client,
        )

        self.assertEqual(result.translations[10], "Aoi đi đến trường.")
        self.assertEqual(result.translations[11], "[IMAGE: illust01.jpg]")
        self.assertEqual(result.translations[12], '"Đợi đã!"')
        self.assertEqual(result.matched_glossary_count, 1)
        self.assertEqual(result.input_tokens, 120)
        self.assertEqual(result.output_tokens, 45)

        sent_prompt = fake_client.models.calls[0]["contents"]
        self.assertIn("葵 => Aoi", sent_prompt)
        self.assertNotIn("魔王", sent_prompt)
        self.assertNotIn("[IMAGE: illust01.jpg]", sent_prompt)

    def test_translate_paragraphs_also_translates_chapter_title(self) -> None:
        fake_client = _FakeClient(
            json.dumps({"chapter_title": "Mở đầu: Cô gái từ bầu trời", "1": "Xin chào."})
        )
        res = translate_paragraphs_batch(
            [{"id": 5, "raw_text": "こんにちは。"}],
            [],
            chapter_title_jp="プロローグ　空から落ちてきた少女",
            client=fake_client,
        )
        self.assertEqual(res.chapter_title_vi, "Mở đầu: Cô gái từ bầu trời")
        self.assertEqual(res.translations[5], "Xin chào.")

    def test_translate_titles_batch_applies_glossary(self) -> None:
        fake_client = _FakeClient(
            json.dumps({"series": "Truyền thuyết về Aoi", "ch_1": "Chương 1: Cuộc gặp gỡ"})
        )
        res = translate_titles_batch(
            [("series", "葵の物語"), ("ch_1", "第一章　出会い")],
            [{"term_jp": "葵", "term_vi": "Aoi", "note": ""}],
            client=fake_client,
        )
        self.assertEqual(res.translations["series"], "Truyền thuyết về Aoi")
        self.assertEqual(res.translations["ch_1"], "Chương 1: Cuộc gặp gỡ")
        self.assertEqual(res.matched_glossary_count, 1)

    def test_resolve_api_key_prefers_explicit_or_env(self) -> None:
        self.assertEqual(resolve_api_key("  secret-1  "), "secret-1")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "env-key", "OPENAI_API_KEY": "oa-key"}):
            self.assertEqual(resolve_api_key(), "env-key")
            self.assertEqual(resolve_api_key(provider="openai"), "oa-key")
        # Local OpenAI-compatible endpoints do not force an API key.
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_api_key(provider="openai_compatible"), "")

    def test_openai_provider_calls_chat_completions_and_parses_usage(self) -> None:
        calls: list[dict] = []

        def fake_post(url, headers=None, json=None, timeout=None, stream=False):
            calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout, "stream": stream})
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "choices": [{"message": {"content": '{"1": "Chào buổi sáng."}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 12},
                },
            )

        res = translate_paragraphs_batch(
            [{"id": 3, "raw_text": "おはよう。"}],
            [],
            provider="openai",
            api_key="sk-test",
            model="gpt-4o-mini",
            http_post=fake_post,
        )
        self.assertEqual(res.provider, "openai")
        self.assertEqual(res.translations[3], "Chào buổi sáng.")
        self.assertEqual(res.input_tokens, 80)
        self.assertEqual(res.output_tokens, 12)
        self.assertEqual(calls[0]["url"], "https://api.openai.com/v1/chat/completions")
        self.assertEqual(calls[0]["headers"]["Authorization"], "Bearer sk-test")

    def test_openai_compatible_retries_without_response_format_when_rejected(self) -> None:
        attempts: list[dict] = []

        def fake_post(url, headers=None, json=None, timeout=None, stream=False):
            attempts.append(dict(json))
            if len(attempts) == 1:
                return SimpleNamespace(
                    status_code=400,
                    text="response_format json_object is not supported",
                    json=lambda: {},
                )
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "choices": [{"message": {"content": '```json\n{"series": "Tiêu đề"}\n```'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                },
            )

        res = translate_titles_batch(
            [("series", "タイトル")],
            [],
            provider="openai_compatible",
            base_url="http://localhost:11434/v1/",
            model="qwen2.5:7b",
            http_post=fake_post,
        )
        self.assertEqual(len(attempts), 2)
        self.assertIn("response_format", attempts[0])
        self.assertNotIn("response_format", attempts[1])
        self.assertEqual(res.translations["series"], "Tiêu đề")
        self.assertEqual(resolve_base_url(provider="openai"), PROVIDERS["openai"].default_base_url)

    def test_transient_504_retries_once_and_succeeds(self) -> None:
        class _FlakyModels:
            def __init__(self) -> None:
                self.calls = 0

            def generate_content(self, **_kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("504 DEADLINE_EXCEEDED")
                return SimpleNamespace(
                    text='{"1": "Thành công sau retry."}',
                    usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5),
                )

        flaky_client = SimpleNamespace(models=_FlakyModels())
        with patch("core.ai_helper.time.sleep"):
            res = translate_paragraphs_batch(
                [{"id": 1, "raw_text": "テスト"}],
                [],
                client=flaky_client,
            )
        self.assertEqual(flaky_client.models.calls, 2)
        self.assertEqual(res.translations[1], "Thành công sau retry.")

    def test_ollama_helpers_strip_think_and_handle_offline(self) -> None:
        import requests

        self.assertEqual(recommended_batch_limits("ollama"), (900, 8))
        self.assertEqual(recommended_batch_limits("gemini"), (2500, 20))

        models = list_ollama_models(
            "http://localhost:11434/v1",
            http_get=lambda url, timeout=3.0: SimpleNamespace(
                status_code=200,
                json=lambda: {"models": [{"name": "qwen2.5:7b"}, {"name": "translategemma:4b"}]},
            ),
        )
        self.assertEqual(models, ["qwen2.5:7b", "translategemma:4b"])

        tagged_with_think = "<think>suy nghi linh tinh</think>\n<<<1>>>\n<think>them</think>Bản dịch sạch."
        self.assertEqual(parse_tagged_translations(tagged_with_think, ["1"]), {"1": "Bản dịch sạch."})

        def offline_post(*_args, **_kwargs):
            raise requests.ConnectionError("Connection refused")

        with self.assertRaisesRegex(RuntimeError, "Không kết nối được tới Ollama"):
            translate_paragraphs_batch(
                [{"id": 1, "raw_text": "テスト"}],
                [],
                provider="ollama",
                http_post=offline_post,
            )


if __name__ == "__main__":
    unittest.main()
