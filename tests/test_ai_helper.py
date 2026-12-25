"""Unit tests for `core.ai_helper` using a mocked Gemini client."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from core.ai_helper import (
    PROVIDERS,
    _has_cjk_leak,
    _strip_source_echo,
    audit_translation_issues,
    build_translation_prompt,
    detect_toc_titles_from_images,
    detect_unregistered_katakana,
    extract_glossary_with_ai,
    find_foreign_word_leaks,
    get_configured_api_keys,
    is_passthru_line,
    list_ollama_models,
    normalize_dialogue_quotes,
    parse_tagged_translations,
    parse_translation_json,
    polish_paragraphs_batch,
    prefilter_paragraphs,
    recommended_batch_limits,
    resolve_api_key,
    resolve_base_url,
    resolve_optional_api_key,
    select_preferred_ai_target,
    split_adaptive_batches,
    translate_image_text,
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
        # Single-item batch tolerates omitted <<<1>>> tag from local models.
        self.assertEqual(parse_tagged_translations("Chỉ có một đoạn.", ["1"]), {"1": "Chỉ có một đoạn."})
        # Multi-item batch without <<<key>>> tags must still raise.
        with self.assertRaisesRegex(ValueError, "<<<key>>>"):
            parse_tagged_translations("Không có thẻ nào.", ["1", "2"])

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
        with tempfile.TemporaryDirectory() as tmp:
            with patch("core.ai_helper._PROJECT_ROOT", Path(tmp)):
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

        self.assertEqual(recommended_batch_limits("ollama"), (550, 4))
        self.assertEqual(recommended_batch_limits("ollama", "translategemma:4b"), (450, 1))
        self.assertEqual(recommended_batch_limits("gemini"), (2500, 20))

        models = list_ollama_models(
            "http://localhost:11434/v1",
            http_get=lambda url, timeout=10.0: SimpleNamespace(
                status_code=200,
                json=lambda: {"models": [{"name": "qwen2.5:7b"}, {"name": "translategemma:4b"}]},
            ),
        )
        self.assertEqual(models, ["qwen2.5:7b", "translategemma:4b"])

        # Falls back from `localhost` -> `127.0.0.1` and retries transient 500 during Ollama GPU startup.
        probe_calls: list[str] = []

        def flaky_localhost_get(url, timeout=10.0):
            probe_calls.append(url)
            if "localhost" in url:
                raise requests.ConnectTimeout("timed out on ::1")
            if len(probe_calls) == 2:
                return SimpleNamespace(status_code=500, json=lambda: {})
            return SimpleNamespace(
                status_code=200,
                json=lambda: {"models": [{"name": "ln-kaguya-qwen25-7b:latest"}]},
            )

        with patch("core.ai_helper.time.sleep"):
            recovered = list_ollama_models("http://localhost:11434", http_get=flaky_localhost_get)
        self.assertEqual(recovered, ["ln-kaguya-qwen25-7b:latest"])
        self.assertEqual(
            probe_calls,
            [
                "http://localhost:11434/api/tags",
                "http://127.0.0.1:11434/api/tags",
                "http://127.0.0.1:11434/api/tags",
            ],
        )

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

    def test_openai_compatible_sse_decodes_utf8_bytes_without_mojibake(self) -> None:
        sse_lines = [
            b'data: {"choices": [{"delta": {"content": "<<<1>>>\\n"}}]}',
            'data: {"choices": [{"delta": {"content": "Đột nhiên, đôi mắt sáng rực."}}]}'.encode("utf-8"),
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 30, "completion_tokens": 11}}',
            b"data: [DONE]",
        ]

        class _StreamResp:
            status_code = 200
            encoding = "ISO-8859-1"
            text = ""

            def iter_lines(self, decode_unicode: bool = False):
                assert decode_unicode is False
                return iter(sse_lines)

        res = translate_paragraphs_batch(
            [{"id": 10, "raw_text": "突然、目が輝いた。"}],
            [],
            provider="openai",
            api_key="sk-test",
            model="gpt-4o-mini",
            stream=True,
            http_post=lambda *_args, **_kwargs: _StreamResp(),
        )
        self.assertEqual(res.translations[10], "Đột nhiên, đôi mắt sáng rực.")
        self.assertEqual(res.input_tokens, 30)
        self.assertEqual(res.output_tokens, 11)

    def test_ollama_native_streams_ndjson_with_utf8_and_qwen3_options(self) -> None:
        calls: list[dict] = []
        ndjson_lines = [
            json.dumps({"message": {"role": "assistant", "content": "<<<1>>>\nĐột nhiên, "}}).encode("utf-8"),
            json.dumps({"message": {"role": "assistant", "content": "Luka cựa mình thức dậy."}}).encode("utf-8"),
            json.dumps(
                {
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 140,
                    "eval_count": 22,
                }
            ).encode("utf-8"),
        ]

        class _NdjsonResp:
            status_code = 200
            encoding = "ISO-8859-1"
            text = ""

            def iter_lines(self, decode_unicode: bool = False):
                assert decode_unicode is False
                return iter(ndjson_lines)

        def fake_post(url, headers=None, json=None, timeout=None, stream=False):
            calls.append({"url": url, "json": dict(json), "stream": stream})
            if len(calls) == 1:
                return SimpleNamespace(status_code=400, text="unknown field: think", json=lambda: {})
            return _NdjsonResp()

        streamed: list[tuple[int, str]] = []
        res = translate_paragraphs_batch(
            [{"id": 7, "raw_text": "ルカは毛布にくるまった。"}],
            [],
            provider="ollama",
            base_url="http://localhost:11434/v1/",
            model="qwen3:8b",
            stream=True,
            on_paragraph=lambda pid, txt: streamed.append((pid, txt)),
            http_post=fake_post,
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["url"], "http://localhost:11434/api/chat")
        self.assertFalse(calls[0]["json"]["think"])
        self.assertEqual(calls[0]["json"]["options"]["num_ctx"], 8192)
        self.assertNotIn("think", calls[1]["json"])
        self.assertEqual(res.translations[7], "Đột nhiên, Luka cựa mình thức dậy.")
        self.assertEqual(streamed, [(7, "Đột nhiên, Luka cựa mình thức dậy.")])
        self.assertEqual(res.input_tokens, 140)
        self.assertEqual(res.output_tokens, 22)

    def test_ollama_translategemma_uses_raw_prompt_and_strips_source_echo(self) -> None:
        self.assertEqual(
            _strip_source_echo("「おはよう」\nChào buổi sáng.", "「おはよう」"),
            "Chào buổi sáng.",
        )

        calls: list[dict] = []

        def fake_post(url, headers=None, json=None, timeout=None, stream=False):
            calls.append({"url": url, "json": dict(json)})
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "message": {"role": "assistant", "content": "「おはよう」\nChào buổi sáng."},
                    "prompt_eval_count": 50,
                    "eval_count": 10,
                },
            )

        res = translate_paragraphs_batch(
            [{"id": 1, "raw_text": "「おはよう」"}],
            [],
            provider="ollama",
            model="translategemma:4b",
            stream=False,
            http_post=fake_post,
        )
        self.assertEqual(calls[0]["url"], "http://127.0.0.1:11434/api/chat")
        self.assertEqual(len(calls[0]["json"]["messages"]), 1)
        self.assertIn("Please translate the following Japanese text into Vietnamese:\n\n\n「おはよう」", calls[0]["json"]["messages"][0]["content"])
        self.assertEqual(res.translations[1], "Chào buổi sáng.")

        with self.assertRaisesRegex(ValueError, "lặp lại nguyên văn tiếng Nhật"):
            translate_paragraphs_batch(
                [{"id": 2, "raw_text": "「おはよう」"}],
                [],
                provider="ollama",
                model="translategemma:4b",
                stream=False,
                http_post=lambda *_args, **_kwargs: SimpleNamespace(
                    status_code=200,
                    text="",
                    json=lambda: {"message": {"content": "「おはよう」\n「おはよう」"}},
                ),
            )

    def test_rejects_chinese_leak_and_skips_poisoned_context(self) -> None:
        self.assertTrue(_has_cjk_leak("「為什麼佔領了我的床？」"))
        self.assertTrue(_has_cjk_leak("卢卡抱着被子，揉着眼睛，显得十分困倦。"))
        self.assertTrue(_has_cjk_leak("trên má có dấu vết枕头的痕迹。"))
        self.assertFalse(_has_cjk_leak("「Sao cậu lại chiếm giường của tôi thế?」"))
        self.assertFalse(_has_cjk_leak("Nghe thấy danh hiệu 「勇者」, cả lớp im phăng phắc."))

        captured_prompts: list[str] = []
        emitted: list[tuple[int, str]] = []

        def leak_post(url, headers=None, json=None, timeout=None, stream=False):
            captured_prompts.append(json["messages"][-1]["content"])
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "message": {
                        "content": "<<<1>>>\n「Vâng」\n<<<2>>>\n「為什麼佔領了我的床？」",
                    }
                },
            )

        with self.assertRaisesRegex(ValueError, "tiếng Trung/tiếng Nhật"):
            translate_paragraphs_batch(
                [
                    {"id": 5, "raw_text": "「はい」"},
                    {"id": 6, "raw_text": "「どうして僕のベッドを占領している？」"},
                ],
                [],
                context_paragraphs=[
                    {"raw_text": "「おはよう」", "translated_text": "「Chào buổi sáng」"},
                    {"raw_text": "ルカは眠そうだ。", "translated_text": "卢卡看起来很困。"},
                ],
                provider="ollama",
                model="qwen2.5:7b",
                stream=False,
                on_paragraph=lambda pid, txt: emitted.append((pid, txt)),
                http_post=leak_post,
            )

        # Valid Vietnamese #5 emitted cleanly; leaked Chinese #6 was NOT emitted/saved.
        self.assertEqual(emitted, [(5, "「Vâng」")])
        # Poisoned Chinese context was excluded from prompt while valid Vietnamese context remained.
        self.assertIn("Chào buổi sáng", captured_prompts[0])
        self.assertNotIn("卢卡看起来很困", captured_prompts[0])

    def test_auto_retries_cjk_leak_and_recovers_cleanly(self) -> None:
        calls: list[str] = []
        emitted: list[tuple[int, str]] = []

        def flaky_cjk_post(url, headers=None, json=None, timeout=None, stream=False):
            calls.append(json["messages"][-1]["content"])
            if len(calls) == 1:
                content = "<<<1>>>\n「Vâng」\n<<<2>>>\n「……明天开始认真」"
            else:
                content = "<<<2>>>\n「……Từ mai mình sẽ nghiêm túc.」"
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {"message": {"content": content}, "prompt_eval_count": 30, "eval_count": 10},
            )

        res = translate_paragraphs_batch(
            [
                {"id": 10, "para_order": 3, "raw_text": "「はい」"},
                {"id": 11, "para_order": 4, "raw_text": "「……明日から本気出す」"},
            ],
            [],
            provider="ollama",
            model="qwen2.5:7b",
            stream=False,
            on_paragraph=lambda pid, txt: emitted.append((pid, txt)),
            http_post=flaky_cjk_post,
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(res.translations[10], "「Vâng」")
        self.assertEqual(res.translations[11], "「……Từ mai mình sẽ nghiêm túc.」")
        self.assertEqual(dict(emitted)[11], "「……Từ mai mình sẽ nghiêm túc.」")

    def test_extract_glossary_flattens_dict_character_sheet(self) -> None:
        extracted = extract_glossary_with_ai(
            [{"raw_text": "「ルカ、おはよう」", "translated_text": "「Ruka, chào buổi sáng」"}],
            provider="ollama",
            model="qwen2.5:7b",
            http_post=lambda *_args, **_kwargs: SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "message": {
                        "content": json.dumps(
                            {
                                "terms": [{"term_jp": "ルカ", "term_vi": "Ruka", "category": "character", "note": ""}],
                                "character_sheet": {"Amamiya Minato": {"xưng": "tôi"}, "Hoshino Ruka": "xưng tôi/cô"},
                            }
                        )
                    }
                },
            ),
        )
        self.assertIn("- Amamiya Minato: xưng: tôi", extracted["character_sheet"])
        self.assertIn("- Hoshino Ruka: xưng tôi/cô", extracted["character_sheet"])
        self.assertNotIn("{", extracted["character_sheet"])

    def test_normalize_dialogue_quotes_and_foreign_audit(self) -> None:
        self.assertEqual(
            normalize_dialogue_quotes("'Có chứ.'", "「あります」", quote_style="jp"),
            "「Có chứ.」",
        )
        self.assertEqual(
            normalize_dialogue_quotes("「 Khoan đã! 」", "「待って！」", quote_style="vi"),
            '"Khoan đã!"',
        )
        self.assertEqual(
            normalize_dialogue_quotes(
                "Cô phản đối: «Ánh sáng quá mạnh», rồi nhắm mắt.",
                "彼女は「まぶしい」と抗議した。",
                quote_style="jp",
            ),
            "Cô phản đối: 「Ánh sáng quá mạnh」, rồi nhắm mắt.",
        )

        # Foreign leak & Glossary mismatch detection
        self.assertEqual(find_foreign_word_leaks("「Văn hóa siesta sao」"), ["siesta"])
        self.assertEqual(find_foreign_word_leaks("Hoshino Ruka và Amamiya Minato đi học."), [])

        glossary = [{"term_jp": "ルカ", "term_vi": "Ruka", "note": ""}]
        issues = audit_translation_issues(
            "ルカは毛布にくるまった。",
            "Lucy quấn chăn vào người.",
            glossary,
            quote_style="jp",
        )
        self.assertTrue(any("Ruka" in i for i in issues))

        quote_issues = audit_translation_issues(
            "「はい」",
            "'Vâng'",
            glossary,
            quote_style="jp",
        )
        self.assertTrue(any("ngoặc thoại" in i for i in quote_issues))

    def test_translate_normalizes_quotes_and_auto_retries_foreign_leak(self) -> None:
        calls: list[str] = []

        def fake_post(url, headers=None, json=None, timeout=None, stream=False):
            prompt_text = json["messages"][-1]["content"]
            calls.append(prompt_text)
            if len(calls) == 1:
                content = "<<<1>>>\n'Có chứ.'\n<<<2>>>\n'Người tương lai cũng có văn hóa siesta sao?'"
            else:
                content = "<<<2>>>\n'Người tương lai cũng có văn hóa ngủ nướng sao?'"
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "message": {"content": content},
                    "prompt_eval_count": 40,
                    "eval_count": 15,
                },
            )

        emitted: list[tuple[int, str]] = []
        res = translate_paragraphs_batch(
            [
                {"id": 1, "raw_text": "「はい」"},
                {"id": 2, "raw_text": "「未来人にも二度寝の文化があるんだな」"},
            ],
            [],
            provider="ollama",
            model="qwen2.5:7b",
            quote_style="jp",
            stream=False,
            on_paragraph=lambda pid, txt: emitted.append((pid, txt)),
            http_post=fake_post,
        )
        self.assertEqual(len(calls), 2)
        self.assertIn("siesta", calls[1])
        self.assertEqual(res.translations[1], "「Có chứ.」")
        self.assertEqual(res.translations[2], "「Người tương lai cũng có văn hóa ngủ nướng sao?」")
        self.assertEqual(dict(emitted)[2], "「Người tương lai cũng có văn hóa ngủ nướng sao?」")

    def test_detect_katakana_and_extract_glossary_with_ai(self) -> None:
        paras = [
            {"raw_text": "星野ルカは笑った。", "translated_text": "Hoshino Ruka mỉm cười."},
            {"raw_text": "「ルカ、おはよう」", "translated_text": "「Ruka, chào buổi sáng」"},
        ]
        missing = detect_unregistered_katakana(paras, [], min_count=2)
        self.assertEqual(missing, [("ルカ", 2)])
        self.assertEqual(detect_unregistered_katakana(paras, [{"term_jp": "ルカ"}], min_count=2), [])

        extracted = extract_glossary_with_ai(
            paras,
            provider="ollama",
            model="qwen2.5:7b",
            http_post=lambda *_args, **_kwargs: SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "message": {
                        "content": json.dumps(
                            {
                                "terms": [
                                    {"term_jp": "星野ルカ", "term_vi": "Hoshino Ruka", "category": "character", "note": "Nữ chính"},
                                    {"term_jp": "ルカ", "term_vi": "Ruka", "category": "character", "note": "Tên gọi"},
                                ],
                                "character_sheet": "- Ruka: nữ chính, xưng tôi/em.",
                            }
                        )
                    },
                    "prompt_eval_count": 70,
                    "eval_count": 30,
                },
            ),
        )
        self.assertEqual(len(extracted["terms"]), 2)
        self.assertEqual(extracted["terms"][1]["term_vi"], "Ruka")
        self.assertIn("Ruka", extracted["character_sheet"])

    def test_translate_image_text_across_providers_and_no_text_case(self) -> None:
        tiny_png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc`\x00\x00"
            b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
        )

        # 1. Gemini Vision (mocked client) returning extracted text + quote normalization
        gemini_calls: list[dict] = []

        class _VisionModels:
            def generate_content(self, **kwargs):
                gemini_calls.append(kwargs)
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "has_text": True,
                            "extracted_jp": "「おはよう、湊」 / 青葉高校",
                            "caption_vi": "Bảng hiệu: 'Trường Cao trung Aoba' · Thoại: 'Chào buổi sáng, Minato'",
                        }
                    ),
                    usage_metadata=SimpleNamespace(prompt_token_count=200, candidates_token_count=35),
                )

        res_gem = translate_image_text(
            tiny_png,
            filename="illust01.png",
            glossary_terms=[{"term_jp": "湊", "term_vi": "Minato", "note": ""}],
            quote_style="jp",
            provider="gemini",
            client=SimpleNamespace(models=_VisionModels()),
        )
        self.assertTrue(res_gem["has_text"])
        self.assertEqual(res_gem["extracted_jp"], "「おはよう、湊」 / 青葉高校")
        self.assertEqual(
            res_gem["caption_vi"],
            "Bảng hiệu: 「Trường Cao trung Aoba」 · Thoại: 「Chào buổi sáng, Minato」",
        )
        self.assertIsInstance(gemini_calls[0]["contents"], list)
        self.assertEqual(len(gemini_calls[0]["contents"]), 2)

        # 2. Ollama Vision: sends `images: [base64]`, handles `has_text=False`, and explains non-vision models
        ollama_calls: list[dict] = []

        def ollama_no_text_post(url, headers=None, json=None, timeout=None, stream=False):
            ollama_calls.append(dict(json))
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "message": {"content": '{"has_text": false, "extracted_jp": "", "caption_vi": ""}'},
                    "prompt_eval_count": 90,
                    "eval_count": 12,
                },
            )

        res_ol = translate_image_text(
            tiny_png,
            provider="ollama",
            model="translategemma:4b",
            http_post=ollama_no_text_post,
        )
        self.assertFalse(res_ol["has_text"])
        self.assertEqual(res_ol["caption_vi"], "")
        self.assertEqual(len(ollama_calls[0]["messages"][-1]["images"]), 1)

        with self.assertRaisesRegex(RuntimeError, "không hỗ trợ đọc ảnh"):
            translate_image_text(
                tiny_png,
                provider="ollama",
                model="qwen2.5:7b",
                http_post=lambda *_a, **_kw: SimpleNamespace(
                    status_code=400,
                    text="this model does not support images / vision",
                    json=lambda: {},
                ),
            )

        # 3. OpenAI Vision: sends multipart `image_url`
        openai_calls: list[dict] = []

        def openai_post(url, headers=None, json=None, timeout=None, stream=False):
            openai_calls.append(dict(json))
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "choices": [
                        {
                            "message": {
                                "content": '{"has_text": true, "extracted_jp": "注意", "caption_vi": "Biển báo: Chú ý"}'
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 110, "completion_tokens": 14},
                },
            )

        res_oa = translate_image_text(
            tiny_png,
            filename="sign.png",
            provider="openai",
            api_key="sk-test",
            http_post=openai_post,
        )
        self.assertTrue(res_oa["has_text"])
        self.assertEqual(res_oa["caption_vi"], "Biển báo: Chú ý")
        content_parts = openai_calls[0]["messages"][-1]["content"]
        self.assertEqual(content_parts[1]["type"], "image_url")
        self.assertTrue(content_parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_ollama_vision_auto_fallback_and_single_cjk_retry(self) -> None:
        tiny_png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc`\x00\x00"
            b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        chat_calls: list[dict] = []

        def fake_get(url, timeout=None):
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {"models": [{"name": "qwen2.5:7b"}, {"name": "translategemma:4b"}]},
            )

        def fake_post(url, headers=None, json=None, timeout=None, stream=False):
            if url.endswith("/api/show"):
                model_q = (json or {}).get("model")
                caps = ["completion", "vision"] if model_q == "translategemma:4b" else ["completion"]
                return SimpleNamespace(status_code=200, text="", json=lambda: {"capabilities": caps})

            chat_calls.append(dict(json or {}))
            if len(chat_calls) == 1:
                # First answer leaks a single untranslated kanji inside `caption_vi`.
                return SimpleNamespace(
                    status_code=200,
                    text="",
                    json=lambda: {
                        "message": {"content": '{"has_text": true, "extracted_jp": "房", "caption_vi": "Bảng hiệu: \'房\'"}'},
                        "prompt_eval_count": 50,
                        "eval_count": 10,
                    },
                )
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "message": {"content": '{"has_text": true, "extracted_jp": "房", "caption_vi": "Bảng hiệu: Phòng"}'},
                    "prompt_eval_count": 60,
                    "eval_count": 12,
                },
            )

        res = translate_image_text(
            tiny_png,
            provider="ollama",
            model="qwen2.5:7b",
            http_get=fake_get,
            http_post=fake_post,
        )
        self.assertEqual(res["model"], "translategemma:4b")
        self.assertEqual(res["fallback_from_model"], "qwen2.5:7b")
        self.assertEqual(res["caption_vi"], "Bảng hiệu: Phòng")
        self.assertEqual(len(chat_calls), 2)
        self.assertEqual(chat_calls[0]["model"], "translategemma:4b")

    def test_detect_toc_titles_from_images_scans_until_toc_found(self) -> None:
        tiny_png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc`\x00\x00"
            b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        responses = [
            '{"is_toc": false, "titles": []}',
            '{"is_toc": true, "titles": ["序章 4p", "第1章 …… 12", "Ae game thủ bắt đầu hành trình 40p"]}',
            '{"is_toc": true, "titles": ["Should not be scanned"]}',
        ]
        idx = 0

        class _SeqModels:
            def generate_content(self, **_kwargs):
                nonlocal idx
                payload = responses[idx]
                idx += 1
                return SimpleNamespace(
                    text=payload,
                    usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20),
                )

        res = detect_toc_titles_from_images(
            [("cover.png", tiny_png), ("toc.png", tiny_png), ("extra.png", tiny_png)],
            provider="gemini",
            client=SimpleNamespace(models=_SeqModels()),
        )
        self.assertTrue(res["found"])
        self.assertEqual(res["matched_filename"], "toc.png")
        self.assertEqual(res["scanned_count"], 2)
        self.assertEqual(res["titles"], ["序章", "第1章", "Ae game thủ bắt đầu hành trình"])

    def test_prompt_lookahead_style_examples_polish_and_api_priority(self) -> None:
        prompt = build_translation_prompt(
            [("1", "「行こう、葵」")],
            [{"term_jp": "葵", "term_vi": "Aoi", "note": ""}],
            [("おはよう", "Chào buổi sáng")],
            character_sheet="Minato gọi Aoi là cậu.",
            style_examples="JP: 走った。\nVI: Cậu lao đi.",
            scene_context="Đang chạy vội tới sân ga.",
            lookahead_texts=["「遅れるぞ！」"],
        )
        self.assertIn("Cậu lao đi.", prompt)
        self.assertIn("Đang chạy vội tới sân ga.", prompt)
        self.assertIn("「遅れるぞ！」", prompt)

        captured_prompts: list[str] = []

        class _PolishModels:
            def generate_content(self, **kwargs):
                captured_prompts.append(str(kwargs.get("contents", "")))
                return SimpleNamespace(
                    text="<<<1>>>\n[Nháp VI]: Ngước nhìn trời xanh, lòng chợt nhẹ bẫng.\n<<<2>>>\n「Đi nào, Aoi!」",
                    usage_metadata=SimpleNamespace(prompt_token_count=150, candidates_token_count=40),
                )

        polished = polish_paragraphs_batch(
            [
                {"id": 10, "para_order": 1, "raw_text": "空を見上げた。", "translated_text": "Tôi đã nhìn lên bầu trời."},
                {"id": 11, "para_order": 2, "raw_text": "「行くぞ、葵！」", "translated_text": "'Đi thôi, Aoi!'"},
                {"id": 12, "para_order": 3, "raw_text": "[IMAGE: p01.jpg]", "translated_text": "[IMAGE: p01.jpg]"},
            ],
            [{"term_jp": "葵", "term_vi": "Aoi", "note": ""}],
            lookahead_paragraphs=[{"raw_text": "鐘が鳴った。"}],
            style_examples="JP: 走った。\nVI: Cậu lao đi.",
            scene_context="Sân trường sau giờ học.",
            quote_style="jp",
            provider="gemini",
            client=SimpleNamespace(models=_PolishModels()),
        )
        self.assertEqual(polished.translations[10], "Ngước nhìn trời xanh, lòng chợt nhẹ bẫng.")
        self.assertEqual(polished.translations[11], "「Đi nào, Aoi!」")
        self.assertNotIn(12, polished.translations)
        self.assertIn("Cậu lao đi.", captured_prompts[0])
        self.assertIn("Sân trường sau giờ học.", captured_prompts[0])
        self.assertIn("鐘が鳴った。", captured_prompts[0])

        # API priority routing tests (prefer API key when entered, else fallback to Ollama)
        routed = select_preferred_ai_target(
            "ollama",
            "qwen2.5:7b",
            "http://localhost:11434",
            explicit_keys={"gemini": "AIza-fake-key"},
            prefer_api=True,
            check_env=False,
        )
        self.assertEqual(routed["provider"], "gemini")
        self.assertEqual(routed["api_key"], "AIza-fake-key")
        self.assertTrue(routed["priority_routed"])

        forced_local = select_preferred_ai_target(
            "ollama",
            "qwen2.5:7b",
            "http://localhost:11434",
            explicit_keys={"gemini": "AIza-fake-key"},
            prefer_api=False,
            check_env=False,
        )
        self.assertEqual(forced_local["provider"], "ollama")
        self.assertFalse(forced_local["priority_routed"])

        no_key_local = select_preferred_ai_target(
            "ollama",
            "qwen2.5:7b",
            "http://localhost:11434",
            explicit_keys={},
            prefer_api=True,
            check_env=False,
        )
        self.assertEqual(no_key_local["provider"], "ollama")

    def test_live_dotenv_reloading_and_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "GEMINI_API_KEY=dotenv-gem-1\nCUSTOM_AI_BASE_URL=https://custom.example/v1/\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(resolve_api_key(dotenv_path=env_path), "dotenv-gem-1")
                self.assertEqual(
                    resolve_base_url(provider="openai_compatible", dotenv_path=env_path),
                    "https://custom.example/v1",
                )
                self.assertEqual(
                    get_configured_api_keys(dotenv_path=env_path),
                    {"gemini": "dotenv-gem-1", "openai": "", "openai_compatible": ""},
                )
                # Ensure reading `.env` did not mutate `os.environ`.
                self.assertNotIn("GEMINI_API_KEY", os.environ)

                # Live reload when user saves changes to `.env` on disk.
                env_path.write_text(
                    "GEMINI_API_KEY=dotenv-gem-2\nOPENAI_API_KEY=dotenv-oa-2\n",
                    encoding="utf-8",
                )
                self.assertEqual(resolve_optional_api_key(provider="gemini", dotenv_path=env_path), "dotenv-gem-2")
                self.assertEqual(resolve_optional_api_key(provider="openai", dotenv_path=env_path), "dotenv-oa-2")
                routed = select_preferred_ai_target("ollama", prefer_api=True, dotenv_path=env_path)
                self.assertEqual(routed["provider"], "gemini")
                self.assertEqual(routed["api_key"], "dotenv-gem-2")
                self.assertTrue(routed["priority_routed"])

            with patch.dict(os.environ, {"GEMINI_API_KEY": "os-env-gem"}, clear=True):
                self.assertEqual(resolve_api_key(dotenv_path=env_path), "os-env-gem")
                self.assertEqual(resolve_api_key("ui-explicit", dotenv_path=env_path), "ui-explicit")

    def test_vision_repairs_truncated_json_and_uses_text_model_on_cjk_leak(self) -> None:
        tiny_png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc`\x00\x00"
            b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        # Case 1: Truncated JSON on both calls (missing closing `"}`) recovers cleanly.
        truncated_calls: list[str] = []

        def fake_post_truncated(url, headers=None, json=None, timeout=None, stream=False):
            if url.endswith("/api/show"):
                return SimpleNamespace(status_code=200, text="", json=lambda: {"capabilities": ["completion", "vision"]})
            truncated_calls.append(str((json or {}).get("model", "")))
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "message": {
                        "content": '{"has_text": true, "extracted_jp": "超かぐや姫！", "caption_vi": "Bìa sách: Siêu Công chúa Kaguya!'
                    },
                    "prompt_eval_count": 30,
                    "eval_count": 20,
                },
            )

        res_trunc = translate_image_text(
            tiny_png,
            provider="ollama",
            model="qwen2.5vl:7b",
            http_post=fake_post_truncated,
        )
        self.assertTrue(res_trunc["has_text"])
        self.assertEqual(res_trunc["caption_vi"], "Bìa sách: Siêu Công chúa Kaguya!")
        self.assertEqual(len(truncated_calls), 2)

        # Case 2: Vision fallback model leaks Kanji twice, then text model (`qwen2.5:7b`) translates cleanly.
        models_called: list[str] = []

        def fake_get(_url, timeout=None):
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {"models": [{"name": "qwen2.5:7b"}, {"name": "translategemma:4b"}]},
            )

        def fake_post_cjk(url, headers=None, json=None, timeout=None, stream=False):
            if url.endswith("/api/show"):
                caps = ["completion", "vision"] if (json or {}).get("model") == "translategemma:4b" else ["completion"]
                return SimpleNamespace(status_code=200, text="", json=lambda: {"capabilities": caps})
            model_used = str((json or {}).get("model", ""))
            models_called.append(model_used)
            if model_used == "translategemma:4b":
                return SimpleNamespace(
                    status_code=200,
                    text="",
                    json=lambda: {
                        "message": {"content": '{"has_text": true, "extracted_jp": "超かぐや姫！", "caption_vi": "Bìa: 超かぐや姫！"}'},
                        "prompt_eval_count": 40,
                        "eval_count": 12,
                    },
                )
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "message": {"content": "<<<1>>>\nSiêu Công chúa Kaguya!"},
                    "prompt_eval_count": 25,
                    "eval_count": 10,
                },
            )

        res_cjk = translate_image_text(
            tiny_png,
            provider="ollama",
            model="qwen2.5:7b",
            http_get=fake_get,
            http_post=fake_post_cjk,
        )
        self.assertTrue(res_cjk["has_text"])
        self.assertEqual(res_cjk["extracted_jp"], "超かぐや姫！")
        self.assertEqual(res_cjk["caption_vi"], "Siêu Công chúa Kaguya!")
        self.assertEqual(models_called, ["translategemma:4b", "translategemma:4b", "qwen2.5:7b"])

    def test_gemini_504_falls_back_to_25_flash_and_resizes_large_image(self) -> None:
        import io
        from PIL import Image
        from core.ai_helper import _prepare_vision_image_payload

        buf = io.BytesIO()
        Image.new("RGB", (2000, 3000), color=(40, 80, 120)).save(buf, format="PNG")
        big_png = buf.getvalue()
        resized_bytes, resized_mime = _prepare_vision_image_payload(big_png, "image/png", max_dim=1280)
        self.assertEqual(resized_mime, "image/jpeg")
        with Image.open(io.BytesIO(resized_bytes)) as out_im:
            self.assertLessEqual(max(out_im.size), 1280)

        seen: list[tuple[str, object]] = []

        class _FallbackModels:
            def generate_content(self, **kwargs):
                m = str(kwargs["model"])
                cfg = kwargs["config"]
                tcfg = getattr(cfg, "thinking_config", None)
                seen.append((m, (getattr(tcfg, "thinking_level", None), getattr(tcfg, "thinking_budget", None))))
                if m == "gemini-3.8-flash":
                    raise RuntimeError("504 DEADLINE_EXCEEDED")
                return SimpleNamespace(
                    text='{"has_text": true, "extracted_jp": "超かぐや姫！", "caption_vi": "Siêu Công chúa Kaguya!"}',
                    usage_metadata=SimpleNamespace(prompt_token_count=90, candidates_token_count=15),
                )

        res = translate_image_text(
            big_png,
            filename="cover.png",
            provider="gemini",
            model="gemini-3.8-flash",
            thinking_level="low",
            client=SimpleNamespace(models=_FallbackModels()),
        )
        self.assertEqual(res["model"], "gemini-2.5-flash")
        self.assertEqual(res["caption_vi"], "Siêu Công chúa Kaguya!")
        self.assertEqual(seen[0][0], "gemini-3.8-flash")
        self.assertEqual(seen[1][0], "gemini-2.5-flash")
        self.assertEqual(seen[1][1], (None, 0))

    def test_chapter_title_cjk_leak_retries_cleanly_and_uses_heading_fallback(self) -> None:
        # Case 1: Mixed batch succeeds when chapter_title CJK leak recovers on retry.
        call_texts = [
            "<<<chapter_title>>>\n口絵・目次\n<<<1>>>\nXin chào.",
            "<<<chapter_title>>>\nMinh họa màu · Mục lục",
        ]
        emitted_titles: list[str] = []

        class _RetryTitleModels:
            def __init__(self) -> None:
                self.i = 0

            def generate_content(self, **_kwargs):
                txt = call_texts[self.i]
                self.i += 1
                return SimpleNamespace(
                    text=txt,
                    usage_metadata=SimpleNamespace(prompt_token_count=20, candidates_token_count=10),
                )

        res = translate_paragraphs_batch(
            [{"id": 1, "raw_text": "こんにちは。"}],
            [],
            chapter_title_jp="口絵・目次",
            on_chapter_title=lambda t: emitted_titles.append(t),
            client=SimpleNamespace(models=_RetryTitleModels()),
        )
        self.assertEqual(res.chapter_title_vi, "Minh họa màu · Mục lục")
        self.assertEqual(res.translations[1], "Xin chào.")
        self.assertEqual(emitted_titles, ["Minh họa màu · Mục lục"])

        # Case 2: translate_titles_batch retries CJK-leaked `口絵・目次` and recovers via standard heading map if needed.
        class _AlwaysCjkModels:
            def generate_content(self, **_kwargs):
                return SimpleNamespace(
                    text='{"ch_1": "口絵・目次"}',
                    usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5),
                )

        res_title = translate_titles_batch(
            [("ch_1", "口絵・目次")],
            [],
            client=SimpleNamespace(models=_AlwaysCjkModels()),
        )
        self.assertEqual(res_title.translations["ch_1"], "Minh họa màu · Mục lục")

    def test_custom_ai_model_endpoint_normalization_and_html_502_retry(self) -> None:
        from core.ai_helper import _normalize_openai_endpoint, resolve_model_name

        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "CUSTOM_AI_API_KEY=sk-tsr-demo\n"
                "CUSTOM_AI_BASE_URL=https://proxy.example\n"
                "CUSTOM_AI_MODEL=gpt-6.2-sol\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(resolve_model_name(provider="openai_compatible", dotenv_path=env_path), "gpt-6.2-sol")
                target = select_preferred_ai_target("ollama", prefer_api=True, dotenv_path=env_path)
                self.assertEqual(target["provider"], "openai_compatible")
                self.assertEqual(target["model"], "gpt-6.2-sol")
                self.assertEqual(target["base_url"], "https://proxy.example")

        self.assertEqual(
            _normalize_openai_endpoint("https://proxy.example", provider="openai_compatible"),
            "https://proxy.example/v1/chat/completions",
        )
        self.assertEqual(
            _normalize_openai_endpoint("https://proxy.example/v1/chat/completions", provider="openai_compatible"),
            "https://proxy.example/v1/chat/completions",
        )

        # Transient 502 HTML page retries once cleanly; repeated 502 surfaces concise HTML <title> + model + URL.
        seen_urls: list[str] = []

        def fake_502_then_ok(url, headers=None, json=None, timeout=None, stream=False):
            seen_urls.append(url)
            if len(seen_urls) == 1:
                return SimpleNamespace(
                    status_code=502,
                    text="<!DOCTYPE html><html><head><title>proxy.example | 502: Bad gateway</title></head></html>",
                    json=lambda: {},
                )
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "choices": [{"message": {"content": '{"1": "Đã dịch thành công"}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6},
                },
            )

        with patch("core.ai_helper.time.sleep"):
            ok_res = translate_paragraphs_batch(
                [{"id": 1, "raw_text": "テスト"}],
                [],
                provider="openai_compatible",
                api_key="sk-tsr-demo",
                base_url="https://proxy.example",
                model="gpt-6.2-sol",
                stream=False,
                http_post=fake_502_then_ok,
            )
        self.assertEqual(len(seen_urls), 2)
        self.assertEqual(seen_urls[0], "https://proxy.example/v1/chat/completions")
        self.assertEqual(ok_res.translations[1], "Đã dịch thành công")

        def always_502(url, headers=None, json=None, timeout=None, stream=False):
            return SimpleNamespace(
                status_code=502,
                text="<!DOCTYPE html><!--[if lt IE 7]><head><title>tuansieure.online | 502: Bad gateway</title></head>",
                json=lambda: {},
            )

        with patch("core.ai_helper.time.sleep"):
            with self.assertRaises(RuntimeError) as ctx:
                translate_paragraphs_batch(
                    [{"id": 1, "raw_text": "テスト"}],
                    [],
                    provider="openai_compatible",
                    api_key="sk-tsr-demo",
                    base_url="https://tuansieure.online/v1",
                    model="gpt-6.2-sol",
                    stream=False,
                    http_post=always_502,
                )
        err_msg = str(ctx.exception)
        self.assertIn("502: Bad gateway", err_msg)
        self.assertIn("model=gpt-6.2-sol", err_msg)
        self.assertIn("https://tuansieure.online/v1/chat/completions", err_msg)
        self.assertNotIn("<!DOCTYPE html>", err_msg)

    def test_stream_parser_handles_split_angle_brackets_and_truncated_streams(self) -> None:
        from core.ai_helper import _TaggedStreamParser

        # 1. Splitting `<<<1>>>` and `<<<10>>>` across `<` | `<<` | `<10>` | `>>` must never bleed tags into text.
        keys = [str(i) for i in range(1, 11)]
        chunks = [
            "<<",
            "<1>>>\nĐoạn 1.<",
            "<",
            "<2>>>\nĐoạn 2.",
        ]
        for idx in range(3, 10):
            chunks.append(f"\n<<<{idx}>>>\nĐoạn {idx}.")
        chunks.extend(["\n\n<<", "<10", ">", ">>\n──Có một nữ sinh."])

        emitted_pairs: list[tuple[str, str]] = []
        parser = _TaggedStreamParser(keys, on_item=lambda k, v: emitted_pairs.append((k, v)))
        for ch in chunks:
            parser.feed(ch)
        parsed = parser.finish()
        self.assertEqual(parsed["1"], "Đoạn 1.")
        self.assertEqual(parsed["9"], "Đoạn 9.")
        self.assertEqual(parsed["10"], "──Có một nữ sinh.")
        self.assertEqual(dict(emitted_pairs)["9"], "Đoạn 9.")
        self.assertNotIn("<<<10>>>", dict(emitted_pairs)["9"])

        # 2. SSE stream dropped mid-sentence without [DONE]/finish_reason retries once cleanly instead of saving partial text.
        attempts = 0

        def drop_then_ok(url, headers=None, json=None, timeout=None, stream=False):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                lines = [
                    b'data: {"choices": [{"delta": {"content": "<<<1>>>\\nM\xe1\xbb\x9f m\xe1\xba\xaft ra, tr\xe1\xbb\x9di s\xe1\xbb\xa5"}}]}',
                ]
            else:
                lines = [
                    b'data: {"choices": [{"delta": {"content": "<<<1>>>\\nM\xe1\xbb\x9f m\xe1\xba\xaft ra, tr\xe1\xbb\x9di s\xe1\xba\xadp t\xe1\xbb\x91i."}}]}',
                    b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
                    b"data: [DONE]",
                ]
            return SimpleNamespace(status_code=200, text="", iter_lines=lambda decode_unicode=False: iter(lines))

        emitted_retry: list[tuple[int, str]] = []
        with patch("core.ai_helper.time.sleep"):
            res = translate_paragraphs_batch(
                [{"id": 19, "raw_text": "目を開けると、部屋は真っ暗だ。"}],
                [],
                provider="openai_compatible",
                api_key="sk-test",
                base_url="https://proxy.example",
                model="gpt-6-sol",
                stream=True,
                on_paragraph=lambda pid, txt: emitted_retry.append((pid, txt)),
                http_post=drop_then_ok,
            )
        self.assertEqual(attempts, 2)
        self.assertEqual(res.translations[19], "Mở mắt ra, trời sập tối.")
        self.assertEqual(emitted_retry, [(19, "Mở mắt ra, trời sập tối.")])

        # 3. `finish_reason=length` aborts before flushing partial text, while `FinishReason.STOP` enum succeeds.
        def length_cut(url, headers=None, json=None, timeout=None, stream=False):
            lines = [
                b'data: {"choices": [{"delta": {"content": "<<<1>>>\\nB\xe1\xbb\x8b c\xe1\xba\xaft"}}]}',
                b'data: {"choices": [{"delta": {}, "finish_reason": "length"}]}',
                b"data: [DONE]",
            ]
            return SimpleNamespace(status_code=200, text="", iter_lines=lambda decode_unicode=False: iter(lines))

        never_saved: list[tuple[int, str]] = []
        with self.assertRaisesRegex(RuntimeError, "finish_reason=length"):
            translate_paragraphs_batch(
                [{"id": 20, "raw_text": "テスト。"}],
                [],
                provider="openai_compatible",
                api_key="sk-test",
                base_url="https://proxy.example",
                model="gpt-6-sol",
                stream=True,
                on_paragraph=lambda pid, txt: never_saved.append((pid, txt)),
                http_post=length_cut,
            )
        self.assertEqual(never_saved, [])

        from google.genai import types

        class _EnumStopGemini:
            def generate_content_stream(self, **_kwargs):
                yield SimpleNamespace(
                    text="<<<1>>>\nHoàn chỉnh.",
                    candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
                    usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5),
                )

        res_gem = translate_paragraphs_batch(
            [{"id": 21, "raw_text": "完了。"}],
            [],
            provider="gemini",
            client=SimpleNamespace(models=_EnumStopGemini()),
        )
        self.assertEqual(res_gem.translations[21], "Hoàn chỉnh.")

    def test_extract_glossary_recovers_concatenated_json_and_proxy_sse_in_non_stream_mode(self) -> None:
        # 1. Proxy concatenates multiple chunk JSON objects on one line (would raise `Extra data` in `resp.json()`).
        chunk_body = (
            json.dumps({"id": "c1", "choices": [{"delta": {"role": "assistant", "content": ""}}]})
            + json.dumps({"choices": [{"delta": {"content": '{"terms": [{"term_jp": "ヤチヨ", '}}]})
            + json.dumps({"choices": [{"delta": {"content": '"term_vi": "Yachiyo", "category": "character", "note": ""}], "character_sheet": "- Yachiyo: xưng tôi."}'}}]})
            + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 50, "completion_tokens": 25}})
        ).encode("utf-8")

        def fake_concat_post(url, headers=None, json=None, timeout=None, stream=False):
            import json as _json

            def _bad_json():
                return _json.loads(chunk_body.decode("utf-8"))

            return SimpleNamespace(status_code=200, content=chunk_body, text=chunk_body.decode("utf-8"), json=_bad_json)

        res1 = extract_glossary_with_ai(
            [{"raw_text": "ヤチヨは笑った。", "translated_text": "Yachiyo mỉm cười."}],
            provider="openai_compatible",
            api_key="sk-test",
            base_url="https://proxy.example",
            model="gpt-6.3-astra",
            http_post=fake_concat_post,
        )
        self.assertEqual(res1["terms"][0]["term_vi"], "Yachiyo")
        self.assertIn("Yachiyo", res1["character_sheet"])
        self.assertEqual(res1["input_tokens"], 50)
        self.assertEqual(res1["output_tokens"], 25)

        # 2. Proxy returns SSE `data:` frames when `stream=False`, plus extra trailing prose after AI's JSON.
        sse_body = (
            'data: {"choices": [{"delta": {"content": "{\\"terms\\": [{\\"term_jp\\": \\"彩葉\\", \\"term_vi\\": \\"Iroha\\", \\"category\\": \\"character\\", \\"note\\": \\"\\"}], \\"character_sheet\\": \\"- Iroha: xưng tớ.\\"} trailing comment"}}]}\n'
            'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n'
            "data: [DONE]\n"
        ).encode("utf-8")

        def fake_sse_nonstream(url, headers=None, json=None, timeout=None, stream=False):
            import json as _json

            return SimpleNamespace(
                status_code=200,
                content=sse_body,
                text=sse_body.decode("utf-8"),
                json=lambda: _json.loads(sse_body.decode("utf-8")),
            )

        res2 = extract_glossary_with_ai(
            [{"raw_text": "彩葉は頷いた。", "translated_text": "Iroha gật đầu."}],
            provider="openai_compatible",
            api_key="sk-test",
            base_url="https://proxy.example",
            model="gpt-6.3-astra",
            http_post=fake_sse_nonstream,
        )
        self.assertEqual(res2["terms"][0]["term_vi"], "Iroha")
        self.assertIn("Iroha", res2["character_sheet"])

        # 3. HTTP 200 HTML error page or metadata+error object surfaces clear error instead of raw JSONDecodeError.
        html_body = b"<!DOCTYPE html><html><head><title>502 Proxy Error</title></head></html>"
        with self.assertRaisesRegex(RuntimeError, "502 Proxy Error"):
            extract_glossary_with_ai(
                [{"raw_text": "テスト。", "translated_text": "Thử nghiệm."}],
                provider="openai_compatible",
                api_key="sk-test",
                base_url="https://proxy.example",
                model="gpt-6.3-astra",
                http_post=lambda *_a, **_kw: SimpleNamespace(
                    status_code=200,
                    content=html_body,
                    text=html_body.decode("utf-8"),
                    json=lambda: json.loads(html_body.decode("utf-8")),
                ),
            )

    def test_ask_translation_assistant_across_providers_with_context(self) -> None:
        from core.ai_helper import ask_translation_assistant

        with self.assertRaisesRegex(ValueError, "câu hỏi"):
            ask_translation_assistant("   ")

        # 1. Ollama native keeps assistant system instruction and strips <think> blocks.
        ollama_calls: list[dict] = []

        def fake_ollama(url, headers=None, json=None, timeout=None, stream=False):
            ollama_calls.append(dict(json or {}))
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "message": {"role": "assistant", "content": "<think>suy nghĩ</think>Nên dịch là: 'Này, đợi tớ với!'"},
                    "prompt_eval_count": 65,
                    "eval_count": 18,
                },
            )

        res_ol = ask_translation_assistant(
            "Câu đoạn #19 xưng hô sao cho mượt?",
            history=[{"role": "user", "content": "Aoi gọi Minato là gì?"}, {"role": "assistant", "content": "Gọi là 'tớ - cậu'."}],
            series_title="Công chúa vũ trụ: Kaguya!",
            chapter_title="#2 · Gặp gỡ",
            character_sheet="- Aoi: xưng 'tớ', gọi Minato là 'cậu'.",
            glossary_terms=[
                {"term_jp": "葵", "term_vi": "Aoi", "note": "Nữ chính"},
                {"term_jp": "魔王", "term_vi": "Ma Vương", "note": "Không xuất hiện"},
            ],
            context_paragraphs=[
                {"para_order": 1, "raw_text": "[IMAGE: cover.jpg]", "translated_text": "[IMAGE: cover.jpg]"},
                {"para_order": 19, "raw_text": "「ちょっと、葵！」", "translated_text": ""},
            ],
            active_page="✍️ Dịch Song Ngữ",
            app_ai_label="Ollama (qwen2.5:7b)",
            last_error="Lỗi API 502 trước đó",
            provider="ollama",
            model="qwen2.5:7b",
            http_post=fake_ollama,
        )
        self.assertEqual(res_ol["answer"], "Nên dịch là: 'Này, đợi tớ với!'")
        self.assertEqual(res_ol["input_tokens"], 65)
        self.assertEqual(res_ol["output_tokens"], 18)
        self.assertEqual(len(ollama_calls[0]["messages"]), 2)
        self.assertEqual(ollama_calls[0]["messages"][0]["role"], "system")
        sent_user_prompt = ollama_calls[0]["messages"][1]["content"]
        self.assertIn("葵 => Aoi", sent_user_prompt)
        self.assertNotIn("魔王", sent_user_prompt)
        self.assertNotIn("cover.jpg", sent_user_prompt)
        self.assertIn("Đoạn #19", sent_user_prompt)
        self.assertIn("Lỗi API 502 trước đó", sent_user_prompt)

        # 2. Gemini client also answers free-form assistant questions cleanly.
        res_gem = ask_translation_assistant(
            "Sao Ollama báo không đọc được ảnh?",
            provider="gemini",
            model="gemini-3.8-flash",
            client=_FakeClient("Vì model văn bản không có Vision; hãy chọn Gemini hoặc tải `qwen2.5vl:7b`."),
        )
        self.assertIn("qwen2.5vl:7b", res_gem["answer"])

        # 3. OpenAI-compatible proxy returns plain text reply cleanly.
        res_oa = ask_translation_assistant(
            "Kiểm tra cấu trúc câu giúp tôi.",
            provider="openai_compatible",
            api_key="sk-test",
            base_url="https://proxy.example",
            model="gpt-6-sol",
            http_post=lambda *_a, **_kw: SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "choices": [{"message": {"content": "Cấu trúc nhấn mạnh tâm trạng ngạc nhiên."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 12},
                },
            ),
        )
        self.assertIn("tâm trạng ngạc nhiên", res_oa["answer"])

        # 4. Image-only or image + question triggers multimodal Vision across Ollama auto-fallback and OpenAI-compatible.
        tiny_png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc`\x00\x00"
            b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        ollama_img_calls: list[dict] = []

        def fake_img_get(_url, timeout=None):
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {"models": [{"name": "qwen2.5:7b"}, {"name": "qwen2.5vl:7b"}]},
            )

        def fake_img_post(url, headers=None, json=None, timeout=None, stream=False):
            if url.endswith("/api/show"):
                caps = ["completion", "vision"] if (json or {}).get("model") == "qwen2.5vl:7b" else ["completion"]
                return SimpleNamespace(status_code=200, text="", json=lambda: {"capabilities": caps})
            ollama_img_calls.append(dict(json or {}))
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "message": {"role": "assistant", "content": "Ảnh báo lỗi 502; hãy kiểm tra Base URL hoặc đổi model."},
                    "prompt_eval_count": 88,
                    "eval_count": 20,
                },
            )

        res_ol_img = ask_translation_assistant(
            "",
            image_source=tiny_png,
            image_filename="error_screen.png",
            provider="ollama",
            model="qwen2.5:7b",
            http_get=fake_img_get,
            http_post=fake_img_post,
        )
        self.assertEqual(res_ol_img["model"], "qwen2.5vl:7b")
        self.assertEqual(res_ol_img["fallback_from_model"], "qwen2.5:7b")
        self.assertIn("502", res_ol_img["answer"])
        self.assertEqual(len(ollama_img_calls[0]["messages"][-1]["images"]), 1)

        oa_img_calls: list[dict] = []

        def fake_oa_img(url, headers=None, json=None, timeout=None, stream=False):
            oa_img_calls.append(dict(json or {}))
            return SimpleNamespace(
                status_code=200,
                text="",
                json=lambda: {
                    "choices": [{"message": {"content": "Chữ trên ảnh là 'Biển báo nguy hiểm'."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 95, "completion_tokens": 15},
                },
            )

        res_oa_img = ask_translation_assistant(
            "Dịch giúp chữ trong ảnh này.",
            image_source=tiny_png,
            image_mime="image/png",
            image_filename="sign.png",
            provider="openai_compatible",
            api_key="sk-test",
            base_url="https://proxy.example",
            model="gpt-6.3-astra",
            http_post=fake_oa_img,
        )
        self.assertIn("Biển báo nguy hiểm", res_oa_img["answer"])
        user_parts = oa_img_calls[0]["messages"][-1]["content"]
        self.assertEqual(user_parts[1]["type"], "image_url")
        self.assertTrue(user_parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))


if __name__ == "__main__":
    unittest.main()
