"""Multi-provider AI draft translation helper for Japanese Light Novels.

Supports Google Gemini (`google-genai`), OpenAI / ChatGPT, and any
OpenAI-compatible endpoint (Ollama local, DeepSeek, OpenRouter, Groq, etc.)
through a single unified JSON translation pipeline.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import requests
from dotenv import load_dotenv

from core.glossary import find_terms_in_batch

DEFAULT_PROVIDER = "gemini"
DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_THINKING_LEVEL = "low"
DEFAULT_TIMEOUT_SECONDS = 120
THINKING_LEVELS = ("minimal", "low", "medium")
CHAPTER_TITLE_KEY = "chapter_title"

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_GEMINI_CLIENTS: dict[tuple[str, int], Any] = {}
_HTTP_SESSION: requests.Session | None = None

_SYSTEM_INSTRUCTION = (
    "Bạn là dịch giả Light Novel chuyên nghiệp từ tiếng Nhật sang tiếng Việt.\n"
    "Nguyên tắc bắt buộc:\n"
    "1. Dịch tự nhiên, giàu sắc thái văn học, giữ đúng giọng điệu nhân vật và văn phong Light Novel.\n"
    "2. Tuân thủ tuyệt đối bảng Glossary được cung cấp (tên nhân vật, địa danh, thuật ngữ, xưng hô).\n"
    "3. Giữ sự nhất quán đại từ nhân xưng và mạch truyện dựa trên phần ngữ cảnh ngay trước đó.\n"
    "4. Không bỏ sót ý, không tự ý thêm lời bình luận.\n"
    "5. Chỉ trả về một JSON object hợp lệ ánh xạ đúng từng key đầu vào sang chuỗi bản dịch tiếng Việt."
)


@dataclass(frozen=True)
class ProviderSpec:
    """Configuration metadata for an AI provider."""

    id: str
    label: str
    env_key: str
    default_model: str
    suggested_models: tuple[str, ...]
    default_base_url: str = ""
    requires_api_key: bool = True


PROVIDERS: dict[str, ProviderSpec] = {
    "gemini": ProviderSpec(
        id="gemini",
        label="Google Gemini",
        env_key="GEMINI_API_KEY",
        default_model="gemini-3.8-flash",
        suggested_models=("gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"),
    ),
    "openai": ProviderSpec(
        id="openai",
        label="OpenAI (ChatGPT)",
        env_key="OPENAI_API_KEY",
        default_model="gpt-4o-mini",
        suggested_models=("gpt-4o-mini", "gpt-4.1-mini", "gpt-6.2-sol", "gpt-6-luna"),
        default_base_url="https://api.openai.com/v1",
    ),
    "openai_compatible": ProviderSpec(
        id="openai_compatible",
        label="Tương thích OpenAI (Ollama / DeepSeek / OpenRouter)",
        env_key="CUSTOM_AI_API_KEY",
        default_model="qwen2.5:7b",
        suggested_models=("qwen2.5:7b", "deepseek-chat", "google/gemini-2.5-flash"),
        default_base_url="http://localhost:11434/v1",
        requires_api_key=False,
    ),
}


@dataclass(frozen=True)
class TranslationResult:
    """Structured output returned by `translate_paragraphs_batch`."""

    translations: dict[int, str]
    matched_glossary_count: int
    input_tokens: int
    output_tokens: int
    model: str
    chapter_title_vi: str | None = None
    provider: str = DEFAULT_PROVIDER


@dataclass(frozen=True)
class TitleTranslationResult:
    """Structured output returned by `translate_titles_batch`."""

    translations: dict[str, str]
    matched_glossary_count: int
    input_tokens: int
    output_tokens: int
    model: str
    provider: str = DEFAULT_PROVIDER


def get_provider_spec(provider: str) -> ProviderSpec:
    """Return `ProviderSpec` for `provider` or raise `ValueError`."""
    key = (provider or DEFAULT_PROVIDER).strip().lower()
    if key not in PROVIDERS:
        supported = ", ".join(PROVIDERS.keys())
        raise ValueError(f"Nhà cung cấp AI không hợp lệ: {provider!r} (hỗ trợ: {supported})")
    return PROVIDERS[key]


def resolve_api_key(explicit_key: str | None = None, *, provider: str = DEFAULT_PROVIDER) -> str:
    """Load API key from explicit input, environment, or `.env` for the chosen provider."""
    spec = get_provider_spec(provider)
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()

    load_dotenv(_PROJECT_ROOT / ".env", override=False)
    key = os.environ.get(spec.env_key, "").strip()
    if not key:
        if not spec.requires_api_key:
            return ""
        raise RuntimeError(
            f"Chưa có {spec.env_key} cho {spec.label}. "
            f"Hãy nhập API key ở thanh bên hoặc điền {spec.env_key} vào file .env."
        )
    return key


def resolve_base_url(explicit_url: str | None = None, *, provider: str = DEFAULT_PROVIDER) -> str:
    """Resolve OpenAI-compatible base URL from explicit input, `.env`, or provider default."""
    spec = get_provider_spec(provider)
    if explicit_url and explicit_url.strip():
        return explicit_url.strip().rstrip("/")
    if spec.id == "openai_compatible":
        load_dotenv(_PROJECT_ROOT / ".env", override=False)
        env_url = os.environ.get("CUSTOM_AI_BASE_URL", "").strip()
        if env_url:
            return env_url.rstrip("/")
    return spec.default_base_url.rstrip("/")


def _is_image_marker(text: str) -> bool:
    stripped = text.strip()
    return stripped.startswith("[IMAGE:") and stripped.endswith("]")


def build_translation_prompt(
    batch_items: Sequence[tuple[str, str]],
    matched_glossary: Sequence[Mapping[str, Any]],
    context_pairs: Sequence[tuple[str, str]] = (),
) -> str:
    """Construct a compact prompt containing only relevant glossary and recent context."""
    sections: list[str] = []

    if matched_glossary:
        glossary_lines = []
        for g in matched_glossary:
            note = str(g.get("note", "")).strip()
            suffix = f" ({note})" if note else ""
            glossary_lines.append(f"- {g['term_jp']} => {g['term_vi']}{suffix}")
        sections.append("### Glossary áp dụng cho đoạn này:\n" + "\n".join(glossary_lines))

    if context_pairs:
        ctx_lines = [f"- JP: {jp}\n  VI: {vi}" for jp, vi in context_pairs]
        sections.append("### Ngữ cảnh liền trước (tham khảo xưng hô, KHÔNG dịch lại):\n" + "\n".join(ctx_lines))

    payload = {key: text for key, text in batch_items}
    sections.append(
        "### Các đoạn cần dịch sang tiếng Việt (trả về đúng JSON object với cùng các key):\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    return "\n\n".join(sections)


def parse_translation_json(raw_response: str, expected_keys: Sequence[str]) -> dict[str, str]:
    """Parse JSON object returned by the model and validate all expected keys exist."""
    cleaned = _FENCE_RE.sub("", (raw_response or "").strip()).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"AI trả về JSON không hợp lệ: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("AI không trả về dạng JSON object {key: translation}.")

    normalized = {str(k): ("" if v is None else str(v)).strip() for k, v in parsed.items()}
    missing = [k for k in expected_keys if k not in normalized]
    if missing:
        raise ValueError(f"Kết quả AI bị thiếu key: {', '.join(missing)}")

    empty = [k for k in expected_keys if not normalized[k]]
    if empty:
        raise ValueError(
            f"AI trả về bản dịch rỗng ở đoạn: {', '.join(empty)} "
            "(thường do bộ lọc an toàn hoặc model bỏ qua câu)."
        )

    return {k: normalized[k] for k in expected_keys}


def _extract_gemini_text(response: Any) -> str:
    """Return Gemini response text or raise an informative error if blocked/empty."""
    text = (getattr(response, "text", None) or "").strip()
    if text:
        return text

    candidates = getattr(response, "candidates", None) or []
    if candidates:
        finish_reason = getattr(candidates[0], "finish_reason", None)
        if finish_reason:
            raise RuntimeError(
                f"AI không trả về nội dung (finish_reason={finish_reason}). "
                "Nếu câu văn có từ nhạy cảm (chiến đấu/chết chóc), thử giảm số đoạn mỗi lần hoặc dịch tay đoạn đó."
            )

    prompt_feedback = getattr(response, "prompt_feedback", None)
    block_reason = getattr(prompt_feedback, "block_reason", None)
    if block_reason:
        raise RuntimeError(f"Prompt bị chặn bởi bộ lọc an toàn của API (block_reason={block_reason}).")

    raise RuntimeError("AI trả về phản hồi rỗng. Vui lòng thử lại.")


def _get_gemini_client(api_key: str, timeout_ms: int) -> Any:
    cache_key = (api_key, timeout_ms)
    cached = _GEMINI_CLIENTS.get(cache_key)
    if cached is not None:
        return cached

    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )
    _GEMINI_CLIENTS[cache_key] = client
    return client


def _get_http_session() -> requests.Session:
    global _HTTP_SESSION
    if _HTTP_SESSION is None:
        _HTTP_SESSION = requests.Session()
    return _HTTP_SESSION


def _call_gemini_json(
    prompt: str,
    expected_keys: Sequence[str],
    *,
    api_key: str | None,
    model: str,
    thinking_level: str,
    timeout_seconds: int,
    client: Any | None,
) -> tuple[dict[str, str], int, int, str]:
    from google.genai import types

    spec = get_provider_spec("gemini")
    resolved_model = (model or "").strip() or spec.default_model
    active_client = (
        client
        if client is not None
        else _get_gemini_client(resolve_api_key(api_key, provider="gemini"), timeout_seconds * 1000)
    )

    safety_settings = [
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
        ),
        types.SafetySetting(
            category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
            threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
        ),
    ]

    config_kwargs: dict[str, Any] = {
        "system_instruction": _SYSTEM_INSTRUCTION,
        "response_mime_type": "application/json",
        "temperature": 0.3,
        "safety_settings": safety_settings,
    }
    clean_thinking = (thinking_level or "").strip().lower()
    if clean_thinking in THINKING_LEVELS:
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=clean_thinking)

    response = active_client.models.generate_content(
        model=resolved_model,
        contents=prompt,
        config=types.GenerateContentConfig(**config_kwargs),
    )

    response_text = _extract_gemini_text(response)
    parsed = parse_translation_json(response_text, expected_keys)
    usage = getattr(response, "usage_metadata", None)
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    return parsed, input_tokens, output_tokens, resolved_model


def _call_openai_compatible_json(
    prompt: str,
    expected_keys: Sequence[str],
    *,
    provider: str,
    api_key: str | None,
    model: str,
    base_url: str | None,
    timeout_seconds: int,
    http_post: Callable[..., Any] | None = None,
) -> tuple[dict[str, str], int, int, str]:
    spec = get_provider_spec(provider)
    resolved_model = (model or "").strip() or spec.default_model
    resolved_url = resolve_base_url(base_url, provider=provider)
    if not resolved_url:
        raise RuntimeError(f"Chưa có Base URL cho {spec.label}.")

    resolved_key = resolve_api_key(api_key, provider=provider)
    headers = {"Content-Type": "application/json"}
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"

    endpoint = f"{resolved_url}/chat/completions"
    body: dict[str, Any] = {
        "model": resolved_model,
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _SYSTEM_INSTRUCTION},
            {"role": "user", "content": prompt},
        ],
    }

    post_fn = http_post if http_post is not None else _get_http_session().post
    resp = post_fn(endpoint, headers=headers, json=body, timeout=timeout_seconds)

    # Some OpenAI-compatible servers reject `response_format`; retry once without it.
    if resp.status_code == 400 and "response_format" in (resp.text or "").lower():
        body.pop("response_format", None)
        resp = post_fn(endpoint, headers=headers, json=body, timeout=timeout_seconds)

    if resp.status_code >= 400:
        detail = (resp.text or "").strip()[:400]
        raise RuntimeError(f"Lỗi API {spec.label} (HTTP {resp.status_code}): {detail}")

    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"API {spec.label} không trả về lựa chọn (choices rỗng).")

    first = choices[0]
    message = first.get("message") or {}
    content = (message.get("content") or "").strip()
    if not content:
        reason = first.get("finish_reason") or "unknown"
        raise RuntimeError(f"API {spec.label} trả về nội dung rỗng (finish_reason={reason}).")

    parsed = parse_translation_json(content, expected_keys)
    usage = data.get("usage") or {}
    input_tokens = int(usage.get("prompt_tokens", 0) or 0)
    output_tokens = int(usage.get("completion_tokens", 0) or 0)
    return parsed, input_tokens, output_tokens, resolved_model


def _is_transient_error(exc: Exception) -> bool:
    """Return True for transient server/timeout errors worth retrying once."""
    msg = str(exc).upper()
    return any(code in msg for code in ("504", "DEADLINE_EXCEEDED", "503", "UNAVAILABLE", "TIMED OUT", "TIMEOUT"))


def _call_provider_json(
    prompt: str,
    expected_keys: Sequence[str],
    *,
    provider: str = DEFAULT_PROVIDER,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
) -> tuple[dict[str, str], int, int, str, str]:
    """Dispatch JSON generation to the selected provider with one transient retry."""
    spec = get_provider_spec(provider)
    chosen_model = (model or "").strip() or spec.default_model

    for attempt in range(2):
        try:
            if spec.id == "gemini":
                parsed, in_tok, out_tok, used_model = _call_gemini_json(
                    prompt,
                    expected_keys,
                    api_key=api_key,
                    model=chosen_model,
                    thinking_level=thinking_level,
                    timeout_seconds=timeout_seconds,
                    client=client,
                )
                return parsed, in_tok, out_tok, used_model, spec.id

            parsed, in_tok, out_tok, used_model = _call_openai_compatible_json(
                prompt,
                expected_keys,
                provider=spec.id,
                api_key=api_key,
                model=chosen_model,
                base_url=base_url,
                timeout_seconds=timeout_seconds,
                http_post=http_post,
            )
            return parsed, in_tok, out_tok, used_model, spec.id
        except Exception as exc:
            if attempt == 0 and _is_transient_error(exc):
                time.sleep(1.0)
                continue
            raise

    raise RuntimeError("Unreachable")


def translate_titles_batch(
    title_items: Sequence[tuple[str, str]],
    glossary_terms: Sequence[Mapping[str, Any]],
    *,
    provider: str = DEFAULT_PROVIDER,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
) -> TitleTranslationResult:
    """Draft Vietnamese translations for book and/or chapter titles."""
    spec = get_provider_spec(provider)
    chosen_model = (model or "").strip() or spec.default_model
    cleaned_items = [(str(k), str(t).strip()) for k, t in title_items if str(t).strip()]
    if not cleaned_items:
        return TitleTranslationResult(
            translations={},
            matched_glossary_count=0,
            input_tokens=0,
            output_tokens=0,
            model=chosen_model,
            provider=spec.id,
        )

    matched_glossary = find_terms_in_batch([t for _, t in cleaned_items], glossary_terms)
    glossary_section = ""
    if matched_glossary:
        lines = []
        for g in matched_glossary:
            note = str(g.get("note", "")).strip()
            suffix = f" ({note})" if note else ""
            lines.append(f"- {g['term_jp']} => {g['term_vi']}{suffix}")
        glossary_section = "### Glossary áp dụng:\n" + "\n".join(lines) + "\n\n"

    payload = {k: t for k, t in cleaned_items}
    prompt = (
        f"{glossary_section}"
        "### Dịch các tiêu đề sách / tên chương Light Novel sau sang tiếng Việt thật tự nhiên, súc tích "
        "(giữ đúng đánh số chương nếu có, trả về JSON object với cùng các key):\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    parsed, in_tok, out_tok, used_model, used_provider = _call_provider_json(
        prompt,
        [k for k, _ in cleaned_items],
        provider=spec.id,
        api_key=api_key,
        model=chosen_model,
        base_url=base_url,
        thinking_level=thinking_level,
        client=client,
        http_post=http_post,
    )
    return TitleTranslationResult(
        translations=parsed,
        matched_glossary_count=len(matched_glossary),
        input_tokens=in_tok,
        output_tokens=out_tok,
        model=used_model,
        provider=used_provider,
    )


def translate_paragraphs_batch(
    paragraphs: Sequence[Mapping[str, Any]],
    glossary_terms: Sequence[Mapping[str, Any]],
    *,
    context_paragraphs: Sequence[Mapping[str, Any]] = (),
    chapter_title_jp: str | None = None,
    provider: str = DEFAULT_PROVIDER,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
) -> TranslationResult:
    """Draft Vietnamese translations for a batch of paragraph rows and optional chapter title."""
    spec = get_provider_spec(provider)
    chosen_model = (model or "").strip() or spec.default_model
    clean_title = (chapter_title_jp or "").strip()
    if not paragraphs and not clean_title:
        return TranslationResult(
            translations={},
            matched_glossary_count=0,
            input_tokens=0,
            output_tokens=0,
            model=chosen_model,
            provider=spec.id,
        )

    passthru: dict[int, str] = {}
    translatable: list[Mapping[str, Any]] = []
    for p in paragraphs:
        raw = str(p["raw_text"]).strip()
        if _is_image_marker(raw):
            passthru[int(p["id"])] = raw
        else:
            translatable.append(p)

    if not translatable and not clean_title:
        return TranslationResult(
            translations=passthru,
            matched_glossary_count=0,
            input_tokens=0,
            output_tokens=0,
            model=chosen_model,
            provider=spec.id,
        )

    texts_for_glossary = [str(p["raw_text"]) for p in translatable]
    if clean_title:
        texts_for_glossary.append(clean_title)
    matched_glossary = find_terms_in_batch(texts_for_glossary, glossary_terms)

    context_pairs = [
        (str(c["raw_text"]).strip(), str(c["translated_text"]).strip())
        for c in context_paragraphs
        if str(c.get("translated_text", "")).strip() and not _is_image_marker(str(c["raw_text"]))
    ][-3:]

    key_to_id: dict[str, int] = {}
    batch_items: list[tuple[str, str]] = []
    if clean_title:
        batch_items.append((CHAPTER_TITLE_KEY, clean_title))
    for idx, p in enumerate(translatable, start=1):
        key = str(idx)
        key_to_id[key] = int(p["id"])
        batch_items.append((key, str(p["raw_text"]).strip()))

    prompt = build_translation_prompt(batch_items, matched_glossary, context_pairs)
    parsed, input_tokens, output_tokens, used_model, used_provider = _call_provider_json(
        prompt,
        [k for k, _ in batch_items],
        provider=spec.id,
        api_key=api_key,
        model=chosen_model,
        base_url=base_url,
        thinking_level=thinking_level,
        client=client,
        http_post=http_post,
    )

    translations = dict(passthru)
    for key, para_id in key_to_id.items():
        translations[para_id] = parsed[key]

    return TranslationResult(
        translations=translations,
        matched_glossary_count=len(matched_glossary),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model=used_model,
        chapter_title_vi=parsed.get(CHAPTER_TITLE_KEY) if clean_title else None,
        provider=used_provider,
    )
