"""Multi-provider AI draft translation helper for Japanese Light Novels.

Features:
- Multi-provider support: Google Gemini (`google-genai`), OpenAI (ChatGPT),
  and any OpenAI-compatible server (Ollama local, DeepSeek, OpenRouter, etc.).
- Local zero-token pre-filtering: skips image markers and decorative dividers,
  and reuses exact Translation Memory matches (e.g. chapter heading duplicates).
- Adaptive batching by character budget (`~2500` Japanese chars / up to `20`
  paragraphs per API call) to minimize request count without risking timeouts.
- Compact `<<<key>>>` tagged streaming format for low-latency live output.
- Per-series Character Sheet & dynamic Glossary injection for consistent tone.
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
DEFAULT_LOCAL_TIMEOUT_SECONDS = 300
DEFAULT_BATCH_MAX_CHARS = 2500
DEFAULT_BATCH_MAX_ITEMS = 20
DEFAULT_LOCAL_BATCH_MAX_CHARS = 900
DEFAULT_LOCAL_BATCH_MAX_ITEMS = 8
THINKING_LEVELS = ("minimal", "low", "medium", "high")
CHAPTER_TITLE_KEY = "chapter_title"

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_TAG_HEADER_RE = re.compile(r"<<<([A-Za-z0-9_]+)>>>")
_CONTENT_CHAR_RE = re.compile(r"[A-Za-zÀ-ỹ\u3005\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\u3400-\u4DBF]")

_GEMINI_CLIENTS: dict[tuple[str, int], Any] = {}
_HTTP_SESSION: requests.Session | None = None

_SYSTEM_INSTRUCTION_TAGGED = (
    "Bạn là dịch giả Light Novel chuyên nghiệp từ tiếng Nhật sang tiếng Việt.\n"
    "Nguyên tắc bắt buộc:\n"
    "1. Dịch tự nhiên, giàu sắc thái văn học, giữ đúng giọng điệu nhân vật và văn phong Light Novel.\n"
    "2. Tuân thủ tuyệt đối Hồ sơ nhân vật (Character Sheet) và bảng Glossary được cung cấp.\n"
    "3. Giữ sự nhất quán đại từ nhân xưng và mạch truyện dựa trên phần ngữ cảnh ngay trước đó.\n"
    "4. Không bỏ sót ý, không tự ý thêm lời bình luận hay giải thích.\n"
    "5. Với mỗi đoạn đầu vào có thẻ <<<key>>>, hãy xuất đúng thẻ <<<key>>> đó rồi đến bản dịch tiếng Việt ngay sau nó."
)

_SYSTEM_INSTRUCTION_JSON = (
    "Bạn là dịch giả Light Novel chuyên nghiệp từ tiếng Nhật sang tiếng Việt.\n"
    "Nguyên tắc bắt buộc:\n"
    "1. Dịch tự nhiên, giàu sắc thái văn học, giữ đúng giọng điệu nhân vật và văn phong Light Novel.\n"
    "2. Tuân thủ tuyệt đối Hồ sơ nhân vật (Character Sheet) và bảng Glossary được cung cấp.\n"
    "3. Không bỏ sót ý, không tự ý thêm lời bình luận.\n"
    "4. Chỉ trả về một JSON object hợp lệ ánh xạ đúng từng key đầu vào sang chuỗi bản dịch tiếng Việt."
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
    "ollama": ProviderSpec(
        id="ollama",
        label="Ollama (Local GPU - 0đ)",
        env_key="OLLAMA_API_KEY",
        default_model="qwen2.5:7b",
        suggested_models=("qwen2.5:7b", "qwen3:8b", "translategemma:4b"),
        default_base_url="http://localhost:11434/v1",
        requires_api_key=False,
    ),
    "gemini": ProviderSpec(
        id="gemini",
        label="Google Gemini",
        env_key="GEMINI_API_KEY",
        default_model="gemini-3.8-flash",
        suggested_models=("gemini-3.8-flash", "gemini-2.5-flash"),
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
        label="Tương thích OpenAI (DeepSeek / OpenRouter / LM Studio)",
        env_key="CUSTOM_AI_API_KEY",
        default_model="deepseek-chat",
        suggested_models=("deepseek-chat", "google/gemini-2.5-flash", "qwen2.5:7b"),
        default_base_url="http://localhost:1234/v1",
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
    local_reused_count: int = 0


@dataclass(frozen=True)
class TitleTranslationResult:
    """Structured output returned by `translate_titles_batch`."""

    translations: dict[str, str]
    matched_glossary_count: int
    input_tokens: int
    output_tokens: int
    model: str
    provider: str = DEFAULT_PROVIDER


def recommended_batch_limits(provider: str) -> tuple[int, int]:
    """Return `(max_chars, max_items)` tuned for cloud APIs vs local 7B-8B models."""
    spec = get_provider_spec(provider)
    if spec.id in ("ollama", "openai_compatible"):
        return DEFAULT_LOCAL_BATCH_MAX_CHARS, DEFAULT_LOCAL_BATCH_MAX_ITEMS
    return DEFAULT_BATCH_MAX_CHARS, DEFAULT_BATCH_MAX_ITEMS


def list_ollama_models(
    base_url: str = "http://localhost:11434",
    *,
    timeout: float = 3.0,
    http_get: Callable[..., Any] | None = None,
) -> list[str]:
    """Query Ollama's `/api/tags` endpoint and return installed model names."""
    root = (base_url or "http://localhost:11434").strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    url = f"{root}/api/tags"
    get_fn = http_get if http_get is not None else _get_http_session().get
    try:
        resp = get_fn(url, timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Không kết nối được tới Ollama tại {root}. Hãy mở Ollama (hoặc chạy 'ollama serve') trước."
        ) from exc
    if resp.status_code >= 400:
        raise RuntimeError(f"Ollama trả về lỗi HTTP {resp.status_code}.")
    data = resp.json()
    return [str(m["name"]) for m in (data.get("models") or []) if m.get("name")]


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


def is_passthru_line(text: str) -> bool:
    """Return True if `text` needs no AI translation (image markers or pure symbols/dividers)."""
    stripped = text.strip()
    if not stripped or _is_image_marker(stripped):
        return True
    return _CONTENT_CHAR_RE.search(stripped) is None


def prefilter_paragraphs(
    paragraphs: Sequence[Mapping[str, Any]],
    translation_memory: Mapping[str, str] | None = None,
) -> tuple[dict[int, str], list[Mapping[str, Any]], int, int]:
    """Resolve non-translatable and exact-TM paragraphs locally at zero token cost.

    Returns `(resolved_map, remaining_for_ai, passthru_count, tm_hit_count)`.
    """
    tm = translation_memory or {}
    resolved: dict[int, str] = {}
    remaining: list[Mapping[str, Any]] = []
    passthru_count = 0
    tm_hits = 0

    for p in paragraphs:
        pid = int(p["id"])
        raw = str(p["raw_text"]).strip()
        if is_passthru_line(raw):
            resolved[pid] = raw
            passthru_count += 1
        elif raw in tm and tm[raw].strip():
            resolved[pid] = tm[raw].strip()
            tm_hits += 1
        else:
            remaining.append(p)

    return resolved, remaining, passthru_count, tm_hits


def split_adaptive_batches(
    paragraphs: Sequence[Mapping[str, Any]],
    *,
    max_chars: int = DEFAULT_BATCH_MAX_CHARS,
    max_items: int = DEFAULT_BATCH_MAX_ITEMS,
) -> list[list[Mapping[str, Any]]]:
    """Group paragraphs into batches capped by total Japanese char count and item count."""
    if not paragraphs:
        return []

    batches: list[list[Mapping[str, Any]]] = []
    current: list[Mapping[str, Any]] = []
    current_chars = 0

    for p in paragraphs:
        text_len = len(str(p["raw_text"]).strip())
        would_exceed_chars = current and (current_chars + text_len > max_chars)
        would_exceed_items = len(current) >= max_items
        if would_exceed_chars or would_exceed_items:
            batches.append(current)
            current = []
            current_chars = 0

        current.append(p)
        current_chars += text_len

    if current:
        batches.append(current)

    return batches


def build_translation_prompt(
    batch_items: Sequence[tuple[str, str]],
    matched_glossary: Sequence[Mapping[str, Any]],
    context_pairs: Sequence[tuple[str, str]] = (),
    *,
    character_sheet: str = "",
) -> str:
    """Construct a compact tagged prompt with character sheet, glossary, and recent context."""
    sections: list[str] = []

    clean_sheet = (character_sheet or "").strip()
    if clean_sheet:
        sections.append(f"### Hồ sơ nhân vật & Quy tắc xưng hô (Character Sheet):\n{clean_sheet}")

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

    item_blocks = [f"<<<{key}>>>\n{text}" for key, text in batch_items]
    sections.append(
        "### Các đoạn cần dịch sang tiếng Việt (giữ đúng thẻ <<<key>>> trước mỗi đoạn dịch):\n"
        + "\n\n".join(item_blocks)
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
    return _validate_parsed_keys(normalized, expected_keys)


def _validate_parsed_keys(parsed: Mapping[str, str], expected_keys: Sequence[str]) -> dict[str, str]:
    missing = [k for k in expected_keys if k not in parsed]
    if missing:
        raise ValueError(f"Kết quả AI bị thiếu key: {', '.join(missing)}")

    empty = [k for k in expected_keys if not parsed[k].strip()]
    if empty:
        raise ValueError(
            f"AI trả về bản dịch rỗng ở đoạn: {', '.join(empty)} "
            "(thường do bộ lọc an toàn hoặc model bỏ qua câu)."
        )
    return {k: parsed[k].strip() for k in expected_keys}


def parse_tagged_translations(raw_response: str, expected_keys: Sequence[str]) -> dict[str, str]:
    """Parse `<<<key>>> ...` tagged output (with JSON fallback if the model returned JSON)."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_response or "").strip()
    stripped_fence = _FENCE_RE.sub("", cleaned).strip()
    if stripped_fence.startswith("{"):
        return parse_translation_json(stripped_fence, expected_keys)

    matches = list(_TAG_HEADER_RE.finditer(cleaned))
    if not matches:
        raise ValueError("AI không trả về đúng định dạng thẻ <<<key>>>.")

    expected_set = set(expected_keys)
    parsed: dict[str, str] = {}
    for idx, match in enumerate(matches):
        key = match.group(1)
        if key not in expected_set:
            continue
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        parsed[key] = cleaned[start:end].strip()

    return _validate_parsed_keys(parsed, expected_keys)


class _TaggedStreamParser:
    """Incremental parser for `<<<key>>> ...` chunks emitted during streaming."""

    def __init__(
        self,
        expected_keys: Sequence[str],
        on_item: Callable[[str, str], None] | None = None,
    ) -> None:
        self._expected_keys = list(expected_keys)
        self._expected_set = set(expected_keys)
        self._on_item = on_item
        self._raw_parts: list[str] = []
        self._buffer = ""
        self._active_key: str | None = None
        self._active_chunks: list[str] = []
        self.results: dict[str, str] = {}

    def feed(self, delta: str) -> None:
        if not delta:
            return
        self._raw_parts.append(delta)
        self._buffer += delta

        while True:
            match = _TAG_HEADER_RE.search(self._buffer)
            if match is None:
                # Retain any trailing partial tag (e.g. `<<<1`) across chunk boundaries.
                partial_idx = self._buffer.rfind("<<<")
                if self._active_key is not None:
                    safe_end = partial_idx if partial_idx != -1 else len(self._buffer)
                    if safe_end > 0:
                        self._active_chunks.append(self._buffer[:safe_end])
                        self._buffer = self._buffer[safe_end:]
                elif partial_idx != -1:
                    self._buffer = self._buffer[partial_idx:]
                else:
                    self._buffer = ""
                break

            before = self._buffer[: match.start()]
            if self._active_key is not None:
                self._active_chunks.append(before)
                self._flush_active()

            next_key = match.group(1)
            self._active_key = next_key if next_key in self._expected_set else None
            self._active_chunks = []
            self._buffer = self._buffer[match.end() :]

    def _flush_active(self) -> None:
        if self._active_key is None:
            return
        text = _THINK_BLOCK_RE.sub("", "".join(self._active_chunks)).strip()
        key = self._active_key
        self._active_key = None
        self._active_chunks = []
        if text:
            self.results[key] = text
            if self._on_item is not None:
                self._on_item(key, text)

    def finish(self) -> dict[str, str]:
        if self._active_key is not None:
            self._active_chunks.append(self._buffer)
            self._buffer = ""
            self._flush_active()

        if len(self.results) == len(self._expected_keys):
            return _validate_parsed_keys(self.results, self._expected_keys)

        # Fallback to full-text parse (handles JSON fallback or edge formatting).
        full_text = "".join(self._raw_parts)
        parsed = parse_tagged_translations(full_text, self._expected_keys)
        for k, v in parsed.items():
            if k not in self.results:
                self.results[k] = v
                if self._on_item is not None:
                    self._on_item(k, v)
        return parsed


def _raise_blocked_or_empty(response: Any) -> None:
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        finish_reason = getattr(candidates[0], "finish_reason", None)
        if finish_reason and str(finish_reason).upper() not in ("STOP", "FINISH_REASON_UNSPECIFIED", "NONE"):
            raise RuntimeError(
                f"AI không trả về nội dung (finish_reason={finish_reason}). "
                "Nếu câu văn có từ nhạy cảm (chiến đấu/chết chóc), thử giảm số đoạn mỗi lần hoặc dịch tay đoạn đó."
            )

    prompt_feedback = getattr(response, "prompt_feedback", None)
    block_reason = getattr(prompt_feedback, "block_reason", None)
    if block_reason:
        raise RuntimeError(f"Prompt bị chặn bởi bộ lọc an toàn của API (block_reason={block_reason}).")


def _extract_gemini_text(response: Any) -> str:
    """Return Gemini response text or raise an informative error if blocked/empty."""
    text = (getattr(response, "text", None) or "").strip()
    if text:
        return text
    _raise_blocked_or_empty(response)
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


def _build_gemini_config(
    *,
    system_instruction: str,
    thinking_level: str,
    json_mode: bool,
) -> Any:
    from google.genai import types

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
        "system_instruction": system_instruction,
        "temperature": 0.3,
        "safety_settings": safety_settings,
    }
    if json_mode:
        config_kwargs["response_mime_type"] = "application/json"

    clean_thinking = (thinking_level or "").strip().lower()
    if clean_thinking in THINKING_LEVELS:
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=clean_thinking)

    return types.GenerateContentConfig(**config_kwargs)


def _call_gemini(
    prompt: str,
    expected_keys: Sequence[str],
    *,
    api_key: str | None,
    model: str,
    thinking_level: str,
    timeout_seconds: int,
    json_mode: bool,
    stream: bool,
    on_item: Callable[[str, str], None] | None,
    client: Any | None,
) -> tuple[dict[str, str], int, int, str]:
    spec = get_provider_spec("gemini")
    resolved_model = (model or "").strip() or spec.default_model
    active_client = (
        client
        if client is not None
        else _get_gemini_client(resolve_api_key(api_key, provider="gemini"), timeout_seconds * 1000)
    )
    config = _build_gemini_config(
        system_instruction=_SYSTEM_INSTRUCTION_JSON if json_mode else _SYSTEM_INSTRUCTION_TAGGED,
        thinking_level=thinking_level,
        json_mode=json_mode,
    )

    if stream and not json_mode and hasattr(active_client.models, "generate_content_stream"):
        stream_parser = _TaggedStreamParser(expected_keys, on_item=on_item)
        input_tokens = 0
        output_tokens = 0
        last_chunk: Any = None
        saw_text = False

        for chunk in active_client.models.generate_content_stream(
            model=resolved_model,
            contents=prompt,
            config=config,
        ):
            last_chunk = chunk
            delta = getattr(chunk, "text", None) or ""
            if delta:
                saw_text = True
                stream_parser.feed(delta)
            usage = getattr(chunk, "usage_metadata", None)
            if usage is not None:
                input_tokens = int(getattr(usage, "prompt_token_count", 0) or input_tokens)
                output_tokens = int(getattr(usage, "candidates_token_count", 0) or output_tokens)

        if not saw_text:
            if last_chunk is not None:
                _raise_blocked_or_empty(last_chunk)
            raise RuntimeError("AI trả về phản hồi rỗng. Vui lòng thử lại.")

        parsed = stream_parser.finish()
        return parsed, input_tokens, output_tokens, resolved_model

    response = active_client.models.generate_content(
        model=resolved_model,
        contents=prompt,
        config=config,
    )
    response_text = _extract_gemini_text(response)
    parsed = (
        parse_translation_json(response_text, expected_keys)
        if json_mode
        else parse_tagged_translations(response_text, expected_keys)
    )
    if not json_mode and on_item is not None:
        for k in expected_keys:
            on_item(k, parsed[k])

    usage = getattr(response, "usage_metadata", None)
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    return parsed, input_tokens, output_tokens, resolved_model


def _call_openai_compatible(
    prompt: str,
    expected_keys: Sequence[str],
    *,
    provider: str,
    api_key: str | None,
    model: str,
    base_url: str | None,
    timeout_seconds: int,
    json_mode: bool,
    stream: bool,
    on_item: Callable[[str, str], None] | None,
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
    use_stream = bool(stream and not json_mode)
    body: dict[str, Any] = {
        "model": resolved_model,
        "temperature": 0.3,
        "messages": [
            {
                "role": "system",
                "content": _SYSTEM_INSTRUCTION_JSON if json_mode else _SYSTEM_INSTRUCTION_TAGGED,
            },
            {"role": "user", "content": prompt},
        ],
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if use_stream:
        body["stream"] = True
        if spec.id == "openai":
            body["stream_options"] = {"include_usage": True}

    post_fn = http_post if http_post is not None else _get_http_session().post
    try:
        resp = post_fn(endpoint, headers=headers, json=body, timeout=timeout_seconds, stream=use_stream)

        # Some OpenAI-compatible servers reject `response_format` or `stream_options`; retry cleanly.
        if resp.status_code == 400:
            err_lower = (getattr(resp, "text", "") or "").lower()
            retried = False
            if "response_format" in err_lower and "response_format" in body:
                body.pop("response_format", None)
                retried = True
            if "stream_options" in err_lower and "stream_options" in body:
                body.pop("stream_options", None)
                retried = True
            if retried:
                resp = post_fn(endpoint, headers=headers, json=body, timeout=timeout_seconds, stream=use_stream)
    except requests.RequestException as exc:
        hint = " Hãy mở ứng dụng Ollama (hoặc chạy 'ollama serve') trước khi dịch." if spec.id == "ollama" else ""
        raise RuntimeError(f"Không kết nối được tới {spec.label} ({endpoint}): {exc}.{hint}") from exc

    if resp.status_code >= 400:
        detail = (getattr(resp, "text", "") or "").strip()[:400]
        raise RuntimeError(f"Lỗi API {spec.label} (HTTP {resp.status_code}): {detail}")

    if use_stream and hasattr(resp, "iter_lines"):
        stream_parser = _TaggedStreamParser(expected_keys, on_item=on_item)
        input_tokens = 0
        output_tokens = 0
        saw_text = False
        finish_reason = ""

        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                break
            try:
                chunk_data = json.loads(payload_str)
            except json.JSONDecodeError:
                continue

            usage = chunk_data.get("usage") or {}
            if usage:
                input_tokens = int(usage.get("prompt_tokens", 0) or input_tokens)
                output_tokens = int(usage.get("completion_tokens", 0) or output_tokens)

            choices = chunk_data.get("choices") or []
            if not choices:
                continue
            first = choices[0]
            if first.get("finish_reason"):
                finish_reason = str(first["finish_reason"])
            delta = (first.get("delta") or {}).get("content") or ""
            if delta:
                saw_text = True
                stream_parser.feed(delta)

        if not saw_text:
            raise RuntimeError(
                f"API {spec.label} trả về nội dung rỗng (finish_reason={finish_reason or 'unknown'})."
            )

        parsed = stream_parser.finish()
        return parsed, input_tokens, output_tokens, resolved_model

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

    parsed = (
        parse_translation_json(content, expected_keys)
        if json_mode
        else parse_tagged_translations(content, expected_keys)
    )
    if not json_mode and on_item is not None:
        for k in expected_keys:
            on_item(k, parsed[k])

    usage = data.get("usage") or {}
    input_tokens = int(usage.get("prompt_tokens", 0) or 0)
    output_tokens = int(usage.get("completion_tokens", 0) or 0)
    return parsed, input_tokens, output_tokens, resolved_model


def _is_transient_error(exc: Exception) -> bool:
    """Return True for transient server/timeout errors worth retrying once."""
    msg = str(exc).upper()
    return any(code in msg for code in ("504", "DEADLINE_EXCEEDED", "503", "UNAVAILABLE", "TIMED OUT", "TIMEOUT"))


def _call_provider(
    prompt: str,
    expected_keys: Sequence[str],
    *,
    provider: str = DEFAULT_PROVIDER,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    timeout_seconds: int | None = None,
    json_mode: bool = False,
    stream: bool = True,
    on_item: Callable[[str, str], None] | None = None,
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
) -> tuple[dict[str, str], int, int, str, str]:
    """Dispatch translation call to the selected provider with one transient retry."""
    spec = get_provider_spec(provider)
    chosen_model = (model or "").strip() or spec.default_model
    resolved_timeout = (
        timeout_seconds
        if timeout_seconds is not None
        else (DEFAULT_LOCAL_TIMEOUT_SECONDS if spec.id in ("ollama", "openai_compatible") else DEFAULT_TIMEOUT_SECONDS)
    )
    emitted_count = 0

    def tracked_on_item(k: str, v: str) -> None:
        nonlocal emitted_count
        emitted_count += 1
        if on_item is not None:
            on_item(k, v)

    for attempt in range(2):
        try:
            if spec.id == "gemini":
                parsed, in_tok, out_tok, used_model = _call_gemini(
                    prompt,
                    expected_keys,
                    api_key=api_key,
                    model=chosen_model,
                    thinking_level=thinking_level,
                    timeout_seconds=resolved_timeout,
                    json_mode=json_mode,
                    stream=stream,
                    on_item=tracked_on_item if on_item is not None else None,
                    client=client,
                )
                return parsed, in_tok, out_tok, used_model, spec.id

            parsed, in_tok, out_tok, used_model = _call_openai_compatible(
                prompt,
                expected_keys,
                provider=spec.id,
                api_key=api_key,
                model=chosen_model,
                base_url=base_url,
                timeout_seconds=resolved_timeout,
                json_mode=json_mode,
                stream=stream,
                on_item=tracked_on_item if on_item is not None else None,
                http_post=http_post,
            )
            return parsed, in_tok, out_tok, used_model, spec.id
        except Exception as exc:
            if attempt == 0 and emitted_count == 0 and _is_transient_error(exc):
                time.sleep(1.0)
                continue
            raise

    raise RuntimeError("Unreachable")


def translate_titles_batch(
    title_items: Sequence[tuple[str, str]],
    glossary_terms: Sequence[Mapping[str, Any]],
    *,
    character_sheet: str = "",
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
    sections: list[str] = []
    if (character_sheet or "").strip():
        sections.append(f"### Hồ sơ nhân vật & Văn phong:\n{character_sheet.strip()}")
    if matched_glossary:
        lines = []
        for g in matched_glossary:
            note = str(g.get("note", "")).strip()
            suffix = f" ({note})" if note else ""
            lines.append(f"- {g['term_jp']} => {g['term_vi']}{suffix}")
        sections.append("### Glossary áp dụng:\n" + "\n".join(lines))

    payload = {k: t for k, t in cleaned_items}
    sections.append(
        "### Dịch các tiêu đề sách / tên chương Light Novel sau sang tiếng Việt thật tự nhiên, súc tích "
        "(giữ đúng đánh số chương nếu có, trả về JSON object với cùng các key):\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    prompt = "\n\n".join(sections)

    parsed, in_tok, out_tok, used_model, used_provider = _call_provider(
        prompt,
        [k for k, _ in cleaned_items],
        provider=spec.id,
        api_key=api_key,
        model=chosen_model,
        base_url=base_url,
        thinking_level=thinking_level,
        json_mode=True,
        stream=False,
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
    character_sheet: str = "",
    translation_memory: Mapping[str, str] | None = None,
    provider: str = DEFAULT_PROVIDER,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    stream: bool = True,
    on_paragraph: Callable[[int, str], None] | None = None,
    on_chapter_title: Callable[[str], None] | None = None,
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
) -> TranslationResult:
    """Draft Vietnamese translations using local pre-filter, character sheet, and streaming."""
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

    local_resolved, translatable, passthru_cnt, tm_cnt = prefilter_paragraphs(
        paragraphs,
        translation_memory=translation_memory,
    )
    local_reused_count = passthru_cnt + tm_cnt

    if on_paragraph is not None:
        for pid, text in local_resolved.items():
            on_paragraph(pid, text)

    if not translatable and not clean_title:
        return TranslationResult(
            translations=local_resolved,
            matched_glossary_count=0,
            input_tokens=0,
            output_tokens=0,
            model=chosen_model,
            provider=spec.id,
            local_reused_count=local_reused_count,
        )

    texts_for_glossary = [str(p["raw_text"]) for p in translatable]
    if clean_title:
        texts_for_glossary.append(clean_title)
    matched_glossary = find_terms_in_batch(texts_for_glossary, glossary_terms)

    context_pairs = [
        (str(c["raw_text"]).strip(), str(c["translated_text"]).strip())
        for c in context_paragraphs
        if str(c.get("translated_text", "")).strip() and not is_passthru_line(str(c["raw_text"]))
    ][-3:]

    key_to_id: dict[str, int] = {}
    batch_items: list[tuple[str, str]] = []
    if clean_title:
        batch_items.append((CHAPTER_TITLE_KEY, clean_title))
    for idx, p in enumerate(translatable, start=1):
        key = str(idx)
        key_to_id[key] = int(p["id"])
        batch_items.append((key, str(p["raw_text"]).strip()))

    prompt = build_translation_prompt(
        batch_items,
        matched_glossary,
        context_pairs,
        character_sheet=character_sheet,
    )

    def handle_stream_item(key: str, text: str) -> None:
        if key == CHAPTER_TITLE_KEY:
            if on_chapter_title is not None:
                on_chapter_title(text)
        elif key in key_to_id and on_paragraph is not None:
            on_paragraph(key_to_id[key], text)

    parsed, input_tokens, output_tokens, used_model, used_provider = _call_provider(
        prompt,
        [k for k, _ in batch_items],
        provider=spec.id,
        api_key=api_key,
        model=chosen_model,
        base_url=base_url,
        thinking_level=thinking_level,
        json_mode=False,
        stream=stream,
        on_item=handle_stream_item,
        client=client,
        http_post=http_post,
    )

    translations = dict(local_resolved)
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
        local_reused_count=local_reused_count,
    )
