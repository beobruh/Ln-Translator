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

import ast
import base64
import json
import mimetypes
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import requests
from dotenv import load_dotenv

from core.glossary import find_terms_in_batch, find_terms_in_text

DEFAULT_PROVIDER = "gemini"
DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_THINKING_LEVEL = "low"
DEFAULT_TIMEOUT_SECONDS = 120
DEFAULT_LOCAL_TIMEOUT_SECONDS = 300
DEFAULT_BATCH_MAX_CHARS = 2500
DEFAULT_BATCH_MAX_ITEMS = 20
DEFAULT_LOCAL_BATCH_MAX_CHARS = 550
DEFAULT_LOCAL_BATCH_MAX_ITEMS = 4
THINKING_LEVELS = ("minimal", "low", "medium", "high")
CHAPTER_TITLE_KEY = "chapter_title"

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_TAG_HEADER_RE = re.compile(r"<<<([A-Za-z0-9_]+)>>>")
_CONTENT_CHAR_RE = re.compile(r"[A-Za-zÀ-ỹ\u3005\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\u3400-\u4DBF]")
_CJK_KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\u3400-\u4DBF]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]")
_ASCII_WORD_RE = re.compile(r"[A-Za-zÀ-ỹ]+")
_KATAKANA_NAME_RE = re.compile(r"[\u30A1-\u30F6\u30FC]{2,}(?:・[\u30A1-\u30F6\u30FC]{2,})?")
_FOREIGN_CLUSTER_RE = re.compile(
    r"(bb|cc|dd|ff|gg|hh|kk|ll|mm|nn|pp|qq|rr|ss|tt|vv|ww|xx|zz|"
    r"st|sp|sk|sc|sl|sm|sn|sw|bl|br|cl|cr|dr|fl|fr|gl|gr|pl|pr|thr|ck|ct|pt|ft|xt|"
    r"ld|lk|lm|lp|lt|rd|rk|rm|rn|rp|rs|rt|th$|gh$|sh$|[bdfgjklqrsvwxz]$|"
    r"(?:tion|sion|ment|ness|tude|able|ible|ious|ous)$)"
)
_COMMON_LOANWORDS = frozenset(
    {
        "ok",
        "km",
        "cm",
        "mm",
        "kg",
        "tv",
        "cd",
        "dvd",
        "usb",
        "id",
        "pc",
        "ai",
        "sns",
        "rpg",
        "hp",
        "mp",
        "xp",
        "lv",
        "ln",
        "mc",
        "dj",
        "vip",
        "app",
        "web",
        "file",
        "link",
        "data",
        "code",
        "pin",
        "sim",
        "card",
        "ram",
        "cpu",
        "gpu",
        "ssd",
        "bus",
        "gas",
        "game",
        "skill",
        "boss",
        "level",
        "club",
        "cafe",
        "sofa",
        "taxi",
        "video",
        "menu",
        "laptop",
        "internet",
        "email",
        "online",
        "offline",
        "idol",
        "fan",
        "stress",
        "shock",
        "soda",
        "cola",
        "pizza",
        "pasta",
        "robot",
        "smartphone",
        "camera",
        "album",
        "test",
        "team",
        "boku",
        "ore",
        "watashi",
        "atashi",
        "senpai",
        "kouhai",
        "sensei",
        "san",
        "kun",
        "chan",
        "sama",
        "tokyo",
        "kyoto",
        "osaka",
        "shibuya",
        "shinjuku",
    }
)

QUOTE_STYLES: dict[str, tuple[str, str, str]] = {
    "jp": ("「...」 (Ngoặc Nhật Light Novel)", "「", "」"),
    "vi": ('"..." (Ngoặc kép tiếng Việt chuẩn)', '"', '"'),
}
DEFAULT_QUOTE_STYLE = "jp"

TERM_MODES: dict[str, str] = {
    "translate_vi": "Dịch thuần Việt tối đa (chỉ mở ngoặc chú thích nếu giữ thuật ngữ)",
    "keep_with_note": "Giữ thuật ngữ gốc Nhật/chuyên môn + chú thích giải nghĩa trong ngoặc",
}
DEFAULT_TERM_MODE = "translate_vi"

_GEMINI_CLIENTS: dict[tuple[str, int], Any] = {}
_HTTP_SESSION: requests.Session | None = None

_SYSTEM_INSTRUCTION_TAGGED = (
    "Bạn là dịch giả Light Novel chuyên nghiệp từ tiếng Nhật sang TIẾNG VIỆT (Japanese to Vietnamese ONLY).\n"
    "Nguyên tắc bắt buộc:\n"
    "1. Dịch 100% sang TIẾNG VIỆT tự nhiên, giàu sắc thái văn học, đúng văn phong Light Novel.\n"
    "2. TUYỆT ĐỐI CẤM xuất chữ Hán, tiếng Trung, chữ Nhật hay từ ngoại lai/tiếng Anh xen lẫn (Vietnamese ONLY; never output Chinese Hanzi or English words).\n"
    "3. Giữ đồng nhất tuyệt đối tên nhân vật theo Hồ sơ nhân vật (Character Sheet) và Glossary; nếu tên chưa có trong Glossary thì phiên âm chuẩn Hepburn tiếng Nhật (ví dụ: ルカ → Ruka), TUYỆT ĐỐI KHÔNG tự đổi sang tên tiếng Anh (như Lucy).\n"
    "4. Tuân thủ thống nhất 1 kiểu dấu ngoặc thoại cho toàn bài và ngữ cảnh xưng hô ngay trước đó.\n"
    "5. Chỉ xuất mỗi thẻ <<<key>>> trên một dòng rồi đến bản dịch tiếng Việt ngay sau nó.\n\n"
    "Ví dụ đầu ra chuẩn:\n"
    "Đầu vào:\n"
    "<<<1>>>\n"
    "「おはよう、先輩！」\n"
    "<<<2>>>\n"
    "空を見上げると、柔らかな光が差し込んでいた。\n"
    "Đầu ra:\n"
    "<<<1>>>\n"
    "「Chào buổi sáng, tiền bối!」\n"
    "<<<2>>>\n"
    "Khi ngước nhìn lên bầu trời, ánh nắng dịu nhẹ đang chiếu rọi xuống."
)

_SYSTEM_INSTRUCTION_JSON = (
    "Bạn là dịch giả Light Novel chuyên nghiệp từ tiếng Nhật sang TIẾNG VIỆT (Japanese to Vietnamese ONLY).\n"
    "Nguyên tắc bắt buộc:\n"
    "1. Dịch 100% sang TIẾNG VIỆT tự nhiên, đúng văn phong Light Novel.\n"
    "2. TUYỆT ĐỐI CẤM xuất chữ Hán, tiếng Trung, chữ Nhật hay từ ngoại lai/tiếng Anh (Vietnamese ONLY; never output Chinese Hanzi).\n"
    "3. Tuân thủ tuyệt đối Hồ sơ nhân vật (Character Sheet) và Glossary.\n"
    "4. Chỉ trả về một JSON object hợp lệ ánh xạ đúng từng key đầu vào sang chuỗi bản dịch tiếng Việt."
)

_SYSTEM_INSTRUCTION_GLOSSARY_EXTRACT = (
    "Bạn là biên tập viên Light Novel Nhật–Việt. Nhiệm vụ của bạn là đọc các đoạn trích tiếng Nhật (và bản dịch tiếng Việt nếu có) "
    "để lập bảng thuật ngữ (Glossary) & Hồ sơ nhân vật (Character Sheet) đồng nhất cho toàn bộ truyện.\n"
    "Quy tắc:\n"
    "1. Nếu bản dịch tiếng Việt đã có dùng tên cụ thể (ví dụ Hoshino Ruka, Amamiya Minato), hãy ưu tiên giữ đúng tên đó và tách cả tên đầy đủ lẫn tên ngắn (ví dụ cả 星野ルカ => Hoshino Ruka và ルカ => Ruka).\n"
    "2. Nếu chưa có trong bản dịch, phiên âm chuẩn Hepburn tiếng Nhật (ví dụ ルカ => Ruka, không đổi thành Lucy).\n"
    "3. Thuật ngữ văn hóa hoặc từ đặc biệt lặp lại nên dịch gọn sang tiếng Việt (hoặc giữ nguyên kèm giải nghĩa ngắn ở trường `note`).\n"
    "4. `character_sheet` BẮT BUỘC là một chuỗi văn bản tiếng Việt thuần liệt kê từng nhân vật và cách xưng hô (KHÔNG dùng nested JSON object `{}`).\n"
    "5. CHỈ trả về duy nhất một JSON object có cấu trúc:\n"
    '{"terms": [{"term_jp": "...", "term_vi": "...", "category": "character|place|skill|term|other", "note": "..."}], '
    '"character_sheet": "- Nhân vật A: xưng tôi/em...\\n- Nhân vật B: ..."}'
)

_SYSTEM_INSTRUCTION_IMAGE_TRANSLATE = (
    "Bạn là dịch giả Light Novel Nhật–Việt kiêm biên tập viên đọc chữ trong tranh minh họa (OCR & dịch thuật).\n"
    "Nhiệm vụ:\n"
    "1. Quan sát kỹ bức tranh minh họa Light Novel được cung cấp, đọc kỹ cả chữ viết dọc từ trên xuống dưới, phải sang trái (tategaki) lẫn chữ viết ngang.\n"
    "2. Tìm mọi chữ tiếng Nhật mang nội dung có nghĩa trong ảnh (bảng hiệu, tin nhắn, màn hình, trang sách/thư, lời thoại, chú thích, hiệu ứng nổi bật).\n"
    "3. Nếu ảnh KHÔNG có chữ tiếng Nhật cần dịch (chỉ có tranh thuần túy hoặc chữ ký/watermark trang trí nhỏ), trả về `has_text: false`, `extracted_jp: \"\"`, `caption_vi: \"\"`.\n"
    "4. Nếu CÓ chữ, ghi nguyên văn vào `extracted_jp` và dịch 100% sang TIẾNG VIỆT tự nhiên vào `caption_vi` dưới dạng ghi chú tách biệt (ví dụ: `Bảng hiệu: \"...\" · Thoại trong tranh: 「...」`), TUYỆT ĐỐI KHÔNG để sót chữ Hán hay chữ Nhật trong `caption_vi`, giữ đúng tên trong Character Sheet & Glossary.\n"
    "5. CHỈ trả về duy nhất một JSON object hợp lệ: "
    '{"has_text": true, "extracted_jp": "...", "caption_vi": "..."}'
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
        default_base_url="http://localhost:11434",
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


def recommended_batch_limits(provider: str, model: str = "") -> tuple[int, int]:
    """Return `(max_chars, max_items)` tuned for cloud APIs vs local 4B-8B models."""
    if "translategemma" in (model or "").lower():
        return 450, 1
    spec = get_provider_spec(provider)
    if spec.id in ("ollama", "openai_compatible"):
        return DEFAULT_LOCAL_BATCH_MAX_CHARS, DEFAULT_LOCAL_BATCH_MAX_ITEMS
    return DEFAULT_BATCH_MAX_CHARS, DEFAULT_BATCH_MAX_ITEMS


def _ollama_root_url(base_url: str | None) -> str:
    root = (base_url or "http://localhost:11434").strip().rstrip("/")
    for suffix in ("/api/chat", "/api/tags", "/v1"):
        if root.endswith(suffix):
            root = root[: -len(suffix)].rstrip("/")
    return root or "http://localhost:11434"


def _force_utf8_encoding(resp: Any) -> None:
    """Force UTF-8 on HTTP responses when the server omits `; charset=utf-8`."""
    try:
        resp.encoding = "utf-8"
    except Exception:
        pass


def _iter_utf8_lines(resp: Any):
    """Yield HTTP response lines strictly decoded as UTF-8."""
    _force_utf8_encoding(resp)
    try:
        lines = resp.iter_lines(decode_unicode=False)
    except TypeError:
        lines = resp.iter_lines()
    for raw_line in lines:
        if isinstance(raw_line, (bytes, bytearray)):
            yield bytes(raw_line).decode("utf-8", errors="replace")
        else:
            yield str(raw_line)


def _is_translategemma_model(model: str) -> bool:
    return "translategemma" in (model or "").strip().lower()


def _build_translategemma_prompt(raw_text: str) -> str:
    """Build TranslateGemma's official Japanese-to-Vietnamese prompt format."""
    return (
        "You are a professional Japanese (ja) to Vietnamese (vi) translator. "
        "Your goal is to accurately convey the meaning and nuances of the original Japanese text "
        "while adhering to Vietnamese grammar, vocabulary, and cultural sensitivities.\n"
        "Produce only the Vietnamese translation, without any additional explanations or commentary. "
        f"Please translate the following Japanese text into Vietnamese:\n\n\n{raw_text.strip()}"
    )


def _strip_think_blocks(text: str) -> str:
    """Strip model reasoning `<think>...</think>` tags from response text."""
    return _THINK_BLOCK_RE.sub("", text or "")


def _has_cjk_leak(text: str) -> bool:
    """Return True if text appears to be untranslated Chinese/Japanese instead of Vietnamese."""
    s = (text or "").strip()
    if not s:
        return False
    cjk_count = len(_CJK_KANA_RE.findall(s))
    if cjk_count == 0:
        return False
    latin_count = len(_LATIN_LETTER_RE.findall(s))
    return latin_count == 0 or cjk_count >= 3


def normalize_dialogue_quotes(
    text: str,
    raw_source: str = "",
    quote_style: str = DEFAULT_QUOTE_STYLE,
) -> str:
    """Unify inconsistent dialogue quotation marks (`「...」`, `'...'`, `\"...\"`, `«...»`) to one chosen style."""
    s = (text or "").strip()
    if not s or is_passthru_line(s):
        return s

    _, open_q, close_q = QUOTE_STYLES.get(quote_style, QUOTE_STYLES[DEFAULT_QUOTE_STYLE])

    def _wrap(inner: str) -> str:
        clean_inner = inner.strip()
        if not clean_inner:
            return ""
        return f"{open_q}{clean_inner}{close_q}"

    # 1. Replace Unicode paired dialogue quotes (Japanese 「」/『』, guillemets «», curly “”).
    for oq, cq in (("「", "」"), ("『", "』"), ("«", "»"), ("“", "”")):
        s = re.sub(
            re.escape(oq) + r"\s*([^\n" + re.escape(cq) + r"]*?)\s*" + re.escape(cq),
            lambda m: _wrap(m.group(1)),
            s,
        )

    # 2. Replace straight ASCII double quotes `"..."`.
    s = re.sub(r'"\s*([^"\n]+?)\s*"', lambda m: _wrap(m.group(1)), s)

    # 3. Replace ASCII/curly single quotes `'...'` only when used as dialogue delimiters (not apostrophes like `it's`).
    if (s.startswith("'") and s.endswith("'")) or (s.startswith("‘") and s.endswith("’")):
        s = _wrap(s[1:-1])
    else:
        s = re.sub(
            r"(^|[\s:：(（\[—–-])['‘]\s*([^'‘’\n]*[^\s'‘’\n])\s*['’](?=$|[\s.,!?;:）\])」』\"])",
            lambda m: f"{m.group(1)}{_wrap(m.group(2))}",
            s,
        )

    # 4. If original Japanese line is a standalone dialogue wrapped in 「...」/『...』 and no quotes remained, wrap it.
    src = (raw_source or "").strip()
    is_single_jp_dialogue = (
        (src.startswith("「") and src.endswith("」") and src.count("「") == 1 and src.count("」") == 1)
        or (src.startswith("『") and src.endswith("』") and src.count("『") == 1 and src.count("』") == 1)
    )
    if is_single_jp_dialogue and open_q not in s and close_q not in s:
        s = _wrap(s)

    return s


def _collect_latin_whitelist(
    raw_source: str = "",
    glossary_terms: Sequence[Mapping[str, Any]] = (),
    character_sheet: str = "",
) -> set[str]:
    """Build a lowercase whitelist of allowed ASCII words from source text, Glossary, and Character Sheet."""
    allowed = set(_COMMON_LOANWORDS)
    sources = [raw_source or "", character_sheet or ""]
    for g in glossary_terms:
        sources.append(str(g.get("term_vi", "")))
        sources.append(str(g.get("note", "")))
    for chunk in sources:
        for tok in _ASCII_WORD_RE.findall(chunk):
            if tok.isascii():
                allowed.add(tok.lower())
    return allowed


def find_foreign_word_leaks(
    translated: str,
    raw_source: str = "",
    glossary_terms: Sequence[Mapping[str, Any]] = (),
    character_sheet: str = "",
    *,
    ignore_capitalized: bool = False,
) -> list[str]:
    """Detect suspicious untranslated foreign ASCII words (e.g. `siesta`, `attitude`) outside Glossary/whitelist."""
    s = (translated or "").strip()
    if not s or is_passthru_line(s):
        return []
    allowed = _collect_latin_whitelist(raw_source, glossary_terms, character_sheet)
    leaks: list[str] = []
    seen: set[str] = set()
    for tok in _ASCII_WORD_RE.findall(s):
        if not tok.isascii() or len(tok) <= 2:
            continue
        low = tok.lower()
        if low in allowed or low in seen:
            continue
        is_English_noun_suffix = bool(re.search(r"(?:tion|sion|ment|ness|tude|able|ible|ious)$", low))
        if ignore_capitalized and tok[0].isupper() and not is_English_noun_suffix:
            continue
        if _FOREIGN_CLUSTER_RE.search(low):
            seen.add(low)
            leaks.append(tok)
    return leaks


def audit_translation_issues(
    raw_text: str,
    translated_text: str,
    glossary_terms: Sequence[Mapping[str, Any]] = (),
    *,
    quote_style: str = DEFAULT_QUOTE_STYLE,
    character_sheet: str = "",
) -> list[str]:
    """Return human-readable consistency warnings (Glossary mismatch, foreign words, CJK leak, quote style)."""
    vi = (translated_text or "").strip()
    raw = (raw_text or "").strip()
    if not vi or is_passthru_line(raw):
        return []

    issues: list[str] = []
    if _has_cjk_leak(vi):
        issues.append("Còn sót chữ Hán/tiếng Nhật chưa dịch.")

    for term in find_terms_in_text(raw, glossary_terms):
        expected_vi = str(term.get("term_vi", "")).strip()
        if not expected_vi:
            continue
        variants = [v.strip() for v in re.split(r"[/|]", expected_vi) if v.strip()]
        if variants and not any(v.lower() in vi.lower() for v in variants):
            issues.append(f"Thiếu tên/thuật ngữ Glossary: **{term['term_jp']}** → `{expected_vi}`")

    foreign = find_foreign_word_leaks(vi, raw, glossary_terms, character_sheet)
    if foreign:
        issues.append(f"Từ ngoại lai nghi chưa dịch/thiếu giải nghĩa: `{', '.join(foreign)}`")

    expected_norm = normalize_dialogue_quotes(vi, raw, quote_style=quote_style)
    if expected_norm != vi:
        style_label = QUOTE_STYLES.get(quote_style, QUOTE_STYLES[DEFAULT_QUOTE_STYLE])[1] + "..." + QUOTE_STYLES.get(quote_style, QUOTE_STYLES[DEFAULT_QUOTE_STYLE])[2]
        issues.append(f"Dấu ngoặc thoại chưa đồng nhất theo `{style_label}`.")

    return issues


def detect_unregistered_katakana(
    paragraphs: Sequence[Mapping[str, Any]],
    glossary_terms: Sequence[Mapping[str, Any]] = (),
    *,
    min_count: int = 2,
) -> list[tuple[str, int]]:
    """Find recurring Katakana names/terms in `paragraphs` not yet registered in Glossary."""
    registered = [str(g.get("term_jp", "")).strip() for g in glossary_terms if str(g.get("term_jp", "")).strip()]
    counts: dict[str, int] = {}
    for p in paragraphs:
        raw = str(p.get("raw_text", ""))
        if not raw or is_passthru_line(raw):
            continue
        for match in _KATAKANA_NAME_RE.finditer(raw):
            term = match.group(0)
            if any(term == reg or term in reg or reg in term for reg in registered):
                continue
            counts[term] = counts.get(term, 0) + 1
    items = [(k, c) for k, c in counts.items() if c >= min_count]
    items.sort(key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    return items[:15]


def _strip_source_echo(translated: str, raw_source: str) -> str:
    """Remove echoed Japanese source text if a local model repeats the input before translating."""
    out = _strip_think_blocks(translated).strip()
    src = (raw_source or "").strip()
    if not src:
        return out
    src_compact = re.sub(r"\s+", "", src)
    for _ in range(3):
        if out.startswith(src):
            out = out[len(src) :].lstrip(" \t\r\n:-—–→>")
            continue
        lines = out.splitlines()
        if lines and re.sub(r"\s+", "", lines[0]) == src_compact:
            out = "\n".join(lines[1:]).lstrip(" \t\r\n:-—–→>")
            continue
        break
    return out


def list_ollama_models(
    base_url: str = "http://localhost:11434",
    *,
    timeout: float = 3.0,
    http_get: Callable[..., Any] | None = None,
) -> list[str]:
    """Query Ollama's `/api/tags` endpoint and return installed model names."""
    root = _ollama_root_url(base_url)
    url = f"{root}/api/tags"
    get_fn = http_get if http_get is not None else _get_http_session().get
    try:
        resp = get_fn(url, timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Không kết nối được tới Ollama tại {root}. Hãy mở Ollama (hoặc chạy 'ollama serve') trước."
        ) from exc
    _force_utf8_encoding(resp)
    if resp.status_code >= 400:
        raise RuntimeError(f"Ollama trả về lỗi HTTP {resp.status_code}.")
    data = resp.json()
    return [str(m["name"]) for m in (data.get("models") or []) if m.get("name")]


_VISION_NAME_HINTS = (
    ("qwen3-vl", 0),
    ("qwen2.5vl", 1),
    ("qwen2.5-vl", 1),
    ("qwen2-vl", 2),
    ("minicpm-v", 3),
    ("llama3.2-vision", 4),
    ("mistral-small3", 5),
    ("gemma3", 6),
    ("translategemma", 7),
    ("llava", 8),
    ("moondream", 9),
    ("vision", 10),
    ("-vl", 10),
)


def _ollama_model_capabilities(
    model_name: str,
    base_url: str = "http://localhost:11434",
    *,
    timeout: float = 3.0,
    http_post: Callable[..., Any] | None = None,
) -> list[str] | None:
    """Query Ollama `/api/show` and return lowercase capability list, or None if unavailable."""
    root = _ollama_root_url(base_url)
    post_fn = http_post if http_post is not None else _get_http_session().post
    try:
        resp = post_fn(f"{root}/api/show", json={"model": model_name}, timeout=timeout)
        _force_utf8_encoding(resp)
        if getattr(resp, "status_code", 500) >= 400:
            return None
        data = resp.json() or {}
    except Exception:
        return None
    caps = data.get("capabilities")
    if isinstance(caps, list):
        return [str(c).strip().lower() for c in caps]
    return None


def _vision_priority(model_name: str) -> int:
    low = (model_name or "").strip().lower()
    for hint, rank in _VISION_NAME_HINTS:
        if hint in low:
            return rank
    return 50


def list_ollama_vision_models(
    base_url: str = "http://localhost:11434",
    *,
    timeout: float = 3.0,
    http_get: Callable[..., Any] | None = None,
    http_post: Callable[..., Any] | None = None,
) -> list[str]:
    """Return installed Ollama models capable of Vision, ranked by OCR quality."""
    try:
        models = list_ollama_models(base_url, timeout=timeout, http_get=http_get)
    except Exception:
        return []
    vision_models: list[str] = []
    for name in models:
        caps = _ollama_model_capabilities(name, base_url, timeout=timeout, http_post=http_post)
        if caps is not None:
            if "vision" in caps:
                vision_models.append(name)
        elif any(hint in name.lower() for hint, _ in _VISION_NAME_HINTS):
            vision_models.append(name)
    vision_models.sort(key=lambda m: (_vision_priority(m), m.lower()))
    return vision_models


def find_ollama_vision_model(
    base_url: str = "http://localhost:11434",
    exclude_model: str = "",
    *,
    timeout: float = 3.0,
    http_get: Callable[..., Any] | None = None,
    http_post: Callable[..., Any] | None = None,
) -> str | None:
    """Pick the best installed Vision-capable Ollama model, excluding `exclude_model`."""
    ex = (exclude_model or "").strip().lower()
    for candidate in list_ollama_vision_models(
        base_url,
        timeout=timeout,
        http_get=http_get,
        http_post=http_post,
    ):
        if candidate.strip().lower() != ex:
            return candidate
    return None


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
    quote_style: str | None = None,
    term_mode: str = DEFAULT_TERM_MODE,
) -> str:
    """Construct a compact tagged prompt with character sheet, glossary, and recent context."""
    sections: list[str] = []

    clean_sheet = _format_character_sheet(character_sheet)
    if clean_sheet:
        sections.append(f"### Hồ sơ nhân vật & Quy tắc xưng hô (Character Sheet):\n{clean_sheet}")

    if matched_glossary:
        glossary_lines = []
        for g in matched_glossary:
            note = str(g.get("note", "")).strip()
            suffix = f" ({note})" if note else ""
            glossary_lines.append(f"- {g['term_jp']} => {g['term_vi']}{suffix}")
        sections.append("### Glossary áp dụng BẮT BUỘC cho đoạn này (giữ đúng chính tả tên/thuật ngữ):\n" + "\n".join(glossary_lines))

    style_rules: list[str] = []
    if quote_style in QUOTE_STYLES:
        _, open_q, close_q = QUOTE_STYLES[quote_style]
        style_rules.append(
            f"- Dấu ngoặc thoại: BẮT BUỘC dùng thống nhất 100% cặp `{open_q}...{close_q}` cho mọi câu thoại (KHÔNG dùng `'...'` hay kiểu ngoặc khác)."
        )
    if term_mode == "keep_with_note":
        style_rules.append(
            "- Thuật ngữ: Nếu gặp thuật ngữ văn hóa Nhật / khái niệm đặc biệt khó chuyển ngữ, hãy giữ nguyên thuật ngữ đó và BẮT BUỘC kèm `(chú thích giải nghĩa tiếng Việt ngắn)` ngay bên cạnh ở lần đầu."
        )
    else:
        style_rules.append(
            "- Thuật ngữ: Dịch TOÀN BỘ khái niệm/từ vựng Nhật sang tiếng Việt thuần tự nhiên, TUYỆT ĐỐI KHÔNG tự đổi thành từ tiếng nước ngoài (như `siesta`, `attitude`); chỉ mở ngoặc giải thích ngắn nếu buộc giữ thuật ngữ gốc."
        )
    if style_rules:
        sections.append("### Quy tắc định dạng & thuật ngữ:\n" + "\n".join(style_rules))

    if context_pairs:
        ctx_lines = [f"- JP: {jp}\n  VI: {vi}" for jp, vi in context_pairs]
        sections.append("### Ngữ cảnh liền trước (tham khảo xưng hô, KHÔNG dịch lại):\n" + "\n".join(ctx_lines))

    item_blocks = [f"<<<{key}>>>\n{text}" for key, text in batch_items]
    sections.append(
        "### Các đoạn cần dịch sang TIẾNG VIỆT (Translate to Vietnamese ONLY; giữ đúng thẻ <<<key>>> trước mỗi đoạn, TUYỆT ĐỐI KHÔNG viết tiếng Trung hay tiếng Nhật):\n"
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
        if len(expected_keys) == 1 and cleaned and "<<<" not in cleaned:
            return _validate_parsed_keys({expected_keys[0]: cleaned}, expected_keys)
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
    system_instruction: str | None = None,
    image_data: tuple[bytes, str] | None = None,
) -> tuple[dict[str, str], int, int, str]:
    spec = get_provider_spec("gemini")
    resolved_model = (model or "").strip() or spec.default_model
    active_client = (
        client
        if client is not None
        else _get_gemini_client(resolve_api_key(api_key, provider="gemini"), timeout_seconds * 1000)
    )
    resolved_sys = (
        system_instruction
        if system_instruction is not None
        else (_SYSTEM_INSTRUCTION_JSON if json_mode else _SYSTEM_INSTRUCTION_TAGGED)
    )
    config = _build_gemini_config(
        system_instruction=resolved_sys,
        thinking_level=thinking_level,
        json_mode=json_mode,
    )

    contents: Any = prompt
    if image_data is not None:
        from google.genai import types

        contents = [types.Part.from_bytes(data=image_data[0], mime_type=image_data[1]), prompt]

    if stream and not json_mode and hasattr(active_client.models, "generate_content_stream"):
        stream_parser = _TaggedStreamParser(expected_keys, on_item=on_item)
        input_tokens = 0
        output_tokens = 0
        last_chunk: Any = None
        saw_text = False

        for chunk in active_client.models.generate_content_stream(
            model=resolved_model,
            contents=contents,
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
        contents=contents,
        config=config,
    )
    response_text = _extract_gemini_text(response)
    parsed = _parse_tagged_or_json(
        response_text,
        expected_keys,
        json_mode=json_mode,
        raw_text_mode=False,
        on_item=on_item,
    )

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
    system_instruction: str | None = None,
    image_data: tuple[bytes, str] | None = None,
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
    resolved_sys = (
        system_instruction
        if system_instruction is not None
        else (_SYSTEM_INSTRUCTION_JSON if json_mode else _SYSTEM_INSTRUCTION_TAGGED)
    )
    user_content: Any = prompt
    if image_data is not None:
        b64 = base64.b64encode(image_data[0]).decode("ascii")
        user_content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{image_data[1]};base64,{b64}"}},
        ]
    body: dict[str, Any] = {
        "model": resolved_model,
        "temperature": 0.3,
        "messages": [
            {"role": "system", "content": resolved_sys},
            {"role": "user", "content": user_content},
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
        _force_utf8_encoding(resp)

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
                _force_utf8_encoding(resp)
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

        for raw_line in _iter_utf8_lines(resp):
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

    parsed = _parse_tagged_or_json(
        content,
        expected_keys,
        json_mode=json_mode,
        raw_text_mode=False,
        on_item=on_item,
    )

    usage = data.get("usage") or {}
    input_tokens = int(usage.get("prompt_tokens", 0) or 0)
    output_tokens = int(usage.get("completion_tokens", 0) or 0)
    return parsed, input_tokens, output_tokens, resolved_model


def _parse_tagged_or_json(
    content: str,
    expected_keys: Sequence[str],
    *,
    json_mode: bool,
    raw_text_mode: bool,
    on_item: Callable[[str, str], None] | None,
) -> dict[str, str]:
    if raw_text_mode:
        clean_text = _strip_think_blocks(content).strip()
        if not clean_text:
            raise RuntimeError("AI trả về nội dung rỗng.")
        parsed = {expected_keys[0]: clean_text}
    elif json_mode and not expected_keys:
        raw_clean = _FENCE_RE.sub("", _strip_think_blocks(content).strip()).strip()
        parsed = {"_raw": raw_clean}
    else:
        parsed = (
            parse_translation_json(content, expected_keys)
            if json_mode
            else parse_tagged_translations(content, expected_keys)
        )
    if not json_mode and on_item is not None:
        for k in expected_keys:
            on_item(k, parsed[k])
    return parsed


def _call_ollama_native(
    prompt: str,
    expected_keys: Sequence[str],
    *,
    api_key: str | None,
    model: str,
    base_url: str | None,
    timeout_seconds: int,
    json_mode: bool,
    raw_text_mode: bool,
    stream: bool,
    on_item: Callable[[str, str], None] | None,
    http_post: Callable[..., Any] | None = None,
    system_instruction: str | None = None,
    image_data: tuple[bytes, str] | None = None,
) -> tuple[dict[str, str], int, int, str]:
    """Call Ollama's native `/api/chat` endpoint with explicit `num_ctx` and UTF-8 NDJSON decoding."""
    spec = get_provider_spec("ollama")
    resolved_model = (model or "").strip() or spec.default_model
    resolved_url = resolve_base_url(base_url, provider="ollama")
    root = _ollama_root_url(resolved_url)
    endpoint = f"{root}/api/chat"

    resolved_key = resolve_api_key(api_key, provider="ollama")
    headers = {"Content-Type": "application/json"}
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"

    use_stream = bool(stream and not json_mode)
    resolved_sys = (
        system_instruction
        if system_instruction is not None
        else (_SYSTEM_INSTRUCTION_JSON if json_mode else _SYSTEM_INSTRUCTION_TAGGED)
    )
    user_msg: dict[str, Any] = {"role": "user", "content": prompt}
    if image_data is not None:
        user_msg["images"] = [base64.b64encode(image_data[0]).decode("ascii")]
    if raw_text_mode:
        messages = [user_msg]
    else:
        messages = [
            {"role": "system", "content": resolved_sys},
            user_msg,
        ]

    body: dict[str, Any] = {
        "model": resolved_model,
        "messages": messages,
        "stream": use_stream,
        "options": {
            "num_ctx": 8192,
            "temperature": 0.2,
            "repeat_penalty": 1.08,
        },
    }
    if json_mode:
        body["format"] = "json"
    if "qwen3" in resolved_model.lower():
        body["think"] = False

    post_fn = http_post if http_post is not None else _get_http_session().post
    try:
        resp = post_fn(endpoint, headers=headers, json=body, timeout=timeout_seconds, stream=use_stream)
        _force_utf8_encoding(resp)

        if resp.status_code == 400:
            err_lower = (getattr(resp, "text", "") or "").lower()
            retried = False
            if "think" in err_lower and "think" in body:
                body.pop("think", None)
                retried = True
            if "format" in err_lower and "format" in body:
                body.pop("format", None)
                retried = True
            if retried:
                resp = post_fn(endpoint, headers=headers, json=body, timeout=timeout_seconds, stream=use_stream)
                _force_utf8_encoding(resp)
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Không kết nối được tới Ollama ({endpoint}): {exc}. Hãy mở ứng dụng Ollama (hoặc chạy 'ollama serve') trước khi dịch."
        ) from exc

    if resp.status_code >= 400:
        detail = (getattr(resp, "text", "") or "").strip()[:400]
        if image_data is not None and any(
            w in detail.lower() for w in ("vision", "image", "support", "multimodal", "missing data")
        ):
            raise RuntimeError(
                f"Model Ollama '{resolved_model}' không hỗ trợ đọc ảnh (Vision). "
                "Hãy chọn Google Gemini / OpenAI ở thanh bên hoặc tải model Vision cho Ollama (vd: `ollama pull translategemma:4b` hay `ollama pull qwen2.5vl:7b`)."
            )
        raise RuntimeError(f"Lỗi API Ollama (HTTP {resp.status_code}): {detail}")

    if use_stream and hasattr(resp, "iter_lines"):
        stream_parser = None if raw_text_mode else _TaggedStreamParser(expected_keys, on_item=on_item)
        raw_chunks: list[str] = []
        input_tokens = 0
        output_tokens = 0
        saw_text = False
        done_reason = ""

        for raw_line in _iter_utf8_lines(resp):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("data:"):
                line = line[5:].strip()
            if line == "[DONE]":
                break
            try:
                chunk_data = json.loads(line)
            except json.JSONDecodeError:
                continue

            if chunk_data.get("error"):
                raise RuntimeError(f"Lỗi API Ollama: {chunk_data['error']}")

            msg = chunk_data.get("message") or {}
            delta = msg.get("content") or ""
            if delta:
                saw_text = True
                if raw_text_mode:
                    raw_chunks.append(delta)
                else:
                    stream_parser.feed(delta)

            if chunk_data.get("prompt_eval_count") is not None:
                input_tokens = int(chunk_data.get("prompt_eval_count") or 0)
            if chunk_data.get("eval_count") is not None:
                output_tokens = int(chunk_data.get("eval_count") or 0)
            if chunk_data.get("done_reason"):
                done_reason = str(chunk_data["done_reason"])

        if not saw_text:
            raise RuntimeError(
                f"API Ollama trả về nội dung rỗng (done_reason={done_reason or 'unknown'})."
            )

        if raw_text_mode:
            parsed = _parse_tagged_or_json(
                "".join(raw_chunks),
                expected_keys,
                json_mode=False,
                raw_text_mode=True,
                on_item=on_item,
            )
            return parsed, input_tokens, output_tokens, resolved_model

        parsed = stream_parser.finish()
        return parsed, input_tokens, output_tokens, resolved_model

    data = resp.json()
    if data.get("error"):
        raise RuntimeError(f"Lỗi API Ollama: {data['error']}")

    msg = data.get("message") or {}
    content = (msg.get("content") or "").strip()
    if not content:
        choices = data.get("choices") or []
        if choices:
            content = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not content:
        reason = data.get("done_reason") or "unknown"
        raise RuntimeError(f"API Ollama trả về nội dung rỗng (done_reason={reason}).")

    parsed = _parse_tagged_or_json(
        content,
        expected_keys,
        json_mode=json_mode,
        raw_text_mode=raw_text_mode,
        on_item=on_item,
    )
    usage = data.get("usage") or {}
    input_tokens = int(data.get("prompt_eval_count") or usage.get("prompt_tokens") or 0)
    output_tokens = int(data.get("eval_count") or usage.get("completion_tokens") or 0)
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
    raw_text_mode: bool = False,
    stream: bool = True,
    on_item: Callable[[str, str], None] | None = None,
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
    system_instruction: str | None = None,
    image_data: tuple[bytes, str] | None = None,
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
                    system_instruction=system_instruction,
                    image_data=image_data,
                )
                return parsed, in_tok, out_tok, used_model, spec.id

            if spec.id == "ollama":
                parsed, in_tok, out_tok, used_model = _call_ollama_native(
                    prompt,
                    expected_keys,
                    api_key=api_key,
                    model=chosen_model,
                    base_url=base_url,
                    timeout_seconds=resolved_timeout,
                    json_mode=json_mode,
                    raw_text_mode=raw_text_mode,
                    stream=stream,
                    on_item=tracked_on_item if on_item is not None else None,
                    http_post=http_post,
                    system_instruction=system_instruction,
                    image_data=image_data,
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
                system_instruction=system_instruction,
                image_data=image_data,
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
    quote_style: str | None = None,
    term_mode: str = DEFAULT_TERM_MODE,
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
        if str(c.get("translated_text", "")).strip()
        and not is_passthru_line(str(c["raw_text"]))
        and not _has_cjk_leak(str(c["translated_text"]))
    ][-3:]

    key_to_id: dict[str, int] = {}
    key_to_source: dict[str, str] = {}
    key_to_label: dict[str, str] = {}
    batch_items: list[tuple[str, str]] = []
    if clean_title:
        batch_items.append((CHAPTER_TITLE_KEY, clean_title))
        key_to_source[CHAPTER_TITLE_KEY] = clean_title
        key_to_label[CHAPTER_TITLE_KEY] = "tiêu đề chương"
    for idx, p in enumerate(translatable, start=1):
        key = str(idx)
        raw_src = str(p["raw_text"]).strip()
        key_to_id[key] = int(p["id"])
        key_to_source[key] = raw_src
        key_to_label[key] = f"#{p['para_order']}" if p.get("para_order") is not None else key
        batch_items.append((key, raw_src))

    use_translategemma_raw = (
        spec.id == "ollama"
        and _is_translategemma_model(chosen_model)
        and len(batch_items) == 1
    )
    if use_translategemma_raw:
        prompt = _build_translategemma_prompt(batch_items[0][1])
    else:
        prompt = build_translation_prompt(
            batch_items,
            matched_glossary,
            context_pairs,
            character_sheet=character_sheet,
            quote_style=quote_style,
            term_mode=term_mode,
        )

    def _clean_item(key: str, text: str) -> str:
        raw_src = key_to_source.get(key, "")
        cleaned = _strip_source_echo(text, raw_src)
        if cleaned and quote_style in QUOTE_STYLES:
            cleaned = normalize_dialogue_quotes(cleaned, raw_src, quote_style=quote_style)
        return cleaned

    def _foreign_leaks_for(key: str, cleaned: str) -> list[str]:
        return find_foreign_word_leaks(
            cleaned,
            key_to_source.get(key, ""),
            matched_glossary,
            character_sheet,
            ignore_capitalized=True,
        )

    emitted_keys: set[str] = set()

    def handle_stream_item(key: str, text: str) -> None:
        cleaned = _clean_item(key, text)
        if not cleaned or _has_cjk_leak(cleaned) or _foreign_leaks_for(key, cleaned):
            return
        emitted_keys.add(key)
        if key == CHAPTER_TITLE_KEY:
            if on_chapter_title is not None:
                on_chapter_title(cleaned)
        elif key in key_to_id and on_paragraph is not None:
            on_paragraph(key_to_id[key], cleaned)

    parsed, input_tokens, output_tokens, used_model, used_provider = _call_provider(
        prompt,
        [k for k, _ in batch_items],
        provider=spec.id,
        api_key=api_key,
        model=chosen_model,
        base_url=base_url,
        thinking_level=thinking_level,
        json_mode=False,
        raw_text_mode=use_translategemma_raw,
        stream=stream,
        on_item=handle_stream_item,
        client=client,
        http_post=http_post,
    )

    translations = dict(local_resolved)
    resolved_by_key: dict[str, str] = {}
    repair_items: list[tuple[str, str, str]] = []

    for key in key_to_id:
        cleaned = _clean_item(key, parsed[key])
        if not cleaned:
            repair_items.append((key, key_to_source[key], "bị lặp lại nguyên văn tiếng Nhật"))
        elif _has_cjk_leak(cleaned):
            repair_items.append((key, key_to_source[key], "bị lẫn chữ Hán/tiếng Trung/tiếng Nhật"))
        else:
            leaks = _foreign_leaks_for(key, cleaned)
            if leaks and key not in emitted_keys:
                repair_items.append((key, key_to_source[key], f"sót từ tiếng nước ngoài ({', '.join(leaks)})"))
            else:
                resolved_by_key[key] = cleaned

    # Auto-retry leaked items one by one so a single stubborn line never drags down other lines.
    if repair_items:
        for key, raw_src, reason in repair_items:
            use_retry_raw = spec.id == "ollama" and _is_translategemma_model(chosen_model)
            if use_retry_raw:
                retry_prompt = _build_translategemma_prompt(raw_src)
            else:
                retry_prompt = build_translation_prompt(
                    [(key, raw_src)],
                    matched_glossary,
                    context_pairs,
                    character_sheet=character_sheet,
                    quote_style=quote_style,
                    term_mode=term_mode,
                ) + (
                    "\n\n### CẢNH BÁO SỬA LỖI BẮT BUỘC:\n"
                    f"Lần dịch trước đoạn {key} gặp lỗi ({reason}). "
                    "Hãy dịch lại câu này 100% sang TIẾNG VIỆT tự nhiên (cấm chữ Hán/Trung, cấm chép lại tiếng Nhật, cấm dùng từ ngoại lai chưa dịch)."
                )
            try:
                retry_parsed, r_in, r_out, _, _ = _call_provider(
                    retry_prompt,
                    [key],
                    provider=spec.id,
                    api_key=api_key,
                    model=chosen_model,
                    base_url=base_url,
                    thinking_level=thinking_level,
                    json_mode=False,
                    raw_text_mode=use_retry_raw,
                    stream=False,
                    client=client,
                    http_post=http_post,
                )
                input_tokens += r_in
                output_tokens += r_out
            except Exception:
                retry_parsed = {}

            candidate = _clean_item(key, retry_parsed[key]) if key in retry_parsed else ""
            if candidate and not _has_cjk_leak(candidate):
                resolved_by_key[key] = candidate
                if on_paragraph is not None and key not in emitted_keys:
                    on_paragraph(key_to_id[key], candidate)
            elif "ngoại lai" in reason:
                fallback_text = _clean_item(key, parsed[key])
                resolved_by_key[key] = fallback_text
                if on_paragraph is not None and key not in emitted_keys:
                    on_paragraph(key_to_id[key], fallback_text)
            else:
                resolved_by_key[key] = _clean_item(key, parsed[key])

    empty_echo_keys: list[str] = []
    non_vi_keys: list[str] = []
    for key, para_id in key_to_id.items():
        final_text = resolved_by_key[key]
        if not final_text:
            empty_echo_keys.append(key_to_label[key])
        elif _has_cjk_leak(final_text):
            non_vi_keys.append(key_to_label[key])
        else:
            translations[para_id] = final_text

    if empty_echo_keys:
        raise ValueError(
            "AI chỉ lặp lại nguyên văn tiếng Nhật mà không dịch sang tiếng Việt "
            f"(đoạn: {', '.join(empty_echo_keys)}). Hãy thử lại hoặc chọn model khác."
        )
    if non_vi_keys:
        raise ValueError(
            "AI đã trả về chữ Hán/tiếng Trung/tiếng Nhật thay vì tiếng Việt "
            f"(đoạn: {', '.join(non_vi_keys)}). Hãy thử dịch lại cụm này hoặc đổi model khác."
        )

    cleaned_title_vi: str | None = None
    if clean_title:
        candidate_title = _clean_item(CHAPTER_TITLE_KEY, parsed.get(CHAPTER_TITLE_KEY, "")) or parsed.get(
            CHAPTER_TITLE_KEY
        )
        if candidate_title and _has_cjk_leak(candidate_title):
            raise ValueError("AI đã trả về tiêu đề chương bằng tiếng Trung/tiếng Nhật thay vì tiếng Việt.")
        cleaned_title_vi = candidate_title

    return TranslationResult(
        translations=translations,
        matched_glossary_count=len(matched_glossary),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model=used_model,
        chapter_title_vi=cleaned_title_vi,
        provider=used_provider,
        local_reused_count=local_reused_count,
    )


def extract_glossary_with_ai(
    paragraphs: Sequence[Mapping[str, Any]],
    *,
    existing_glossary: Sequence[Mapping[str, Any]] = (),
    existing_character_sheet: str = "",
    provider: str = DEFAULT_PROVIDER,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Scan chapter paragraphs (and existing Vietnamese drafts) to extract consistent Glossary & Character Sheet."""
    spec = get_provider_spec(provider)
    chosen_model = (model or "").strip() or spec.default_model

    samples: list[str] = []
    char_budget = 0
    for p in paragraphs:
        raw = str(p.get("raw_text", "")).strip()
        if not raw or is_passthru_line(raw):
            continue
        vi = str(p.get("translated_text", "")).strip()
        entry = f"- JP: {raw}"
        if vi and not _has_cjk_leak(vi):
            entry += f"\n  VI (đã dịch): {vi}"
        if char_budget + len(entry) > 4500 and samples:
            break
        samples.append(entry)
        char_budget += len(entry)
        if len(samples) >= 35:
            break

    if not samples:
        return {
            "terms": [],
            "character_sheet": existing_character_sheet,
            "input_tokens": 0,
            "output_tokens": 0,
            "model": chosen_model,
            "provider": spec.id,
        }

    sections: list[str] = []
    if existing_character_sheet.strip():
        sections.append(f"### Hồ sơ nhân vật hiện có:\n{existing_character_sheet.strip()}")
    if existing_glossary:
        ex_lines = [f"- {g['term_jp']} => {g['term_vi']}" for g in existing_glossary[:40]]
        sections.append("### Glossary hiện có (giữ đồng nhất, chỉ bổ sung hoặc hoàn thiện):\n" + "\n".join(ex_lines))
    sections.append(
        "### Các đoạn trích cần phân tích tên nhân vật, địa danh, thuật ngữ & xưng hô:\n" + "\n".join(samples)
    )
    prompt = "\n\n".join(sections)

    parsed, in_tok, out_tok, used_model, used_provider = _call_provider(
        prompt,
        (),
        provider=spec.id,
        api_key=api_key,
        model=chosen_model,
        base_url=base_url,
        thinking_level=thinking_level,
        json_mode=True,
        stream=False,
        client=client,
        http_post=http_post,
        system_instruction=_SYSTEM_INSTRUCTION_GLOSSARY_EXTRACT,
    )
    raw_json = parsed.get("_raw", "{}")
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"AI trả về JSON Glossary không hợp lệ: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("AI không trả về JSON object hợp lệ khi trích Glossary.")

    valid_categories = {"character", "place", "skill", "term", "other"}
    cleaned_terms: list[dict[str, str]] = []
    seen_jp: set[str] = set()
    for item in data.get("terms") or []:
        if not isinstance(item, dict):
            continue
        t_jp = str(item.get("term_jp", "")).strip()
        t_vi = str(item.get("term_vi", "")).strip()
        if not t_jp or not t_vi or t_jp in seen_jp or _has_cjk_leak(t_vi):
            continue
        cat = str(item.get("category", "other")).strip().lower()
        if cat not in valid_categories:
            cat = "other"
        note = str(item.get("note", "")).strip()
        seen_jp.add(t_jp)
        cleaned_terms.append({"term_jp": t_jp, "term_vi": t_vi, "category": cat, "note": note})

    sheet = _format_character_sheet(data.get("character_sheet")) or existing_character_sheet.strip()
    return {
        "terms": cleaned_terms,
        "character_sheet": sheet,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "model": used_model,
        "provider": used_provider,
    }


def _format_character_sheet(raw_val: Any) -> str:
    """Convert string, list, or dict `character_sheet` values into readable multi-line text."""
    if raw_val is None:
        return ""
    if isinstance(raw_val, str):
        s = raw_val.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed_obj = ast.literal_eval(s)
                if isinstance(parsed_obj, (dict, list)):
                    return _format_character_sheet(parsed_obj)
            except (ValueError, SyntaxError):
                pass
        return s
    if isinstance(raw_val, list):
        return "\n".join(f"- {str(item).strip()}" for item in raw_val if str(item).strip())
    if isinstance(raw_val, dict):
        lines: list[str] = []
        for k, v in raw_val.items():
            key_s = str(k).strip()
            if not key_s:
                continue
            if isinstance(v, dict):
                detail = ", ".join(f"{dk}: {dv}" for dk, dv in v.items() if str(dv).strip())
            elif isinstance(v, list):
                detail = ", ".join(str(x).strip() for x in v if str(x).strip())
            else:
                detail = str(v).strip()
            lines.append(f"- {key_s}: {detail}" if detail else f"- {key_s}")
        return "\n".join(lines)
    return str(raw_val).strip()


def _infer_image_mime(image_bytes: bytes, hint_name: str = "") -> str:
    """Infer image MIME type from filename or magic bytes."""
    if hint_name:
        guessed, _ = mimetypes.guess_type(hint_name)
        if guessed and guessed.startswith("image/"):
            return guessed
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def translate_image_text(
    image_source: Path | str | bytes,
    *,
    mime_type: str = "",
    filename: str = "",
    glossary_terms: Sequence[Mapping[str, Any]] = (),
    surrounding_context: Sequence[Mapping[str, Any]] = (),
    character_sheet: str = "",
    quote_style: str | None = None,
    term_mode: str = DEFAULT_TERM_MODE,
    provider: str = DEFAULT_PROVIDER,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    vision_fallback: bool = True,
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
    http_get: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Read and translate Japanese text embedded inside an illustration into a standalone note."""
    if isinstance(image_source, (bytes, bytearray)):
        img_bytes = bytes(image_source)
        hint_name = filename
    else:
        img_path = Path(image_source)
        if not img_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file ảnh minh họa: {img_path}")
        img_bytes = img_path.read_bytes()
        hint_name = filename or img_path.name

    if not img_bytes:
        raise ValueError("File ảnh rỗng, không thể đọc nội dung.")

    resolved_mime = mime_type.strip() or _infer_image_mime(img_bytes, hint_name)
    sections: list[str] = []

    clean_sheet = _format_character_sheet(character_sheet)
    if clean_sheet:
        sections.append(f"### Hồ sơ nhân vật & Quy tắc xưng hô:\n{clean_sheet}")

    if glossary_terms:
        g_lines = []
        for g in list(glossary_terms)[:35]:
            note = str(g.get("note", "")).strip()
            suffix = f" ({note})" if note else ""
            g_lines.append(f"- {g['term_jp']} => {g['term_vi']}{suffix}")
        sections.append("### Glossary của bộ truyện:\n" + "\n".join(g_lines))

    valid_ctx = [
        (str(c.get("raw_text", "")).strip(), str(c.get("translated_text", "")).strip())
        for c in surrounding_context
        if str(c.get("translated_text", "")).strip()
        and not is_passthru_line(str(c.get("raw_text", "")))
        and not _has_cjk_leak(str(c.get("translated_text", "")))
    ][-3:]
    if valid_ctx:
        ctx_lines = [f"- JP: {jp}\n  VI: {vi}" for jp, vi in valid_ctx]
        sections.append("### Ngữ cảnh đoạn văn gần ảnh (tham khảo xưng hô):\n" + "\n".join(ctx_lines))

    style_notes: list[str] = []
    if quote_style in QUOTE_STYLES:
        _, open_q, close_q = QUOTE_STYLES[quote_style]
        style_notes.append(f"- Nếu có lời thoại trong ảnh, dùng ngoặc `{open_q}...{close_q}`.")
    if term_mode == "keep_with_note":
        style_notes.append("- Nếu giữ thuật ngữ đặc thù trong ảnh, kèm `(chú thích giải nghĩa)` ngắn gọn.")
    else:
        style_notes.append("- Dịch toàn bộ chữ trong ảnh sang tiếng Việt tự nhiên, không chèn chữ Hán hay tiếng Anh vô cớ.")
    sections.append("### Yêu cầu:\n" + "\n".join(style_notes) + "\nHãy kiểm tra ảnh đính kèm và trả về JSON.")

    base_prompt = "\n\n".join(sections)
    spec = get_provider_spec(provider)
    active_model = (model or "").strip() or spec.default_model
    fallback_from_model = ""
    can_probe_ollama = spec.id == "ollama" and vision_fallback and (http_post is None or http_get is not None)

    if can_probe_ollama:
        resolved_ollama_url = resolve_base_url(base_url, provider="ollama")
        caps = _ollama_model_capabilities(active_model, resolved_ollama_url, http_post=http_post)
        if caps is not None and "vision" not in caps:
            alt = find_ollama_vision_model(
                resolved_ollama_url,
                exclude_model=active_model,
                http_get=http_get,
                http_post=http_post,
            )
            if alt:
                fallback_from_model = active_model
                active_model = alt

    def _invoke(target_model: str, prompt_text: str) -> tuple[dict[str, str], int, int, str, str]:
        return _call_provider(
            prompt_text,
            (),
            provider=provider,
            api_key=api_key,
            model=target_model,
            base_url=base_url,
            thinking_level=thinking_level,
            json_mode=True,
            stream=False,
            client=client,
            http_post=http_post,
            system_instruction=_SYSTEM_INSTRUCTION_IMAGE_TRANSLATE,
            image_data=(img_bytes, resolved_mime),
        )

    try:
        parsed, in_tok, out_tok, used_model, used_provider = _invoke(active_model, base_prompt)
    except RuntimeError as exc:
        if can_probe_ollama and "không hỗ trợ đọc ảnh" in str(exc):
            alt = find_ollama_vision_model(
                resolve_base_url(base_url, provider="ollama"),
                exclude_model=active_model,
                http_get=http_get,
                http_post=http_post,
            )
            if alt:
                fallback_from_model = active_model
                active_model = alt
                parsed, in_tok, out_tok, used_model, used_provider = _invoke(active_model, base_prompt)
            else:
                raise
        else:
            raise

    def _parse_image_payload(raw_payload: str) -> tuple[bool, str, str]:
        try:
            obj = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"AI trả về JSON đọc ảnh không hợp lệ: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError("AI không trả về JSON object hợp lệ khi đọc chữ trong ảnh.")
        jp_txt = str(obj.get("extracted_jp", "") or "").strip()
        vi_txt = str(obj.get("caption_vi", "") or "").strip()
        return bool(obj.get("has_text")) and bool(vi_txt), jp_txt, vi_txt

    has_text, extracted_jp, caption_vi = _parse_image_payload(parsed.get("_raw", "{}"))

    if has_text and (_has_cjk_leak(caption_vi) or _CJK_KANA_RE.search(caption_vi)):
        retry_prompt = base_prompt + (
            f"\n\n### SỬA LỖI BẮT BUỘC:\n"
            f"`caption_vi` trước đó (`{caption_vi}`) vẫn còn sót chữ Hán/tiếng Nhật. "
            "Hãy dịch 100% nội dung trong ảnh sang TIẾNG VIỆT thuần túy, TUYỆT ĐỐI KHÔNG để ký tự chữ Hán/Kana nào trong `caption_vi`."
        )
        r_parsed, r_in, r_out, _, _ = _invoke(active_model, retry_prompt)
        in_tok += r_in
        out_tok += r_out
        r_has, r_jp, r_vi = _parse_image_payload(r_parsed.get("_raw", "{}"))
        if r_has and not _CJK_KANA_RE.search(r_vi):
            has_text, extracted_jp, caption_vi = r_has, (r_jp or extracted_jp), r_vi
        elif _CJK_KANA_RE.search(r_vi or caption_vi):
            raise ValueError("Bản dịch chữ trên ảnh vẫn còn lẫn chữ Hán/tiếng Nhật, vui lòng thử lại hoặc dùng model Vision mạnh hơn.")

    if has_text:
        if quote_style in QUOTE_STYLES:
            caption_vi = normalize_dialogue_quotes(caption_vi, quote_style=quote_style)
    else:
        caption_vi = ""

    return {
        "has_text": has_text,
        "extracted_jp": extracted_jp,
        "caption_vi": caption_vi,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "model": used_model,
        "provider": used_provider,
        "fallback_from_model": fallback_from_model,
    }
###fsdfsdfsdf