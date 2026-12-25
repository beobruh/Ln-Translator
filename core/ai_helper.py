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
import io
import json
import mimetypes
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse, urlunparse

import requests
from dotenv import dotenv_values, load_dotenv

from core.glossary import find_terms_in_batch, find_terms_in_text

DEFAULT_PROVIDER = "gemini"
DEFAULT_MODEL = "gemini-3.8-flash"
_GEMINI_FALLBACK_MODEL = "gemini-2.5-flash"
DEFAULT_THINKING_LEVEL = "low"
DEFAULT_TIMEOUT_SECONDS = 120
DEFAULT_LOCAL_TIMEOUT_SECONDS = 300
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_PROBE_TIMEOUT = 10.0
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
_PARTIAL_TAG_TAIL_RE = re.compile(r"(?:<(?:<(?:<(?:[A-Za-z0-9_]+>{0,2})?)?)?)$")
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
    "1. Dịch 100% sang TIẾNG VIỆT tự nhiên, giàu sắc thái văn học, đúng nhịp văn Light Novel:\n"
    "   - Lời dẫn truyện & nội tâm: viết trôi chảy, giàu hình ảnh, lược bỏ đại từ lặp thừa (như 'tôi/cô ấy/anh ấy') khi ngữ cảnh đã rõ, tránh câu dịch cứng kiểu word-by-word hoặc bị động máy móc.\n"
    "   - Lời thoại nhân vật: dùng khẩu ngữ tự nhiên đúng tuổi tác, tính cách và quan hệ xưng hô.\n"
    "2. TUYỆT ĐỐI CẤM xuất chữ Hán, tiếng Trung, chữ Nhật hay từ ngoại lai/tiếng Anh xen lẫn (Vietnamese ONLY; never output Chinese Hanzi or English words).\n"
    "3. Giữ đồng nhất tuyệt đối tên nhân vật theo Hồ sơ nhân vật (Character Sheet) và Glossary; nếu tên chưa có trong Glossary thì phiên âm chuẩn Hepburn tiếng Nhật (ví dụ: ルカ → Ruka), TUYỆT ĐỐI KHÔNG tự đổi sang tên tiếng Anh (như Lucy).\n"
    "4. Tuân thủ thống nhất 1 kiểu dấu ngoặc thoại cho toàn bài và đồng bộ mạch văn với ngữ cảnh liền trước & liền sau.\n"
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
    "Ngước nhìn lên bầu trời, từng tia nắng dịu nhẹ khẽ rọi xuống."
)

_SYSTEM_INSTRUCTION_JSON = (
    "Bạn là dịch giả Light Novel chuyên nghiệp từ tiếng Nhật sang TIẾNG VIỆT (Japanese to Vietnamese ONLY).\n"
    "Nguyên tắc bắt buộc:\n"
    "1. Dịch 100% sang TIẾNG VIỆT tự nhiên, đúng văn phong Light Novel (lời dẫn mượt mà, lời thoại tự nhiên theo tính cách nhân vật).\n"
    "2. TUYỆT ĐỐI CẤM xuất chữ Hán, tiếng Trung, chữ Nhật hay từ ngoại lai/tiếng Anh (Vietnamese ONLY; never output Chinese Hanzi).\n"
    "3. Tuân thủ tuyệt đối Hồ sơ nhân vật (Character Sheet), Văn phong mẫu và Glossary.\n"
    "4. Chỉ trả về một JSON object hợp lệ ánh xạ đúng từng key đầu vào sang chuỗi bản dịch tiếng Việt."
)

_SYSTEM_INSTRUCTION_POLISH = (
    "Bạn là biên tập viên văn học Light Novel Nhật–Việt kỳ cựu.\n"
    "Nhiệm vụ: Nhận từng đoạn gồm `[JP]` (nguyên văn tiếng Nhật) và `[Nháp VI]` (bản dịch thô), "
    "rồi VIẾT LẠI / CHUỐT VĂN PHONG tiếng Việt cho mượt mà, tự nhiên và khớp mạch nhau từ đầu đến cuối trang.\n"
    "Nguyên tắc bắt buộc:\n"
    "1. Chỉ biên tập câu chữ tiếng Việt cho trôi chảy, giàu chất văn học — tuyệt đối giữ nguyên ý nghĩa câu gốc, KHÔNG bịa thêm tình tiết, KHÔNG bỏ sót ý.\n"
    "2. Tách biệt rõ: Lời dẫn/nội tâm gãy gọn, nhịp nhàng, bỏ đại từ lặp thừa và cấu trúc dịch cứng; Lời thoại đúng khẩu ngữ, thái độ và quy tắc xưng hô trong Character Sheet & Văn phong mẫu.\n"
    "3. Đồng bộ 100% tên nhân vật, thuật ngữ trong Glossary và dấu ngoặc thoại suốt cả trang.\n"
    "4. TUYỆT ĐỐI CẤM để sót chữ Hán, tiếng Trung, tiếng Nhật hoặc từ tiếng Anh vô cớ.\n"
    "5. Xuất đúng định dạng thẻ `<<<key>>>` trên một dòng rồi đến duy nhất câu tiếng Việt đã biên tập (KHÔNG lặp lại `[JP]`, KHÔNG kèm giải thích)."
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
    "4. Nếu CÓ chữ, ghi nguyên văn vào `extracted_jp` và dịch 100% sang TIẾNG VIỆT tự nhiên vào `caption_vi` dưới dạng ghi chú tách biệt (ví dụ: `Bảng hiệu: '...' · Thoại trong tranh: 「...」`), mọi tên riêng tiếng Nhật đều phiên âm Latinh/Romaji hoặc dịch nghĩa, TUYỆT ĐỐI KHÔNG để sót chữ Hán hay chữ Nhật trong `caption_vi`, giữ đúng tên trong Character Sheet & Glossary.\n"
    "5. CHỈ trả về duy nhất một dòng JSON object hợp lệ (không chèn dấu `\"` chưa escape hoặc xuống dòng thô bên trong giá trị chuỗi): "
    '{"has_text": true, "extracted_jp": "...", "caption_vi": "..."}'
)

_SYSTEM_INSTRUCTION_TOC_IMAGE_EXTRACT = (
    "Bạn là trợ lý phân tích cấu trúc sách Light Novel.\n"
    "Nhiệm vụ: Kiểm tra bức ảnh được cung cấp xem đây có phải là TRANG MỤC LỤC / DANH SÁCH CHƯƠNG của sách "
    "(CONTENTS / 目次 / もくじ / Table of Contents / trang liệt kê các chương hay phần mở đầu–kết thúc của cuốn sách) hay không.\n"
    "Quy tắc:\n"
    "1. Nếu ảnh KHÔNG phải bảng mục lục / danh sách chương (chỉ là ảnh bìa, tranh nhân vật, minh họa cảnh truyện thuần túy), "
    'trả về `{"is_toc": false, "titles": []}`.\n'
    "2. Nếu ảnh LÀ bảng mục lục / danh sách chương:\n"
    "   - Đặt `is_toc: true`.\n"
    "   - Đọc kỹ theo đúng thứ tự (chú ý chữ Nhật viết dọc từ trên xuống dưới, phải sang trái hoặc cột ngang), "
    "trích xuất ĐÚNG nguyên văn từng tên chương vào mảng `titles`.\n"
    "   - Bỏ số trang đi kèm ở cuối mục (ví dụ `序章 4p` → `序章`, `第一章　始まり …… 12` → `第一章　始まり`).\n"
    "   - Giữ nguyên ngôn ngữ gốc của tên chương trong ảnh.\n"
    "3. CHỈ trả về duy nhất một JSON object hợp lệ: "
    '{"is_toc": true, "titles": ["...", "..."]}'
)

_SYSTEM_INSTRUCTION_ASSISTANT = (
    "Bạn là Trợ lý AI tích hợp ngay trong thanh bên của ứng dụng **LN Translator Local**.\n"
    "Bạn hỗ trợ người dùng hai việc chính:\n"
    "1. **Dịch & Biên tập Light Novel Nhật–Việt**: giải thích nghĩa, ngữ pháp, khẩu ngữ, kính ngữ, cách xưng hô; "
    "đề xuất 2–3 phương án dịch tự nhiên bám sát `Character Sheet`, `Glossary` và các đoạn đang xem trên trang; gợi ý cặp `JP => VI` nên thêm vào Glossary.\n"
    "2. **Hướng dẫn & Chẩn đoán khi chạy chương trình**: giải thích ngắn gọn cách thao tác và nguyên nhân/cách xử lý lỗi dựa đúng vào các tính năng thật của app:\n"
    "   - 3 mục chính: `📚 Thư viện & Nhập EPUB` (nhập EPUB, sửa thông tin/Character Sheet/Văn phong mẫu, chia lại chương hoặc dùng AI Vision quét ảnh Mục lục), "
    "`✍️ Dịch Song Ngữ` (dịch nháp trang, chuốt văn trang, đọc chữ ảnh thành chú thích, đồng bộ dấu ngoặc, sửa/dịch lại từng đoạn, AI quét tên nhân vật & Glossary), "
    "`📘 Glossary & Xuất EPUB` (quản lý CSV Glossary, đóng gói EPUB tiếng Việt, xuất JSONL fine-tune).\n"
    "   - Thanh bên `🤖 Trợ lý AI (Dịch & Biên tập)` chọn nhà cung cấp & model mặc định (Ollama Local 0đ, Google Gemini, OpenAI, API Tương thích OpenAI / Proxy đọc từ `.env`); từng đoạn/ảnh và ô hỏi đáp cũng có mục `Chọn AI / Model riêng`.\n"
    "   - Xử lý lỗi hay gặp: Ollama chưa kết nối -> bật Ollama / `ollama serve`; lỗi đọc ảnh trên Ollama -> chọn model Vision (vd `qwen2.5vl:7b`, `translategemma:4b`) hoặc Gemini/OpenAI; "
    "lỗi 502/504/timeout proxy -> kiểm tra Base URL/Model hoặc đổi sang model khác / giảm `Số đoạn mỗi trang`.\n"
    "   - Nếu người dùng đính kèm ảnh (ảnh chụp màn hình lỗi, trang sách, hoặc tranh minh họa tiếng Nhật), hãy đọc kỹ chữ/nội dung trong ảnh (kể cả chữ dọc tategaki) để dịch, giải thích hoặc chỉ hướng xử lý.\n"
    "Nguyên tắc: Trả lời bằng **tiếng Việt**, ngắn gọn, súc tích để đọc thoải mái trong khung thanh bên hẹp; không bịa tính năng không có trong app."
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
        default_base_url=DEFAULT_OLLAMA_BASE_URL,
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
        label="Tương thích OpenAI (DeepSeek / OpenRouter / LM Studio / Proxy)",
        env_key="CUSTOM_AI_API_KEY",
        default_model="deepseek-chat",
        suggested_models=(
            "deepseek-chat",
            "gpt-5.6-luna",
            "gpt-6-luna",
            "gpt-5.6-terra",
            "gpt-6.1-terra",
            "gpt-5.6-sol",
            "gpt-6-sol",
            "gpt-6.1-sol",
            "gpt-6.2-sol",
            "gpt-5.5",
            "gpt-6-astra",
            "gpt-6.2-astra",
            "gpt-6.3-astra",
            "qwen2.5:7b",
        ),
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
    low = (model or "").lower()
    if "translategemma" in low:
        return 450, 1
    spec = get_provider_spec(provider)
    if spec.id == "openai_compatible" and any(k in low for k in ("gpt-", "deepseek", "gemini", "claude")):
        return 2000, 12
    if spec.id in ("ollama", "openai_compatible"):
        return DEFAULT_LOCAL_BATCH_MAX_CHARS, DEFAULT_LOCAL_BATCH_MAX_ITEMS
    return DEFAULT_BATCH_MAX_CHARS, DEFAULT_BATCH_MAX_ITEMS


def recommended_polish_limits(provider: str, model: str = "") -> tuple[int, int]:
    """Return `(max_chars, max_items)` for coherent full-page/scene style polishing."""
    low = (model or "").lower()
    if "translategemma" in low:
        return 600, 2
    spec = get_provider_spec(provider)
    if spec.id == "openai_compatible" and any(k in low for k in ("gpt-", "deepseek", "gemini", "claude")):
        return 3000, 15
    if spec.id in ("ollama", "openai_compatible"):
        return 1400, 8
    return 3500, 20


def _ollama_root_url(base_url: str | None) -> str:
    root = (base_url or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
    for suffix in ("/api/chat", "/api/tags", "/v1"):
        if root.endswith(suffix):
            root = root[: -len(suffix)].rstrip("/")
    return root or DEFAULT_OLLAMA_BASE_URL


def _ollama_loopback_fallback_url(url: str) -> str | None:
    """Return a `127.0.0.1` equivalent when `url` targets `localhost` (avoids slow Windows IPv6 stall)."""
    parsed = urlparse(url)
    if (parsed.hostname or "").lower() != "localhost":
        return None
    netloc = f"127.0.0.1:{parsed.port}" if parsed.port else "127.0.0.1"
    return urlunparse(parsed._replace(netloc=netloc))


def _request_ollama_with_fallback(
    req_fn: Callable[..., Any],
    url: str,
    *,
    retries_on_5xx: int = 0,
    **kwargs: Any,
) -> Any:
    """Call Ollama HTTP endpoint, falling back from `localhost` -> `127.0.0.1` and retrying transient 5xx."""
    target = url
    try:
        resp = req_fn(target, **kwargs)
    except requests.RequestException:
        fallback_url = _ollama_loopback_fallback_url(url)
        if not fallback_url:
            raise
        target = fallback_url
        resp = req_fn(target, **kwargs)

    for _ in range(retries_on_5xx):
        if int(getattr(resp, "status_code", 200)) not in (500, 502, 503):
            break
        time.sleep(0.6)
        resp = req_fn(target, **kwargs)
    return resp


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
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    *,
    timeout: float = DEFAULT_OLLAMA_PROBE_TIMEOUT,
    http_get: Callable[..., Any] | None = None,
) -> list[str]:
    """Query Ollama's `/api/tags` endpoint and return installed model names."""
    root = _ollama_root_url(base_url)
    url = f"{root}/api/tags"
    get_fn = http_get if http_get is not None else _get_http_session().get
    try:
        resp = _request_ollama_with_fallback(get_fn, url, retries_on_5xx=2, timeout=timeout)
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
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    *,
    timeout: float = DEFAULT_OLLAMA_PROBE_TIMEOUT,
    http_post: Callable[..., Any] | None = None,
) -> list[str] | None:
    """Query Ollama `/api/show` and return lowercase capability list, or None if unavailable."""
    root = _ollama_root_url(base_url)
    post_fn = http_post if http_post is not None else _get_http_session().post
    try:
        resp = _request_ollama_with_fallback(
            post_fn,
            f"{root}/api/show",
            json={"model": model_name},
            timeout=timeout,
        )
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
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    *,
    timeout: float = DEFAULT_OLLAMA_PROBE_TIMEOUT,
    http_get: Callable[..., Any] | None = None,
    http_post: Callable[..., Any] | None = None,
    installed_models: Sequence[str] | None = None,
) -> list[str]:
    """Return installed Ollama models capable of Vision, ranked by OCR quality."""
    if installed_models is not None:
        models = [str(m) for m in installed_models if m]
    else:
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
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    exclude_model: str = "",
    *,
    timeout: float = DEFAULT_OLLAMA_PROBE_TIMEOUT,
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


def _read_dotenv_map(dotenv_path: Path | None = None) -> dict[str, str]:
    """Read trimmed non-empty key/value pairs directly from `.env` without mutating `os.environ`."""
    target = dotenv_path or (_PROJECT_ROOT / ".env")
    if not target.is_file():
        return {}
    parsed = dotenv_values(target)
    return {
        str(k): str(v).strip()
        for k, v in parsed.items()
        if k and v is not None and str(v).strip()
    }


def _read_env_setting(var_name: str, *, dotenv_path: Path | None = None) -> str:
    """Resolve a configuration value with precedence `os.environ` > live `.env` file."""
    env_val = os.environ.get(var_name, "").strip()
    if env_val:
        return env_val
    return _read_dotenv_map(dotenv_path).get(var_name, "")


def resolve_api_key(
    explicit_key: str | None = None,
    *,
    provider: str = DEFAULT_PROVIDER,
    dotenv_path: Path | None = None,
) -> str:
    """Load API key from explicit input, environment, or live `.env` for the chosen provider."""
    spec = get_provider_spec(provider)
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()

    key = _read_env_setting(spec.env_key, dotenv_path=dotenv_path)
    if not key:
        if not spec.requires_api_key:
            return ""
        raise RuntimeError(
            f"Chưa có {spec.env_key} cho {spec.label}. "
            f"Hãy nhập API key ở thanh bên hoặc điền {spec.env_key} vào file .env."
        )
    return key


def resolve_optional_api_key(
    explicit_key: str | None = None,
    *,
    provider: str = DEFAULT_PROVIDER,
    check_env: bool = True,
    dotenv_path: Path | None = None,
) -> str:
    """Return trimmed API key if present in explicit input, env, or `.env`, or `""` without raising."""
    spec = get_provider_spec(provider)
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    if not check_env:
        return ""
    return _read_env_setting(spec.env_key, dotenv_path=dotenv_path)


def get_configured_api_keys(
    explicit_keys: Mapping[str, str] | None = None,
    *,
    check_env: bool = True,
    dotenv_path: Path | None = None,
) -> dict[str, str]:
    """Return `{provider_id: resolved_key}` for keyed cloud providers (`gemini`, `openai`, `openai_compatible`)."""
    keys_map = {k: str(v or "").strip() for k, v in (explicit_keys or {}).items()}
    return {
        pid: resolve_optional_api_key(
            keys_map.get(pid, ""),
            provider=pid,
            check_env=check_env,
            dotenv_path=dotenv_path,
        )
        for pid in ("gemini", "openai", "openai_compatible")
    }


def select_preferred_ai_target(
    ui_provider: str,
    ui_model: str = "",
    ui_base_url: str = "",
    explicit_keys: Mapping[str, str] | None = None,
    *,
    prefer_api: bool = True,
    check_env: bool = True,
    dotenv_path: Path | None = None,
) -> dict[str, Any]:
    """Select active AI provider/key/model, prioritizing Cloud API when an API key is configured."""
    available_keys = get_configured_api_keys(
        explicit_keys,
        check_env=check_env,
        dotenv_path=dotenv_path,
    )
    chosen_spec = get_provider_spec(ui_provider)
    resolved_ui_model = resolve_model_name(ui_model, provider=chosen_spec.id, dotenv_path=dotenv_path)
    resolved_ui_url = resolve_base_url(ui_base_url, provider=chosen_spec.id, dotenv_path=dotenv_path)

    if not prefer_api:
        return {
            "provider": chosen_spec.id,
            "api_key": available_keys.get(chosen_spec.id, ""),
            "model": resolved_ui_model,
            "base_url": resolved_ui_url,
            "priority_routed": False,
            "available_keys": available_keys,
        }

    # Respect an explicitly selected Cloud API when its key is available (or custom endpoint with no key required).
    if chosen_spec.id in ("gemini", "openai", "openai_compatible"):
        own_key = available_keys.get(chosen_spec.id, "")
        if own_key or not chosen_spec.requires_api_key:
            return {
                "provider": chosen_spec.id,
                "api_key": own_key,
                "model": resolved_ui_model,
                "base_url": resolved_ui_url,
                "priority_routed": False,
                "available_keys": available_keys,
            }

    # When `prefer_api` is enabled and Ollama (or a keyless provider) is selected, promote to the first keyed API.
    for api_pid in ("gemini", "openai", "openai_compatible"):
        found_key = available_keys.get(api_pid, "")
        if found_key:
            api_spec = get_provider_spec(api_pid)
            return {
                "provider": api_spec.id,
                "api_key": found_key,
                "model": resolve_model_name("", provider=api_spec.id, dotenv_path=dotenv_path),
                "base_url": resolve_base_url("", provider=api_spec.id, dotenv_path=dotenv_path),
                "priority_routed": api_spec.id != chosen_spec.id,
                "available_keys": available_keys,
            }

    return {
        "provider": chosen_spec.id,
        "api_key": available_keys.get(chosen_spec.id, ""),
        "model": resolved_ui_model,
        "base_url": resolved_ui_url,
        "priority_routed": False,
        "available_keys": available_keys,
    }


def resolve_base_url(
    explicit_url: str | None = None,
    *,
    provider: str = DEFAULT_PROVIDER,
    dotenv_path: Path | None = None,
) -> str:
    """Resolve OpenAI-compatible base URL from explicit input, env/live `.env`, or provider default."""
    spec = get_provider_spec(provider)
    if explicit_url and explicit_url.strip():
        return explicit_url.strip().rstrip("/")
    if spec.id == "openai_compatible":
        env_url = _read_env_setting("CUSTOM_AI_BASE_URL", dotenv_path=dotenv_path)
        if env_url:
            return env_url.rstrip("/")
    return spec.default_base_url.rstrip("/")


def resolve_model_name(
    explicit_model: str | None = None,
    *,
    provider: str = DEFAULT_PROVIDER,
    dotenv_path: Path | None = None,
) -> str:
    """Resolve model name from explicit input, env/live `.env` (`CUSTOM_AI_MODEL`), or provider default."""
    spec = get_provider_spec(provider)
    if explicit_model and explicit_model.strip():
        return explicit_model.strip()
    if spec.id == "openai_compatible":
        env_model = _read_env_setting("CUSTOM_AI_MODEL", dotenv_path=dotenv_path)
        if env_model:
            return env_model
    return spec.default_model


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
    style_examples: str = "",
    scene_context: str = "",
    lookahead_texts: Sequence[str] = (),
    quote_style: str | None = None,
    term_mode: str = DEFAULT_TERM_MODE,
    task_mode: str = "translate",
) -> str:
    """Construct a compact tagged prompt with character sheet, style examples, glossary, and surrounding context."""
    sections: list[str] = []

    clean_sheet = _format_character_sheet(character_sheet)
    if clean_sheet:
        sections.append(f"### Hồ sơ nhân vật & Quy tắc xưng hô (Character Sheet):\n{clean_sheet}")

    clean_style = (style_examples or "").strip()
    if clean_style:
        sections.append(
            "### Văn phong mẫu & Giọng văn riêng (hãy bắt chước sát nhịp ngắt câu, khẩu ngữ & xưng hô):\n"
            + clean_style
        )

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
    style_rules.append(
        "- Giọng văn: Lời dẫn/nội tâm viết mượt, lược chủ ngữ lặp thừa; lời thoại giữ đúng giọng điệu nhân vật."
    )
    if style_rules:
        sections.append("### Quy tắc định dạng & thuật ngữ:\n" + "\n".join(style_rules))

    clean_scene = (scene_context or "").strip()
    if clean_scene:
        sections.append(f"### Tóm tắt bối cảnh cảnh hiện tại:\n{clean_scene}")

    if context_pairs:
        ctx_lines = [f"- JP: {jp}\n  VI: {vi}" for jp, vi in context_pairs]
        sections.append("### Ngữ cảnh liền trước (tham khảo xưng hô, KHÔNG dịch lại):\n" + "\n".join(ctx_lines))

    clean_lookahead = [str(t).strip() for t in lookahead_texts if str(t).strip()]
    if clean_lookahead:
        sections.append(
            "### Ngữ cảnh ngay sau (CHỈ ĐỌC ĐỂ HIỂU MẠCH TRUYỆN & ĐOÁN XƯNG HÔ, KHÔNG DỊCH LẠI):\n"
            + "\n".join(f"- JP: {t}" for t in clean_lookahead)
        )

    item_blocks = [f"<<<{key}>>>\n{text}" for key, text in batch_items]
    if task_mode == "polish":
        sections.append(
            "### Các đoạn cần BIÊN TẬP & CHUỐT VĂN PHONG sang tiếng Việt văn học mượt mà "
            "(giữ đúng thẻ <<<key>>>, CHỈ xuất bản tiếng Việt đã chuốt, TUYỆT ĐỐI KHÔNG chép lại [JP] hoặc sót chữ Hán/Nhật):\n"
            + "\n\n".join(item_blocks)
        )
    else:
        sections.append(
            "### Các đoạn cần dịch sang TIẾNG VIỆT (Translate to Vietnamese ONLY; giữ đúng thẻ <<<key>>> trước mỗi đoạn, TUYỆT ĐỐI KHÔNG viết tiếng Trung hay tiếng Nhật):\n"
            + "\n\n".join(item_blocks)
        )
    return "\n\n".join(sections)


def parse_translation_json(raw_response: str, expected_keys: Sequence[str]) -> dict[str, str]:
    """Parse JSON object returned by the model and validate all expected keys exist."""
    parsed = _extract_json_dict(
        raw_response,
        error_label="AI trả về JSON không hợp lệ",
        allow_truncation_repair=False,
    )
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
                # Retain any trailing partial tag (even `<`, `<<`, `<<<1`, `<<<10>`) across chunk boundaries.
                tail_match = _PARTIAL_TAG_TAIL_RE.search(self._buffer)
                partial_idx = tail_match.start() if tail_match is not None else -1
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
            if self.results.get(k) != v:
                self.results[k] = v
                if self._on_item is not None:
                    self._on_item(k, v)
        return parsed


def _extract_finish_reason_name(reason: Any) -> str:
    """Normalize enum/string finish reasons (e.g. `FinishReason.STOP`) to uppercase name."""
    if reason is None:
        return ""
    val = getattr(reason, "value", reason)
    return str(val).strip().rsplit(".", 1)[-1].upper()


def _raise_blocked_or_empty(response: Any) -> None:
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        finish_reason = getattr(candidates[0], "finish_reason", None)
        finish_name = _extract_finish_reason_name(finish_reason)
        if finish_name and finish_name not in ("STOP", "FINISH_REASON_UNSPECIFIED", "NONE"):
            if finish_name in ("MAX_TOKENS", "LENGTH"):
                raise RuntimeError(
                    f"AI bị cắt nội dung giữa chừng (finish_reason={finish_name}). "
                    "Hãy giảm số đoạn mỗi lần dịch hoặc thử lại."
                )
            raise RuntimeError(
                f"AI không trả về nội dung (finish_reason={finish_name}). "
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
    model: str = DEFAULT_MODEL,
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
    model_low = (model or "").strip().lower()
    if clean_thinking in THINKING_LEVELS:
        if "gemini-2.5" in model_low:
            if "flash" in model_low:
                budget_map = {"minimal": 0, "low": 0, "medium": 1024, "high": 4096}
                config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=budget_map[clean_thinking])
        else:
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
    raw_text_mode: bool = False,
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
        model=resolved_model,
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
        last_finish_reason = ""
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
            cands = getattr(chunk, "candidates", None) or []
            if cands:
                fr = _extract_finish_reason_name(getattr(cands[0], "finish_reason", None))
                if fr:
                    last_finish_reason = fr
            usage = getattr(chunk, "usage_metadata", None)
            if usage is not None:
                input_tokens = int(getattr(usage, "prompt_token_count", 0) or input_tokens)
                output_tokens = int(getattr(usage, "candidates_token_count", 0) or output_tokens)

        if not saw_text:
            if last_chunk is not None:
                _raise_blocked_or_empty(last_chunk)
            raise RuntimeError("AI trả về phản hồi rỗng. Vui lòng thử lại.")

        if last_finish_reason and last_finish_reason not in ("STOP", "FINISH_REASON_UNSPECIFIED", "NONE"):
            if last_finish_reason in ("MAX_TOKENS", "LENGTH"):
                raise RuntimeError(
                    f"AI bị cắt nội dung giữa chừng (finish_reason={last_finish_reason}). "
                    "Hãy giảm số đoạn mỗi lần dịch hoặc thử lại."
                )
            raise RuntimeError(
                f"AI dừng bất thường (finish_reason={last_finish_reason}). "
                "Nếu câu văn có từ nhạy cảm, thử giảm số đoạn hoặc dịch tay đoạn đó."
            )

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
        raw_text_mode=raw_text_mode,
        on_item=on_item,
    )

    usage = getattr(response, "usage_metadata", None)
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    return parsed, input_tokens, output_tokens, resolved_model


def _decode_response_text(resp: Any) -> str:
    """Decode HTTP response body as UTF-8 text when bytes are present, else fall back to `resp.text`."""
    raw_bytes = getattr(resp, "content", None)
    if isinstance(raw_bytes, (bytes, bytearray)):
        return bytes(raw_bytes).decode("utf-8", errors="replace")
    return str(getattr(resp, "text", "") or "")


def _merge_openai_json_objects(objects: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], bool]:
    """Assemble a normalized OpenAI completion dict from one or more chunk/response JSON payloads."""
    msg_parts: list[str] = []
    delta_parts: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason = ""
    errors: list[Any] = []

    for obj in objects:
        if obj.get("error"):
            errors.append(obj["error"])
        if isinstance(obj.get("usage"), Mapping) and obj["usage"]:
            usage = dict(obj["usage"])
        for ch in obj.get("choices") or []:
            if not isinstance(ch, Mapping):
                continue
            if ch.get("finish_reason"):
                finish_reason = str(ch["finish_reason"])
            msg = ch.get("message")
            if isinstance(msg, Mapping) and msg.get("content"):
                msg_parts.append(str(msg["content"]))
            delta = ch.get("delta")
            if isinstance(delta, Mapping) and delta.get("content"):
                delta_parts.append(str(delta["content"]))

    content = "".join(msg_parts) if msg_parts else "".join(delta_parts)
    if not content and errors:
        raise RuntimeError(errors[-1])
    if not content:
        last_choices = objects[-1].get("choices") if objects else None
        if isinstance(last_choices, list) and last_choices:
            return {"choices": last_choices, "usage": usage}, False
        return {"choices": [], "usage": usage}, False
    return {
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason or "stop"}],
        "usage": usage,
    }, True


def _parse_openai_response_payload(
    resp: Any,
    *,
    spec_label: str,
    model: str,
    endpoint: str,
) -> dict[str, Any]:
    """Parse non-streaming OpenAI body, recovering concatenated JSON, NDJSON, or SSE sent by proxies."""
    parse_exc: Exception | None = None
    try:
        data = resp.json()
        if isinstance(data, Mapping):
            if data.get("error") and not data.get("choices"):
                raise RuntimeError(f"Lỗi API {spec_label} (model={model}): {data['error']}")
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], Mapping) and "message" not in choices[0] and "delta" in choices[0]:
                merged, _ = _merge_openai_json_objects([data])
                return merged
            return dict(data)
    except RuntimeError:
        raise
    except Exception as exc:
        parse_exc = exc

    raw_text = _decode_response_text(resp).lstrip("\ufeff").strip()
    if not raw_text:
        raise RuntimeError(
            f"API {spec_label} trả về phản hồi rỗng không đọc được JSON (model={model} · url={endpoint})."
        ) from parse_exc

    low = raw_text.lower()
    if "<html" in low or "<!doctype" in low:
        status = int(getattr(resp, "status_code", 200) or 200)
        raise RuntimeError(
            _summarize_http_error(status, raw_text, spec_label=spec_label, model=model, endpoint=endpoint)
        ) from parse_exc

    # Recover concatenated `{...}{...}`, NDJSON lines, or SSE `data: {...}` emitted even with `stream=False`.
    decoder = json.JSONDecoder()
    objs: list[Mapping[str, Any]] = []
    pos = 0
    length = len(raw_text)
    while pos < length:
        while pos < length and raw_text[pos].isspace():
            pos += 1
        if pos >= length:
            break
        if raw_text.startswith("data:", pos):
            pos += 5
            while pos < length and raw_text[pos] in " \t":
                pos += 1
            if raw_text.startswith("[DONE]", pos):
                pos += 6
                continue
            if pos < length and raw_text[pos] in "\r\n":
                continue
        try:
            obj, next_pos = decoder.raw_decode(raw_text, pos)
        except json.JSONDecodeError:
            break
        if isinstance(obj, Mapping):
            objs.append(obj)
        pos = next_pos

    trailing_unparsed = pos < length
    if objs:
        try:
            merged, has_content = _merge_openai_json_objects(objs)
        except RuntimeError as err_exc:
            raise RuntimeError(f"Lỗi API {spec_label} (model={model}): {err_exc}") from err_exc
        if has_content or (merged.get("choices") and not trailing_unparsed):
            return merged

    snippet = re.sub(r"\s+", " ", raw_text)[:320]
    detail = f": {parse_exc}" if parse_exc is not None else ""
    raise RuntimeError(
        f"API {spec_label} trả về phản hồi không đúng chuẩn JSON{detail} (model={model} · url={endpoint} · nội dung: {snippet!r})."
    ) from parse_exc


def _normalize_openai_endpoint(resolved_url: str, *, provider: str) -> str:
    """Build `/chat/completions` URL cleanly, handling missing `/v1` or already-suffixed endpoints."""
    clean = resolved_url.strip().rstrip("/")
    if clean.endswith(("/chat/completions", "/responses")):
        return clean
    if provider == "openai_compatible":
        parsed = urlparse(clean)
        if not parsed.path.strip("/"):
            return f"{clean}/v1/chat/completions"
    return f"{clean}/chat/completions"


def _summarize_http_error(status_code: int, raw_text: str, *, spec_label: str, model: str, endpoint: str) -> str:
    """Format concise HTTP errors, stripping Cloudflare/nginx HTML boilerplate."""
    text = (raw_text or "").strip()
    low = text.lower()
    if "<html" in low or "<!doctype" in low:
        title_match = re.search(r"<title[^>]*>(.*?)</title>", text, re.IGNORECASE | re.DOTALL)
        title = re.sub(r"\s+", " ", title_match.group(1)).strip() if title_match else f"HTTP {status_code} HTML error"
        extra = ""
        if status_code in (502, 503, 504, 520, 521, 522, 524):
            extra = (
                " (Server proxy đang lỗi kết nối nguồn hoặc Base URL / Model trong .env chưa khớp — "
                "hãy kiểm tra lại CUSTOM_AI_BASE_URL, CUSTOM_AI_MODEL và mục Cấu hình 60s trên portal.)"
            )
        return f"Lỗi API {spec_label} (HTTP {status_code} · model={model} · url={endpoint}): {title}{extra}"
    return f"Lỗi API {spec_label} (HTTP {status_code} · model={model}): {text[:400]}"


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
    raw_text_mode: bool = False,
    stream: bool,
    on_item: Callable[[str, str], None] | None,
    http_post: Callable[..., Any] | None = None,
    system_instruction: str | None = None,
    image_data: tuple[bytes, str] | None = None,
) -> tuple[dict[str, str], int, int, str]:
    spec = get_provider_spec(provider)
    resolved_model = resolve_model_name(model, provider=provider)
    resolved_url = resolve_base_url(base_url, provider=provider)
    if not resolved_url:
        raise RuntimeError(f"Chưa có Base URL cho {spec.label}.")

    resolved_key = resolve_api_key(api_key, provider=provider)
    endpoint = _normalize_openai_endpoint(resolved_url, provider=spec.id)
    use_stream = bool(stream and not json_mode)
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream, application/json" if use_stream else "application/json",
    }
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"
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
        raise RuntimeError(
            _summarize_http_error(
                resp.status_code,
                getattr(resp, "text", "") or "",
                spec_label=spec.label,
                model=resolved_model,
                endpoint=endpoint,
            )
        )

    if use_stream and hasattr(resp, "iter_lines"):
        stream_parser = _TaggedStreamParser(expected_keys, on_item=on_item)
        input_tokens = 0
        output_tokens = 0
        saw_text = False
        saw_done = False
        finish_reason = ""

        for raw_line in _iter_utf8_lines(resp):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                saw_done = True
                break
            try:
                chunk_data = json.loads(payload_str)
            except json.JSONDecodeError:
                continue

            if chunk_data.get("error"):
                raise RuntimeError(f"Lỗi API {spec.label}: {chunk_data['error']}")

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

        finish_upper = finish_reason.strip().upper()
        if finish_upper in ("LENGTH", "MAX_TOKENS", "CONTENT_FILTER"):
            raise RuntimeError(
                f"API {spec.label} dừng giữa chừng (finish_reason={finish_reason} · model={resolved_model}). "
                "Hãy thử lại hoặc giảm số đoạn mỗi lần dịch."
            )
        if not saw_done and not finish_upper:
            raise RuntimeError(
                f"Kết nối stream từ {spec.label} bị ngắt giữa chừng (chưa nhận [DONE]). Vui lòng thử lại."
            )

        parsed = stream_parser.finish()
        return parsed, input_tokens, output_tokens, resolved_model

    data = _parse_openai_response_payload(
        resp,
        spec_label=spec.label,
        model=resolved_model,
        endpoint=endpoint,
    )
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"API {spec.label} không trả về lựa chọn (choices rỗng).")

    first = choices[0]
    message = first.get("message") or {}
    content = (message.get("content") or "").strip()
    if not content:
        reason = first.get("finish_reason") or "unknown"
        raise RuntimeError(f"API {spec.label} trả về nội dung rỗng (finish_reason={reason}).")
    non_stream_reason = str(first.get("finish_reason") or "").strip()
    if non_stream_reason.upper() in ("LENGTH", "MAX_TOKENS"):
        raise RuntimeError(
            f"API {spec.label} bị cắt nội dung giữa chừng (finish_reason={non_stream_reason} · model={resolved_model}). "
            "Hãy thử lại hoặc giảm số đoạn mỗi lần dịch."
        )

    parsed = _parse_tagged_or_json(
        content,
        expected_keys,
        json_mode=json_mode,
        raw_text_mode=raw_text_mode,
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
    if raw_text_mode and system_instruction is None:
        messages = [user_msg]
    else:
        messages = [
            {"role": "system", "content": resolved_sys},
            user_msg,
        ]

    options: dict[str, Any] = {
        "num_ctx": 8192,
        "temperature": 0.2,
        "repeat_penalty": 1.08,
    }
    if image_data is not None:
        options["num_predict"] = 1024

    body: dict[str, Any] = {
        "model": resolved_model,
        "messages": messages,
        "stream": use_stream,
        "options": options,
    }
    if json_mode:
        body["format"] = "json"
    if "qwen3" in resolved_model.lower():
        body["think"] = False

    post_fn = http_post if http_post is not None else _get_http_session().post
    try:
        resp = _request_ollama_with_fallback(
            post_fn,
            endpoint,
            headers=headers,
            json=body,
            timeout=timeout_seconds,
            stream=use_stream,
        )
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
                resp = _request_ollama_with_fallback(
                    post_fn,
                    endpoint,
                    headers=headers,
                    json=body,
                    timeout=timeout_seconds,
                    stream=use_stream,
                )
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
        saw_done = False
        done_reason = ""

        for raw_line in _iter_utf8_lines(resp):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("data:"):
                line = line[5:].strip()
            if line == "[DONE]":
                saw_done = True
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
            if chunk_data.get("done"):
                saw_done = True
            if chunk_data.get("done_reason"):
                done_reason = str(chunk_data["done_reason"])

        if not saw_text:
            raise RuntimeError(
                f"API Ollama trả về nội dung rỗng (done_reason={done_reason or 'unknown'})."
            )

        done_upper = done_reason.strip().upper()
        if done_upper == "LENGTH":
            raise RuntimeError(
                f"Ollama ({resolved_model}) bị cắt giữa chừng do hết giới hạn độ dài (done_reason=length). "
                "Hãy giảm số đoạn mỗi lần dịch."
            )
        if not saw_done and not done_upper:
            raise RuntimeError(
                f"Kết nối stream từ Ollama ({resolved_model}) bị ngắt giữa chừng. Vui lòng thử lại."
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
    """Return True for transient server/timeout/gateway/stream-drop errors worth retrying once."""
    msg = str(exc).upper()
    return any(
        code in msg
        for code in (
            "502",
            "BAD GATEWAY",
            "504",
            "DEADLINE_EXCEEDED",
            "503",
            "UNAVAILABLE",
            "520",
            "521",
            "522",
            "524",
            "TIMED OUT",
            "TIMEOUT",
            "READTIMEOUT",
            "BỊ NGẮT GIỮA CHỪNG",
        )
    )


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
    """Dispatch translation call to the selected provider with transient retry & Gemini model fallback."""
    spec = get_provider_spec(provider)
    chosen_model = resolve_model_name(model, provider=spec.id)
    active_model = chosen_model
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
        attempt_timeout = (
            min(resolved_timeout, 60)
            if (spec.id == "gemini" and image_data is not None and attempt == 0 and active_model != _GEMINI_FALLBACK_MODEL)
            else resolved_timeout
        )
        try:
            if spec.id == "gemini":
                parsed, in_tok, out_tok, used_model = _call_gemini(
                    prompt,
                    expected_keys,
                    api_key=api_key,
                    model=active_model,
                    thinking_level=thinking_level,
                    timeout_seconds=attempt_timeout,
                    json_mode=json_mode,
                    raw_text_mode=raw_text_mode,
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
                    model=active_model,
                    base_url=base_url,
                    timeout_seconds=attempt_timeout,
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
                model=active_model,
                base_url=base_url,
                timeout_seconds=attempt_timeout,
                json_mode=json_mode,
                raw_text_mode=raw_text_mode,
                stream=stream,
                on_item=tracked_on_item if on_item is not None else None,
                http_post=http_post,
                system_instruction=system_instruction,
                image_data=image_data,
            )
            return parsed, in_tok, out_tok, used_model, spec.id
        except Exception as exc:
            if attempt == 0 and emitted_count == 0 and _is_transient_error(exc):
                if spec.id == "gemini" and active_model != _GEMINI_FALLBACK_MODEL:
                    active_model = _GEMINI_FALLBACK_MODEL
                else:
                    time.sleep(1.0)
                continue
            raise

    raise RuntimeError("Unreachable")


_COMMON_LN_HEADING_VI: dict[str, str] = {
    "口絵": "Minh họa màu",
    "目次": "Mục lục",
    "もくじ": "Mục lục",
    "口絵・目次": "Minh họa màu · Mục lục",
    "口絵/目次": "Minh họa màu / Mục lục",
    "扉絵": "Tranh đầu sách",
    "カバー": "Bìa sách",
    "表紙": "Bìa sách",
    "奥付": "Trang bản quyền",
    "プロローグ": "Mở đầu",
    "エピローグ": "Kết thúc",
    "あとがき": "Lời bạt",
    "序章": "Chương mở đầu",
    "終章": "Chương kết",
}


def _lookup_common_ln_heading(raw_title: str) -> str:
    """Return standard Vietnamese title for boilerplate LN front/back-matter headings if matched."""
    norm = re.sub(r"\s+", "", (raw_title or "").strip())
    return _COMMON_LN_HEADING_VI.get(norm, "")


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
        "### Dịch các tiêu đề sách / tên chương Light Novel sau sang 100% TIẾNG VIỆT thật tự nhiên, súc tích "
        "(TUYỆT ĐỐI không giữ chữ Hán/Trung/Nhật; vd 口絵・目次 => Minh họa màu · Mục lục, giữ đúng đánh số chương nếu có, trả về JSON object với cùng các key):\n"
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
    resolved: dict[str, str] = {}
    retry_payload: dict[str, str] = {}
    for k, src in cleaned_items:
        cand = _strip_source_echo(parsed.get(k, ""), src)
        if not cand or _has_cjk_leak(cand):
            retry_payload[k] = src
        else:
            resolved[k] = cand

    if retry_payload:
        retry_prompt = (
            (sections[0] + "\n\n" if sections else "")
            + "### SỬA LỖI BẮT BUỘC:\n"
            + "Các tiêu đề sau trước đó bị lẫn chữ Hán/Nhật hoặc bị lặp nguyên văn. "
            + "Hãy dịch 100% sang TIẾNG VIỆT thuần túy (ví dụ 口絵・目次 => Minh họa màu · Mục lục, 序章 => Chương mở đầu), trả về JSON object:\n"
            + json.dumps(retry_payload, ensure_ascii=False, indent=2)
        )
        try:
            r_parsed, r_in, r_out, _, _ = _call_provider(
                retry_prompt,
                list(retry_payload.keys()),
                provider=spec.id,
                api_key=api_key,
                model=used_model,
                base_url=base_url,
                thinking_level=thinking_level,
                json_mode=True,
                stream=False,
                client=client,
                http_post=http_post,
            )
            in_tok += r_in
            out_tok += r_out
        except Exception:
            r_parsed = {}

        for k, src in retry_payload.items():
            cand = _strip_source_echo(r_parsed.get(k, ""), src)
            if cand and not _has_cjk_leak(cand):
                resolved[k] = cand
                continue
            fallback = _lookup_common_ln_heading(src)
            if fallback:
                resolved[k] = fallback
                continue
            raise ValueError(
                "AI đã trả về tiêu đề bằng tiếng Trung/tiếng Nhật thay vì tiếng Việt. "
                "Hãy thử lại hoặc chọn AI khác (vd Google Gemini)."
            )

    return TitleTranslationResult(
        translations=resolved,
        matched_glossary_count=len(matched_glossary),
        input_tokens=in_tok,
        output_tokens=out_tok,
        model=used_model,
        provider=used_provider,
    )


def _strip_polish_labels(text: str) -> str:
    """Remove accidental `[Nháp VI]:` / `[VI]:` / `[JP]: ...` echo prefixes emitted during polishing."""
    out = (text or "").strip()
    lines = out.splitlines()
    if len(lines) >= 2 and re.match(r"^\[JP\]\s*[:：]", lines[0].strip(), re.IGNORECASE):
        lines = lines[1:]
        out = "\n".join(lines).strip()
    out = re.sub(
        r"^\[(?:Nháp\s*VI|Bản\s*nháp(?:\s*hiện\s*tại)?|Bản\s*(?:sửa|chuốt|dịch)|VI)\]\s*[:：]\s*",
        "",
        out,
        flags=re.IGNORECASE,
    ).strip()
    return out


def _execute_tagged_paragraph_batch(
    batch_items: Sequence[tuple[str, str]],
    key_to_id: Mapping[str, int],
    key_to_source: Mapping[str, str],
    key_to_label: Mapping[str, str],
    *,
    matched_glossary: Sequence[Mapping[str, Any]],
    context_pairs: Sequence[tuple[str, str]],
    lookahead_texts: Sequence[str],
    character_sheet: str,
    style_examples: str,
    scene_context: str,
    quote_style: str | None,
    term_mode: str,
    provider_id: str,
    api_key: str | None,
    chosen_model: str,
    base_url: str | None,
    thinking_level: str,
    stream: bool,
    on_paragraph: Callable[[int, str], None] | None,
    on_chapter_title: Callable[[str], None] | None,
    client: Any | None,
    http_post: Callable[..., Any] | None,
    task_mode: str,
    system_instruction: str | None,
    initial_translations: Mapping[int, str],
    clean_title: str = "",
) -> tuple[dict[int, str], int, int, str, str, str | None]:
    """Shared streaming, leak-detection, single-item retry, and quote-normalization pipeline."""
    use_translategemma_raw = (
        task_mode == "translate"
        and provider_id == "ollama"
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
            style_examples=style_examples,
            scene_context=scene_context,
            lookahead_texts=lookahead_texts,
            quote_style=quote_style,
            term_mode=term_mode,
            task_mode=task_mode,
        )

    def _clean_item(key: str, text: str) -> str:
        raw_src = key_to_source.get(key, "")
        prepared = _strip_polish_labels(text) if task_mode == "polish" else text
        cleaned = _strip_source_echo(prepared, raw_src)
        if cleaned and quote_style in QUOTE_STYLES:
            cleaned = normalize_dialogue_quotes(cleaned, raw_src, quote_style=quote_style)
        return cleaned

    def _foreign_leaks_for(key: str, cleaned: str) -> list[str]:
        return find_foreign_word_leaks(
            cleaned,
            key_to_source.get(key, ""),
            matched_glossary,
            character_sheet + "\n" + (style_examples or ""),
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
        provider=provider_id,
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
        system_instruction=system_instruction,
    )

    translations = dict(initial_translations)
    resolved_by_key: dict[str, str] = {}
    resolved_title = ""
    repair_items: list[tuple[str, str, str]] = []
    item_payload_by_key = {k: v for k, v in batch_items}

    if clean_title:
        cleaned_title_first = _clean_item(CHAPTER_TITLE_KEY, parsed.get(CHAPTER_TITLE_KEY, ""))
        if not cleaned_title_first:
            repair_items.append((CHAPTER_TITLE_KEY, clean_title, "tiêu đề chương bị lặp lại nguyên văn tiếng Nhật"))
        elif _has_cjk_leak(cleaned_title_first):
            repair_items.append((CHAPTER_TITLE_KEY, clean_title, "tiêu đề chương bị lẫn chữ Hán/tiếng Trung/tiếng Nhật"))
        else:
            resolved_title = cleaned_title_first

    for key in key_to_id:
        cleaned = _clean_item(key, parsed[key])
        if not cleaned:
            repair_items.append((key, item_payload_by_key[key], "bị lặp lại nguyên văn tiếng Nhật"))
        elif _has_cjk_leak(cleaned):
            repair_items.append((key, item_payload_by_key[key], "bị lẫn chữ Hán/tiếng Trung/tiếng Nhật"))
        else:
            leaks = _foreign_leaks_for(key, cleaned)
            if leaks and key not in emitted_keys:
                repair_items.append((key, item_payload_by_key[key], f"sót từ tiếng nước ngoài ({', '.join(leaks)})"))
            else:
                resolved_by_key[key] = cleaned

    if repair_items:
        for key, item_payload, reason in repair_items:
            use_retry_raw = task_mode == "translate" and provider_id == "ollama" and _is_translategemma_model(chosen_model)
            if use_retry_raw:
                retry_prompt = _build_translategemma_prompt(item_payload)
            else:
                extra_hint = (
                    " (Với tiêu đề phần sách như 口絵・目次 hãy dịch là 'Minh họa màu · Mục lục', 序章 là 'Chương mở đầu'.)"
                    if key == CHAPTER_TITLE_KEY
                    else ""
                )
                retry_prompt = build_translation_prompt(
                    [(key, item_payload)],
                    matched_glossary,
                    context_pairs,
                    character_sheet=character_sheet,
                    style_examples=style_examples,
                    scene_context=scene_context,
                    lookahead_texts=lookahead_texts,
                    quote_style=quote_style,
                    term_mode=term_mode,
                    task_mode=task_mode,
                ) + (
                    "\n\n### CẢNH BÁO SỬA LỖI BẮT BUỘC:\n"
                    f"Lần xử lý trước mục {key} gặp lỗi ({reason}). "
                    "Hãy viết lại mục này 100% bằng TIẾNG VIỆT tự nhiên (cấm chữ Hán/Trung, cấm chép lại tiếng Nhật, cấm dùng từ ngoại lai chưa dịch)."
                    + extra_hint
                )
            try:
                retry_parsed, r_in, r_out, _, _ = _call_provider(
                    retry_prompt,
                    [key],
                    provider=provider_id,
                    api_key=api_key,
                    model=chosen_model,
                    base_url=base_url,
                    thinking_level=thinking_level,
                    json_mode=False,
                    raw_text_mode=use_retry_raw,
                    stream=False,
                    client=client,
                    http_post=http_post,
                    system_instruction=system_instruction,
                )
                input_tokens += r_in
                output_tokens += r_out
            except Exception:
                retry_parsed = {}

            candidate = _clean_item(key, retry_parsed[key]) if key in retry_parsed else ""
            if key == CHAPTER_TITLE_KEY:
                if candidate and not _has_cjk_leak(candidate):
                    resolved_title = candidate
                    if on_chapter_title is not None and key not in emitted_keys:
                        on_chapter_title(candidate)
                else:
                    fallback_title = _lookup_common_ln_heading(clean_title)
                    if fallback_title:
                        resolved_title = fallback_title
                        if on_chapter_title is not None and key not in emitted_keys:
                            on_chapter_title(fallback_title)
                    else:
                        resolved_title = _clean_item(key, parsed.get(key, ""))
                continue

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
            f"(đoạn: {', '.join(non_vi_keys)}). Hãy thử lại cụm này hoặc đổi model khác."
        )

    cleaned_title_vi: str | None = None
    if clean_title:
        if not resolved_title:
            raise ValueError("AI chỉ lặp lại nguyên văn tiêu đề chương tiếng Nhật mà không dịch sang tiếng Việt.")
        if _has_cjk_leak(resolved_title):
            raise ValueError("AI đã trả về tiêu đề chương bằng tiếng Trung/tiếng Nhật thay vì tiếng Việt.")
        cleaned_title_vi = resolved_title

    return translations, input_tokens, output_tokens, used_model, used_provider, cleaned_title_vi


def _extract_surrounding_context(
    context_paragraphs: Sequence[Mapping[str, Any]],
    lookahead_paragraphs: Sequence[Mapping[str, Any]],
) -> tuple[list[tuple[str, str]], list[str]]:
    context_pairs = [
        (str(c["raw_text"]).strip(), str(c["translated_text"]).strip())
        for c in context_paragraphs
        if str(c.get("translated_text", "")).strip()
        and not is_passthru_line(str(c["raw_text"]))
        and not _has_cjk_leak(str(c["translated_text"]))
    ][-5:]
    lookahead_texts = [
        str(p.get("raw_text", "")).strip()
        for p in lookahead_paragraphs
        if str(p.get("raw_text", "")).strip() and not is_passthru_line(str(p.get("raw_text", "")))
    ][:3]
    return context_pairs, lookahead_texts


def translate_paragraphs_batch(
    paragraphs: Sequence[Mapping[str, Any]],
    glossary_terms: Sequence[Mapping[str, Any]],
    *,
    context_paragraphs: Sequence[Mapping[str, Any]] = (),
    lookahead_paragraphs: Sequence[Mapping[str, Any]] = (),
    chapter_title_jp: str | None = None,
    character_sheet: str = "",
    style_examples: str = "",
    scene_context: str = "",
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
    """Draft Vietnamese translations using local pre-filter, character sheet, style examples, lookahead, and streaming."""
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

    context_pairs, lookahead_texts = _extract_surrounding_context(context_paragraphs, lookahead_paragraphs)
    texts_for_glossary = [str(p["raw_text"]) for p in translatable] + list(lookahead_texts)
    if clean_title:
        texts_for_glossary.append(clean_title)
    matched_glossary = find_terms_in_batch(texts_for_glossary, glossary_terms)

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

    translations, input_tokens, output_tokens, used_model, used_provider, cleaned_title_vi = _execute_tagged_paragraph_batch(
        batch_items,
        key_to_id,
        key_to_source,
        key_to_label,
        matched_glossary=matched_glossary,
        context_pairs=context_pairs,
        lookahead_texts=lookahead_texts,
        character_sheet=character_sheet,
        style_examples=style_examples,
        scene_context=scene_context,
        quote_style=quote_style,
        term_mode=term_mode,
        provider_id=spec.id,
        api_key=api_key,
        chosen_model=chosen_model,
        base_url=base_url,
        thinking_level=thinking_level,
        stream=stream,
        on_paragraph=on_paragraph,
        on_chapter_title=on_chapter_title,
        client=client,
        http_post=http_post,
        task_mode="translate",
        system_instruction=None,
        initial_translations=local_resolved,
        clean_title=clean_title,
    )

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


def polish_paragraphs_batch(
    paragraphs: Sequence[Mapping[str, Any]],
    glossary_terms: Sequence[Mapping[str, Any]],
    *,
    context_paragraphs: Sequence[Mapping[str, Any]] = (),
    lookahead_paragraphs: Sequence[Mapping[str, Any]] = (),
    character_sheet: str = "",
    style_examples: str = "",
    scene_context: str = "",
    quote_style: str | None = None,
    term_mode: str = DEFAULT_TERM_MODE,
    provider: str = DEFAULT_PROVIDER,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    stream: bool = True,
    on_paragraph: Callable[[int, str], None] | None = None,
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
) -> TranslationResult:
    """Pass-2 editor: rewrite existing Vietnamese drafts to achieve fluent, consistent Light Novel prose."""
    spec = get_provider_spec(provider)
    chosen_model = (model or "").strip() or spec.default_model

    editable: list[Mapping[str, Any]] = [
        p
        for p in paragraphs
        if str(p.get("raw_text", "")).strip()
        and not is_passthru_line(str(p.get("raw_text", "")))
        and str(p.get("translated_text", "")).strip()
    ]
    if not editable:
        return TranslationResult(
            translations={},
            matched_glossary_count=0,
            input_tokens=0,
            output_tokens=0,
            model=chosen_model,
            provider=spec.id,
        )

    context_pairs, lookahead_texts = _extract_surrounding_context(context_paragraphs, lookahead_paragraphs)
    texts_for_glossary = [str(p["raw_text"]) for p in editable] + list(lookahead_texts)
    matched_glossary = find_terms_in_batch(texts_for_glossary, glossary_terms)

    key_to_id: dict[str, int] = {}
    key_to_source: dict[str, str] = {}
    key_to_label: dict[str, str] = {}
    batch_items: list[tuple[str, str]] = []
    for idx, p in enumerate(editable, start=1):
        key = str(idx)
        raw_src = str(p["raw_text"]).strip()
        draft_vi = str(p["translated_text"]).strip()
        key_to_id[key] = int(p["id"])
        key_to_source[key] = raw_src
        key_to_label[key] = f"#{p['para_order']}" if p.get("para_order") is not None else key
        batch_items.append((key, f"[JP]: {raw_src}\n[Nháp VI]: {draft_vi}"))

    translations, input_tokens, output_tokens, used_model, used_provider, _ = _execute_tagged_paragraph_batch(
        batch_items,
        key_to_id,
        key_to_source,
        key_to_label,
        matched_glossary=matched_glossary,
        context_pairs=context_pairs,
        lookahead_texts=lookahead_texts,
        character_sheet=character_sheet,
        style_examples=style_examples,
        scene_context=scene_context,
        quote_style=quote_style,
        term_mode=term_mode,
        provider_id=spec.id,
        api_key=api_key,
        chosen_model=chosen_model,
        base_url=base_url,
        thinking_level=thinking_level,
        stream=stream,
        on_paragraph=on_paragraph,
        on_chapter_title=None,
        client=client,
        http_post=http_post,
        task_mode="polish",
        system_instruction=_SYSTEM_INSTRUCTION_POLISH,
        initial_translations={},
        clean_title="",
    )

    return TranslationResult(
        translations=translations,
        matched_glossary_count=len(matched_glossary),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model=used_model,
        provider=used_provider,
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
    data = _extract_json_dict(
        raw_json,
        error_label="AI trả về JSON Glossary không hợp lệ",
        allow_truncation_repair=False,
    )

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


def _read_image_bytes(image_source: Path | str | bytes, filename: str = "") -> tuple[bytes, str]:
    """Load non-empty image bytes and infer MIME type cleanly."""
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
    return img_bytes, hint_name


def _extract_json_dict(
    raw_response: str,
    *,
    error_label: str,
    allow_truncation_repair: bool = False,
) -> dict[str, Any]:
    """Extract a JSON object cleanly, tolerating fences, extra prose, concatenated objects, or truncation."""
    cleaned = _THINK_BLOCK_RE.sub("", (raw_response or "")).strip()
    cleaned = _FENCE_RE.sub("", cleaned).strip()

    candidates: list[str] = []
    if cleaned:
        candidates.append(cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1:
        if end > start:
            candidates.append(cleaned[start : end + 1].strip())
        sliced = cleaned[start:].strip()
        if sliced not in candidates:
            candidates.append(sliced)

    last_exc: json.JSONDecodeError | None = None
    for cand in candidates:
        try:
            parsed = json.loads(cand, strict=False)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            last_exc = exc

    if start != -1:
        try:
            obj, _ = json.JSONDecoder(strict=False).raw_decode(cleaned, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError as exc:
            last_exc = last_exc or exc

    if allow_truncation_repair:
        for cand in candidates:
            for suffix in ('"}', '" }', '}', '"]}'):
                try:
                    parsed = json.loads(cand + suffix, strict=False)
                    if isinstance(parsed, dict) and parsed:
                        return parsed
                except json.JSONDecodeError:
                    continue

    raise ValueError(f"{error_label}: {last_exc or 'không đúng cấu trúc JSON object'}")


def _parse_vision_json_object(raw_response: str, *, allow_truncation_repair: bool = True) -> dict[str, Any]:
    """Parse JSON object from Vision output cleanly, tolerating fences, extra prose, and truncated endings."""
    return _extract_json_dict(
        raw_response,
        error_label="AI trả về JSON đọc ảnh không hợp lệ",
        allow_truncation_repair=allow_truncation_repair,
    )


def _prepare_vision_image_payload(
    img_bytes: bytes,
    mime_type: str,
    *,
    max_dim: int = 1280,
    max_bytes: int = 600_000,
) -> tuple[bytes, str]:
    """Resize large illustrations in memory to keep Vision OCR uploads fast and within API deadlines."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(img_bytes)) as im:
            w, h = im.size
            if max(w, h) <= max_dim and len(img_bytes) <= max_bytes:
                return img_bytes, mime_type
            work = im
            if work.mode in ("RGBA", "LA") or (work.mode == "P" and "transparency" in work.info):
                rgba = work.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                work = bg
            elif work.mode != "RGB":
                work = work.convert("RGB")
            if max(w, h) > max_dim:
                work.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            work.save(out, format="JPEG", quality=88, optimize=True)
            compressed = out.getvalue()
            if compressed and (len(compressed) < len(img_bytes) or max(w, h) > max_dim):
                return compressed, "image/jpeg"
    except Exception:
        pass
    return img_bytes, mime_type


def _call_with_vision_fallback(
    base_prompt: str,
    expected_keys: Sequence[str],
    img_bytes: bytes,
    resolved_mime: str,
    *,
    system_instruction: str,
    provider: str,
    api_key: str | None,
    model: str | None,
    base_url: str | None,
    thinking_level: str,
    vision_fallback: bool,
    json_mode: bool,
    raw_text_mode: bool,
    client: Any | None,
    http_post: Callable[..., Any] | None,
    http_get: Callable[..., Any] | None,
) -> tuple[dict[str, str], int, int, str, str, str, Callable[[str], tuple[dict[str, str], int, int, str, str]]]:
    """Dispatch a multimodal call with image resizing and automatic Ollama Vision model fallback."""
    spec = get_provider_spec(provider)
    active_model = (model or "").strip() or spec.default_model
    fallback_from_model = ""
    can_probe_ollama = spec.id == "ollama" and vision_fallback and (http_post is None or http_get is not None)
    send_bytes, send_mime = _prepare_vision_image_payload(img_bytes, resolved_mime)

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

    def _invoke_with_active(prompt_text: str) -> tuple[dict[str, str], int, int, str, str]:
        return _call_provider(
            prompt_text,
            expected_keys,
            provider=provider,
            api_key=api_key,
            model=active_model,
            base_url=base_url,
            thinking_level=thinking_level,
            json_mode=json_mode,
            raw_text_mode=raw_text_mode,
            stream=False,
            client=client,
            http_post=http_post,
            system_instruction=system_instruction,
            image_data=(send_bytes, send_mime),
        )

    try:
        parsed, in_tok, out_tok, used_model, used_provider = _invoke_with_active(base_prompt)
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
                parsed, in_tok, out_tok, used_model, used_provider = _invoke_with_active(base_prompt)
            else:
                raise
        else:
            raise
    if used_model:
        active_model = used_model
    return parsed, in_tok, out_tok, used_model, used_provider, fallback_from_model, _invoke_with_active


def _run_vision_json_call(
    base_prompt: str,
    img_bytes: bytes,
    resolved_mime: str,
    *,
    system_instruction: str,
    provider: str,
    api_key: str | None,
    model: str | None,
    base_url: str | None,
    thinking_level: str,
    vision_fallback: bool,
    client: Any | None,
    http_post: Callable[..., Any] | None,
    http_get: Callable[..., Any] | None,
) -> tuple[dict[str, Any], int, int, str, str, str, Callable[[str], tuple[dict[str, str], int, int, str, str]]]:
    """Dispatch a multimodal JSON call with automatic Ollama Vision model fallback and JSON repair retry."""
    parsed, in_tok, out_tok, used_model, used_provider, fallback_from_model, _invoke_with_active = _call_with_vision_fallback(
        base_prompt,
        (),
        img_bytes,
        resolved_mime,
        system_instruction=system_instruction,
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        thinking_level=thinking_level,
        vision_fallback=vision_fallback,
        json_mode=True,
        raw_text_mode=False,
        client=client,
        http_post=http_post,
        http_get=http_get,
    )

    raw_json = parsed.get("_raw", "{}")
    try:
        data = _parse_vision_json_object(raw_json, allow_truncation_repair=False)
    except ValueError:
        # Retry once asking for strict concise single-line JSON before attempting truncation repair.
        repair_prompt = base_prompt + (
            "\n\n### SỬA ĐỊNH DẠNG JSON BẮT BUỘC:\n"
            "Phản hồi trước bị lỗi cú pháp/cắt dở JSON. Hãy trả về DUY NHẤT 1 dòng JSON object hoàn chỉnh, ngắn gọn; "
            "không xuống dòng thô hoặc dùng dấu `\"` chưa escape bên trong chuỗi."
        )
        r_parsed, r_in, r_out, _, _ = _invoke_with_active(repair_prompt)
        in_tok += r_in
        out_tok += r_out
        try:
            data = _parse_vision_json_object(r_parsed.get("_raw", "{}"), allow_truncation_repair=True)
        except ValueError:
            data = _parse_vision_json_object(raw_json, allow_truncation_repair=True)
    return data, in_tok, out_tok, used_model, used_provider, fallback_from_model, _invoke_with_active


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
    img_bytes, hint_name = _read_image_bytes(image_source, filename)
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
    data, in_tok, out_tok, used_model, used_provider, fallback_from_model, retry_fn = _run_vision_json_call(
        base_prompt,
        img_bytes,
        resolved_mime,
        system_instruction=_SYSTEM_INSTRUCTION_IMAGE_TRANSLATE,
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        thinking_level=thinking_level,
        vision_fallback=vision_fallback,
        client=client,
        http_post=http_post,
        http_get=http_get,
    )

    extracted_jp = str(data.get("extracted_jp", "") or "").strip()
    caption_vi = str(data.get("caption_vi", "") or "").strip()
    has_text = bool(data.get("has_text")) and bool(caption_vi)

    if has_text and (_has_cjk_leak(caption_vi) or _CJK_KANA_RE.search(caption_vi)):
        retry_prompt = base_prompt + (
            f"\n\n### SỬA LỖI BẮT BUỘC:\n"
            f"`caption_vi` trước đó (`{caption_vi}`) vẫn còn sót chữ Hán/tiếng Nhật. "
            "Hãy dịch 100% nội dung trong ảnh sang TIẾNG VIỆT thuần túy; mọi tên riêng/tựa đề tiếng Nhật PHẢI phiên âm Latinh (Romaji/Hepburn) hoặc dịch nghĩa, "
            "TUYỆT ĐỐI KHÔNG giữ ký tự chữ Hán/Hiragana/Katakana nào trong `caption_vi`."
        )
        r_parsed, r_in, r_out, _, _ = retry_fn(retry_prompt)
        in_tok += r_in
        out_tok += r_out
        r_obj = _parse_vision_json_object(r_parsed.get("_raw", "{}"), allow_truncation_repair=True)
        r_jp = str(r_obj.get("extracted_jp", "") or "").strip()
        r_vi = str(r_obj.get("caption_vi", "") or "").strip()
        r_has = bool(r_obj.get("has_text")) and bool(r_vi)
        if r_has and not _CJK_KANA_RE.search(r_vi):
            has_text, extracted_jp, caption_vi = r_has, (r_jp or extracted_jp), r_vi
        else:
            best_jp = r_jp or extracted_jp
            translated_by_text_model = False
            if best_jp and fallback_from_model and fallback_from_model != used_model:
                try:
                    txt_res = translate_paragraphs_batch(
                        [{"id": 1, "raw_text": best_jp}],
                        glossary_terms,
                        character_sheet=character_sheet,
                        quote_style=quote_style,
                        term_mode=term_mode,
                        provider=used_provider,
                        api_key=api_key,
                        model=fallback_from_model,
                        base_url=base_url,
                        thinking_level=thinking_level,
                        stream=False,
                        client=client,
                        http_post=http_post,
                    )
                    in_tok += txt_res.input_tokens
                    out_tok += txt_res.output_tokens
                    cleaned_vi = txt_res.translations.get(1, "").strip()
                    if cleaned_vi and not _CJK_KANA_RE.search(cleaned_vi):
                        has_text, extracted_jp, caption_vi = True, best_jp, cleaned_vi
                        translated_by_text_model = True
                except Exception:
                    pass
            if not translated_by_text_model and _CJK_KANA_RE.search(r_vi or caption_vi):
                raise ValueError(
                    "Bản dịch chữ trên ảnh vẫn còn lẫn chữ Hán/tiếng Nhật (thường gặp khi chữ bìa/logo vẽ cách điệu). "
                    "Hãy thử chọn Google Gemini hoặc OpenAI ở ô Chọn AI cạnh nút Đọc ảnh, hoặc dùng model Vision mạnh hơn."
                )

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


def extract_toc_titles_from_image(
    image_source: Path | str | bytes,
    *,
    mime_type: str = "",
    filename: str = "",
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
    """Use AI Vision to check if an image is a Light Novel Table of Contents and extract chapter titles."""
    img_bytes, hint_name = _read_image_bytes(image_source, filename)
    resolved_mime = mime_type.strip() or _infer_image_mime(img_bytes, hint_name)
    prompt = (
        "Hãy kiểm tra ảnh đính kèm: đây có phải trang Mục lục (CONTENTS / 目次 / danh sách chương truyện) không? "
        "Nếu có, trích xuất toàn bộ tên chương theo đúng thứ tự (bỏ số trang đi kèm) thành JSON."
    )
    data, in_tok, out_tok, used_model, used_provider, fallback_from, _ = _run_vision_json_call(
        prompt,
        img_bytes,
        resolved_mime,
        system_instruction=_SYSTEM_INSTRUCTION_TOC_IMAGE_EXTRACT,
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        thinking_level=thinking_level,
        vision_fallback=vision_fallback,
        client=client,
        http_post=http_post,
        http_get=http_get,
    )

    is_toc = bool(data.get("is_toc"))
    raw_titles = data.get("titles") or []
    cleaned_titles: list[str] = []
    if is_toc and isinstance(raw_titles, list):
        for item in raw_titles:
            t = str(item or "").strip()
            t = re.sub(r"[\s.…・─―\-　\t]+(?:p\.?\s*)?\d+\s*(?:p|P|頁|ページ)?$", "", t).strip()
            if t and t not in cleaned_titles:
                cleaned_titles.append(t)
    if len(cleaned_titles) < 2:
        is_toc = False
        cleaned_titles = []

    return {
        "is_toc": is_toc,
        "titles": cleaned_titles,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "model": used_model,
        "provider": used_provider,
        "fallback_from_model": fallback_from,
    }


def detect_toc_titles_from_images(
    image_items: Sequence[tuple[str, Path | str | bytes]],
    *,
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
    """Scan ordered front-matter EPUB images and stop at the first image-based Table of Contents found."""
    total_in = 0
    total_out = 0
    used_model = (model or "").strip()
    used_provider = provider
    fallback_from = ""
    scanned = 0

    for fname, payload in image_items:
        scanned += 1
        res = extract_toc_titles_from_image(
            payload,
            filename=fname,
            provider=provider,
            api_key=api_key,
            model=model,
            base_url=base_url,
            thinking_level=thinking_level,
            vision_fallback=vision_fallback,
            client=client,
            http_post=http_post,
            http_get=http_get,
        )
        total_in += res["input_tokens"]
        total_out += res["output_tokens"]
        used_model = res["model"]
        used_provider = res["provider"]
        if res.get("fallback_from_model"):
            fallback_from = res["fallback_from_model"]
        if res["is_toc"] and res["titles"]:
            return {
                "found": True,
                "matched_filename": fname,
                "titles": res["titles"],
                "input_tokens": total_in,
                "output_tokens": total_out,
                "model": used_model,
                "provider": used_provider,
                "fallback_from_model": fallback_from,
                "scanned_count": scanned,
            }

    return {
        "found": False,
        "matched_filename": "",
        "titles": [],
        "input_tokens": total_in,
        "output_tokens": total_out,
        "model": used_model,
        "provider": used_provider,
        "fallback_from_model": fallback_from,
        "scanned_count": scanned,
    }


def ask_translation_assistant(
    question: str = "",
    *,
    image_source: Path | str | bytes | None = None,
    image_mime: str = "",
    image_filename: str = "",
    vision_fallback: bool = True,
    history: Sequence[Mapping[str, str]] = (),
    series_title: str = "",
    chapter_title: str = "",
    character_sheet: str = "",
    glossary_terms: Sequence[Mapping[str, Any]] = (),
    context_paragraphs: Sequence[Mapping[str, Any]] = (),
    active_page: str = "",
    app_ai_label: str = "",
    last_error: str = "",
    provider: str = DEFAULT_PROVIDER,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
    http_get: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Answer translation, image, or app-usage/troubleshooting questions with bounded context."""
    clean_q = (question or "").strip()
    has_image = image_source is not None and (not isinstance(image_source, (bytes, bytearray)) or len(image_source) > 0)
    if not clean_q and not has_image:
        raise ValueError("Vui lòng nhập câu hỏi hoặc đính kèm ảnh cho Trợ lý AI.")

    effective_q = clean_q or (
        "Hãy xem ảnh đính kèm: nếu là ảnh truyện/minh họa tiếng Nhật thì đọc và dịch sang tiếng Việt; "
        "nếu là ảnh giao diện hoặc thông báo lỗi app thì giải thích nguyên nhân và cách xử lý."
    )

    spec = get_provider_spec(provider)
    chosen_model = (model or "").strip() or spec.default_model

    ctx_lines: list[str] = []
    if (active_page or "").strip():
        ctx_lines.append(f"- Trang đang mở: {active_page.strip()}")
    if (app_ai_label or "").strip():
        ctx_lines.append(f"- AI mặc định trên thanh bên: {app_ai_label.strip()}")
    if (series_title or "").strip():
        ctx_lines.append(f"- Bộ truyện: {series_title.strip()}")
    if (chapter_title or "").strip():
        ctx_lines.append(f"- Chương đang chọn: {chapter_title.strip()}")
    if (last_error or "").strip():
        ctx_lines.append(f"- Lỗi gần nhất trên app: {last_error.strip()[:500]}")

    sections: list[str] = []
    if ctx_lines:
        sections.append("### Ngữ cảnh phiên làm việc:\n" + "\n".join(ctx_lines))

    clean_sheet = _format_character_sheet(character_sheet)
    if clean_sheet:
        sections.append("### Hồ sơ nhân vật (tóm tắt):\n" + clean_sheet[:800])

    # Include up to 6 non-image paragraphs from the active page within a tight token budget.
    para_lines: list[str] = []
    para_budget = 0
    raw_texts_for_glossary: list[str] = [effective_q]
    for p in context_paragraphs:
        raw = str(p.get("raw_text", "")).strip()
        if not raw or is_passthru_line(raw):
            continue
        vi = str(p.get("translated_text", "")).strip()
        order = p.get("para_order", "?")
        entry = f"- Đoạn #{order} | JP: {raw}" + (f" | VI: {vi}" if vi else "")
        if para_budget + len(entry) > 1400 and para_lines:
            break
        para_lines.append(entry)
        para_budget += len(entry)
        raw_texts_for_glossary.append(raw)
        if len(para_lines) >= 6:
            break
    if para_lines:
        sections.append("### Các đoạn đang hiển thị:\n" + "\n".join(para_lines))

    matched_glossary = find_terms_in_batch(raw_texts_for_glossary, glossary_terms)[:15]
    if matched_glossary:
        g_lines = []
        for g in matched_glossary:
            note = str(g.get("note", "")).strip()
            g_lines.append(f"- {g['term_jp']} => {g['term_vi']}" + (f" ({note})" if note else ""))
        sections.append("### Glossary liên quan:\n" + "\n".join(g_lines))

    hist_lines: list[str] = []
    for msg in list(history)[-6:]:
        role = str(msg.get("role", "")).strip().lower()
        body = str(msg.get("content", "")).strip()
        if not body:
            continue
        speaker = "Người dùng" if role == "user" else "Trợ lý"
        hist_lines.append(f"- {speaker}: {body[:400]}")
    if hist_lines:
        sections.append("### Trao đổi gần đây:\n" + "\n".join(hist_lines))

    if has_image:
        img_note = f" (tệp `{image_filename}`)" if (image_filename or "").strip() else ""
        sections.append(f"### Câu hỏi hiện tại (có đính kèm ảnh{img_note}):\n" + effective_q)
    else:
        sections.append("### Câu hỏi hiện tại:\n" + effective_q)
    prompt = "\n\n".join(sections)

    fallback_from_model = ""
    if has_image:
        img_bytes, hint_name = _read_image_bytes(image_source, image_filename)
        resolved_mime = image_mime.strip() or _infer_image_mime(img_bytes, hint_name)
        parsed, in_tok, out_tok, used_model, used_provider, fallback_from_model, _ = _call_with_vision_fallback(
            prompt,
            ["reply"],
            img_bytes,
            resolved_mime,
            system_instruction=_SYSTEM_INSTRUCTION_ASSISTANT,
            provider=spec.id,
            api_key=api_key,
            model=chosen_model,
            base_url=base_url,
            thinking_level=thinking_level,
            vision_fallback=vision_fallback,
            json_mode=False,
            raw_text_mode=True,
            client=client,
            http_post=http_post,
            http_get=http_get,
        )
    else:
        parsed, in_tok, out_tok, used_model, used_provider = _call_provider(
            prompt,
            ["reply"],
            provider=spec.id,
            api_key=api_key,
            model=chosen_model,
            base_url=base_url,
            thinking_level=thinking_level,
            json_mode=False,
            raw_text_mode=True,
            stream=False,
            client=client,
            http_post=http_post,
            system_instruction=_SYSTEM_INSTRUCTION_ASSISTANT,
        )
    return {
        "answer": parsed["reply"].strip(),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "model": used_model,
        "provider": used_provider,
        "fallback_from_model": fallback_from_model,
    }