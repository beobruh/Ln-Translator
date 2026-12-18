"""Local Streamlit workbench for translating Japanese Light Novels."""

from __future__ import annotations

import csv
import html
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st

from core.ai_helper import (
    DEFAULT_MODEL,
    DEFAULT_QUOTE_STYLE,
    DEFAULT_TERM_MODE,
    DEFAULT_THINKING_LEVEL,
    PROVIDERS,
    QUOTE_STYLES,
    TERM_MODES,
    THINKING_LEVELS,
    audit_translation_issues,
    detect_unregistered_katakana,
    extract_glossary_with_ai,
    list_ollama_models,
    normalize_dialogue_quotes,
    prefilter_paragraphs,
    recommended_batch_limits,
    split_adaptive_batches,
    translate_image_text,
    translate_paragraphs_batch,
    translate_titles_batch,
)
from core.dataset_exporter import export_series_training_jsonl
from core.database import (
    create_series,
    delete_glossary_term,
    delete_series,
    extract_image_filename,
    get_paragraphs,
    init_db,
    list_chapters,
    list_glossary,
    list_series,
    lookup_translation_memory,
    resolve_series_image_path,
    save_paragraph_translation,
    save_paragraphs_batch,
    series_images_dir,
    update_chapter,
    update_chapters_titles,
    update_series,
    update_series_character_sheet,
    update_series_source_epub,
    upsert_glossary_term,
)
from core.epub_exporter import export_series_to_epub
from core.epub_parser import extract_epub_images, import_epub_to_db, resplit_series_from_epub
from core.glossary import find_terms_in_text, highlight_terms_html

DEFAULT_UI_PROVIDER = "ollama"
RAW_EPUB_DIR = Path(__file__).resolve().parent / "data" / "raw_epubs"
GLOSSARY_CATEGORIES = ("character", "place", "skill", "term", "other")
CHAPTER_STATUSES = ("raw", "translating", "done")

_CUSTOM_CSS = """
<style>
.jp-para-box {
    background-color: rgba(128, 128, 128, 0.06);
    border-left: 3px solid #6b7280;
    border-radius: 6px;
    padding: 0.75rem 0.9rem;
    font-size: 1.03rem;
    line-height: 1.8;
    margin-bottom: 0.25rem;
}
.jp-para-box mark {
    background-color: #fde047;
    color: #111827;
    padding: 0.05rem 0.2rem;
    border-radius: 3px;
    font-weight: 600;
}
.book-meta-list {
    margin: 0.45rem 0 0.75rem 0;
    border-top: 1px solid rgba(128, 128, 128, 0.22);
}
.book-meta-row {
    display: flex;
    align-items: baseline;
    gap: 1.25rem;
    padding: 0.42rem 0;
    border-bottom: 1px solid rgba(128, 128, 128, 0.22);
    font-size: 0.94rem;
}
.book-meta-label {
    min-width: 115px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #b45309;
}
.book-meta-value {
    font-weight: 500;
}
</style>
"""


def _nav_mem() -> dict[str, Any]:
    """Return persistent non-widget navigation dictionary across page/filter reruns."""
    return st.session_state.setdefault(
        "_nav_memory",
        {
            "chapter_by_series": {},
            "only_untranslated_by_series": {},
            "page_size_by_series": {},
            "page_all": {},
            "page_un": {},
            "last_filter_by_ch": {},
        },
    )


def _rev_map(bucket: str) -> dict[Any, int]:
    """Return mutable revision counter map stored outside Streamlit widget keys."""
    revs = st.session_state.setdefault("_widget_revs", {})
    return revs.setdefault(bucket, {})


def _get_rev(bucket: str, item_id: Any) -> int:
    return int(_rev_map(bucket).get(item_id, 0))


def _bump_rev(bucket: str, item_id: Any) -> int:
    rmap = _rev_map(bucket)
    nxt = int(rmap.get(item_id, 0)) + 1
    rmap[item_id] = nxt
    return nxt


def _select_active_series(series_list: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Resolve and persist the active series selection in `st.session_state`."""
    if not series_list:
        return None

    id_to_series = {s["id"]: s for s in series_list}
    options = [s["id"] for s in series_list]
    nav_mem = _nav_mem()
    pending_id = st.session_state.pop("pending_series_id", None)
    if pending_id in id_to_series:
        st.session_state["selected_series_id"] = pending_id
    elif st.session_state.get("selected_series_id") not in id_to_series:
        saved_sid = nav_mem.get("series_id")
        st.session_state["selected_series_id"] = saved_sid if saved_sid in id_to_series else options[0]

    chosen_id = st.sidebar.selectbox(
        "Bộ truyện đang chọn",
        options=options,
        key="selected_series_id",
        format_func=lambda sid: id_to_series[sid]["title_vi"] or id_to_series[sid]["title_jp"],
    )
    nav_mem["series_id"] = chosen_id
    return id_to_series[chosen_id]


@dataclass(frozen=True)
class AISettings:
    """User-selected AI provider and credentials from the sidebar."""

    provider: str
    api_key: str
    model: str
    base_url: str
    thinking_level: str
    only_empty: bool
    quote_style: str = DEFAULT_QUOTE_STYLE
    term_mode: str = DEFAULT_TERM_MODE
    vision_model: str = ""

    def call_kwargs(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "api_key": self.api_key,
            "model": self.model,
            "base_url": self.base_url,
            "thinking_level": self.thinking_level,
        }


def _ai_translate_series_titles(series: dict[str, Any], ai_settings: AISettings) -> None:
    """Translate the series title and chapter titles in batches using AI."""
    chapters = list_chapters(series["id"])
    glossary = list_glossary(series["id"])

    items: list[tuple[str, str]] = []
    if (not ai_settings.only_empty or not (series["title_vi"] or "").strip()) and (series["title_jp"] or "").strip():
        items.append(("series", series["title_jp"]))
    for ch in chapters:
        if (not ai_settings.only_empty or not (ch["title_vi"] or "").strip()) and (ch["title_jp"] or "").strip():
            items.append((f"ch_{ch['id']}", ch["title_jp"]))

    if not items:
        st.info("Tên sách và toàn bộ tên chương đều đã có bản dịch tiếng Việt.")
        return

    total_in = 0
    total_out = 0
    translated_count = 0
    used_model = ai_settings.model
    batch_size = 15
    ch_by_key = {f"ch_{ch['id']}": ch for ch in chapters}

    progress_bar = st.progress(0.0, text=f"Đang gọi {used_model} dịch {len(items)} tiêu đề...")
    total_chunks = math.ceil(len(items) / batch_size)
    for chunk_idx, start in enumerate(range(0, len(items), batch_size), start=1):
        chunk = items[start : start + batch_size]
        res = translate_titles_batch(
            chunk,
            glossary,
            character_sheet=series.get("character_sheet", ""),
            **ai_settings.call_kwargs(),
        )
        total_in += res.input_tokens
        total_out += res.output_tokens
        used_model = res.model

        if "series" in res.translations:
            update_series(series["id"], series["title_jp"], res.translations["series"], series["author"])
            st.session_state.pop(f"series_vi_input_{series['id']}", None)
            _bump_rev("series_vi", series["id"])

        ch_updates: list[tuple[int, str]] = []
        for key, title_vi in res.translations.items():
            if key in ch_by_key:
                ch_id = ch_by_key[key]["id"]
                ch_updates.append((ch_id, title_vi))
                _bump_rev("ch_title", ch_id)
        if ch_updates:
            update_chapters_titles(ch_updates)
            _bump_rev("ch_picker", series["id"])

        translated_count += len(res.translations)
        progress_bar.progress(chunk_idx / total_chunks, text=f"Đã dịch {translated_count}/{len(items)} tiêu đề...")

    st.session_state["last_title_notice"] = (
        f"AI đã dịch {translated_count} tiêu đề ({used_model}) · "
        f"Tokens: {total_in:,} in / {total_out:,} out"
    )
    st.rerun()


def _render_library_page(series_list: list[dict[str, Any]], ai_settings: AISettings) -> None:
    st.header("📚 Thư viện & Nhập EPUB")

    last_title_notice = st.session_state.pop("last_title_notice", None)
    if last_title_notice:
        st.success(last_title_notice)

    with st.expander("➕ Nhập file EPUB tiếng Nhật mới", expanded=not series_list):
        with st.form("import_epub_form", clear_on_submit=True):
            uploaded = st.file_uploader("Chọn file .epub gốc", type=["epub"])
            custom_title_vi = st.text_input("Tên sách tiếng Việt (tùy chọn, có thể bổ sung sau)")
            m1, m2 = st.columns(2)
            import_author = m1.text_input("Tác giả (để trống nếu lấy từ EPUB)")
            import_illustrator = m2.text_input("Minh họa (để trống nếu lấy từ EPUB)")
            m3, m4 = st.columns(2)
            import_release = m3.text_input("Ngày phát hành (vd: 30.01.2026)")
            import_shelf = m4.text_input("Ngày lên kệ (để trống lấy ngày hôm nay)", placeholder="vd: 05.02.2026")
            submitted = st.form_submit_button("Phân tích & Nhập vào thư viện", type="primary")

        if submitted:
            if uploaded is None:
                st.warning("Vui lòng chọn một file .epub trước.")
            else:
                RAW_EPUB_DIR.mkdir(parents=True, exist_ok=True)
                dest = RAW_EPUB_DIR / Path(uploaded.name).name
                dest.write_bytes(uploaded.getvalue())
                with st.spinner("Đang đọc EPUB và tách chương..."):
                    summary = import_epub_to_db(
                        dest,
                        title_vi=custom_title_vi,
                        author=import_author,
                        illustrator=import_illustrator,
                        release_date=import_release,
                        shelf_date=import_shelf,
                    )
                st.session_state["pending_series_id"] = summary["series_id"]
                st.success(
                    f"Đã nhập **{summary['title_jp']}** "
                    f"({summary['chapters_imported']} chương, {summary['paragraphs_imported']} đoạn văn)."
                )
                st.rerun()

    with st.expander("📝 Tạo bộ truyện trống (không cần EPUB)"):
        with st.form("manual_series_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            t_jp = c1.text_input("Tên gốc tiếng Nhật *")
            t_vi = c2.text_input("Tên sách tiếng Việt")
            c3, c4 = st.columns(2)
            author = c3.text_input("Tác giả")
            illustrator = c4.text_input("Minh họa")
            c5, c6 = st.columns(2)
            release_date = c5.text_input("Ngày phát hành (vd: 30.01.2026)")
            shelf_date = c6.text_input("Ngày lên kệ (để trống lấy ngày hôm nay)", placeholder="vd: 05.02.2026")
            if st.form_submit_button("Tạo bộ truyện"):
                if not t_jp.strip():
                    st.warning("Tên gốc tiếng Nhật không được để trống.")
                else:
                    sid = create_series(
                        t_jp,
                        t_vi,
                        author,
                        illustrator=illustrator,
                        release_date=release_date,
                        shelf_date=shelf_date,
                    )
                    st.session_state["pending_series_id"] = sid
                    st.success("Đã tạo bộ truyện mới.")
                    st.rerun()

    st.subheader("Danh sách bộ truyện")
    if not series_list:
        st.info("Thư viện chưa có truyện nào. Hãy tải lên một file `.epub` ở trên.")
        return

    for s in series_list:
        total = s["paragraph_count"] or 0
        done = s["translated_count"] or 0
        pct = (done / total) if total else 0.0
        display_name = s["title_vi"] or s["title_jp"]
        meta_rows = [
            ("Tác giả", (s.get("author") or "").strip() or "Chưa rõ"),
            ("Minh họa", (s.get("illustrator") or "").strip() or "Chưa rõ"),
            ("Phát hành", (s.get("release_date") or "").strip() or "Chưa rõ"),
            ("Lên kệ", (s.get("shelf_date") or "").strip() or "Chưa rõ"),
        ]

        with st.container(border=True):
            top_left, top_right = st.columns([4, 1])
            with top_left:
                st.markdown(f"### {display_name}")
                if s["title_vi"] and s["title_jp"]:
                    st.caption(f"Tên gốc: {s['title_jp']}")
                rows_html = "".join(
                    f'<div class="book-meta-row"><span class="book-meta-label">{html.escape(label)}</span>'
                    f'<span class="book-meta-value">{html.escape(value)}</span></div>'
                    for label, value in meta_rows
                )
                meta_html = f'<div class="book-meta-list">{rows_html}</div>'
                st.markdown(meta_html, unsafe_allow_html=True)
                st.progress(pct, text=f"{s['chapter_count']} chương · Đã dịch {done}/{total} đoạn ({pct:.0%})")

            with top_right:
                if st.button("Mở dịch", key=f"open_s_{s['id']}", use_container_width=True):
                    st.session_state["pending_series_id"] = s["id"]
                    st.session_state["pending_nav_page"] = "✍️ Dịch Song Ngữ"
                    st.rerun()

                if st.button("✨ AI dịch tên", key=f"ai_titles_{s['id']}", help="Dịch tên sách & tên tất cả chương", use_container_width=True):
                    try:
                        _ai_translate_series_titles(s, ai_settings)
                    except Exception as exc:
                        st.error(f"Lỗi khi gọi AI: {exc}")

                confirm_key = f"confirm_del_s_{s['id']}"
                if st.session_state.get(confirm_key):
                    if st.button("Xác nhận xóa", key=f"do_del_s_{s['id']}", type="primary", use_container_width=True):
                        delete_series(s["id"])
                        st.session_state.pop(confirm_key, None)
                        st.rerun()
                elif st.button("Xóa", key=f"ask_del_s_{s['id']}", use_container_width=True):
                    st.session_state[confirm_key] = True
                    st.rerun()

            with st.expander("Sửa thông tin bộ truyện & Hồ sơ nhân vật"):
                with st.form(f"edit_series_{s['id']}"):
                    e1, e2 = st.columns(2)
                    new_jp = e1.text_input("Tên gốc JP", value=s["title_jp"], key=f"series_jp_input_{s['id']}")
                    new_vi = e2.text_input("Tên tiếng Việt", value=s["title_vi"], key=f"series_vi_input_{s['id']}")
                    e3, e4 = st.columns(2)
                    new_author = e3.text_input("Tác giả", value=s["author"], key=f"series_author_input_{s['id']}")
                    new_illustrator = e4.text_input(
                        "Minh họa",
                        value=s.get("illustrator", ""),
                        key=f"series_illustrator_input_{s['id']}",
                    )
                    e5, e6 = st.columns(2)
                    new_release = e5.text_input(
                        "Ngày phát hành",
                        value=s.get("release_date", ""),
                        key=f"series_release_input_{s['id']}",
                        placeholder="vd: 30.01.2026",
                    )
                    new_shelf = e6.text_input(
                        "Ngày lên kệ",
                        value=s.get("shelf_date", ""),
                        key=f"series_shelf_input_{s['id']}",
                        placeholder="vd: 05.02.2026",
                    )
                    new_sheet = st.text_area(
                        "Hồ sơ nhân vật & Quy tắc xưng hô (Character Sheet — gửi kèm AI)",
                        value=s.get("character_sheet", ""),
                        height=95,
                        key=f"series_sheet_input_{s['id']}",
                        placeholder="Ví dụ: Nam chính (Boku) xưng 'tôi' với người lạ, 'tớ - cậu' với bạn; Luka gọi nam chính là 'anh'.",
                    )
                    if st.form_submit_button("Cập nhật"):
                        if new_jp.strip():
                            update_series(
                                s["id"],
                                new_jp,
                                new_vi,
                                new_author,
                                character_sheet=new_sheet,
                                illustrator=new_illustrator,
                                release_date=new_release,
                                shelf_date=new_shelf,
                            )
                            st.session_state.pop(f"tr_series_sheet_{s['id']}", None)
                            _bump_rev("series_sheet", s["id"])
                            st.success("Đã cập nhật thông tin.")
                            st.rerun()

                src_epub = (s.get("source_epub_path") or "").strip()
                if src_epub and Path(src_epub).is_file():
                    if st.button(
                        "🔄 Phân chia lại chương từ EPUB gốc",
                        key=f"resplit_series_{s['id']}",
                        help="Áp dụng thuật toán tách chương Light Novel mới mà vẫn giữ nguyên tên truyện, metadata, Glossary và các đoạn đã dịch.",
                    ):
                        try:
                            with st.spinner("Đang đọc lại cấu trúc chương từ EPUB gốc..."):
                                res_split = resplit_series_from_epub(s["id"])
                            _nav_mem()["chapter_by_series"].pop(s["id"], None)
                            _bump_rev("ch_picker", s["id"])
                            st.session_state["last_title_notice"] = (
                                f"Đã phân chia lại thành {res_split['chapters_count']} chương "
                                f"({res_split['paragraphs_count']:,} đoạn; giữ nguyên tên truyện & {res_split['restored_count']} đoạn đã dịch)."
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Không thể phân chia lại chương: {exc}")


def _render_sidebar_ai_settings() -> AISettings:
    st.sidebar.divider()
    with st.sidebar.expander("🤖 Trợ lý AI (Dịch nháp)", expanded=False):
        provider_ids = list(PROVIDERS.keys())
        default_idx = provider_ids.index(DEFAULT_UI_PROVIDER) if DEFAULT_UI_PROVIDER in provider_ids else 0
        provider = st.selectbox(
            "Nhà cung cấp API",
            options=provider_ids,
            index=default_idx,
            format_func=lambda pid: PROVIDERS[pid].label,
            key="ai_provider",
        )
        spec = PROVIDERS[provider]

        # Initialize or reset model & base_url defaults whenever the user switches providers.
        if st.session_state.get("_prev_ai_provider") != provider:
            st.session_state["ai_model_name"] = spec.default_model
            st.session_state["ai_base_url"] = spec.default_base_url
            st.session_state["_prev_ai_provider"] = provider

        api_key = ""
        if spec.id != "ollama":
            key_hint = f"để trống nếu dùng {spec.env_key}" if spec.requires_api_key else "tùy chọn với server local"
            api_key = st.text_input(
                f"API Key ({key_hint})",
                type="password",
                key=f"ai_api_key_{provider}",
            )

        base_url = ""
        if spec.id != "gemini":
            base_url = st.text_input("Base URL", key="ai_base_url")

        if spec.id == "ollama":
            if st.button("🔄 Lấy model đã cài trên Ollama", use_container_width=True):
                try:
                    found = list_ollama_models(base_url or spec.default_base_url)
                    st.session_state["ollama_installed_models"] = found
                    if not found:
                        st.warning("Ollama đang chạy nhưng chưa tải model nào. Chạy `ollama pull qwen2.5:7b`.")
                except Exception as exc:
                    st.error(str(exc))

            installed_models = st.session_state.get("ollama_installed_models") or []
            if installed_models:
                chosen_installed = st.selectbox(
                    "Model đang có sẵn trong Ollama",
                    options=installed_models,
                    key="ollama_model_picker",
                )
                if st.button("Dùng model này", use_container_width=True):
                    st.session_state["ai_model_name"] = chosen_installed
                    st.rerun()

        model_name = st.text_input("Model", key="ai_model_name")
        st.caption("Gợi ý: " + ", ".join(f"`{m}`" for m in spec.suggested_models))

        vision_model = ""
        if spec.id == "ollama":
            vision_model = st.text_input(
                "Model đọc ảnh (Vision — để trống sẽ tự chọn trên Ollama)",
                key="ollama_vision_model",
                placeholder="Tự động (vd: qwen2.5vl:7b, translategemma:4b)",
                help="Dùng riêng khi bấm AI đọc chữ ảnh nếu model dịch chính không hỗ trợ Vision.",
            )

        thinking_level = DEFAULT_THINKING_LEVEL
        if spec.id == "gemini":
            if st.session_state.get("ai_thinking_level") not in THINKING_LEVELS:
                st.session_state["ai_thinking_level"] = DEFAULT_THINKING_LEVEL
            thinking_level = st.selectbox(
                "Mức suy luận (Thinking)",
                options=THINKING_LEVELS,
                key="ai_thinking_level",
                help="`low` phản hồi nhanh & tiết kiệm token; `medium` suy nghĩ kỹ hơn.",
            )

        quote_style = st.selectbox(
            "Kiểu ngoặc thoại",
            options=list(QUOTE_STYLES.keys()),
            format_func=lambda q: QUOTE_STYLES[q][0],
            key="ai_quote_style",
        )
        term_mode = st.selectbox(
            "Xử lý thuật ngữ",
            options=list(TERM_MODES.keys()),
            format_func=lambda t: TERM_MODES[t],
            key="ai_term_mode",
        )
        only_empty = st.checkbox("Chỉ dịch các đoạn đang trống", value=True, key="ai_only_empty")

    return AISettings(
        provider=provider,
        api_key=api_key,
        model=model_name.strip() or spec.default_model,
        base_url=base_url.strip() or spec.default_base_url,
        thinking_level=thinking_level,
        only_empty=only_empty,
        quote_style=quote_style,
        term_mode=term_mode,
        vision_model=vision_model.strip(),
    )


def _render_sidebar_quick_glossary(series_id: int) -> None:
    st.sidebar.divider()
    st.sidebar.subheader("⚡ Thêm nhanh Glossary")
    with st.sidebar.form("quick_glossary_form", clear_on_submit=True):
        term_jp = st.text_input("Từ gốc (JP)")
        term_vi = st.text_input("Nghĩa / Tên dịch (VN)")
        category = st.selectbox("Phân loại", GLOSSARY_CATEGORIES)
        note = st.text_input("Ghi chú xưng hô / giải nghĩa thuật ngữ")
        if st.form_submit_button("Lưu thuật ngữ"):
            if not term_jp.strip() or not term_vi.strip():
                st.sidebar.warning("Cần nhập cả từ JP và nghĩa VN.")
            else:
                upsert_glossary_term(series_id, term_jp, term_vi, category, note)
                st.sidebar.success(f"Đã lưu: {term_jp} → {term_vi}")
                st.rerun()


def _ensure_series_images_extracted(series: dict[str, Any]) -> None:
    """Lazily extract original EPUB illustrations when a linked source `.epub` exists on disk."""
    sid = int(series["id"])
    img_dir = series_images_dir(sid)
    if img_dir.is_dir() and any(img_dir.iterdir()):
        return
    src_str = (series.get("source_epub_path") or "").strip()
    if src_str and Path(src_str).is_file():
        extract_epub_images(src_str, img_dir)


def _translate_one_image_paragraph(
    para: dict[str, Any],
    img_path: Path,
    all_ch_full: list[dict[str, Any]],
    glossary_terms: list[dict[str, Any]],
    character_sheet: str,
    ai_settings: AISettings,
) -> dict[str, Any]:
    """Run Vision OCR + translation on one `[IMAGE: ...]` paragraph and save `note` cleanly."""
    para_order = int(para["para_order"])
    surrounding = [
        row
        for row in all_ch_full
        if abs(int(row["para_order"]) - para_order) <= 4
        and not extract_image_filename(str(row["raw_text"]))
        and (row["translated_text"] or "").strip()
    ]
    img_kwargs = ai_settings.call_kwargs()
    if ai_settings.vision_model:
        img_kwargs["model"] = ai_settings.vision_model
    result = translate_image_text(
        img_path,
        filename=img_path.name,
        glossary_terms=glossary_terms,
        surrounding_context=surrounding,
        character_sheet=character_sheet,
        quote_style=ai_settings.quote_style,
        term_mode=ai_settings.term_mode,
        **img_kwargs,
    )
    if result["has_text"]:
        save_paragraph_translation(int(para["id"]), str(para["raw_text"]), note=result["caption_vi"])
        _bump_rev("img_note", int(para["id"]))
        _bump_rev("vi", int(para["id"]))
    return result


def _render_translate_page(
    series: dict[str, Any] | None,
    ai_settings: AISettings,
) -> None:
    if series is None:
        st.info("Chưa có bộ truyện nào. Hãy qua mục **Thư viện & Nhập EPUB** để thêm sách.")
        return

    _ensure_series_images_extracted(series)

    chapters = list_chapters(series["id"])
    if not chapters:
        st.warning("Bộ truyện này chưa có chương nào.")
        return

    chapter_map = {c["id"]: c for c in chapters}
    chapter_ids = [c["id"] for c in chapters]
    nav_mem = _nav_mem()
    ch_by_s = nav_mem.setdefault("chapter_by_series", {})
    ch_widget_key = f"selected_ch_s_{series['id']}_r{_get_rev('ch_picker', series['id'])}"
    if st.session_state.get(ch_widget_key) not in chapter_map:
        saved_cid = ch_by_s.get(series["id"])
        st.session_state[ch_widget_key] = saved_cid if saved_cid in chapter_map else chapter_ids[0]

    chosen_cid = st.sidebar.selectbox(
        "Chọn chương",
        options=chapter_ids,
        key=ch_widget_key,
        # Keep option labels independent of paragraph progress so edits never invalidate browser selection state.
        format_func=lambda cid: (
            f"#{chapter_map[cid]['chapter_order']} · "
            f"{chapter_map[cid]['title_vi'] or chapter_map[cid]['title_jp']}"
        ),
    )
    ch_by_s[series["id"]] = chosen_cid
    chapter = chapter_map[chosen_cid]
    st.sidebar.caption(
        f"Tiến độ chương #{chapter['chapter_order']}: "
        f"{chapter['translated_count']}/{chapter['paragraph_count']} đoạn"
    )

    un_by_s = nav_mem.setdefault("only_untranslated_by_series", {})
    un_key = f"only_untranslated_s_{series['id']}"
    if un_key not in st.session_state:
        st.session_state[un_key] = bool(un_by_s.get(series["id"], False))
    only_untranslated = st.sidebar.checkbox("Chỉ hiện đoạn chưa dịch", key=un_key)
    un_by_s[series["id"]] = bool(only_untranslated)

    ps_by_s = nav_mem.setdefault("page_size_by_series", {})
    ps_key = f"page_size_s_{series['id']}"
    if st.session_state.get(ps_key) not in (10, 15, 25):
        st.session_state[ps_key] = ps_by_s.get(series["id"], 10)
    page_size = st.sidebar.selectbox("Số đoạn mỗi trang", [10, 15, 25], key=ps_key)
    ps_by_s[series["id"]] = page_size

    _render_sidebar_quick_glossary(series["id"])

    glossary_terms = list_glossary(series["id"])

    character_sheet = series.get("character_sheet", "")
    st.header(f"✍️ {series['title_vi'] or series['title_jp']}")
    with st.expander(
        "📘 Tên bộ truyện & Hồ sơ nhân vật (Character Sheet)",
        expanded=not (series["title_vi"] or "").strip(),
    ):
        b1, b2 = st.columns(2, gap="medium")
        b1.caption("Tên gốc tiếng Nhật")
        b1.markdown(
            f'<div class="jp-para-box">{highlight_terms_html(series["title_jp"], glossary_terms)}</div>',
            unsafe_allow_html=True,
        )
        with b2:
            new_series_vi = st.text_input(
                "Tên sách tiếng Việt",
                value=series["title_vi"],
                key=f"tr_series_vi_{series['id']}_r{_get_rev('series_vi', series['id'])}",
                placeholder="Nhập hoặc bấm AI dịch tên sách...",
            )
            sb1, sb2 = st.columns(2)
            if sb1.button("💾 Lưu tên sách", key=f"save_s_title_{series['id']}", use_container_width=True):
                update_series(series["id"], series["title_jp"], new_series_vi, series["author"])
                st.toast("Đã lưu tên bộ truyện!", icon="✅")
                st.rerun()
            if sb2.button("✨ AI dịch tên sách", key=f"ai_s_title_{series['id']}", use_container_width=True):
                try:
                    with st.spinner("Đang dịch tên bộ truyện..."):
                        res_title = translate_titles_batch(
                            [("series", series["title_jp"])],
                            glossary_terms,
                            character_sheet=character_sheet,
                            **ai_settings.call_kwargs(),
                        )
                    translated_book = res_title.translations.get("series", "")
                    if translated_book:
                        update_series(series["id"], series["title_jp"], translated_book, series["author"])
                        _bump_rev("series_vi", series["id"])
                        st.session_state.pop(f"series_vi_input_{series['id']}", None)
                        st.session_state["last_ai_notice"] = (
                            f"Đã dịch tên sách ({res_title.model}) · "
                            f"Tokens: {res_title.input_tokens:,} in / {res_title.output_tokens:,} out"
                        )
                        st.rerun()
                except Exception as exc:
                    st.error(f"Lỗi khi gọi AI: {exc}")

        new_sheet = st.text_area(
            "Hồ sơ nhân vật & Quy tắc xưng hô (Character Sheet — tự gửi kèm khi dịch)",
            value=character_sheet,
            height=105,
            key=f"tr_series_sheet_{series['id']}_r{_get_rev('series_sheet', series['id'])}",
            placeholder="Ví dụ:\n- Nhân vật chính (Boku): xưng 'tôi', thân thiết gọi Luka là 'cậu'.\n- Luka: xưng tên hoặc 'tôi', gọi nam chính là 'anh', giọng điềm tĩnh.",
        )
        sc1, sc2 = st.columns([1, 1.3])
        if sc1.button("💾 Lưu Character Sheet", key=f"save_s_sheet_{series['id']}", use_container_width=True):
            update_series_character_sheet(series["id"], new_sheet)
            st.session_state.pop(f"series_sheet_input_{series['id']}", None)
            st.toast("Đã lưu Character Sheet!", icon="✅")
            st.rerun()
        if sc2.button(
            "✨ AI quét tên nhân vật & Glossary (từ chương này)",
            key=f"ai_scan_glossary_{series['id']}_{chapter['id']}",
            help="Đọc các đoạn trong chương (và bản dịch sẵn có) để tự trích Glossary & Character Sheet giúp đồng nhất tên.",
            use_container_width=True,
        ):
            try:
                all_ch_for_scan = get_paragraphs(chapter["id"])
                with st.spinner("Đang phân tích tên nhân vật & thuật ngữ..."):
                    extracted = extract_glossary_with_ai(
                        all_ch_for_scan,
                        existing_glossary=glossary_terms,
                        existing_character_sheet=character_sheet,
                        **ai_settings.call_kwargs(),
                    )
                added = 0
                for t in extracted["terms"]:
                    upsert_glossary_term(
                        series["id"],
                        t["term_jp"],
                        t["term_vi"],
                        category=t["category"],
                        note=t["note"],
                    )
                    added += 1
                if extracted["character_sheet"]:
                    update_series_character_sheet(series["id"], extracted["character_sheet"])
                    _bump_rev("series_sheet", series["id"])
                    st.session_state.pop(f"series_sheet_input_{series['id']}", None)
                st.session_state["last_ai_notice"] = (
                    f"AI đã trích/cập nhật {added} mục Glossary & Character Sheet ({extracted['model']}) · "
                    f"Tokens: {extracted['input_tokens']:,} in / {extracted['output_tokens']:,} out"
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Lỗi khi quét Glossary: {exc}")

    with st.container(border=True):
        st.caption(f"Tiêu đề Chương #{chapter['chapter_order']} · Trạng thái: `{chapter['status']}`")
        c_jp, c_vi = st.columns(2, gap="medium")
        with c_jp:
            st.markdown(
                f'<div class="jp-para-box">{highlight_terms_html(chapter["title_jp"], glossary_terms)}</div>',
                unsafe_allow_html=True,
            )
        with c_vi:
            new_ch_vi = st.text_input(
                "Tiêu đề chương tiếng Việt",
                value=chapter["title_vi"],
                key=f"ch_title_vi_{chapter['id']}_r{_get_rev('ch_title', chapter['id'])}",
                label_visibility="collapsed",
                placeholder="Nhập tiêu đề chương tiếng Việt...",
            )
            ch_ctrl1, ch_ctrl2, ch_ctrl3 = st.columns([1.2, 1, 1.2])
            new_status = ch_ctrl1.selectbox(
                "Trạng thái",
                CHAPTER_STATUSES,
                index=CHAPTER_STATUSES.index(chapter["status"]),
                key=f"ch_status_{chapter['id']}",
                label_visibility="collapsed",
            )
            if ch_ctrl2.button("💾 Lưu", key=f"save_ch_meta_{chapter['id']}", use_container_width=True):
                update_chapter(chapter["id"], title_vi=new_ch_vi, status=new_status)
                if new_ch_vi.strip() != (chapter["title_vi"] or "").strip():
                    _bump_rev("ch_picker", series["id"])
                st.toast("Đã lưu tiêu đề & trạng thái chương!", icon="✅")
                st.rerun()
            if ch_ctrl3.button("✨ AI dịch tên", key=f"ai_ch_title_{chapter['id']}", use_container_width=True):
                try:
                    with st.spinner("Đang dịch tên chương..."):
                        res_ch = translate_titles_batch(
                            [("chapter", chapter["title_jp"])],
                            glossary_terms,
                            character_sheet=character_sheet,
                            **ai_settings.call_kwargs(),
                        )
                    translated_ch = res_ch.translations.get("chapter", "")
                    if translated_ch:
                        update_chapter(chapter["id"], title_vi=translated_ch)
                        _bump_rev("ch_title", chapter["id"])
                        _bump_rev("ch_picker", series["id"])
                        st.session_state["last_ai_notice"] = (
                            f"Đã dịch tên chương ({res_ch.model}) · "
                            f"Tokens: {res_ch.input_tokens:,} in / {res_ch.output_tokens:,} out"
                        )
                        st.rerun()
                except Exception as exc:
                    st.error(f"Lỗi khi gọi AI: {exc}")

    total_paras = chapter["paragraph_count"] or 0
    done_paras = chapter["translated_count"] or 0
    st.progress((done_paras / total_paras) if total_paras else 0.0, text=f"Tiến độ chương: {done_paras}/{total_paras} đoạn")

    all_ch_full = get_paragraphs(chapter["id"])
    unreg_katakana = detect_unregistered_katakana(all_ch_full, glossary_terms, min_count=2)
    if unreg_katakana:
        katakana_preview = ", ".join(f"`{term}` ({cnt})" for term, cnt in unreg_katakana[:6])
        st.caption(
            f"💡 Tên riêng / Katakana lặp lại chưa có trong Glossary: {katakana_preview} "
            "— nên dùng **✨ AI quét tên nhân vật & Glossary** ở trên hoặc thêm nhanh bên trái để tránh đổi tên giữa các chương."
        )

    all_matching = [p for p in all_ch_full if not (p["translated_text"] or "").strip()] if only_untranslated else all_ch_full
    if not all_matching:
        st.success("Không còn đoạn nào chưa dịch trong chương này!" if only_untranslated else "Chương này chưa có nội dung.")
        return

    total_pages = max(1, math.ceil(len(all_matching) / page_size))
    page_key = f"page_ch_{chapter['id']}"
    pending_page_key = f"_pending_{page_key}"
    page_bucket = "page_un" if only_untranslated else "page_all"
    page_mem = nav_mem.setdefault(page_bucket, {})
    last_filter_map = nav_mem.setdefault("last_filter_by_ch", {})

    pending_page = st.session_state.pop(pending_page_key, None)
    if pending_page is not None:
        target_page = min(max(1, int(pending_page)), total_pages)
        st.session_state[page_key] = target_page
        page_mem[chapter["id"]] = target_page
    elif last_filter_map.get(chapter["id"]) != only_untranslated:
        restored = int(page_mem.get(chapter["id"], 1) or 1)
        st.session_state[page_key] = min(max(1, restored), total_pages)
    elif page_key not in st.session_state:
        restored = int(page_mem.get(chapter["id"], 1) or 1)
        st.session_state[page_key] = min(max(1, restored), total_pages)
    else:
        clamped = min(max(1, int(st.session_state[page_key] or 1)), total_pages)
        if st.session_state[page_key] != clamped:
            st.session_state[page_key] = clamped

    last_filter_map[chapter["id"]] = only_untranslated

    st.caption(f"Trang {st.session_state[page_key]}/{total_pages} · tổng {len(all_matching)} đoạn")
    raw_page = int(
        st.number_input(
            "Số trang",
            min_value=1,
            step=1,
            key=page_key,
            label_visibility="collapsed",
        )
    )
    current_page = min(max(1, raw_page), total_pages)
    page_mem[chapter["id"]] = current_page

    start_idx = (current_page - 1) * page_size
    page_paras = all_matching[start_idx : start_idx + page_size]

    last_ai_notice = st.session_state.pop("last_ai_notice", None)
    if last_ai_notice:
        st.info(last_ai_notice)

    last_ai_error = st.session_state.pop("last_ai_error", None)
    if last_ai_error:
        st.error(last_ai_error)

    page_img_items: list[tuple[dict[str, Any], str, Path | None]] = []
    for row in page_paras:
        fname = extract_image_filename(str(row["raw_text"]))
        if fname:
            page_img_items.append((row, fname, resolve_series_image_path(series["id"], fname)))

    missing_img_items = [(r, fn) for r, fn, p_path in page_img_items if p_path is None]
    if missing_img_items:
        with st.expander("📎 Thiếu file ảnh minh họa gốc (nếu truyện được nhập trước bản cập nhật) — tải ảnh hoặc EPUB gốc"):
            up_epub = st.file_uploader("Tải lại file `.epub` gốc để tự trích toàn bộ ảnh", type=["epub"], key=f"relink_epub_{series['id']}")
            if up_epub is not None and st.button("Trích ảnh từ EPUB", key=f"do_relink_epub_{series['id']}"):
                RAW_EPUB_DIR.mkdir(parents=True, exist_ok=True)
                dest = RAW_EPUB_DIR / Path(up_epub.name).name
                dest.write_bytes(up_epub.getvalue())
                extracted = extract_epub_images(dest, series_images_dir(series["id"]))
                update_series_source_epub(series["id"], str(dest))
                st.session_state["last_ai_notice"] = f"Đã trích xuất {len(extracted)} ảnh minh họa từ `{dest.name}`."
                st.rerun()
            up_imgs = st.file_uploader(
                "Hoặc tải trực tiếp ảnh minh họa lẻ (.jpg / .png / .webp)",
                type=["jpg", "jpeg", "png", "webp", "gif"],
                accept_multiple_files=True,
                key=f"up_missing_imgs_{chapter['id']}_{current_page}",
            )
            if up_imgs and st.button("Lưu ảnh đã chọn", key=f"save_missing_imgs_{chapter['id']}_{current_page}"):
                target_dir = series_images_dir(series["id"])
                target_dir.mkdir(parents=True, exist_ok=True)
                for f in up_imgs:
                    (target_dir / Path(f.name).name).write_bytes(f.getvalue())
                st.session_state["last_ai_notice"] = f"Đã lưu {len(up_imgs)} ảnh vào thư mục minh họa."
                st.rerun()

    ready_img_items = [(r, p_path) for r, _, p_path in page_img_items if p_path is not None]
    scan_imgs_clicked = False
    if ready_img_items:
        act_ai, act_img, act_quote = st.columns([1.25, 1.15, 1.1])
        ai_clicked = act_ai.button(
            "✨ AI dịch nháp trang này",
            help="Gửi các đoạn trên trang kèm tên chương (nếu trống), Glossary khớp & ngữ cảnh",
            use_container_width=True,
        )
        scan_imgs_clicked = act_img.button(
            f"🖼️ AI đọc chữ {len(ready_img_items)} ảnh trang này",
            help="Dùng AI Vision đọc chữ tiếng Nhật trên các ảnh minh họa của trang và lưu thành chú thích riêng (không đè lên ảnh).",
            use_container_width=True,
        )
    else:
        act_ai, act_quote = st.columns([1.4, 1])
        ai_clicked = act_ai.button(
            "✨ AI dịch nháp trang này",
            help="Gửi các đoạn trên trang kèm tên chương (nếu trống), Glossary khớp & ngữ cảnh",
            use_container_width=True,
        )

    if scan_imgs_clicked:
        targets_img = [
            (r, p_path)
            for r, p_path in ready_img_items
            if not ai_settings.only_empty or not (r.get("note") or "").strip()
        ]
        if not targets_img:
            st.info("Các ảnh có file gốc trên trang này đều đã có chú thích (hoặc bỏ tick chỉ dịch trống để đọc lại).")
        else:
            try:
                img_found = 0
                img_in = 0
                img_out = 0
                img_model = ai_settings.vision_model or ai_settings.model
                last_res_img: dict[str, Any] = {}
                with st.spinner(f"Đang dùng {img_model} đọc chữ trên {len(targets_img)} ảnh..."):
                    for row, img_path in targets_img:
                        last_res_img = _translate_one_image_paragraph(
                            row,
                            img_path,
                            all_ch_full,
                            glossary_terms,
                            character_sheet,
                            ai_settings,
                        )
                        img_in += last_res_img["input_tokens"]
                        img_out += last_res_img["output_tokens"]
                        img_model = last_res_img["model"]
                        if last_res_img["has_text"]:
                            img_found += 1
                fallback_note = (
                    f" (tự động dùng Vision thay `{last_res_img['fallback_from_model']}`)"
                    if last_res_img.get("fallback_from_model")
                    else ""
                )
                st.session_state["last_ai_notice"] = (
                    f"Đã kiểm tra {len(targets_img)} ảnh ({img_found} ảnh có chữ Nhật đã lưu vào chú thích) · "
                    f"Model: {img_model}{fallback_note} · Tokens: {img_in:,} in / {img_out:,} out"
                )
                st.rerun()
            except Exception as exc:
                st.session_state["last_ai_error"] = f"Lỗi khi đọc chữ ảnh: {exc}"
                st.rerun()
    if act_quote.button(
        "🪄 Đồng bộ dấu ngoặc chương này",
        help="Chuẩn hóa toàn bộ đoạn đã dịch trong chương về đúng kiểu ngoặc thoại đã chọn (0 token AI).",
        use_container_width=True,
    ):
        quote_updates: list[tuple[int, str, str | None]] = []
        for row in all_ch_full:
            vi_cur = (row["translated_text"] or "").strip()
            if not vi_cur:
                continue
            vi_norm = normalize_dialogue_quotes(vi_cur, row["raw_text"], quote_style=ai_settings.quote_style)
            if vi_norm != vi_cur:
                pid = int(row["id"])
                quote_updates.append((pid, vi_norm, None))
                _bump_rev("vi", pid)
        if quote_updates:
            save_paragraphs_batch(quote_updates)
        st.session_state["last_ai_notice"] = (
            f"Đã chuẩn hóa đồng bộ dấu ngoặc thoại cho {len(quote_updates)} đoạn trong chương (0 token)."
        )
        st.rerun()

    if ai_clicked:
        targets = [p for p in page_paras if not (p["translated_text"] or "").strip()] if ai_settings.only_empty else page_paras
        need_chapter_title = (
            bool((chapter["title_jp"] or "").strip())
            and (not ai_settings.only_empty or not (chapter["title_vi"] or "").strip())
        )
        if not targets and not need_chapter_title:
            st.info("Tất cả các đoạn trên trang này và tiêu đề chương đã có bản dịch.")
        else:
            all_ch_paras = get_paragraphs(chapter["id"]) if only_untranslated else all_matching
            first_order = targets[0]["para_order"] if targets else (all_ch_paras[-1]["para_order"] + 1 if all_ch_paras else 1)
            context_paras = [
                p for p in all_ch_paras
                if p["para_order"] < first_order and (p["translated_text"] or "").strip()
            ][-3:]
            try:
                tm = lookup_translation_memory(series["id"])
                local_resolved, ai_targets, passthru_cnt, tm_cnt = prefilter_paragraphs(
                    targets,
                    translation_memory=tm,
                )

                # If the chapter title is also being translated in this run, avoid calling AI twice for a heading paragraph.
                heading_dup_ids: list[int] = []
                clean_ch_title = (chapter["title_jp"] or "").strip()
                if need_chapter_title and clean_ch_title:
                    filtered_ai_targets = []
                    for p in ai_targets:
                        if str(p["raw_text"]).strip() == clean_ch_title:
                            heading_dup_ids.append(int(p["id"]))
                        else:
                            filtered_ai_targets.append(p)
                    ai_targets = filtered_ai_targets

                total_goal = len(targets) + (1 if need_chapter_title else 0)
                progress = st.progress(0.0, text="Đang kiểm tra bộ nhớ dịch & ký tự đặc biệt...")
                live_box = st.empty()

                saved_ids: set[int] = set()
                streamed_lines: list[str] = []
                para_order_by_id = {int(p["id"]): p["para_order"] for p in targets}

                if local_resolved:
                    save_paragraphs_batch([(pid, text, None) for pid, text in local_resolved.items()])
                    for pid in local_resolved:
                        _bump_rev("vi", pid)
                        saved_ids.add(pid)
                    progress.progress(
                        min(1.0, len(saved_ids) / max(1, total_goal)),
                        text=f"Đã xử lý cục bộ {len(saved_ids)} đoạn (0 token)...",
                    )

                max_chars, max_items = recommended_batch_limits(ai_settings.provider, ai_settings.model)
                batches = split_adaptive_batches(ai_targets, max_chars=max_chars, max_items=max_items)
                if need_chapter_title and not batches:
                    batches = [[]]

                total_in = 0
                total_out = 0
                matched_terms_max = 0
                used_model = ai_settings.model
                translated_title_done = False
                running_context = list(context_paras)

                def _refresh_progress(batch_idx: int, total_batches: int) -> None:
                    done_items = len(saved_ids) + (1 if translated_title_done else 0)
                    progress.progress(
                        min(1.0, done_items / max(1, total_goal)),
                        text=f"Đang stream cụm {batch_idx}/{total_batches} ({used_model}) · Xong {len(saved_ids)}/{len(targets)} đoạn...",
                    )

                for idx, batch in enumerate(batches, start=1):
                    _refresh_progress(idx, len(batches))

                    def on_para_done(pid: int, text: str, b_idx: int = idx, b_tot: int = len(batches)) -> None:
                        save_paragraphs_batch([(pid, text, None)])
                        _bump_rev("vi", pid)
                        saved_ids.add(pid)
                        order = para_order_by_id.get(pid, pid)
                        streamed_lines.append(f"**Đoạn #{order}:** {text}")
                        live_box.markdown("\n\n".join(streamed_lines[-8:]))
                        _refresh_progress(b_idx, b_tot)

                    def on_title_done(title_vi: str) -> None:
                        nonlocal translated_title_done
                        update_chapter(chapter["id"], title_vi=title_vi)
                        _bump_rev("ch_title", chapter["id"])
                        _bump_rev("ch_picker", series["id"])
                        translated_title_done = True
                        if heading_dup_ids:
                            save_paragraphs_batch([(pid, title_vi, None) for pid in heading_dup_ids])
                            for pid in heading_dup_ids:
                                _bump_rev("vi", pid)
                                saved_ids.add(pid)
                        streamed_lines.append(f"**Tiêu đề chương:** {title_vi}")
                        live_box.markdown("\n\n".join(streamed_lines[-8:]))

                    res = translate_paragraphs_batch(
                        batch,
                        glossary_terms,
                        context_paragraphs=running_context,
                        chapter_title_jp=chapter["title_jp"] if (need_chapter_title and idx == 1) else None,
                        character_sheet=character_sheet,
                        quote_style=ai_settings.quote_style,
                        term_mode=ai_settings.term_mode,
                        stream=True,
                        on_paragraph=on_para_done,
                        on_chapter_title=on_title_done,
                        **ai_settings.call_kwargs(),
                    )

                    # Feed freshly translated pairs into the next adaptive batch's context window.
                    running_context = (
                        running_context
                        + [
                            {"raw_text": p["raw_text"], "translated_text": res.translations[int(p["id"])]}
                            for p in batch
                            if int(p["id"]) in res.translations
                        ]
                    )[-3:]

                    total_in += res.input_tokens
                    total_out += res.output_tokens
                    matched_terms_max = max(matched_terms_max, res.matched_glossary_count)
                    used_model = res.model

                progress.progress(1.0, text=f"Hoàn tất {len(saved_ids)}/{len(targets)} đoạn!")
                title_note = " + tên chương" if translated_title_done else ""
                local_total = passthru_cnt + tm_cnt + len(heading_dup_ids)
                local_note = f" (tái sử dụng local: {local_total}, gọi AI: {len(batches)} lần)" if batches else f" (xử lý local 100%, 0 lần gọi AI)"
                st.session_state["last_ai_notice"] = (
                    f"AI đã dịch nháp {len(saved_ids)} đoạn{title_note}{local_note} · "
                    f"Model: {used_model} · Glossary khớp: {matched_terms_max} · "
                    f"Tokens: {total_in:,} in / {total_out:,} out"
                )
                st.rerun()
            except Exception as exc:
                st.session_state["last_ai_error"] = f"Lỗi khi gọi AI: {exc}"
                st.rerun()

    single_img_request: tuple[dict[str, Any], Path] | None = None
    with st.form(f"translate_form_{chapter['id']}_{current_page}"):
        save_top = st.form_submit_button("💾 Lưu bản dịch trang này", type="primary")

        for p in page_paras:
            col_jp, col_vi = st.columns(2, gap="medium")
            img_filename = extract_image_filename(str(p["raw_text"]))
            if img_filename:
                img_path = resolve_series_image_path(series["id"], img_filename)
                with col_jp:
                    st.caption(f"Đoạn #{p['para_order']} · 🖼️ Hình minh họa: `{img_filename}`")
                    if img_path is not None:
                        try:
                            st.image(str(img_path), width="stretch")
                        except Exception:
                            st.info(f"[IMAGE: {img_filename}] — Không hiển thị xem trước được định dạng ảnh này.")
                    else:
                        st.info(f"[IMAGE: {img_filename}] — Chưa có file ảnh trên máy.")
                with col_vi:
                    st.caption("Chú thích chữ trên ảnh (lưu riêng vào ghi chú, KHÔNG đè lên ảnh)")
                    st.text_area(
                        label=f"Chú thích ảnh {p['para_order']}",
                        value=p.get("note", ""),
                        height=140,
                        key=f"img_note_{p['id']}_r{_get_rev('img_note', p['id'])}",
                        label_visibility="collapsed",
                        placeholder="Nếu ảnh không có chữ Nhật thì để trống; nếu có chữ, nhập chú thích hoặc bấm AI đọc ảnh bên dưới...",
                    )
                    if img_path is not None:
                        if st.form_submit_button(
                            f"🖼️ AI đọc & dịch chữ ảnh #{p['para_order']}",
                            key=f"ai_img_btn_{p['id']}",
                            use_container_width=True,
                        ):
                            single_img_request = (p, img_path)
                st.divider()
                continue

            with col_jp:
                st.caption(f"Đoạn #{p['para_order']}")
                highlighted = highlight_terms_html(p["raw_text"], glossary_terms)
                st.markdown(f'<div class="jp-para-box">{highlighted}</div>', unsafe_allow_html=True)

                matched = find_terms_in_text(p["raw_text"], glossary_terms)
                if matched:
                    summary_line = " | ".join(f"**{m['term_jp']}** → {m['term_vi']}" for m in matched)
                    st.caption(f"Glossary: {summary_line}")

            with col_vi:
                st.caption("Bản dịch tiếng Việt")
                height = max(90, min(260, len(p["raw_text"]) * 2))
                st.text_area(
                    label=f"Dịch đoạn {p['para_order']}",
                    value=p["translated_text"],
                    height=height,
                    key=f"vi_{p['id']}_r{_get_rev('vi', p['id'])}",
                    label_visibility="collapsed",
                    placeholder="Nhập bản dịch tiếng Việt...",
                )
                issues = audit_translation_issues(
                    p["raw_text"],
                    p["translated_text"],
                    glossary_terms,
                    quote_style=ai_settings.quote_style,
                    character_sheet=character_sheet,
                )
                if issues:
                    st.caption("⚠️ " + " · ".join(issues))
            st.divider()

        save_bottom = st.form_submit_button("💾 Lưu bản dịch trang này", type="primary", key="save_bottom_btn")

    if single_img_request is not None:
        target_p, target_img = single_img_request
        try:
            spin_model = ai_settings.vision_model or ai_settings.model
            with st.spinner(f"Đang dùng {spin_model} đọc chữ trong ảnh #{target_p['para_order']}..."):
                res_single = _translate_one_image_paragraph(
                    target_p,
                    target_img,
                    all_ch_full,
                    glossary_terms,
                    character_sheet,
                    ai_settings,
                )
            fb_single = (
                f", tự động dùng Vision thay `{res_single['fallback_from_model']}`"
                if res_single.get("fallback_from_model")
                else ""
            )
            if res_single["has_text"]:
                st.session_state["last_ai_notice"] = (
                    f"Ảnh #{target_p['para_order']} ({res_single['model']}{fb_single}): đã trích chữ gốc `{res_single['extracted_jp']}` "
                    f"và lưu chú thích tiếng Việt · Tokens: {res_single['input_tokens']:,} in / {res_single['output_tokens']:,} out"
                )
            else:
                st.session_state["last_ai_notice"] = (
                    f"Ảnh #{target_p['para_order']} ({res_single['model']}{fb_single}) không chứa chữ tiếng Nhật cần dịch."
                )
            st.rerun()
        except Exception as exc:
            st.session_state["last_ai_error"] = f"Lỗi khi đọc chữ ảnh #{target_p['para_order']}: {exc}"
            st.rerun()

    if save_top or save_bottom:
        updates: list[tuple[int, str, str | None]] = []
        for p in page_paras:
            pid = int(p["id"])
            if extract_image_filename(str(p["raw_text"])):
                note_val = st.session_state.get(f"img_note_{pid}_r{_get_rev('img_note', pid)}", "")
                updates.append((pid, str(p["raw_text"]), note_val))
            else:
                vi_val = st.session_state.get(f"vi_{pid}_r{_get_rev('vi', pid)}", "")
                updates.append((pid, vi_val, None))
        save_paragraphs_batch(updates)
        st.toast(f"Đã lưu {len(updates)} đoạn văn!", icon="✅")
        st.rerun()

    nav_prev, _, nav_next = st.columns([1, 3, 1])
    if nav_prev.button("⬅️ Trang trước", disabled=current_page <= 1, use_container_width=True):
        st.session_state[pending_page_key] = current_page - 1
        st.rerun()
    if nav_next.button("Trang sau ➡️", disabled=current_page >= total_pages, use_container_width=True):
        st.session_state[pending_page_key] = current_page + 1
        st.rerun()


def _glossary_to_csv(terms: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["term_jp", "term_vi", "category", "note"])
    for t in terms:
        writer.writerow([t["term_jp"], t["term_vi"], t["category"], t["note"]])
    return buf.getvalue()


def _import_glossary_csv(series_id: int, raw_bytes: bytes) -> int:
    text = raw_bytes.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    count = 0
    for row in reader:
        jp = (row.get("term_jp") or "").strip()
        vi = (row.get("term_vi") or "").strip()
        if not jp or not vi:
            continue
        upsert_glossary_term(
            series_id,
            jp,
            vi,
            category=(row.get("category") or "other").strip(),
            note=(row.get("note") or "").strip(),
        )
        count += 1
    return count


def _render_glossary_export_page(series: dict[str, Any] | None) -> None:
    if series is None:
        st.info("Chưa có bộ truyện nào.")
        return

    st.header(f"📘 Glossary & Xuất EPUB — {series['title_vi'] or series['title_jp']}")

    col_glossary, col_export = st.columns([3, 2], gap="large")

    with col_glossary:
        st.subheader("Bảng thuật ngữ (Glossary)")
        with st.form("manage_glossary_form", clear_on_submit=True):
            g1, g2, g3 = st.columns([2, 2, 1])
            jp = g1.text_input("Từ gốc JP *")
            vi = g2.text_input("Từ dịch VN *")
            cat = g3.selectbox("Loại", GLOSSARY_CATEGORIES)
            note = st.text_input("Ghi chú ngữ cảnh / xưng hô")
            if st.form_submit_button("Thêm / Cập nhật thuật ngữ", type="primary"):
                if not jp.strip() or not vi.strip():
                    st.warning("Vui lòng nhập đầy đủ từ JP và từ dịch VN.")
                else:
                    upsert_glossary_term(series["id"], jp, vi, cat, note)
                    st.success(f"Đã lưu `{jp}` → `{vi}`")
                    st.rerun()

        terms = list_glossary(series["id"])
        if terms:
            st.download_button(
                "⬇️ Tải Glossary (CSV)",
                data=_glossary_to_csv(terms).encode("utf-8-sig"),
                file_name=f"glossary_series_{series['id']}.csv",
                mime="text/csv",
            )
            for t in terms:
                r1, r2, r3, r4 = st.columns([2, 2, 2, 1])
                r1.markdown(f"**{t['term_jp']}**")
                r2.write(t["term_vi"])
                r3.caption(f"[{t['category']}] {t['note']}".strip())
                if r4.button("Xóa", key=f"del_g_{t['id']}"):
                    delete_glossary_term(t["id"])
                    st.rerun()
        else:
            st.info("Chưa có thuật ngữ nào cho bộ truyện này.")

        with st.expander("Nhập hàng loạt từ CSV (`term_jp,term_vi,category,note`)"):
            csv_file = st.file_uploader("Chọn file CSV", type=["csv"], key="csv_glossary_up")
            if st.button("Nhập CSV") and csv_file is not None:
                imported = _import_glossary_csv(series["id"], csv_file.getvalue())
                st.success(f"Đã nhập/cập nhật {imported} thuật ngữ.")
                st.rerun()

    with col_export:
        st.subheader("Xuất thành phẩm EPUB")
        only_done = st.checkbox("Chỉ xuất các chương có trạng thái `done`", value=False)
        include_raw = st.checkbox("Giữ lại text gốc cho các đoạn chưa dịch", value=True)

        if st.button("📦 Đóng gói EPUB tiếng Việt", type="primary", use_container_width=True):
            try:
                exported_path = export_series_to_epub(
                    series["id"],
                    include_untranslated=include_raw,
                    only_done_chapters=only_done,
                )
                st.session_state["last_exported_path"] = str(exported_path)
                st.success(f"Đã xuất xong: `{exported_path.name}`")
            except ValueError as err:
                st.error(f"Không thể xuất EPUB: {err}")

        last_path_str = st.session_state.get("last_exported_path")
        if last_path_str and Path(last_path_str).is_file():
            last_path = Path(last_path_str)
            st.download_button(
                "⬇️ Tải file EPUB về máy",
                data=last_path.read_bytes(),
                file_name=last_path.name,
                mime="application/epub+zip",
                use_container_width=True,
            )

        st.divider()
        with st.expander("🧪 Xuất dữ liệu Fine-tune (Giai đoạn 2 — JSONL)"):
            st.caption("Xuất các cặp Nhật–Việt bạn đã biên tập chuẩn thành file `.jsonl` (ChatML) để fine-tune QLoRA trên Kaggle/Colab về sau.")
            ds_only_done = st.checkbox("Chỉ xuất chương đã đánh dấu `done`", value=True, key="ds_only_done")
            if st.button("🧾 Tạo tập dữ liệu JSONL", use_container_width=True):
                try:
                    ds_path, ds_count = export_series_training_jsonl(
                        series["id"],
                        only_done_chapters=ds_only_done,
                    )
                    st.session_state["last_dataset_path"] = str(ds_path)
                    st.success(f"Đã xuất {ds_count:,} mẫu huấn luyện: `{ds_path.name}`")
                except ValueError as err:
                    st.error(str(err))

            last_ds_str = st.session_state.get("last_dataset_path")
            if last_ds_str and Path(last_ds_str).is_file():
                last_ds = Path(last_ds_str)
                st.download_button(
                    "⬇️ Tải file JSONL về máy",
                    data=last_ds.read_bytes(),
                    file_name=last_ds.name,
                    mime="application/jsonl",
                    use_container_width=True,
                )


def main() -> None:
    st.set_page_config(page_title="LN Translator Local", page_icon="📖", layout="wide")
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    init_db()

    st.sidebar.title("📖 LN Translator")
    nav_options = ["📚 Thư viện & Nhập EPUB", "✍️ Dịch Song Ngữ", "📘 Glossary & Xuất EPUB"]
    pending_nav = st.session_state.pop("pending_nav_page", None)
    if pending_nav in nav_options:
        st.session_state["nav_page"] = pending_nav
    elif st.session_state.get("nav_page") not in nav_options:
        st.session_state["nav_page"] = nav_options[0]

    page = st.sidebar.radio("Chức năng", nav_options, key="nav_page")

    series_list = list_series()
    active_series = _select_active_series(series_list)
    ai_settings = _render_sidebar_ai_settings()

    if page == nav_options[0]:
        _render_library_page(series_list, ai_settings)
    elif page == nav_options[1]:
        _render_translate_page(active_series, ai_settings)
    else:
        _render_glossary_export_page(active_series)


if __name__ == "__main__":
    main()
