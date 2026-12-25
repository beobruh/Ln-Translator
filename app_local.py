"""Local Streamlit workbench for translating Japanese Light Novels."""

from __future__ import annotations

import csv
import html
import io
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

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
    TranslationResult,
    ask_translation_assistant,
    audit_translation_issues,
    detect_toc_titles_from_images,
    detect_unregistered_katakana,
    extract_glossary_with_ai,
    get_configured_api_keys,
    is_passthru_line,
    list_ollama_models,
    list_ollama_vision_models,
    normalize_dialogue_quotes,
    polish_paragraphs_batch,
    prefilter_paragraphs,
    recommended_batch_limits,
    recommended_polish_limits,
    resolve_base_url,
    resolve_model_name,
    resolve_optional_api_key,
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
    update_series_style_examples,
    upsert_glossary_term,
)
from core.epub_exporter import export_series_to_epub
from core.epub_parser import (
    extract_epub_images,
    import_epub_to_db,
    inspect_epub_toc_status,
    resplit_series_from_epub,
)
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

    def vision_call_kwargs(self) -> dict[str, Any]:
        kw = self.call_kwargs()
        if self.vision_model:
            kw["model"] = self.vision_model
        return kw


_SHORT_PROVIDER_LABELS: dict[str, str] = {
    "ollama": "Ollama (Local 0đ)",
    "gemini": "Google Gemini",
    "openai": "OpenAI (ChatGPT)",
    "openai_compatible": "API Tương thích OpenAI",
}


def _format_active_ai_banner(ai_settings: AISettings) -> str:
    vis_note = (
        (f" · Ảnh: `{ai_settings.vision_model}`" if ai_settings.vision_model else " · Ảnh: `Tự chọn Vision`")
        if ai_settings.provider == "ollama"
        else ""
    )
    return (
        f"🤖 AI chính đang dùng (thanh bên): **{PROVIDERS[ai_settings.provider].label}** "
        f"(`{ai_settings.model}`){vis_note}"
    )


def _model_candidates_for_provider(pid: str, *, is_vision: bool = False) -> list[str]:
    """Return ordered deduplicated model list for `pid` from installed Ollama, `.env`, or presets."""
    spec = PROVIDERS[pid]
    candidates: list[str] = []
    if is_vision and pid == "ollama":
        candidates.extend(st.session_state.get("ollama_vision_models") or [])
        candidates.extend(st.session_state.get("ollama_installed_models") or [])
        candidates.extend(["qwen2.5vl:7b", "qwen3-vl", "translategemma:4b"])
    elif pid == "ollama":
        candidates.extend(st.session_state.get("ollama_installed_models") or [])
        candidates.extend(spec.suggested_models)
    else:
        env_model = resolve_model_name("", provider=pid)
        if env_model:
            candidates.append(env_model)
        candidates.extend(spec.suggested_models)
    return list(dict.fromkeys(m for m in candidates if m))


def _resolve_item_ai_settings(
    base: AISettings,
    override_provider: str | None,
    override_model: str | None,
    *,
    is_vision: bool = False,
) -> AISettings:
    """Resolve effective AI settings for one paragraph, title batch, or image."""
    pid = (override_provider or "").strip().lower()
    custom_model = (override_model or "").strip()

    if not pid or pid == "default" or pid not in PROVIDERS:
        if not custom_model:
            return base
        return replace(
            base,
            model=base.model if is_vision else custom_model,
            vision_model=custom_model if is_vision else base.vision_model,
        )

    explicit_key = str(st.session_state.get(f"ai_api_key_{pid}", "") or "")
    resolved_key = resolve_optional_api_key(explicit_key, provider=pid) if pid != "ollama" else ""
    sidebar_pid = str(st.session_state.get("ai_provider", "") or "").strip().lower()
    resolved_url = resolve_base_url(
        str(st.session_state.get("ai_base_url", "") or "") if pid == sidebar_pid else "",
        provider=pid,
    )
    resolved_thinking = (
        str(st.session_state.get("ai_thinking_level", "") or "").strip() or base.thinking_level
        if pid == "gemini"
        else base.thinking_level
    )
    fallback_model = base.model if pid == base.provider else resolve_model_name("", provider=pid)
    chosen_model = custom_model or fallback_model
    return AISettings(
        provider=pid,
        api_key=resolved_key,
        model=fallback_model if (is_vision and pid == "ollama" and not custom_model) else chosen_model,
        base_url=resolved_url,
        thinking_level=resolved_thinking,
        only_empty=base.only_empty,
        quote_style=base.quote_style,
        term_mode=base.term_mode,
        vision_model=custom_model if is_vision else (base.vision_model if pid == "ollama" else ""),
    )


def _render_item_ai_override(
    item_title: str,
    *,
    key_suffix: str,
    base_ai: AISettings,
    is_vision: bool = False,
    as_expander: bool = True,
    in_form: bool = True,
    stacked: bool = False,
) -> tuple[str, str]:
    """Render a compact AI + model selector for one item (library action, paragraph, or image)."""
    env_keys = get_configured_api_keys()
    options = ["", *PROVIDERS.keys()]
    ovr_key = f"ai_ovr_{key_suffix}"
    pick_key = f"ai_mdl_pick_{key_suffix}"
    mdl_key = f"ai_mdl_{key_suffix}"
    if st.session_state.get(ovr_key) not in options:
        st.session_state[ovr_key] = ""

    def _fmt_provider(pid: str) -> str:
        if not pid:
            base_short = _SHORT_PROVIDER_LABELS.get(base_ai.provider, PROVIDERS[base_ai.provider].label)
            return f"Theo thanh bên ({base_short})"
        label = _SHORT_PROVIDER_LABELS.get(pid, PROVIDERS[pid].label)
        if pid != "ollama" and (env_keys.get(pid) or str(st.session_state.get(f"ai_api_key_{pid}", "") or "").strip()):
            return f"{label} 🔑"
        return label

    active_ovr = str(st.session_state.get(ovr_key) or "")
    target_pid = active_ovr if active_ovr in PROVIDERS else base_ai.provider
    model_pool = _model_candidates_for_provider(target_pid, is_vision=is_vision)
    if in_form and not active_ovr:
        for other_pid in PROVIDERS:
            if other_pid != target_pid:
                model_pool.extend(_model_candidates_for_provider(other_pid, is_vision=is_vision))
        model_pool = list(dict.fromkeys(model_pool))

    pick_options = ["", *model_pool, "__custom__"]
    if st.session_state.get(pick_key) not in pick_options:
        st.session_state[pick_key] = ""

    active_pick = str(st.session_state.get(pick_key) or "")
    active_typed = str(st.session_state.get(mdl_key) or "").strip()
    has_override = bool(active_ovr or active_typed or (active_pick and active_pick != "__custom__"))
    badge = " (đang tùy chỉnh)" if has_override else ""

    def _draw_controls() -> tuple[str, str]:
        if stacked:
            chosen_pid = st.selectbox(
                "Nhà cung cấp AI",
                options=options,
                key=ovr_key,
                format_func=_fmt_provider,
            )
            picked_m = st.selectbox(
                "Model riêng",
                options=pick_options,
                key=pick_key,
                format_func=lambda m: (
                    "Theo mặc định AI trên"
                    if m == ""
                    else ("✍️ Nhập tên model khác..." if m == "__custom__" else m)
                ),
            )
        else:
            c1, c2 = st.columns(2)
            chosen_pid = c1.selectbox(
                "Nhà cung cấp AI",
                options=options,
                key=ovr_key,
                format_func=_fmt_provider,
            )
            picked_m = c2.selectbox(
                "Model riêng",
                options=pick_options,
                key=pick_key,
                format_func=lambda m: (
                    "Theo mặc định AI trên"
                    if m == ""
                    else ("✍️ Nhập tên model khác..." if m == "__custom__" else m)
                ),
            )
        typed_m = ""
        if in_form or picked_m == "__custom__":
            typed_m = st.text_input(
                "Hoặc nhập tên model khác (tùy chọn)",
                key=mdl_key,
                placeholder="Tự động / model trên" if is_vision else base_ai.model,
            )
        else:
            typed_m = str(st.session_state.get(mdl_key) or "")
        effective_m = typed_m.strip() or ("" if picked_m in ("", "__custom__") else str(picked_m))
        return str(chosen_pid or ""), effective_m

    if as_expander:
        with st.expander(f"🎛️ Chọn AI / Model riêng cho {item_title}{badge}", expanded=False):
            return _draw_controls()
    with st.container(border=True):
        st.caption(f"🎛️ Chọn AI / Model riêng cho {item_title}{badge}")
        return _draw_controls()


def _parse_manual_toc_lines(raw_text: str) -> list[str]:
    """Split user-supplied chapter list textarea into ordered non-empty chapter names."""
    return [line.strip() for line in (raw_text or "").splitlines() if line.strip()]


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
    st.caption(_format_active_ai_banner(ai_settings))

    last_title_notice = st.session_state.pop("last_title_notice", None)
    if last_title_notice:
        st.success(last_title_notice)
    last_title_warning = st.session_state.pop("last_title_warning", None)
    if last_title_warning:
        st.warning(last_title_warning)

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
            auto_scan_toc_img = st.checkbox(
                "🖼️ Tự dùng AI Vision quét ảnh Mục lục (chỉ chạy khi EPUB không có mục lục dạng chữ)",
                value=True,
            )
            import_toc_ovr, import_toc_mdl = _render_item_ai_override(
                "quét ảnh Mục lục khi nhập",
                key_suffix="lib_import_toc",
                base_ai=ai_settings,
                is_vision=True,
                as_expander=False,
                in_form=True,
            )
            import_manual_toc = st.text_area(
                "Hoặc tự dán danh sách tên chương (tùy chọn — mỗi dòng 1 tên, dùng khi mục lục chỉ có ảnh)",
                height=70,
                placeholder="Bắt đầu\nChương 1: Cạm bẫy\nAe game thủ bắt đầu hành trình\nKết thúc",
            )
            submitted = st.form_submit_button("Phân tích & Nhập vào thư viện", type="primary")

        if submitted:
            if uploaded is None:
                st.warning("Vui lòng chọn một file .epub trước.")
            else:
                RAW_EPUB_DIR.mkdir(parents=True, exist_ok=True)
                dest = RAW_EPUB_DIR / Path(uploaded.name).name
                dest.write_bytes(uploaded.getvalue())

                resolved_toc_titles = _parse_manual_toc_lines(import_manual_toc)
                resolved_toc_img = ""
                if not resolved_toc_titles and auto_scan_toc_img:
                    toc_info = inspect_epub_toc_status(dest)
                    if toc_info["needs_image_toc"] and toc_info["front_images"]:
                        import_vision_ai = _resolve_item_ai_settings(
                            ai_settings,
                            import_toc_ovr,
                            import_toc_mdl,
                            is_vision=True,
                        )
                        with st.spinner(
                            f"EPUB không có mục lục chữ — đang dùng AI Vision kiểm tra {len(toc_info['front_images'])} ảnh đầu sách..."
                        ):
                            try:
                                scan_res = detect_toc_titles_from_images(
                                    toc_info["front_images"],
                                    **import_vision_ai.vision_call_kwargs(),
                                )
                                if scan_res["found"]:
                                    resolved_toc_titles = scan_res["titles"]
                                    resolved_toc_img = scan_res["matched_filename"]
                                    st.session_state["last_title_notice"] = (
                                        f"AI Vision ({scan_res['model']}) đã nhận diện Mục lục từ ảnh `{resolved_toc_img}` "
                                        f"({len(resolved_toc_titles)} chương: {', '.join(resolved_toc_titles)})."
                                    )
                            except Exception as exc:
                                st.session_state["last_title_warning"] = (
                                    f"Chưa quét được ảnh Mục lục bằng AI ({exc}). "
                                    "Bạn vẫn có thể nhập danh sách chương hoặc quét lại trong mục Sửa thông tin bộ truyện."
                                )

                with st.spinner("Đang đọc EPUB và tách chương..."):
                    summary = import_epub_to_db(
                        dest,
                        title_vi=custom_title_vi,
                        author=import_author,
                        illustrator=import_illustrator,
                        release_date=import_release,
                        shelf_date=import_shelf,
                        toc_titles=resolved_toc_titles or None,
                        toc_image_name=resolved_toc_img,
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
                lib_title_ovr, lib_title_mdl = _render_item_ai_override(
                    f"dịch tên '{display_name}'",
                    key_suffix=f"lib_titles_{s['id']}",
                    base_ai=ai_settings,
                    is_vision=False,
                    as_expander=True,
                    in_form=False,
                )

            with top_right:
                if st.button("Mở dịch", key=f"open_s_{s['id']}", use_container_width=True):
                    st.session_state["pending_series_id"] = s["id"]
                    st.session_state["pending_nav_page"] = "✍️ Dịch Song Ngữ"
                    st.rerun()

                if st.button("✨ AI dịch tên", key=f"ai_titles_{s['id']}", help="Dịch tên sách & tên tất cả chương", use_container_width=True):
                    try:
                        title_ai = _resolve_item_ai_settings(ai_settings, lib_title_ovr, lib_title_mdl, is_vision=False)
                        _ai_translate_series_titles(s, title_ai)
                    except Exception as exc:
                        st.error(_record_app_error(f"Lỗi khi gọi AI: {exc}"))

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
                    new_style = st.text_area(
                        "Văn phong mẫu (Style Examples — 3–5 cặp JP => VI chuẩn gu)",
                        value=s.get("style_examples", ""),
                        height=80,
                        key=f"series_style_input_{s['id']}",
                        placeholder="Ví dụ:\nJP: 「お、おはようっ！」\nVI: 「Ch-Chào buổi sáng!」",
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
                                style_examples=new_style,
                            )
                            st.session_state.pop(f"tr_series_sheet_{s['id']}", None)
                            st.session_state.pop(f"tr_series_style_{s['id']}", None)
                            _bump_rev("series_sheet", s["id"])
                            _bump_rev("series_style", s["id"])
                            st.success("Đã cập nhật thông tin.")
                            st.rerun()

                src_epub = (s.get("source_epub_path") or "").strip()
                if src_epub and Path(src_epub).is_file():
                    custom_toc_raw = st.text_area(
                        "Danh sách tên chương tùy chỉnh (tùy chọn — mỗi dòng 1 tên, dùng khi sách chỉ có ảnh Mục lục)",
                        height=80,
                        key=f"custom_toc_input_{s['id']}",
                        placeholder="Để trống để tự phân tích; hoặc nhập mỗi dòng 1 tên chương theo đúng thứ tự trong sách...",
                    )
                    toc_ovr, toc_mdl = _render_item_ai_override(
                        "quét ảnh Mục lục & chia chương",
                        key_suffix=f"lib_toc_{s['id']}",
                        base_ai=ai_settings,
                        is_vision=True,
                        as_expander=False,
                        in_form=False,
                    )
                    rs1, rs2 = st.columns(2)
                    if rs1.button(
                        "🔄 Phân chia lại chương từ EPUB gốc",
                        key=f"resplit_series_{s['id']}",
                        help="Áp dụng thuật toán tách chương Light Novel (hoặc danh sách chương bạn vừa nhập) mà vẫn giữ nguyên tên truyện, metadata, Glossary và các đoạn đã dịch.",
                        use_container_width=True,
                    ):
                        try:
                            manual_list = _parse_manual_toc_lines(custom_toc_raw)
                            with st.spinner("Đang đọc lại cấu trúc chương từ EPUB gốc..."):
                                res_split = resplit_series_from_epub(
                                    s["id"],
                                    toc_titles=manual_list or None,
                                )
                            _nav_mem()["chapter_by_series"].pop(s["id"], None)
                            _bump_rev("ch_picker", s["id"])
                            st.session_state["last_title_notice"] = (
                                f"Đã phân chia lại thành {res_split['chapters_count']} chương "
                                f"({res_split['paragraphs_count']:,} đoạn; giữ nguyên tên truyện & {res_split['restored_count']} đoạn đã dịch)."
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(_record_app_error(f"Không thể phân chia lại chương: {exc}"))

                    if rs2.button(
                        "🖼️ AI quét ảnh Mục lục & chia chương",
                        key=f"ai_toc_resplit_{s['id']}",
                        help="Dùng AI Vision kiểm tra các ảnh đầu sách để tìm ảnh Mục lục, trích danh sách chương và chia lại chương tự động.",
                        use_container_width=True,
                    ):
                        try:
                            toc_info = inspect_epub_toc_status(src_epub)
                            if not toc_info["front_images"]:
                                st.warning("Không tìm thấy ảnh đầu sách phù hợp để quét Mục lục.")
                            else:
                                toc_ai = _resolve_item_ai_settings(ai_settings, toc_ovr, toc_mdl, is_vision=True)
                                with st.spinner(
                                    f"Đang dùng AI Vision kiểm tra {len(toc_info['front_images'])} ảnh đầu sách..."
                                ):
                                    scan_res = detect_toc_titles_from_images(
                                        toc_info["front_images"],
                                        **toc_ai.vision_call_kwargs(),
                                    )
                                if not scan_res["found"]:
                                    st.warning(
                                        f"Đã kiểm tra {scan_res['scanned_count']} ảnh đầu sách bằng `{scan_res['model']}` "
                                        "nhưng không nhận ra trang Mục lục rõ ràng. Bạn có thể tự nhập danh sách tên chương ở ô trên rồi bấm Phân chia lại."
                                    )
                                else:
                                    res_split = resplit_series_from_epub(
                                        s["id"],
                                        toc_titles=scan_res["titles"],
                                        toc_image_name=scan_res["matched_filename"],
                                    )
                                    _nav_mem()["chapter_by_series"].pop(s["id"], None)
                                    _bump_rev("ch_picker", s["id"])
                                    st.session_state["last_title_notice"] = (
                                        f"AI ({scan_res['model']}) đọc Mục lục từ `{scan_res['matched_filename']}` "
                                        f"({', '.join(scan_res['titles'])}) và chia lại thành {res_split['chapters_count']} chương "
                                        f"(giữ {res_split['restored_count']} đoạn đã dịch)."
                                    )
                                    st.rerun()
                        except Exception as exc:
                            st.error(_record_app_error(f"Lỗi khi AI quét ảnh Mục lục: {exc}"))


def _render_sidebar_ai_settings() -> AISettings:
    st.sidebar.divider()
    env_keys = get_configured_api_keys()
    with st.sidebar.expander("🤖 Trợ lý AI (Dịch & Biên tập)", expanded=False):
        detected_env = [
            f"`{PROVIDERS[pid].env_key}`"
            for pid in ("gemini", "openai", "openai_compatible")
            if env_keys.get(pid)
        ]
        if detected_env:
            st.caption("🔐 Đã có key trong `.env`: " + ", ".join(detected_env))
        else:
            st.caption("💡 Có thể điền API Key vào `.env` để dùng tự động khi chọn Gemini / OpenAI / Proxy.")

        provider_ids = list(PROVIDERS.keys())
        default_idx = provider_ids.index(DEFAULT_UI_PROVIDER) if DEFAULT_UI_PROVIDER in provider_ids else 0
        provider = st.selectbox(
            "Nhà cung cấp AI chính",
            options=provider_ids,
            index=default_idx,
            format_func=lambda pid: PROVIDERS[pid].label,
            key="ai_provider",
            help="Chọn 1 AI duy nhất tại đây — toàn bộ chức năng dịch trang, dịch/sửa đoạn, đọc ảnh, dịch tên và Glossary đều tự động dùng đúng AI & Model này.",
        )
        spec = PROVIDERS[provider]

        # Initialize or reset model, base URL & pickers cleanly when switching providers.
        if st.session_state.get("_prev_ai_provider") != provider:
            init_model = resolve_model_name("", provider=provider)
            st.session_state["ai_model_name"] = init_model
            st.session_state["ai_base_url"] = resolve_base_url("", provider=provider)
            st.session_state.pop("ai_model_picker", None)
            st.session_state.pop("_prev_ai_model_picker", None)
            st.session_state["_prev_ai_provider"] = provider

        explicit_key = ""
        if spec.id != "ollama":
            has_env_key = bool(env_keys.get(spec.id))
            key_label = (
                f"API Key (tự nạp `{spec.env_key}` từ `.env` — nhập để ghi đè)"
                if has_env_key
                else f"API Key ({'hoặc điền `' + spec.env_key + '` vào `.env`' if spec.requires_api_key else 'tùy chọn với server local'})"
            )
            explicit_key = st.text_input(
                key_label,
                type="password",
                key=f"ai_api_key_{provider}",
                placeholder="Đã tự lấy từ .env ✓" if has_env_key else "",
            )

        base_url = ""
        if spec.id != "gemini":
            if spec.id == "ollama" and st.session_state.get("ai_base_url") == "http://localhost:11434":
                st.session_state["ai_base_url"] = spec.default_base_url
            base_url = st.text_input("Base URL", key="ai_base_url")

        if spec.id == "ollama":
            if st.button("🔄 Lấy danh sách model trên Ollama", use_container_width=True):
                try:
                    target_ollama_url = base_url or spec.default_base_url
                    found = list_ollama_models(target_ollama_url)
                    st.session_state["ollama_installed_models"] = found
                    st.session_state["ollama_vision_models"] = list_ollama_vision_models(
                        target_ollama_url,
                        installed_models=found,
                    )
                    if not found:
                        st.warning("Ollama đang chạy nhưng chưa tải model nào. Chạy `ollama pull qwen2.5:7b`.")
                except Exception as exc:
                    st.error(str(exc))

        preset_candidates = _model_candidates_for_provider(spec.id, is_vision=False)
        cur_model = str(st.session_state.get("ai_model_name") or "").strip() or resolve_model_name("", provider=spec.id)
        if cur_model and cur_model not in preset_candidates:
            preset_candidates.insert(0, cur_model)
        model_choices = list(dict.fromkeys(m for m in preset_candidates if m))
        model_options = [*model_choices, "__custom__"]

        if st.session_state.get("ai_model_picker") not in model_options:
            st.session_state["ai_model_picker"] = cur_model if cur_model in model_choices else "__custom__"
            st.session_state["_prev_ai_model_picker"] = st.session_state["ai_model_picker"]

        picked_model = st.selectbox(
            "Model dịch đoạn văn",
            options=model_options,
            key="ai_model_picker",
            format_func=lambda m: "✍️ Nhập tên model khác..." if m == "__custom__" else m,
        )
        if picked_model != "__custom__" and picked_model != st.session_state.get("_prev_ai_model_picker"):
            st.session_state["ai_model_name"] = picked_model
        st.session_state["_prev_ai_model_picker"] = picked_model

        model_name = st.text_input("Model đang dùng (hoặc sửa tay)", key="ai_model_name")
        resolved_model = (model_name or "").strip() or resolve_model_name("", provider=spec.id)

        vision_model = ""
        if spec.id == "ollama":
            vis_choices = _model_candidates_for_provider("ollama", is_vision=True)
            vis_options = ["", *vis_choices, "__custom__"]

            if st.session_state.get("ollama_vision_picker") not in vis_options:
                st.session_state["ollama_vision_picker"] = ""

            picked_vis = st.selectbox(
                "Model đọc ảnh (Vision)",
                options=vis_options,
                key="ollama_vision_picker",
                format_func=lambda m: (
                    "🔄 Tự động đổi model Vision phù hợp"
                    if m == ""
                    else ("✍️ Tự nhập tên model Vision..." if m == "__custom__" else m)
                ),
                help="Nếu để Tự động và model dịch văn bản không đọc được ảnh, hệ thống tự chuyển sang model Vision cài trên Ollama; hoặc bạn có thể chọn model cụ thể tại đây.",
            )
            if picked_vis == "__custom__":
                vision_model = st.text_input(
                    "Tên model Vision tùy chỉnh",
                    key="ollama_vision_model",
                    placeholder="vd: qwen2.5vl:7b, translategemma:4b",
                ).strip()
            else:
                vision_model = picked_vis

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

    resolved_key = resolve_optional_api_key(explicit_key, provider=spec.id) if spec.id != "ollama" else ""
    resolved_url = resolve_base_url(base_url, provider=spec.id)
    summary_parts = [f"🤖 AI hiện tại: **{spec.label}**", f"`{resolved_model}`"]
    if spec.id == "ollama":
        summary_parts.append(f"Ảnh: `{vision_model}`" if vision_model else "Ảnh: `Tự động Vision`")
    elif resolved_key:
        summary_parts.append("🔑 Key tùy chỉnh" if explicit_key.strip() else "🔑 Key từ `.env`")
    elif spec.requires_api_key:
        summary_parts.append("⚠️ Chưa có API Key")
    st.sidebar.caption(" · ".join(summary_parts))

    return AISettings(
        provider=spec.id,
        api_key=resolved_key,
        model=resolved_model,
        base_url=resolved_url,
        thinking_level=thinking_level,
        only_empty=only_empty,
        quote_style=quote_style,
        term_mode=term_mode,
        vision_model=vision_model,
    )


def _record_app_error(msg: str) -> str:
    """Persist the latest non-secret error text so the sidebar AI assistant can diagnose it."""
    clean = str(msg or "").strip()
    if clean:
        st.session_state["assistant_last_error"] = clean
    return clean


def _collect_sidebar_assistant_context(series: dict[str, Any] | None) -> dict[str, Any]:
    """Gather lightweight active chapter/page snippets and latest error for sidebar Q&A."""
    ctx: dict[str, Any] = {
        "series_title": "",
        "chapter_title": "",
        "character_sheet": "",
        "glossary_terms": [],
        "context_paragraphs": [],
        "last_error": str(st.session_state.get("assistant_last_error") or st.session_state.get("last_ai_error") or ""),
    }
    if series is None:
        return ctx

    sid = int(series["id"])
    ctx["series_title"] = str(series.get("title_vi") or series.get("title_jp") or "")
    ctx["character_sheet"] = str(series.get("character_sheet") or "")
    ctx["glossary_terms"] = list_glossary(sid)

    chapters = list_chapters(sid)
    if not chapters:
        return ctx

    chapter_map = {c["id"]: c for c in chapters}
    nav_mem = _nav_mem()
    ch_widget_key = f"selected_ch_s_{sid}_r{_get_rev('ch_picker', sid)}"
    chosen_cid = st.session_state.get(ch_widget_key)
    if chosen_cid not in chapter_map:
        chosen_cid = nav_mem.get("chapter_by_series", {}).get(sid)
    if chosen_cid not in chapter_map:
        chosen_cid = chapters[0]["id"]

    chapter = chapter_map[chosen_cid]
    ctx["chapter_title"] = f"#{chapter['chapter_order']} · {chapter['title_vi'] or chapter['title_jp']}"

    only_un = bool(
        st.session_state.get(
            f"only_untranslated_s_{sid}",
            nav_mem.get("only_untranslated_by_series", {}).get(sid, False),
        )
    )
    page_size = int(
        st.session_state.get(
            f"page_size_s_{sid}",
            nav_mem.get("page_size_by_series", {}).get(sid, 10),
        )
        or 10
    )
    all_ch_full = get_paragraphs(chosen_cid)
    all_matching = [p for p in all_ch_full if not (p["translated_text"] or "").strip()] if only_un else all_ch_full
    if not all_matching:
        return ctx

    total_pages = max(1, math.ceil(len(all_matching) / page_size))
    bucket = "page_un" if only_un else "page_all"
    raw_page = st.session_state.get(
        f"page_ch_{chosen_cid}",
        nav_mem.get(bucket, {}).get(chosen_cid, 1),
    )
    current_page = min(max(1, int(raw_page or 1)), total_pages)
    start_idx = (current_page - 1) * page_size
    page_slice = all_matching[start_idx : start_idx + page_size]

    snippet_rows: list[dict[str, Any]] = []
    for p in page_slice:
        raw_t = str(p.get("raw_text") or "")
        if extract_image_filename(raw_t) or is_passthru_line(raw_t):
            continue
        snippet_rows.append(
            {
                "para_order": p.get("para_order"),
                "raw_text": raw_t,
                "translated_text": _latest_para_text(p),
            }
        )
        if len(snippet_rows) >= 6:
            break
    ctx["context_paragraphs"] = snippet_rows
    return ctx


def _render_sidebar_assistant(
    active_page: str,
    series: dict[str, Any] | None,
    ai_settings: AISettings,
) -> None:
    """Render compact Style-3 sidebar Q&A assistant inheriting sidebar AI with optional override."""
    with st.sidebar.expander("💬 Hỏi nhanh Trợ lý AI", expanded=False):
        asst_ovr, asst_mdl = _render_item_ai_override(
            "Trợ lý hỏi đáp",
            key_suffix="sidebar_assistant",
            base_ai=ai_settings,
            is_vision=False,
            as_expander=False,
            in_form=False,
            stacked=True,
        )
        eff_ai = _resolve_item_ai_settings(ai_settings, asst_ovr, asst_mdl, is_vision=False)
        st.caption(
            f"AI trả lời: **{_SHORT_PROVIDER_LABELS.get(eff_ai.provider, PROVIDERS[eff_ai.provider].label)}** · `{eff_ai.model}`"
        )
        include_ctx = st.checkbox(
            "Đính kèm đoạn đang xem & lỗi gần nhất",
            value=True,
            key="sidebar_assistant_include_ctx",
        )

        chat_hist: list[dict[str, str]] = st.session_state.setdefault("sidebar_assistant_history", [])
        with st.container(height=230):
            if not chat_hist:
                st.caption(
                    "💡 Hỏi nghĩa câu tiếng Nhật, cách xưng hô theo Character Sheet, gợi ý Glossary, "
                    "hoặc hỏi cách dùng / xử lý lỗi khi chạy app."
                )
            else:
                for msg in chat_hist[-12:]:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

        with st.form("sidebar_assistant_form", clear_on_submit=True):
            up_img = st.file_uploader(
                "Đính kèm ảnh (tùy chọn — lỗi, trang sách, chữ Nhật)",
                type=["png", "jpg", "jpeg", "webp", "gif"],
                key="sidebar_assistant_image",
            )
            q_text = st.text_input(
                "Hỏi nhanh Trợ lý AI",
                key="sidebar_assistant_question",
                label_visibility="collapsed",
                placeholder="Hỏi dịch câu, đọc ảnh, hoặc lỗi app...",
            )
            send_clicked = st.form_submit_button("Gửi câu hỏi", type="primary", use_container_width=True)

        if send_clicked:
            clean_q = q_text.strip()
            has_img = up_img is not None and bool(up_img.getvalue())
            if not clean_q and not has_img:
                st.warning("Vui lòng nhập câu hỏi hoặc chọn ảnh trước khi gửi.")
            else:
                try:
                    ctx = _collect_sidebar_assistant_context(series) if include_ctx else {}
                    app_label = f"{PROVIDERS[ai_settings.provider].label} ({ai_settings.model})"
                    call_ai = (
                        _resolve_item_ai_settings(ai_settings, asst_ovr, asst_mdl, is_vision=True)
                        if has_img
                        else eff_ai
                    )
                    call_kwargs = call_ai.vision_call_kwargs() if has_img else call_ai.call_kwargs()
                    img_bytes = up_img.getvalue() if has_img and up_img is not None else None
                    img_name = up_img.name if has_img and up_img is not None else ""
                    img_mime = (getattr(up_img, "type", "") or "") if has_img and up_img is not None else ""
                    spin_model = call_kwargs.get("model") or call_ai.model
                    with st.spinner(f"Đang hỏi {spin_model}..."):
                        res = ask_translation_assistant(
                            clean_q,
                            image_source=img_bytes,
                            image_mime=img_mime,
                            image_filename=img_name,
                            history=chat_hist,
                            series_title=ctx.get("series_title", ""),
                            chapter_title=ctx.get("chapter_title", ""),
                            character_sheet=ctx.get("character_sheet", ""),
                            glossary_terms=ctx.get("glossary_terms", ()),
                            context_paragraphs=ctx.get("context_paragraphs", ()),
                            active_page=active_page,
                            app_ai_label=app_label,
                            last_error=ctx.get("last_error", ""),
                            **call_kwargs,
                        )
                    display_user_msg = (
                        f"[🖼️ {img_name}]\n{clean_q}"
                        if has_img and clean_q
                        else (f"[🖼️ {img_name}]" if has_img else clean_q)
                    )
                    chat_hist.append({"role": "user", "content": display_user_msg})
                    chat_hist.append({"role": "assistant", "content": res["answer"]})
                    if len(chat_hist) > 20:
                        del chat_hist[:-20]
                    fb_note = (
                        f" · tự dùng Vision thay `{res['fallback_from_model']}`"
                        if res.get("fallback_from_model")
                        else ""
                    )
                    st.session_state["sidebar_assistant_meta"] = (
                        f"Model: `{res['model']}`{fb_note} · Tokens: {res['input_tokens']:,} in / {res['output_tokens']:,} out"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Lỗi Trợ lý AI: {exc}")

        meta_note = st.session_state.get("sidebar_assistant_meta")
        if meta_note:
            st.caption(meta_note)
        if chat_hist and st.button("🗑️ Xóa lịch sử chat", key="clear_sidebar_assistant_btn", use_container_width=True):
            st.session_state["sidebar_assistant_history"] = []
            st.session_state.pop("sidebar_assistant_meta", None)
            st.rerun()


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
    result = translate_image_text(
        img_path,
        filename=img_path.name,
        glossary_terms=glossary_terms,
        surrounding_context=surrounding,
        character_sheet=character_sheet,
        quote_style=ai_settings.quote_style,
        term_mode=ai_settings.term_mode,
        **ai_settings.vision_call_kwargs(),
    )
    if result["has_text"]:
        save_paragraph_translation(int(para["id"]), str(para["raw_text"]), note=result["caption_vi"])
        _bump_rev("img_note", int(para["id"]))
        _bump_rev("vi", int(para["id"]))
    return result


def _latest_para_text(para: Mapping[str, Any]) -> str:
    """Read current text from `st.session_state` if edited on page, else stored `translated_text`."""
    pid = int(para["id"])
    wkey = f"vi_{pid}_r{_get_rev('vi', pid)}"
    if wkey in st.session_state:
        return str(st.session_state.get(wkey) or "")
    return str(para.get("translated_text") or "")


def _translate_one_text_paragraph(
    para: Mapping[str, Any],
    *,
    mode: str,
    all_ch_full: Sequence[Mapping[str, Any]],
    glossary_terms: Sequence[Mapping[str, Any]],
    character_sheet: str,
    style_examples: str,
    scene_context: str,
    ai_settings: AISettings,
    edited_text: str | None = None,
) -> TranslationResult:
    """Translate, re-translate, or polish a single paragraph with surrounding chapter context."""
    pid = int(para["id"])
    order = int(para["para_order"])
    raw_text = str(para["raw_text"])

    context_paras = [
        {"raw_text": p["raw_text"], "translated_text": _latest_para_text(p) or p["translated_text"]}
        for p in all_ch_full
        if int(p["para_order"]) < order and (_latest_para_text(p) or p["translated_text"] or "").strip()
    ][-5:]
    lookahead_paras = [
        p
        for p in all_ch_full
        if int(p["para_order"]) > order and not is_passthru_line(str(p["raw_text"]))
    ][:3]

    if mode == "polish":
        source_draft = (edited_text if edited_text is not None else _latest_para_text(para)).strip()
        if not source_draft:
            raise ValueError("Đoạn này chưa có bản dịch tiếng Việt để AI sửa.")
        res = polish_paragraphs_batch(
            [{**para, "translated_text": source_draft}],
            glossary_terms,
            context_paragraphs=context_paras,
            lookahead_paragraphs=lookahead_paras,
            character_sheet=character_sheet,
            style_examples=style_examples,
            scene_context=scene_context,
            quote_style=ai_settings.quote_style,
            term_mode=ai_settings.term_mode,
            **ai_settings.call_kwargs(),
        )
    else:
        res = translate_paragraphs_batch(
            [{"id": pid, "raw_text": raw_text}],
            glossary_terms,
            context_paragraphs=context_paras,
            lookahead_paragraphs=lookahead_paras,
            character_sheet=character_sheet,
            style_examples=style_examples,
            scene_context=scene_context,
            quote_style=ai_settings.quote_style,
            term_mode=ai_settings.term_mode,
            **ai_settings.call_kwargs(),
        )

    out_text = res.translations.get(pid, "")
    if out_text:
        save_paragraphs_batch([(pid, out_text, None)])
        _bump_rev("vi", pid)
    return res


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
    style_examples = series.get("style_examples", "")
    st.header(f"✍️ {series['title_vi'] or series['title_jp']}")
    with st.expander(
        "📘 Tên bộ truyện, Hồ sơ nhân vật & Văn phong mẫu",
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
                    with st.spinner(f"Đang dùng {ai_settings.model} dịch tên bộ truyện..."):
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
                    st.error(_record_app_error(f"Lỗi khi gọi AI: {exc}"))

        new_sheet = st.text_area(
            "Hồ sơ nhân vật & Quy tắc xưng hô (Character Sheet — tự gửi kèm khi dịch & biên tập)",
            value=character_sheet,
            height=105,
            key=f"tr_series_sheet_{series['id']}_r{_get_rev('series_sheet', series['id'])}",
            placeholder="Ví dụ:\n- Nhân vật chính (Boku): xưng 'tôi', thân thiết gọi Luka là 'cậu'.\n- Luka: xưng tên hoặc 'tôi', gọi nam chính là 'anh', giọng điềm tĩnh.",
        )
        new_style = st.text_area(
            "Văn phong mẫu (Style Examples — dán 3–5 câu JP => VI chuẩn gu để AI bắt chước giọng văn)",
            value=style_examples,
            height=95,
            key=f"tr_series_style_{series['id']}_r{_get_rev('series_style', series['id'])}",
            placeholder="Ví dụ:\nJP: 「お、おはようっ！」\nVI: 「Ch-Chào buổi sáng!」\nJP: 窓の外では冷たい雨が降っていた。\nVI: Ngoài khung cửa sổ, cơn mưa lạnh lẽo vẫn rơi rả rích.",
        )
        sc1, sc2 = st.columns([1, 1.3])
        if sc1.button("💾 Lưu Hồ sơ & Văn phong mẫu", key=f"save_s_sheet_{series['id']}", use_container_width=True):
            update_series_character_sheet(series["id"], new_sheet)
            update_series_style_examples(series["id"], new_style)
            st.session_state.pop(f"series_sheet_input_{series['id']}", None)
            st.session_state.pop(f"series_style_input_{series['id']}", None)
            st.toast("Đã lưu Hồ sơ nhân vật & Văn phong mẫu!", icon="✅")
            st.rerun()
        if sc2.button(
            "✨ AI quét tên nhân vật & Glossary (từ chương này)",
            key=f"ai_scan_glossary_{series['id']}_{chapter['id']}",
            help="Đọc các đoạn trong chương (và bản dịch sẵn có) để tự trích Glossary & Character Sheet giúp đồng nhất tên.",
            use_container_width=True,
        ):
            try:
                all_ch_for_scan = get_paragraphs(chapter["id"])
                with st.spinner(f"Đang dùng {ai_settings.model} phân tích tên nhân vật & thuật ngữ..."):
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
                st.error(_record_app_error(f"Lỗi khi quét Glossary: {exc}"))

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
                    with st.spinner(f"Đang dùng {ai_settings.model} dịch tên chương..."):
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
                    st.error(_record_app_error(f"Lỗi khi gọi AI: {exc}"))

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
        _record_app_error(last_ai_error)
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

    scene_context = st.text_input(
        "🎬 Bối cảnh cảnh đang dịch (tùy chọn — giúp AI bắt đúng không khí & xưng hô)",
        key=f"scene_ctx_ch_{chapter['id']}",
        placeholder="Ví dụ: Đêm mưa trong phòng trọ, Kaguya và Iroha đang tranh luận căng thẳng chuyện livestream.",
    )
    st.caption(_format_active_ai_banner(ai_settings))

    ready_img_items = [(r, p_path) for r, _, p_path in page_img_items if p_path is not None]
    scan_imgs_clicked = False
    if ready_img_items:
        act_ai, act_polish, act_img, act_quote = st.columns([1.1, 1.15, 1.05, 1.0])
        ai_clicked = act_ai.button(
            "✨ AI dịch nháp trang này",
            help="Gửi các đoạn trên trang kèm 5 câu trước + 3 câu sau, Glossary, Character Sheet & Văn phong mẫu",
            use_container_width=True,
        )
        polish_clicked = act_polish.button(
            "🪄 AI chuốt văn trang này",
            help="Biên tập lại các bản dịch đang có trên trang cho mượt mà văn học, bỏ lặp từ và khớp mạch nhau",
            use_container_width=True,
        )
        scan_imgs_clicked = act_img.button(
            f"🖼️ AI đọc chữ {len(ready_img_items)} ảnh",
            help="Dùng AI Vision đọc chữ tiếng Nhật trên các ảnh minh họa của trang và lưu thành chú thích riêng (không đè lên ảnh).",
            use_container_width=True,
        )
    else:
        act_ai, act_polish, act_quote = st.columns([1.2, 1.2, 1.0])
        ai_clicked = act_ai.button(
            "✨ AI dịch nháp trang này",
            help="Gửi các đoạn trên trang kèm 5 câu trước + 3 câu sau, Glossary, Character Sheet & Văn phong mẫu",
            use_container_width=True,
        )
        polish_clicked = act_polish.button(
            "🪄 AI chuốt văn trang này",
            help="Biên tập lại các bản dịch đang có trên trang cho mượt mà văn học, bỏ lặp từ và khớp mạch nhau",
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

    if ai_clicked or polish_clicked:
        is_polish_mode = bool(polish_clicked)
        if is_polish_mode:
            targets = [
                p for p in page_paras
                if (p["translated_text"] or "").strip() and not is_passthru_line(str(p["raw_text"]))
            ]
            need_chapter_title = False
        else:
            targets = [p for p in page_paras if not (p["translated_text"] or "").strip()] if ai_settings.only_empty else page_paras
            need_chapter_title = (
                bool((chapter["title_jp"] or "").strip())
                and (not ai_settings.only_empty or not (chapter["title_vi"] or "").strip())
            )

        if not targets and not need_chapter_title:
            st.info(
                "Trang này chưa có bản nháp tiếng Việt nào để chuốt văn."
                if is_polish_mode
                else "Tất cả các đoạn trên trang này và tiêu đề chương đã có bản dịch."
            )
        else:
            first_order = targets[0]["para_order"] if targets else (all_ch_full[-1]["para_order"] + 1 if all_ch_full else 1)
            context_paras = [
                p for p in all_ch_full
                if p["para_order"] < first_order and (p["translated_text"] or "").strip()
            ][-5:]
            try:
                if is_polish_mode:
                    local_resolved, ai_targets, passthru_cnt, tm_cnt = {}, targets, 0, 0
                else:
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
                progress = st.progress(0.0, text="Đang chuẩn bị ngữ cảnh & Glossary..." if is_polish_mode else "Đang kiểm tra bộ nhớ dịch & ký tự đặc biệt...")
                live_box = st.empty()

                saved_ids: set[int] = set()
                saved_texts: dict[int, str] = {}
                streamed_lines: list[str] = []
                para_order_by_id = {int(p["id"]): p["para_order"] for p in targets}

                if local_resolved:
                    save_paragraphs_batch([(pid, text, None) for pid, text in local_resolved.items()])
                    for pid, text in local_resolved.items():
                        _bump_rev("vi", pid)
                        saved_ids.add(pid)
                        saved_texts[pid] = text
                    progress.progress(
                        min(1.0, len(saved_ids) / max(1, total_goal)),
                        text=f"Đã xử lý cục bộ {len(saved_ids)} đoạn (0 token)...",
                    )

                max_chars, max_items = (
                    recommended_polish_limits(ai_settings.provider, ai_settings.model)
                    if is_polish_mode
                    else recommended_batch_limits(ai_settings.provider, ai_settings.model)
                )
                batches = split_adaptive_batches(ai_targets, max_chars=max_chars, max_items=max_items)
                if need_chapter_title and not batches:
                    batches = [[]]

                total_in = 0
                total_out = 0
                matched_terms_max = 0
                used_model = ai_settings.model
                translated_title_done = False
                running_context = list(context_paras)
                action_verb = "chuốt văn" if is_polish_mode else "dịch"

                def _refresh_progress(batch_idx: int, total_batches: int) -> None:
                    done_items = len(saved_ids) + (1 if translated_title_done else 0)
                    progress.progress(
                        min(1.0, done_items / max(1, total_goal)),
                        text=f"Đang {action_verb} & stream cụm {batch_idx}/{total_batches} ({used_model}) · Xong {len(saved_ids)}/{len(targets)} đoạn...",
                    )

                for idx, batch in enumerate(batches, start=1):
                    _refresh_progress(idx, len(batches))

                    def on_para_done(pid: int, text: str, b_idx: int = idx, b_tot: int = len(batches)) -> None:
                        save_paragraphs_batch([(pid, text, None)])
                        _bump_rev("vi", pid)
                        saved_ids.add(pid)
                        saved_texts[pid] = text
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
                                saved_texts[pid] = title_vi
                        streamed_lines.append(f"**Tiêu đề chương:** {title_vi}")
                        live_box.markdown("\n\n".join(streamed_lines[-8:]))

                    last_batch_order = int(batch[-1]["para_order"]) if batch else 0
                    batch_lookahead = (
                        [
                            p for p in all_ch_full
                            if int(p["para_order"]) > last_batch_order and not is_passthru_line(str(p["raw_text"]))
                        ][:3]
                        if batch
                        else []
                    )

                    if is_polish_mode:
                        res = polish_paragraphs_batch(
                            batch,
                            glossary_terms,
                            context_paragraphs=running_context,
                            lookahead_paragraphs=batch_lookahead,
                            character_sheet=character_sheet,
                            style_examples=style_examples,
                            scene_context=scene_context,
                            quote_style=ai_settings.quote_style,
                            term_mode=ai_settings.term_mode,
                            stream=True,
                            on_paragraph=on_para_done,
                            **ai_settings.call_kwargs(),
                        )
                    else:
                        res = translate_paragraphs_batch(
                            batch,
                            glossary_terms,
                            context_paragraphs=running_context,
                            lookahead_paragraphs=batch_lookahead,
                            chapter_title_jp=chapter["title_jp"] if (need_chapter_title and idx == 1) else None,
                            character_sheet=character_sheet,
                            style_examples=style_examples,
                            scene_context=scene_context,
                            quote_style=ai_settings.quote_style,
                            term_mode=ai_settings.term_mode,
                            stream=True,
                            on_paragraph=on_para_done,
                            on_chapter_title=on_title_done,
                            **ai_settings.call_kwargs(),
                        )

                    # Ensure DB matches final resolved batch translations even if stream fallback repaired an item.
                    final_sync = [
                        (pid, txt, None)
                        for pid, txt in res.translations.items()
                        if txt and saved_texts.get(pid) != txt
                    ]
                    if final_sync:
                        save_paragraphs_batch(final_sync)
                        for pid, txt, _ in final_sync:
                            _bump_rev("vi", pid)
                            saved_ids.add(pid)
                            saved_texts[pid] = txt

                    # Feed freshly processed pairs into the next adaptive batch's context window.
                    running_context = (
                        running_context
                        + [
                            {"raw_text": p["raw_text"], "translated_text": res.translations[int(p["id"])]}
                            for p in batch
                            if int(p["id"]) in res.translations
                        ]
                    )[-5:]

                    total_in += res.input_tokens
                    total_out += res.output_tokens
                    matched_terms_max = max(matched_terms_max, res.matched_glossary_count)
                    used_model = res.model

                progress.progress(1.0, text=f"Hoàn tất {len(saved_ids)}/{len(targets)} đoạn!")
                if is_polish_mode:
                    st.session_state["last_ai_notice"] = (
                        f"AI đã biên tập & chuốt văn phong {len(saved_ids)} đoạn ({len(batches)} lần gọi) · "
                        f"Model: {used_model} · Glossary khớp: {matched_terms_max} · "
                        f"Tokens: {total_in:,} in / {total_out:,} out"
                    )
                else:
                    title_note = " + tên chương" if translated_title_done else ""
                    local_total = passthru_cnt + tm_cnt + len(heading_dup_ids)
                    local_note = f" (tái sử dụng local: {local_total}, gọi AI: {len(batches)} lần)" if batches else " (xử lý local 100%, 0 lần gọi AI)"
                    st.session_state["last_ai_notice"] = (
                        f"AI đã dịch nháp {len(saved_ids)} đoạn{title_note}{local_note} · "
                        f"Model: {used_model} · Glossary khớp: {matched_terms_max} · "
                        f"Tokens: {total_in:,} in / {total_out:,} out"
                    )
                st.rerun()
            except Exception as exc:
                st.session_state["last_ai_error"] = f"Lỗi khi gọi AI: {exc}"
                st.rerun()

    single_img_request: tuple[dict[str, Any], Path, str, str] | None = None
    single_text_request: tuple[dict[str, Any], str, str, str] | None = None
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
                            img_pid_ovr = str(st.session_state.get(f"ai_ovr_img_{p['id']}") or "")
                            img_mdl_ovr = str(st.session_state.get(f"ai_mdl_img_{p['id']}") or "")
                            single_img_request = (p, img_path, img_pid_ovr, img_mdl_ovr)
                        img_ovr, img_mdl = _render_item_ai_override(
                            f"ảnh #{p['para_order']}",
                            key_suffix=f"img_{p['id']}",
                            base_ai=ai_settings,
                            is_vision=True,
                        )
                        if single_img_request is not None and int(single_img_request[0]["id"]) == int(p["id"]):
                            single_img_request = (p, img_path, img_ovr, img_mdl)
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

                has_draft = bool((p["translated_text"] or "").strip())
                clicked_mode: str | None = None
                if has_draft:
                    p_edit_col, p_redo_col = st.columns(2)
                    if p_edit_col.form_submit_button(
                        f"🪄 AI sửa đoạn #{p['para_order']}",
                        key=f"ai_para_edit_btn_{p['id']}",
                        help="Chỉnh sửa / chuốt văn lại bản dịch hiện tại của đoạn này bằng AI đang chọn.",
                        use_container_width=True,
                    ):
                        clicked_mode = "polish"
                    if p_redo_col.form_submit_button(
                        f"🔄 Dịch lại #{p['para_order']}",
                        key=f"ai_para_redo_btn_{p['id']}",
                        help="Dịch lại đoạn này từ nguyên văn tiếng Nhật bằng AI đang chọn.",
                        use_container_width=True,
                    ):
                        clicked_mode = "retranslate"
                else:
                    if st.form_submit_button(
                        f"✨ AI dịch đoạn #{p['para_order']}",
                        key=f"ai_para_draft_btn_{p['id']}",
                        help="Dịch riêng đoạn này (kèm ngữ cảnh trước/sau & Glossary).",
                        use_container_width=True,
                    ):
                        clicked_mode = "draft"
                para_ovr, para_mdl = _render_item_ai_override(
                    f"đoạn #{p['para_order']}",
                    key_suffix=f"para_{p['id']}",
                    base_ai=ai_settings,
                    is_vision=False,
                )
                if clicked_mode is not None:
                    single_text_request = (p, clicked_mode, para_ovr, para_mdl)
            st.divider()

        save_bottom = st.form_submit_button("💾 Lưu bản dịch trang này", type="primary", key="save_bottom_btn")

    if single_img_request is not None:
        target_p, target_img, img_ovr, img_mdl = single_img_request
        eff_img_ai = _resolve_item_ai_settings(ai_settings, img_ovr, img_mdl, is_vision=True)
        try:
            spin_model = eff_img_ai.vision_model or eff_img_ai.model
            with st.spinner(f"Đang dùng {spin_model} đọc chữ trong ảnh #{target_p['para_order']}..."):
                res_single = _translate_one_image_paragraph(
                    target_p,
                    target_img,
                    all_ch_full,
                    glossary_terms,
                    character_sheet,
                    eff_img_ai,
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

    if single_text_request is not None:
        target_p, action_mode, text_ovr, text_mdl = single_text_request
        eff_ai = _resolve_item_ai_settings(ai_settings, text_ovr, text_mdl, is_vision=False)
        edited_now = _latest_para_text(target_p)
        verb_map = {"draft": "dịch", "polish": "chỉnh sửa", "retranslate": "dịch lại"}
        verb = verb_map.get(action_mode, "xử lý")
        try:
            with st.spinner(
                f"Đang dùng {eff_ai.model} ({PROVIDERS[eff_ai.provider].label}) {verb} đoạn #{target_p['para_order']}..."
            ):
                res_one = _translate_one_text_paragraph(
                    target_p,
                    mode=action_mode,
                    all_ch_full=all_ch_full,
                    glossary_terms=glossary_terms,
                    character_sheet=character_sheet,
                    style_examples=style_examples,
                    scene_context=scene_context,
                    ai_settings=eff_ai,
                    edited_text=edited_now,
                )
            st.session_state["last_ai_notice"] = (
                f"AI đã {verb} Đoạn #{target_p['para_order']} ({res_one.model} · {PROVIDERS[res_one.provider].label}) · "
                f"Glossary khớp: {res_one.matched_glossary_count} · "
                f"Tokens: {res_one.input_tokens:,} in / {res_one.output_tokens:,} out"
            )
            st.rerun()
        except Exception as exc:
            st.session_state["last_ai_error"] = f"Lỗi khi AI {verb} đoạn #{target_p['para_order']}: {exc}"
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
    _render_sidebar_assistant(page, active_series, ai_settings)

    if page == nav_options[0]:
        _render_library_page(series_list, ai_settings)
    elif page == nav_options[1]:
        _render_translate_page(active_series, ai_settings)
    else:
        _render_glossary_export_page(active_series)


if __name__ == "__main__":
    main()
