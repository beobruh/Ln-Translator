"""EPUB exporter for translated Vietnamese light novels."""

from __future__ import annotations

import html
import mimetypes
import re
from pathlib import Path

from ebooklib import epub

from core.database import (
    extract_image_filename,
    get_paragraphs,
    get_series,
    list_chapters,
    resolve_series_image_path,
)

DEFAULT_EXPORT_DIR = Path(__file__).resolve().parent.parent / "data" / "exported_epubs"
_INVALID_FILENAME_RE = re.compile(r'[\\/:*?"<>|]+')

_EPUB_CSS = """
body {
    font-family: Georgia, "Times New Roman", serif;
    line-height: 1.75;
    margin: 1em;
}
h1, h2 {
    line-height: 1.35;
    margin-bottom: 1em;
}
p {
    margin: 0.55em 0;
    text-indent: 1.2em;
}
p.illust-marker {
    text-indent: 0;
    text-align: center;
    color: #666;
    font-style: italic;
}
p.illust-img {
    text-indent: 0;
    text-align: center;
    margin: 1em 0 0.35em;
}
p.illust-img img {
    max-width: 100%;
    height: auto;
}
p.illust-note {
    text-indent: 0;
    text-align: center;
    color: #4b5563;
    font-size: 0.92em;
    font-style: italic;
    margin: 0.25em 1.2em 1em;
}
""".strip()


def _safe_filename(name: str) -> str:
    cleaned = _INVALID_FILENAME_RE.sub("_", name).strip(" .")
    return cleaned or "exported_novel"


def _format_image_note(note: str) -> str:
    clean = (note or "").strip()
    if not clean:
        return ""
    if clean.lower().startswith("[chú thích"):
        return clean
    return f"[Chú thích ảnh]: {clean}"


def _render_chapter_html(title: str, items: list[tuple[str, str, str]]) -> str:
    body_lines = [f"<h1>{html.escape(title)}</h1>"]
    for kind, primary, note in items:
        if kind == "image_embed":
            alt_text = _format_image_note(note) or Path(primary).name
            body_lines.append(
                f'<p class="illust-img"><img src="{html.escape(primary, quote=True)}" '
                f'alt="{html.escape(alt_text, quote=True)}" /></p>'
            )
            if note:
                body_lines.append(f'<p class="illust-note">{html.escape(_format_image_note(note))}</p>')
        elif kind == "image_marker":
            body_lines.append(f'<p class="illust-marker">{html.escape(primary)}</p>')
            if note:
                body_lines.append(f'<p class="illust-note">{html.escape(_format_image_note(note))}</p>')
        else:
            body_lines.append(f"<p>{html.escape(primary)}</p>")

    joined = "\n".join(body_lines)
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml" lang="vi">'
        "<head>"
        f"<title>{html.escape(title)}</title>"
        '<link rel="stylesheet" type="text/css" href="styles/main.css" />'
        "</head>"
        f"<body>{joined}</body>"
        "</html>"
    )


def export_series_to_epub(
    series_id: int,
    output_path: Path | str | None = None,
    *,
    include_untranslated: bool = True,
    only_done_chapters: bool = False,
    db_path: Path | str | None = None,
) -> Path:
    """Bundle translated chapters, embedded illustrations, and captions into an `.epub` file."""
    series = get_series(series_id, db_path=db_path)
    if series is None:
        raise ValueError(f"Series {series_id} not found")

    chapters = list_chapters(series_id, db_path=db_path)
    if only_done_chapters:
        chapters = [ch for ch in chapters if ch["status"] == "done"]
    if not chapters:
        raise ValueError("No chapters available to export")

    book = epub.EpubBook()
    book_title = (series["title_vi"] or series["title_jp"] or f"Series {series_id}").strip()
    book.set_identifier(f"ln-translator-series-{series_id}")
    book.set_title(book_title)
    book.set_language("vi")
    if series["author"]:
        book.add_author(series["author"])

    style_item = epub.EpubItem(
        uid="style_main",
        file_name="styles/main.css",
        media_type="text/css",
        content=_EPUB_CSS.encode("utf-8"),
    )
    book.add_item(style_item)

    embedded_images: dict[str, epub.EpubImage] = {}
    chapter_items: list[epub.EpubHtml] = []
    for idx, ch in enumerate(chapters, start=1):
        rows = get_paragraphs(ch["id"], db_path=db_path)
        rendered_items: list[tuple[str, str, str]] = []
        for row in rows:
            raw_txt = (row["raw_text"] or "").strip()
            vi_txt = (row["translated_text"] or "").strip()
            note_txt = (row.get("note") or "").strip()

            img_filename = extract_image_filename(raw_txt) or extract_image_filename(vi_txt)
            if img_filename:
                if not vi_txt and not include_untranslated:
                    continue
                local_img = resolve_series_image_path(series_id, img_filename, db_path=db_path)
                if local_img is not None:
                    asset_rel = f"images/{local_img.name}"
                    if asset_rel not in embedded_images:
                        mime, _ = mimetypes.guess_type(local_img.name)
                        img_item = epub.EpubImage(
                            uid=f"img_{len(embedded_images) + 1}",
                            file_name=asset_rel,
                            media_type=mime or "image/jpeg",
                            content=local_img.read_bytes(),
                        )
                        book.add_item(img_item)
                        embedded_images[asset_rel] = img_item
                    rendered_items.append(("image_embed", asset_rel, note_txt))
                else:
                    rendered_items.append(("image_marker", f"[IMAGE: {img_filename}]", note_txt))
                continue

            text = vi_txt or (raw_txt if include_untranslated else "")
            if text:
                rendered_items.append(("text", text, ""))

        if not rendered_items:
            continue

        ch_title = (ch["title_vi"] or ch["title_jp"] or f"Chương {ch['chapter_order']}").strip()
        item = epub.EpubHtml(
            title=ch_title,
            file_name=f"ch_{idx:03d}.xhtml",
            lang="vi",
        )
        item.content = _render_chapter_html(ch_title, rendered_items)
        item.add_item(style_item)
        book.add_item(item)
        chapter_items.append(item)

    if not chapter_items:
        raise ValueError("No translated content available to export")

    book.toc = tuple(chapter_items)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", *chapter_items]

    dest = (
        Path(output_path)
        if output_path is not None
        else DEFAULT_EXPORT_DIR / f"{_safe_filename(book_title)}.epub"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    epub.write_epub(str(dest), book)
    return dest
