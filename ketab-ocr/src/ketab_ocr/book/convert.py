"""PDF or page images -> EPUB, HTML, searchable PDF and per-page JSON."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path

from ..ocr import DEFAULT_VERSION, HUB_REPO, KetabOCR, hub_config
from .layout.analyze import Models, analyze_page
from .layout.book_rules import fix_book
from .models.couplets import CoupletModel
from .models.english import EnglishReader
from .models.layout_detector import LayoutDetector
from .models.tables import TableModel
from .models.text_lines import TextLineDetector
from .output.epub import write_epub
from .output.export import write_docx, write_markdown
from .output.render import CSS, BookRenderer
from .output.searchable_pdf import write_searchable_pdf
from .output.toc import table_of_contents
from .page import Page
from .source import iter_pages

log = logging.getLogger(__name__)
BOOK_MODELS = {
    "lines": "book/lines.onnx",
    "layout": "book/layout.onnx",
    "couplets": "book/couplets.onnx",
    "english": "book/english.onnx",
    "tables": "book/tables.onnx",  # optional: without it tables are rebuilt from text positions
}


@dataclass
class Result:
    epub: Path
    html: Path
    searchable_pdf: Path | None  # None when no page needed a text layer (born-digital PDF, images)
    pages: list[Page]
    markdown: Path | None = None
    docx: Path | None = None


def load_models(
    version: str = DEFAULT_VERSION,
    repo_id: str = HUB_REPO,
    model_dir: str | Path | None = None,
    english: bool = True,
    threads: int | None = None,
) -> Models:
    """Models from the Hugging Face Hub (downloaded once, then cached), or from ``model_dir`` laid out as on the Hub."""

    def path(name: str) -> str:
        if model_dir is not None:
            return str(Path(model_dir) / name)
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id, name)

    if model_dir is None:
        hub_config(repo_id)
    return Models(
        reader=KetabOCR(path(f"models/{version}.onnx"), threads=threads),
        lines=TextLineDetector(path(BOOK_MODELS["lines"]), threads=threads),
        layout=LayoutDetector(path(BOOK_MODELS["layout"]), threads=threads),
        couplets=CoupletModel(path(BOOK_MODELS["couplets"]), threads=threads),
        english=EnglishReader(path(BOOK_MODELS["english"]), threads=threads) if english else None,
        tables=_optional(lambda: TableModel(path(BOOK_MODELS["tables"]), threads=threads)),
    )


def _optional(load: Callable[[], TableModel]) -> TableModel | None:
    """A model older Hub revisions or model folders don't have: None (and the fallback) when it can't be loaded."""
    try:
        return load()
    except Exception as e:  # not on the Hub / not in model_dir / no network
        log.info("table model not loaded (%s): tables from text positions", e)
        return None


def convert(
    inputs: str | Path | Sequence[str | Path],
    out_dir: str | Path,
    *,
    pages: Sequence[int] | None = None,
    title: str | None = None,
    models: Models | None = None,
    progress: Callable[[int, Page], None] | None = None,
) -> Result:
    """Convert a PDF (or several PDFs / page images, in order) into ``out_dir``.

    ``pages``: 1-based page numbers to convert (PDF inputs only; all pages when None).
    Writes ``book.epub``, ``book.html``, ``book.md``, ``book.docx`` (Word), ``searchable.pdf`` (PDF pages without
    real text only), ``pages/*.json`` (plus ``pages/*.jpg`` for scanned pages, used for the searchable PDF) and
    ``assets/*.png``.
    """
    paths = [Path(inputs)] if isinstance(inputs, (str, Path)) else [Path(p) for p in inputs]
    out = Path(out_dir)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    (out / "assets").mkdir(exist_ok=True)
    models = models or load_models()
    analyzed: list[Page] = []
    for k, item in enumerate(_page_images(paths, pages)):
        result = analyze_page(models, item.name, item.image, item.source)
        for name, crop in result.crops.items():
            crop.save(out / "assets" / name)
        (out / "pages" / f"{item.name}.json").write_text(
            json.dumps(result.page.to_dict(), ensure_ascii=False), encoding="utf-8"
        )
        if item.source is not None and item.source.scan:
            item.image.save(out / "pages" / f"{item.name}.jpg", quality=80)
        analyzed.append(result.page)
        if progress:
            progress(k, result.page)
    return build_outputs(analyzed, out, title or paths[0].stem)


def build_outputs(pages: list[Page], out: str | Path, title: str) -> Result:
    """Book-level fixes, then EPUB, HTML, Markdown, Word and the searchable PDF from analysed pages (also used to
    rebuild from JSON)."""
    out = Path(out)
    fix_book(pages)
    renderer = BookRenderer()
    chunks = renderer.render(pages)
    toc = table_of_contents(renderer.headings, len(chunks))
    used = {a.file for p in pages for a in p.assets}
    assets = {name: (out / "assets" / name).read_bytes() for name in sorted(used) if (out / "assets" / name).exists()}
    write_epub(out / "book.epub", title, chunks, toc, assets)
    html = (
        f'<html dir="rtl"><head><meta charset="utf-8"><title>{escape(title)}</title><style>{CSS}</style></head><body>'
    )
    (out / "book.html").write_text(html + "<hr/>".join(chunks) + "</body></html>", encoding="utf-8")
    write_markdown(out / "book.md", chunks, toc, title)
    write_docx(out / "book.docx", chunks, toc, title, out)
    pdf_path = out / "searchable.pdf"
    written = write_searchable_pdf(pages, out / "pages", pdf_path)
    log.info("%s: %d pages, %d headings, %d searchable PDF pages", out, len(pages), len(renderer.headings), written)
    return Result(
        out / "book.epub", out / "book.html", pdf_path if written else None, pages, out / "book.md", out / "book.docx"
    )


def load_pages(out_dir: str | Path) -> list[Page]:
    return [
        Page.from_dict(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(Path(out_dir).glob("pages/*.json"))
    ]


def _page_images(paths: Iterable[Path], pages: Sequence[int] | None):
    for path in paths:
        yield from iter_pages(path, pages if path.suffix.lower() == ".pdf" else None)
