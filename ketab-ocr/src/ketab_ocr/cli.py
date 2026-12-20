"""Command line.

ketab-ocr book.pdf -o out/            whole book -> out/book.epub, book.docx (Word), book.md, book.html,
                                      searchable.pdf
ketab-ocr book.pdf --pages 1-20       some pages only
ketab-ocr line1.png line2.png         single text lines -> text (as in 1.x)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__
from .ocr import DEFAULT_VERSION, KetabOCR

LINE_HELP = "images of single text lines are read as lines; PDFs (or --page images) are converted as books"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ketab-ocr", description="Persian OCR: text lines, pages and whole books.", epilog=LINE_HELP
    )
    parser.add_argument("inputs", nargs="+", help="PDF files, page images or line images")
    parser.add_argument("-o", "--out", type=Path, help="output folder for books (default: next to the first input)")
    parser.add_argument("--pages", help="PDF pages to convert, e.g. 1-20,25 (default: all)")
    parser.add_argument("--page", action="store_true", help="treat images as whole pages, not single lines")
    parser.add_argument("--title", help="book title in the EPUB (default: the file name)")
    parser.add_argument("--version", default=DEFAULT_VERSION, help=f"reader model version (default: {DEFAULT_VERSION})")
    parser.add_argument("--model", help="path to a local reader .onnx instead of downloading one (lines only)")
    parser.add_argument("--no-crop", action="store_true", help="lines: do not cut oversized blank margins")
    parser.add_argument(
        "--no-english", action="store_true", help="books: do not use the second reader for English lines"
    )
    parser.add_argument("-V", action="version", version=f"ketab-ocr {__version__}")
    args = parser.parse_args(argv)

    is_book = args.page or any(Path(p).suffix.lower() == ".pdf" for p in args.inputs)
    if is_book:
        return _book(args)
    ocr = KetabOCR(args.model) if args.model else KetabOCR.from_hub(args.version)
    texts = ocr.read_many(args.inputs, crop=not args.no_crop)
    for path, text in zip(args.inputs, texts):
        print(text if len(args.inputs) == 1 else f"{path}\t{text}")
    return 0


def _book(args: argparse.Namespace) -> int:
    from .book import convert, load_models
    from .book.source import parse_page_range

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    first = Path(args.inputs[0])
    out = args.out or first.with_suffix("")
    pages = parse_page_range(args.pages) if args.pages else None
    models = load_models(version=args.version, english=not args.no_english)

    def progress(k: int, page) -> None:
        print(f"\rpage {k + 1}: {page.name}", end="", file=sys.stderr, flush=True)

    result = convert(args.inputs, out, pages=pages, title=args.title, models=models, progress=progress)
    print(file=sys.stderr)
    print(result.epub)
    print(result.docx)
    print(result.markdown)
    if result.searchable_pdf:
        print(result.searchable_pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
