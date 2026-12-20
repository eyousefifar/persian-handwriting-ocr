"""Whole pages and books: PDF or page images -> EPUB, Word (.docx), Markdown, HTML and searchable PDF.

>>> from ketab_ocr.book import convert
>>> convert("book.pdf", "out/")          # out/book.epub, book.docx, book.md, book.html, searchable.pdf
"""

from .convert import Result, build_outputs, convert, load_models, load_pages
from .page import Asset, Line, Page
from .roles import Role

__all__ = ["Asset", "Line", "Page", "Result", "Role", "build_outputs", "convert", "load_models", "load_pages"]
