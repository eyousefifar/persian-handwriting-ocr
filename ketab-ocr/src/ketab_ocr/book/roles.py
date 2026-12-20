"""What a line is on the page."""

from __future__ import annotations

from enum import Enum


class Role(str, Enum):
    BODY = "body"
    HEADING = "heading"
    HEADER = "header"  # running header (book or chapter title repeated at the top of pages)
    PAGE_NUMBER = "pagenum"
    FOOTNOTE = "footnote"
    POETRY = "poetry"  # one half of a couplet
    CAPTION = "caption"
    TABLE = "table"  # text inside a table
    FIGURE_TEXT = "figure_text"  # text inside a picture or chart
    CODE = "code"  # program code, kept as printed (left to right, one line each)
    OTHER = "other"  # ornaments, watermarks: not part of the text

    def __str__(self) -> str:
        return self.value


# Lines that never go into the running text
OUT_OF_FLOW = {Role.HEADER, Role.PAGE_NUMBER, Role.FIGURE_TEXT, Role.OTHER, Role.TABLE}
