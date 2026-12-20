"""One page, analysed: its lines (box, text, role), reading order, couplets and assets (pictures, tables, ...)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .roles import Role


@dataclass
class Line:
    box: tuple[int, int, int, int]
    text: str  # logical (reading) order
    visual: str  # left-to-right as printed, for the searchable PDF's text layer
    role: Role = Role.BODY
    start: bool = False  # starts a paragraph (or a heading, footnote, couplet)
    reader: str = "ketab"  # "english" when the English reader's text was kept


@dataclass
class Asset:
    label: str  # picture, table, formula, ornament
    box: tuple[int, int, int, int]
    file: str  # image file name inside the book's assets
    score: float
    cells: list[list[str]] = field(default_factory=list)  # tables: rows of cells, right to left
    spans: list[list[list[int]]] = field(default_factory=list)  # tables: [rowspan, colspan] per cell (empty: all 1x1)
    caption_lines: list[int] = field(default_factory=list)
    text: bool = False  # a picture made mostly of text lines (a chart of labelled boxes): its lines are output too


@dataclass
class Source:
    """Where a page came from (PDF pages only)."""

    pdf: str
    index: int  # 0-based page index in the PDF
    scale: float  # pixels per PDF point of the rendered image
    has_text: bool  # the PDF page already carries real text (no text layer needed)
    scan: bool  # the page is one big image


@dataclass
class Page:
    name: str
    width: int
    height: int
    lines: list[Line]
    order: list[int]
    pairs: list[tuple[int, int]]  # couplets: (right half, left half)
    assets: list[Asset]
    source: Source | None = None
    entries: list[tuple[int, int]] = field(default_factory=list)  # contents rows: (title, page number)

    def in_order(self) -> list[Line]:
        return [self.lines[i] for i in self.order]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for line in d["lines"]:
            line["role"] = str(line["role"])
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Page:
        return cls(
            name=d["name"],
            width=d["width"],
            height=d["height"],
            lines=[Line(**{**x, "box": tuple(x["box"]), "role": Role(x["role"])}) for x in d["lines"]],
            order=list(d["order"]),
            pairs=[tuple(p) for p in d["pairs"]],  # type: ignore[misc]
            assets=[Asset(**{**a, "box": tuple(a["box"])}) for a in d["assets"]],
            source=Source(**d["source"]) if d.get("source") else None,
            entries=[tuple(e) for e in d.get("entries", [])],  # type: ignore[misc]
        )
