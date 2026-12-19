"""Contact sheets for visual QC: every sample next to its label, the label written with a real Persian font.

    >>> contact_sheet.word_sheet(records, bank).save("contact_sheet_words.png")

`records` are the metadata dicts of the JSONL files (``file``, ``id``, ``text``, ``width``).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .fonts import FontBank, FontInfo

LABEL = 15                 # px, label text
GAP = 10                   # px, between cells
MARGIN = 12                # px, around the sheet
BACKGROUND = (225, 225, 225)
INK = (35, 35, 35)


class _Pen:
    """Draws Persian labels with the first curated Naskh face that can draw the text."""

    def __init__(self, bank: FontBank):
        self.bank = bank
        self.fonts: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self.tag = ImageFont.load_default(size=11)

    def text(self, draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, anchor: str = "mm") -> bool:
        if not any(face.renders(text) for face in self.bank.faces):
            return False
        naskh = next((f for f in self.bank.faces if f.category == "naskh" and f.renders(text)), None)
        face: FontInfo = naskh or self.bank.faces_for(text)[0]
        if (face.key, LABEL) not in self.fonts:
            self.fonts[face.key, LABEL] = ImageFont.truetype(str(face.path), LABEL, layout_engine=ImageFont.Layout.RAQM)
        draw.text(xy, text, font=self.fonts[face.key, LABEL], fill=INK, anchor=anchor, direction="rtl", language="fa")
        return True


def _load(root: Path, record: dict) -> Image.Image:
    return Image.open(root / record["file"]).convert("L")


def word_sheet(records: list[dict], bank: FontBank, root: Path, columns: int = 6) -> Image.Image:
    """Words in a grid of 256x64 cells; a long (512 px) word takes two cells. Label and id under each."""
    cell_w, cell_h, row_h = 256, 64, 64 + LABEL + 14
    slots = sum(2 if r["width"] == 512 else 1 for r in records)
    rows = max(1, math.ceil(slots / columns))
    sheet = Image.new("RGB", (2 * MARGIN + columns * cell_w + (columns - 1) * GAP, 2 * MARGIN + rows * row_h), BACKGROUND)
    draw, pen, column, row = ImageDraw.Draw(sheet), _Pen(bank), 0, 0
    for record in records:
        span = 2 if record["width"] == 512 else 1
        if column + span > columns:
            column, row = 0, row + 1
        x, y = MARGIN + column * (cell_w + GAP), MARGIN + row * row_h
        image = _load(root, record)
        sheet.paste(image, (x, y))
        draw.rectangle([x - 1, y - 1, x + image.width, y + image.height], outline=(150, 150, 150))
        draw.text((x + 3, y + 2), record["id"], font=pen.tag, fill=(90, 90, 160))
        shown = pen.text(draw, (x + image.width // 2, y + 64 + LABEL // 2 + 6), record["text"])
        if not shown:                                                # not drawable by any face: say so
            draw.text((x + image.width // 2, y + 64 + 10), "(label needs another font)", font=pen.tag, fill=(160, 40, 40))
        column += span
    return sheet


def line_sheet(records: list[dict], bank: FontBank, root: Path, max_width: int = 1100) -> Image.Image:
    """Lines at their own width (shrunk when longer than `max_width`), label above each, in as many columns
    as it takes to keep the sheet under ~4200 px."""
    widths = [min(r["width"], max_width) for r in records] or [max_width]
    row_h = 48 + LABEL + 14
    columns = max(1, min(4, math.ceil(len(records) * row_h / 4200)))
    sheet = Image.new("RGB", (2 * MARGIN + columns * (max(widths) + GAP), 2 * MARGIN + math.ceil(len(records) / columns) * row_h), BACKGROUND)
    draw, pen = ImageDraw.Draw(sheet), _Pen(bank)
    for i, record in enumerate(records):
        x = MARGIN + (i % columns) * (max(widths) + GAP)
        y = MARGIN + (i // columns) * row_h
        image = _load(root, record)
        if image.width > max_width:
            image = image.resize((max_width, 48), Image.Resampling.LANCZOS)
        draw.text((x + 3, y), record["id"], font=pen.tag, fill=(90, 90, 160))
        pen.text(draw, (x + image.width, y + LABEL // 2 + 2), record["text"], anchor="rm")
        sheet.paste(image, (x, y + LABEL + 4))
        draw.rectangle([x - 1, y + LABEL + 3, x + image.width, y + LABEL + 4 + 48], outline=(150, 150, 150))
    return sheet


def save_sheets(root: Path, bank: FontBank, words: list[dict], lines: list[dict]) -> list[Path]:
    """Write contact_sheet_words.png / contact_sheet_lines.png into `root` for the given records."""
    written = []
    if words:
        path = root / "contact_sheet_words.png"
        word_sheet(words, bank, root).save(path)
        written.append(path)
    if lines:
        path = root / "contact_sheet_lines.png"
        line_sheet(lines, bank, root).save(path)
        written.append(path)
    return written
