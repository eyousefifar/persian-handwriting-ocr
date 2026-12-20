"""Pictures, tables, formulas and ornaments: which are real images, which are text, their crops, cells and captions."""

from __future__ import annotations

import re

import cv2
import numpy as np
from PIL import Image

from ..geometry import Box, contains_center, iou, line_height
from ..models.layout_detector import Region
from ..models.tables import TableModel, grid_table, table_cells
from ..page import Asset, Line
from ..roles import Role

ASSET_LABELS = {"picture", "table", "formula", "ornament"}
ASSET_MIN_SCORE = 0.5
# a picture is text when it holds at least TEXT_PICTURE_LINES lines of two or more Persian/Arabic words and those are
# most of its lines: org charts and scanned text are; photos, logos and circuit or graph labels (short Latin tokens,
# numbers) are not. On 376 pictures of 17 test books 7 fire, all real text; at 4 lines covers and comic panels
# would too, and at 7 lines and half, icon junk of infographics gets in.
TEXT_PICTURE_LINES = 8
TEXT_PICTURE_SHARE = 0.6
SNIPPET_LINES = 8  # an image at most this many line heights tall is a snippet, not a page
TEXT_COVER = 0.5  # ...or with line boxes over this much of its area (a line on a photo or a textured background)
TEXT_INK = 0.85  # a "picture" with this much of its ink in lines of words is text (a cut-out paragraph)
BARE_NUMBER = re.compile(r"^[\s\-–—]*[0-9۰-۹٠-٩]+[\s\-–—]*$")  # a lone page number
WHOLE_PAGE = 0.85  # a text picture covering this much of the page is the page itself
WORD = re.compile(r"[\u0621-\u064a\u0671-\u06d3\u06fa-\u06fc]{2,}")
LETTERS = re.compile(r"[^\W\d_]{2,}")  # a word of two letters or more, any script


def text_pictures(regions: list[Region], boxes: list[Box], texts: list[str]) -> set[int]:
    """ids of the picture regions that are made of text lines (see TEXT_PICTURE_LINES)."""
    out = set()
    for r in regions:
        if r.label != "picture" or r.score < ASSET_MIN_SCORE:
            continue
        inside = [i for i, b in enumerate(boxes) if contains_center(r.box, b)]
        wordy = sum(len(WORD.findall(texts[i] or "")) >= 2 for i in inside)
        if wordy >= TEXT_PICTURE_LINES and wordy >= TEXT_PICTURE_SHARE * len(inside):
            out.add(id(r))
    return out


def tables_seen_as_pictures(regions: list[Region], boxes: list[Box], texts: list[str]) -> set[int]:
    """ids of picture regions that are also found as a table and hold TEXT_PICTURE_LINES lines of words (a signed table
    of names): the table is kept, whatever the scores. A chart found both ways (numbers, Latin labels) stays a
    picture."""
    tables = [r for r in regions if r.label == "table" and r.score >= ASSET_MIN_SCORE]
    out = set()
    for r in regions:
        if r.label != "picture" or not any(iou(r.box, t.box) > 0.6 for t in tables):
            continue
        inside = [i for i, b in enumerate(boxes) if contains_center(r.box, b)]
        if sum(len(WORD.findall(texts[i] or "")) >= 2 for i in inside) >= TEXT_PICTURE_LINES:
            out.add(id(r))
    return out


def covered_by_text(regions: list[Region], boxes: list[Box], texts: list[str], gray: np.ndarray) -> set[int]:
    """In an image of a few lines (a paragraph cut out of a page, at most SNIPPET_LINES line heights tall): ids of the
    picture and ornament regions that are text, TEXT_INK of their ink inside line boxes and most of those lines with
    words (any script), or TEXT_COVER of their area under such lines. The layout model calls such an image a picture,
    often with smaller pictures inside it. Pictures too unsure to be kept as an image are left out too, so their lines
    are not dropped as the text of a picture."""
    height, width = gray.shape
    pictures = [r for r in regions if r.label in ("picture", "ornament")]
    if not boxes or not pictures or height > SNIPPET_LINES * line_height(boxes):
        return set()  # a page: its logos, icons and stamps can hold a "line" and keep their ink inside it
    ink = gray <= cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]  # <=: 0 on a black-white image
    in_lines = np.zeros_like(ink)
    for b in boxes:
        in_lines[int(max(0, b[1])) : int(np.ceil(b[3])), int(max(0, b[0])) : int(np.ceil(b[2]))] = True

    def share(r: Region) -> float:
        x0, y0 = int(max(0, r.box[0])), int(max(0, r.box[1]))
        x1, y1 = int(min(width, np.ceil(r.box[2]))), int(min(height, np.ceil(r.box[3])))
        total = int(ink[y0:y1, x0:x1].sum())
        return float((ink[y0:y1, x0:x1] & in_lines[y0:y1, x0:x1]).sum()) / total if total else 0.0

    def cover(r: Region) -> float:  # share of the region's area under line boxes
        x0, y0 = int(max(0, r.box[0])), int(max(0, r.box[1]))
        x1, y1 = int(min(width, np.ceil(r.box[2]))), int(min(height, np.ceil(r.box[3])))
        return float(in_lines[y0:y1, x0:x1].mean()) if y1 > y0 and x1 > x0 else 0.0

    def wordy(r: Region) -> bool:
        inside = [i for i, b in enumerate(boxes) if contains_center(r.box, b)]
        n = sum(bool(LETTERS.search(texts[i] or "")) for i in inside)
        return bool(inside) and n >= TEXT_PICTURE_SHARE * len(inside)

    weak = {id(r) for r in pictures if r.score < ASSET_MIN_SCORE}  # never an image: its lines must not vanish either
    text = [r for r in pictures if (share(r) >= TEXT_INK or cover(r) >= TEXT_COVER) and wordy(r)]
    if not text:
        return weak
    # a smaller picture or ornament inside one that is text, with its ink in lines, is text too (a number, a mark)
    return weak | {
        id(r)
        for r in pictures
        if any(r is t for t in text) or (share(r) >= TEXT_INK and any(_inside(r, t) for t in text))
    }


def _inside(a: Region, b: Region) -> bool:
    return (
        a.box[0] >= b.box[0] - 2 and a.box[1] >= b.box[1] - 2 and a.box[2] <= b.box[2] + 2 and a.box[3] <= b.box[3] + 2
    )


def find_assets(
    name: str,
    gray: Image.Image,
    regions: list[Region],
    boxes: list[Box],
    texts: list[str],
    texty: frozenset[int] | set[int] = frozenset(),
    table_model: TableModel | None = None,
):
    """Crops of pictures, tables, formulas and ornaments. A region found twice (as a table and as a picture) is kept
    once, under its more confident label. ``texty``: ids of the picture regions made of text lines."""
    width, height = gray.size
    kept: list[Region] = []
    for r in sorted(
        (r for r in regions if r.label in ASSET_LABELS and r.score >= ASSET_MIN_SCORE), key=lambda r: -r.score
    ):
        if not any(iou(k.box, r.box) > 0.6 for k in kept):
            kept.append(r)
    assets: list[Asset] = []
    crops: dict[str, Image.Image] = {}
    for r in sorted(kept, key=lambda r: r.box[1]):
        x0, y0, x1, y1 = (int(v) for v in r.box)
        file = f"{name}_{len(assets):02d}_{r.label}.png"
        crops[file] = gray.crop(asset_crop_box((x0, y0, x1, y1), (width, height)))
        asset = Asset(label=r.label, box=(x0, y0, x1, y1), file=file, score=round(r.score, 3), text=id(r) in texty)
        if r.label == "table":
            inside = [i for i, b in enumerate(boxes) if contains_center(asset.box, b)]
            found = None
            if table_model is not None:
                cells = table_model.cells(np.asarray(gray), asset.box)
                found = grid_table(cells, [boxes[i] for i in inside], [texts[i] for i in inside])
            if found is not None:
                asset.cells = found.rows
                asset.spans = [[list(s) for s in row] for row in found.spans]
            else:
                asset.cells = table_cells([boxes[i] for i in inside], [texts[i] for i in inside])
        assets.append(asset)
    return assets, crops


def asset_crop_box(box: Box, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """An asset's box with a 4-pixel margin, inside the page."""
    x0, y0, x1, y1 = (int(v) for v in box)
    return max(0, x0 - 4), max(0, y0 - 4), min(size[0], x1 + 4), min(size[1], y1 + 4)


def link_captions(assets: list[Asset], lines: list[Line], height: int) -> None:
    """Each caption line goes to an asset just above or below it that overlaps it horizontally.

    A book puts the captions of one kind of asset on one side: under every picture, or over every table, or over
    every photo of a product grid. With two or more assets of a kind on the page, the side that gives more captions
    an asset wins (the nearest asset could be the next row's photo); otherwise the nearest asset does.
    """
    # a bare number is never a caption (a page number, or a stray digit of the text the detector boxed as one)
    captions = [
        i for i, line in enumerate(lines) if line.role == Role.CAPTION and not BARE_NUMBER.match(line.text or "")
    ]
    for label in sorted({a.label for a in assets} - {"ornament"}):
        targets = [k for k, a in enumerate(assets) if a.label == label]
        links = _caption_links(captions, targets, assets, lines, height, "near")
        if len(targets) >= 2:
            below = _caption_links(captions, targets, assets, lines, height, "below")
            above = _caption_links(captions, targets, assets, lines, height, "above")
            if len(below) != len(above):
                links = max(below, above, key=len)
        for i, k in links.items():
            assets[k].caption_lines.append(i)
        captions = [i for i in captions if i not in links]
    for a in assets:
        a.caption_lines.sort(key=lambda i: lines[i].box[1])


def _caption_links(captions, targets, assets, lines, height, side: str) -> dict[int, int]:
    """caption line -> asset, looking only below the assets, only above them, or on the nearer side."""
    out: dict[int, int] = {}
    slack = 0.01 * height  # a caption box may touch the asset's edge
    for i in captions:
        b = lines[i].box
        best = None
        for k in targets:
            a = assets[k].box
            under, over = b[1] - a[3], a[1] - b[3]
            gap = {"below": under, "above": over, "near": min(abs(under), abs(over))}[side]
            overlap = min(b[2], a[2]) - max(b[0], a[0])
            if overlap > 0 and -slack < gap < 0.12 * height and (best is None or gap < best[0]):
                best = (gap, k)
        if best:
            out[i] = best[1]
    return out
