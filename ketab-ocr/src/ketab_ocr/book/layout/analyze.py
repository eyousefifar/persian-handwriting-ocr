"""Page image in, structured page out.

1. lines      the line finder boxes every text line
2. regions    the layout detector finds pictures, tables, formulas, ornaments and text regions
3. text       Ketab OCR reads every line; lines it reads as English go to the English reader too
4. layout     rules + the detector's regions give roles, reading order and paragraph starts; the footnote separator
              rule and the watermark test adjust roles; the couplet model pairs the halves of verse lines
5. assets     picture/table crops, table cells (the table model's grid filled with our lines), captions linked to
              their picture; a picture made mostly of text
              lines (a chart of labelled boxes) keeps its lines as text, and one that covers the whole page is no
              picture at all (a scanned page the detector took for a photo)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..geometry import Box, area, contains_center, line_height
from ..lines.detect import Detections, Models, detect
from ..models.couplets import CoupletModel
from ..models.layout_detector import Region
from ..models.tables import TableModel
from ..page import Line, Page, Source
from ..roles import Role
from . import rules
from .assets import (
    ASSET_MIN_SCORE,
    WHOLE_PAGE,
    asset_crop_box,
    covered_by_text,
    find_assets,
    link_captions,
    tables_seen_as_pictures,
    text_pictures,
)
from .footnotes import apply_separator_rule

FIGURE_LABELS = {"picture"}  # regions text runs beside
CODE_LINE = re.compile(r"^[\x20-\x7e“”’‘]*[=()\[\]{}:;#\"'][\x20-\x7e“”’‘]*$")  # ASCII with a code symbol
STATEMENT = re.compile(  # unmistakable program statements: assignment, import, definition, return, C-style end
    r"^[\x20-\x7e“”’‘]*(\w\s*[-+*/%]?=\s*\S|^\s*(import|from|def|class|return|#include|public|private)\b|;\s*$)"
    r"[\x20-\x7e“”’‘]*$"
)
NEVER_VERSE = {Role.CODE, Role.TABLE, Role.FIGURE_TEXT, Role.PAGE_NUMBER}
# layout detector label -> role hint for the rules
REGION_ROLE = {
    "text": Role.BODY,
    "list_item": Role.BODY,
    "formula": Role.BODY,
    "code": Role.CODE,
    "section_header": Role.HEADING,
    "title": Role.HEADING,
    "page_header": Role.HEADER,
    "page_footer": Role.PAGE_NUMBER,
    "footnote": Role.FOOTNOTE,
    "caption": Role.CAPTION,
    "table": Role.TABLE,
    "picture": Role.FIGURE_TEXT,
}
WATERMARK_INK = (205, 235)  # faint grey print: on the hand-checked pages no real line falls in this band
DIGITS = "[0-9۰-۹٠-٩]+"
PAGE_OF = re.compile(  # 'صفحه ۵۰ از ۱۱۱', 'Page 3 of 9', '۵۰ از ۱۱۱': a page number, wherever the detector put it
    rf"^[\s\-–—]*(?:(?:صفحه|page)\s*{DIGITS}(?:\s*(?:از|of|/)\s*{DIGITS})?|{DIGITS}\s*(?:از|of)\s*{DIGITS})[\s\-–—]*$",
    re.IGNORECASE,
)


@dataclass
class AnalyzedPage:
    page: Page
    crops: dict[str, Image.Image]  # asset file name -> image


def analyze_page(models: Models, name: str, image: Image.Image, source: Source | None = None) -> AnalyzedPage:
    gray = image.convert("L")
    result = build_page(name, gray, detect(models, gray), models.couplets, source, models.tables)
    if image.mode != "L":  # pictures keep the page's colours
        colour = image.convert("RGB")
        result.crops = {a.file: colour.crop(asset_crop_box(a.box, image.size)) for a in result.page.assets}
    return result


def build_page(
    name: str,
    gray: Image.Image,
    det: Detections,
    couplets: CoupletModel,
    source: Source | None = None,
    tables: TableModel | None = None,
) -> AnalyzedPage:
    """Layout, assets and captions from the detections."""
    width, height = gray.size
    texty = text_pictures(det.regions, det.boxes, det.texts)
    tabular = tables_seen_as_pictures(det.regions, det.boxes, det.texts) | covered_by_text(
        det.regions, det.boxes, det.texts, np.asarray(gray)
    )
    regions = [
        r
        for r in det.regions
        if not (id(r) in texty and area(r.box) >= WHOLE_PAGE * width * height) and id(r) not in tabular
    ]
    layout = structure(det.boxes, det.texts, regions, np.asarray(gray), couplets)
    roles = _page_numbers(layout.roles, det.texts)
    lines = [
        Line(
            box=tuple(round(v) for v in b),  # type: ignore[arg-type]
            text=t,
            visual=v,
            role=r,
            start=i in layout.starts,
            reader="english" if i in det.english else "ketab",
        )
        for i, (b, t, v, r) in enumerate(zip(det.boxes, det.texts, det.visuals, roles))
    ]
    assets, crops = find_assets(name, gray, regions, det.boxes, det.texts, texty, tables)
    link_captions(assets, lines, height)
    page = Page(
        name=name,
        width=width,
        height=height,
        lines=lines,
        order=layout.order,
        pairs=layout.pairs,
        entries=layout.entries,
        assets=assets,
        source=source,
    )
    return AnalyzedPage(page, crops)


@dataclass
class PageStructure:
    roles: list[Role]
    order: list[int]  # reading order of all lines (line indices)
    starts: set[int]  # lines that start a paragraph
    pairs: list[tuple[int, int]]  # couplet halves (right, left)
    entries: list[tuple[int, int]]  # contents rows (title, page number)


def structure(
    boxes: list[Box], texts: list[str], regions: list[Region], gray: np.ndarray, couplets: CoupletModel
) -> PageStructure:
    """Roles, reading order, paragraph starts and couplets from the lines, their text and the detector's regions."""
    height, width = gray.shape
    hints = {i: _hint(b, regions) for i, b in enumerate(boxes)}
    figures = [r.box for r in regions if r.label in FIGURE_LABELS and r.score >= ASSET_MIN_SCORE]
    base = rules.layout(boxes, texts, width, height, hints, figures)
    roles = [base.roles.get(i, Role.BODY) for i in range(len(boxes))]
    if boxes:
        assets = [r.box for r in regions if r.label in ("table", "picture") and r.score >= ASSET_MIN_SCORE]
        for ids in rules.split_spread(boxes, width, height) or [list(range(len(boxes)))]:  # each page on its own
            found = apply_separator_rule(
                {k: roles[i] for k, i in enumerate(ids)}, [boxes[i] for i in ids], gray, assets
            )
            for k, i in enumerate(ids):
                roles[i] = found[k]
        roles = _drop_watermarks(roles, boxes, gray)
        _extend_code(roles, boxes, texts)
    pairs = _couplets(couplets.pairs(boxes, texts, width, height, regions, base), roles, base, texts)
    for a, b in pairs:
        roles[a] = roles[b] = Role.POETRY
    order = _pairs_in_order(base.order, [(a, b) for a, b in pairs if _rtl(texts[a]) and _rtl(texts[b])])
    return PageStructure(roles=roles, order=order, starts=set(base.starts), pairs=pairs, entries=base.entries)


def _rtl(text: str | None) -> bool:
    """More Persian or Arabic letters than Latin ones: a line read right to left."""
    t = text or ""
    return len(re.findall(r"[\u0600-\u06FF]", t)) > len(re.findall(r"[A-Za-z]", t))


def _pairs_in_order(order: list[int], pairs: list[tuple[int, int]]) -> list[int]:
    """The reading order with each couplet as right half then left half, where the first of the two stood. The order
    comes from the geometric rules, which may have missed a couplet the model found (a mark between the halves, a
    left half set a little higher): those halves were ordered as two separate lines, the left one possibly first.
    Only right-to-left pairs are passed in: Latin side-by-side lines (answer options) keep the rules' order."""
    out = list(order)
    for right, left in pairs:
        if right not in out or left not in out:
            continue
        at = min(out.index(right), out.index(left))
        out = [i for i in out if i not in (right, left)]
        out[at:at] = [right, left]
    return out


def _extend_code(roles: list[Role], boxes: list[Box], texts: list[str]) -> None:
    """Code the detector missed: two or more stacked statements ('x = 1', 'import os', 'return y;') are a code block,
    and a line that reads like a program line (Latin letters and code symbols only) right above or below a code line
    is code too, since the detector's code box often stops a line short."""
    h = line_height(boxes)

    def stacked(i: int, j: int) -> bool:
        b, c = boxes[i], boxes[j]
        return min(b[2], c[2]) - max(b[0], c[0]) > 0 and max(b[1] - c[3], c[1] - b[3]) < 0.8 * h

    statements = [
        i
        for i, r in enumerate(roles)
        if r in (Role.BODY, Role.FOOTNOTE, Role.CAPTION) and STATEMENT.match(texts[i] or "")
    ]
    for i in statements:
        if any(stacked(i, j) for j in statements if j != i):
            roles[i] = Role.CODE
    grew = True
    while grew:
        grew = False
        code = [i for i, r in enumerate(roles) if r == Role.CODE]
        for i, r in enumerate(roles):
            if r in (Role.CODE, Role.HEADING, Role.PAGE_NUMBER, Role.HEADER) or not CODE_LINE.match(texts[i] or ""):
                continue
            if any(stacked(i, j) for j in code):
                roles[i] = Role.CODE
                grew = True


def _couplets(
    found: list[tuple[int, int]], roles: list[Role], base: rules.Layout, texts: list[str]
) -> list[tuple[int, int]]:
    """The model's couplets, minus lines that can't be verse (code, table cells, contents rows), and none at all when
    the paired rows don't rhyme (two prose columns, a word list, 'name: value' credits)."""
    in_entry = {i for e in base.entries for i in e}
    pairs = [p for p in found if not any(roles[i] in NEVER_VERSE or i in in_entry for i in p)]
    return [] if rules.is_verse(pairs, texts) is False else pairs


def _hint(box: Box, regions: list[Region]) -> Role:
    hits = [r for r in regions if contains_center(r.box, box)]
    if not hits:
        return Role.BODY
    return REGION_ROLE.get(min(hits, key=lambda r: area(r.box)).label, Role.OTHER)


def _drop_watermarks(roles: list[Role], boxes: list[Box], gray: np.ndarray) -> list[Role]:
    """Faint repeated watermark text (light grey) on a page that also has dark text is not part of the book."""
    ink = [
        float(np.percentile(gray[int(b[1]) : int(b[3]), int(b[0]) : int(b[2])], 3))
        if b[3] > b[1] and b[2] > b[0]
        else 255.0
        for b in boxes
    ]
    if min(ink) >= 150:
        return roles
    lo, hi = WATERMARK_INK
    return [Role.OTHER if lo < v < hi else r for r, v in zip(roles, ink)]


def _page_numbers(roles: list[Role], texts: list[str]) -> list[Role]:
    """'صفحه N از M' is a page number wherever it sits."""
    return [Role.PAGE_NUMBER if PAGE_OF.match(t or "") else r for r, t in zip(roles, texts)]
