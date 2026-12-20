"""Page layout rules on top of the found lines: split two-page spreads, give each line a role, order the lines, mark
paragraph starts and couplets.

Lines come from the line finder, so no text is ever dropped here. The layout detector's regions arrive as per-line
role hints; where a hint exists (heading, header, footnote, caption, table, text inside a figure) it wins over the
geometric rules. Right-to-left throughout: columns right to left, a spread's right page first, a couplet's right
half first.

On the 120 hand-checked pages, these rules with the detector's hints get roles right for 91.4% of lines and 93.0% of
reading-order steps.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..geometry import line_height
from ..roles import Role

Boxes = Sequence[Sequence[float]]
HINTED = {Role.HEADING, Role.HEADER, Role.FOOTNOTE, Role.CAPTION, Role.TABLE, Role.FIGURE_TEXT, Role.CODE}
FLOWING = (Role.BODY, Role.HEADING, Role.POETRY, Role.CAPTION, Role.CODE)
DIGITS_ONLY = re.compile(r"^[\s\-–—()\[\]۰-۹٠-٩0-9.:/]+$")
LEADER_NUMBER = re.compile(r"^[\s.…·ـ_\-]*[0-9۰-۹٠-٩]{1,4}[\s.…·ـ_\-]*$")  # "۴۳......": a contents page number
LEADER = re.compile(r"^[\s.…·ـ_\-]*$")
PERSIAN_LETTER = re.compile("[ء-يپچژکگیۀ]")
FOLD = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه", "أ": "ا", "إ": "ا", "آ": "ا"})


@dataclass
class Layout:
    order: list[int] = field(default_factory=list)
    roles: dict[int, Role] = field(default_factory=dict)
    starts: set[int] = field(default_factory=set)
    pairs: list[tuple[int, int]] = field(default_factory=list)  # couplets: (right half, left half)
    entries: list[tuple[int, int]] = field(default_factory=list)  # contents rows: (title, page number)
    spread: bool = False


def layout(
    boxes: Boxes,
    texts: Sequence[str],
    width: float,
    height: float,
    hints: Mapping[int, Role] | None = None,
    figures: Boxes = (),
) -> Layout:
    """``hints``: per-line roles from the layout detector (``None`` = rules only); ``figures``: picture and table
    boxes, which narrow the lines that run beside them."""
    out = Layout()
    if not boxes:
        return out
    hm = line_height(boxes)
    spread = split_spread(boxes, width, height)
    out.spread = spread is not None
    for ids in spread or [list(range(len(boxes)))]:
        part = _page(ids, boxes, texts, hm, hints, figures)
        out.order += part.order
        out.roles.update(part.roles)
        out.starts |= part.starts
        out.pairs += part.pairs
        out.entries += part.entries
    return out


def split_spread(boxes: Boxes, width: float, height: float) -> tuple[list[int], list[int]] | None:
    """A landscape scan of two pages: the widest empty vertical band near the middle.

    Returns (right page ids, left page ids), or None for a single page."""
    if width < 1.1 * height or len(boxes) < 6:
        return None
    cover = np.zeros(int(width) + 1, int)
    cy = [(b[1] + b[3]) / 2 for b in boxes]
    y_lo, y_hi = np.percentile(cy, 5), np.percentile(cy, 95)
    for b, c in zip(boxes, cy):
        # a line spanning both pages would be a merge error; lines in the top/bottom margins (a site's watermark, a
        # running title set across the gutter) say nothing about the gutter: only body lines count
        if b[2] - b[0] < 0.6 * width and y_lo <= c <= y_hi:
            cover[int(b[0]) : int(b[2]) + 1] += 1
    allowed = max(1, int(0.04 * len(boxes)))  # a speck or a stray mark may cross the gutter
    best_run, gutter, run = 0, None, 0
    for x in range(int(0.35 * width), int(0.65 * width)):
        run = run + 1 if cover[x] <= allowed else 0
        if run > best_run:
            best_run, gutter = run, x - run // 2
    if gutter is None or best_run < 0.01 * width:
        return None
    right = [i for i, b in enumerate(boxes) if (b[0] + b[2]) / 2 >= gutter]
    return right, [i for i, b in enumerate(boxes) if (b[0] + b[2]) / 2 < gutter]


def is_verse(pairs: Sequence[tuple[int, int]], texts: Sequence[str]) -> bool | None:
    """Do these side-by-side rows rhyme like Persian verse?

    Geometry alone can't tell a couplet (two half-lines on one row) from two prose columns or a two-page spread. Verse
    rhymes: the halves of a masnavi couplet end alike, and in a ghazal or qasida every second half ends alike; prose
    line ends fall anywhere in a sentence. On the hand-checked pages 67-100% of real couplets rhyme, against 0-17% of
    prose rows. Returns None when there is too little text to judge.
    """
    both = [(_ending(texts[a], 1), _ending(texts[b], 1)) for a, b in pairs]
    both = [(x, y) for x, y in both if x and y]
    if len(both) < 3:
        return None
    if sum(x == y for x, y in both) >= 0.5 * len(both):  # masnavi: each couplet rhymes in itself
        return True
    ends = [e for e in (_ending(texts[b], 2) for _, b in pairs) if e]
    return len(ends) >= 4 and Counter(ends).most_common(1)[0][1] >= 0.6 * len(ends)  # ghazal: one rhyme throughout


def rows(ids: Sequence[int], boxes: Boxes, hm: float) -> list[list[int]]:
    """Lines grouped into rows (centres within half a line height), top to bottom."""
    out: list[tuple[float, list[int]]] = []
    for i in sorted(ids, key=lambda i: (boxes[i][1] + boxes[i][3]) / 2):
        cy = (boxes[i][1] + boxes[i][3]) / 2
        if out and abs(cy - out[-1][0]) < 0.5 * hm:
            out[-1][1].append(i)
        else:
            out.append((cy, [i]))
    return [m for _, m in out]


def columns(ids: Sequence[int], boxes: Boxes, hm: float) -> list[list[int]]:
    """Lines grouped into columns by horizontal overlap, right to left."""
    groups: list[dict] = []
    for i in sorted(ids, key=lambda i: boxes[i][0]):
        if groups and boxes[i][0] <= groups[-1]["x1"] - 0.4 * hm:
            groups[-1]["ids"].append(i)
            groups[-1]["x1"] = max(groups[-1]["x1"], boxes[i][2])
        else:
            groups.append({"x1": boxes[i][2], "ids": [i]})
    return [g["ids"] for g in sorted(groups, key=lambda g: -g["x1"])]


def _ending(text: str, n: int) -> str | None:
    letters = "".join(PERSIAN_LETTER.findall((text or "").translate(FOLD)))
    return letters[-n:] if len(letters) >= n else None


def _couplet_rows(ids: Sequence[int], boxes: Boxes, hm: float) -> list[tuple[int, int]]:
    """Rows of exactly two boxes with a gap between them, the gaps lined up over >= 2 rows -> (right, left) pairs."""
    candidates = []
    for row in rows(ids, boxes, hm):
        if len(row) == 2:
            a, b = sorted(row, key=lambda i: -boxes[i][2])
            if boxes[a][0] - boxes[b][2] > 0.8 * hm:
                candidates.append((a, b, (boxes[a][0] + boxes[b][2]) / 2))
    if len(candidates) < 2:
        return []
    mid = np.median([g for *_, g in candidates])
    span = max(boxes[a][2] for a, *_ in candidates) - min(boxes[b][0] for _, b, _ in candidates)
    return [(a, b) for a, b, g in candidates if abs(g - mid) < 0.08 * span]


def contents_rows(ids: Sequence[int], boxes: Boxes, texts: Sequence[str], hm: float) -> list[tuple[int, int]]:
    """Rows of a contents page: a title on the right and its page number on the left, often joined by a dotted leader
    (which the line finder may box on its own). Needs >= 3 such rows: one alone may be a table row or a couplet.
    -> [(title, page number)]"""
    found = []
    for row in rows(ids, boxes, hm):
        row = [i for i in sorted(row, key=lambda i: -boxes[i][2]) if not LEADER.match(texts[i] or "")]
        if len(row) == 2:
            title, number = row
            if LEADER_NUMBER.match(texts[number] or "") and len(PERSIAN_LETTER.findall(texts[title] or "")) >= 2:
                found.append((title, number))
    return found if len(found) >= 3 else []


def _page(
    ids: list[int], boxes: Boxes, texts: Sequence[str], hm: float, hints: Mapping[int, Role] | None, figures: Boxes
) -> Layout:
    out = Layout()
    if not ids:
        return out
    roles, starts = out.roles, out.starts
    top, bottom = min(boxes[i][1] for i in ids), max(boxes[i][3] for i in ids)
    span = max(1.0, bottom - top)
    by_y = sorted(ids, key=lambda i: boxes[i][1])
    gaps = [boxes[b][1] - boxes[a][1] for a, b in zip(by_y, by_y[1:]) if 0 < boxes[b][1] - boxes[a][1] < 3 * hm]
    step = float(np.median(gaps or [1.5 * hm]))

    # contents rows: the title and its page number are one entry, read together
    out.entries = contents_rows(ids, boxes, texts, hm)
    for title, number in out.entries:
        roles[title] = roles[number] = Role.BODY
        starts.add(title)

    # page numbers: digits only, at the top or bottom edge of the text area
    for i in ids:
        if i in roles:
            continue
        t = (texts[i] or "").strip()
        at_edge = boxes[i][1] - top < 0.06 * span or bottom - boxes[i][3] < 0.06 * span
        if at_edge and (
            (t and DIGITS_ONLY.match(t) and len(t) <= 6) or (not t and boxes[i][2] - boxes[i][0] < 2.5 * hm)
        ):
            roles[i] = Role.PAGE_NUMBER

    # the detector's roles win over the rules below
    for k, i in enumerate(by_y):
        hint = hints.get(i) if hints else None
        if hint in HINTED and i not in roles:
            roles[i] = hint
            prev = by_y[k - 1] if k else None
            opens_block = prev is None or roles.get(prev) != hint or boxes[i][1] - boxes[prev][3] > 0.8 * hm
            # a program line stands on its own; a heading, note or caption starts where its block starts
            if hint == Role.CODE or (hint in (Role.HEADING, Role.FOOTNOTE, Role.CAPTION) and opens_block):
                starts.add(i)
    rest = [i for i in by_y if i not in roles]

    if hints is None:
        _rule_header_and_footnotes(rest, boxes, roles, starts, top, span, step, hm)
        rest = [i for i in rest if i not in roles]

    # couplets: rows of two that rhyme
    pairs = _couplet_rows(rest, boxes, hm)
    if is_verse(pairs, texts) is False:
        pairs = []
    for a, b in pairs:
        roles[a] = roles[b] = Role.POETRY
        starts.add(a)
    out.pairs = pairs
    rest = [i for i in rest if i not in roles]

    for col in columns(rest, boxes, hm):
        _column_roles(col, boxes, roles, starts, step, hm, figures, rules_only=hints is None)

    out.order = _order(ids, boxes, texts, roles, [*pairs, *out.entries], hm)
    return out


def _rule_header_and_footnotes(rest, boxes, roles, starts, top, span, step, hm) -> None:
    """Without a detector: a top row set apart by a gap is a running header; a bottom block in smaller type after a
    gap is footnotes."""
    if len(rest) > 3:
        first = rest[0]
        nxt = next((j for j in rest if boxes[j][1] > boxes[first][3] + 0.2 * hm), None)
        if nxt is not None and boxes[nxt][1] - boxes[first][1] > 1.6 * step and boxes[first][1] - top < 0.08 * span:
            for j in rest:
                if boxes[j][1] < boxes[nxt][1] - 0.3 * hm:
                    roles[j] = Role.HEADER
    rest = [i for i in rest if i not in roles]
    if len(rest) > 4:
        body_h = np.median([boxes[i][3] - boxes[i][1] for i in rest])
        for k in range(len(rest) - 1, 0, -1):
            a, b = rest[k - 1], rest[k]
            if boxes[b][1] - boxes[a][1] > 1.35 * step:
                tail = rest[k:]
                if (
                    len(tail) <= 0.4 * len(rest)
                    and np.median([boxes[i][3] - boxes[i][1] for i in tail]) < 0.88 * body_h
                ):
                    roles.update(dict.fromkeys(tail, Role.FOOTNOTE))
                    starts.add(tail[0])
                break


def _column_roles(col, boxes, roles, starts, step, hm, figures, rules_only: bool) -> None:
    """Headings (rules only: centred and set apart, or clearly taller), body, and paragraph starts in one column."""
    x0, x1 = np.percentile([boxes[i][0] for i in col], 10), np.percentile([boxes[i][2] for i in col], 90)
    width = max(1.0, x1 - x0)
    left, right = _text_edges(col, boxes, figures, x0, x1, hm)
    ys = sorted(col, key=lambda i: boxes[i][1])
    if rules_only:
        for k, i in enumerate(ys):
            w = boxes[i][2] - boxes[i][0]
            c = (boxes[i][0] + boxes[i][2]) / 2
            above = boxes[i][1] - boxes[ys[k - 1]][1] if k else 9 * step
            below = boxes[ys[k + 1]][1] - boxes[i][1] if k + 1 < len(ys) else 9 * step
            centred = abs(c - (x0 + x1) / 2) < 0.08 * width and w < 0.75 * width
            taller = boxes[i][3] - boxes[i][1] > 1.4 * hm and w < 0.9 * width
            if (centred and above > 1.3 * step and below > 1.3 * step) or taller:
                roles[i] = Role.HEADING
                starts.add(i)
    for i in col:
        roles.setdefault(i, Role.BODY)
    # a paragraph starts after a short line, or with an indented first line (measured from the edges of the text
    # beside it: a picture in the column narrows the lines next to it, which are neither short nor indented)
    body = [i for i in ys if roles[i] == Role.BODY]
    for p, i in zip(body, body[1:]):
        if 0.8 * hm < right[i] - boxes[i][2] < 0.5 * width or boxes[p][0] - left[p] > 2.0 * hm:
            starts.add(i)
    if body:
        first = body[0]
        k = ys.index(first)
        if (k and roles.get(ys[k - 1]) == Role.HEADING) or 0.8 * hm < right[first] - boxes[first][2] < 0.5 * width:
            starts.add(first)


def _text_edges(col, boxes, figures, x0, x1, hm) -> tuple[dict[int, float], dict[int, float]]:
    """Left and right text edges for each line of a column: the column's edges, or, for lines running beside a
    picture, the edges of the text beside that picture."""
    left, right = dict.fromkeys(col, x0), dict.fromkeys(col, x1)
    for f in figures:
        beside = [i for i in col if boxes[i][1] < f[3] and boxes[i][3] > f[1]]
        on_left = [i for i in beside if f[2] <= boxes[i][0] + 0.5 * hm]  # picture to the left of the line
        on_right = [i for i in beside if f[0] >= boxes[i][2] - 0.5 * hm]
        if len(on_left) >= 2:
            edge = float(np.percentile([boxes[i][0] for i in on_left], 10))
            for i in on_left:
                left[i] = max(left[i], edge)
        if len(on_right) >= 2:
            edge = float(np.percentile([boxes[i][2] for i in on_right], 90))
            for i in on_right:
                right[i] = min(right[i], edge)
    return left, right


NOTE_NUMBER = re.compile(r"^\W{0,2}([0-9۰-۹٠-٩]{1,3})\s*[.)\-:]|^[^.:]{1,40}\.\s*([0-9۰-۹٠-٩]{1,3})\s*:")
TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def _by_note_number(notes: list[int], texts: Sequence[str]) -> list[int]:
    """Numbered notes follow their numbers: notes of names in Latin script are often set left to right, in rows or
    columns. A note is a numbered line plus the unnumbered lines after it. Kept as they are unless every note is
    numbered."""
    groups: list[tuple[int, list[int]]] = []
    for i in notes:
        m = NOTE_NUMBER.match(texts[i] or "")
        if m:
            groups.append((int((m.group(1) or m.group(2)).translate(TO_ASCII)), [i]))
        elif groups:
            groups[-1][1].append(i)
        else:
            return notes
    if len(groups) < 2:
        return notes
    return [i for _, g in sorted(groups, key=lambda g: g[0]) for i in g]


def _order(ids, boxes, texts, roles, pairs, hm) -> list[int]:
    """Header, then columns right to left (the second line of a pair - a couplet's left half, a contents entry's page
    number - right after the first), tables and figure text as blocks where they start, footnotes, page numbers last."""
    left_of = dict(pairs)
    main = [i for i in ids if roles[i] in FLOWING and i not in left_of.values()]
    flow: list[int] = []
    for col in columns(main, boxes, hm):
        for i in sorted(col, key=lambda i: boxes[i][1]):
            flow += [i, left_of[i]] if i in left_of else [i]
    for kind in (Role.TABLE, Role.FIGURE_TEXT):
        block = [i for i in ids if roles[i] == kind]
        if not block:
            continue
        seq = [i for row in rows(block, boxes, hm) for i in sorted(row, key=lambda i: -boxes[i][2])]
        y0 = min(boxes[i][1] for i in block)
        at = next((k for k, i in enumerate(flow) if boxes[i][1] > y0 and roles[i] != Role.CAPTION), len(flow))
        flow[at:at] = seq
    header = sorted((i for i in ids if roles[i] == Role.HEADER), key=lambda i: (boxes[i][1], -boxes[i][2]))
    note_cols = columns([i for i in ids if roles[i] == Role.FOOTNOTE], boxes, hm)  # read column by column, right first
    notes = _by_note_number([i for col in note_cols for i in sorted(col, key=lambda i: boxes[i][1])], texts)
    return header + flow + notes + [i for i in ids if roles[i] == Role.PAGE_NUMBER]
