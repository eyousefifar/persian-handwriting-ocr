"""Book-level role fixes: what one page can't tell but the whole book can (a header repeated on many pages, the
book's footnote style, a verse book's section titles, a scanner's stamp, numbered sections)."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from difflib import SequenceMatcher

from ..page import Line, Page
from ..roles import Role

PERSIAN_LETTER = "[ء-يپچژکگی]"
NUMBER_LINE = re.compile(r"^[\W_ـ=\-–—]*[0-9۰-۹٠-٩]{1,4}[\W_ـ=\-–—]*$")
SECTION_NUMBER = re.compile(r"^[\W_ـ\-–—]*([0-9۰-۹٠-٩]{1,3})[\W_ـ\-–—]*$")
ENGLISH_NOTE = re.compile(r"^[A-Za-z\"'”“(].*[-–—]\s*[0-9۰-۹٠-٩.]{1,4}\s*$|^\s*[0-9۰-۹٠-٩]{1,4}\s*[-–—]\s*[A-Za-z]")
# who made this copy: scanner, publisher, translator, editor... and web addresses. Never a heading.
CREDIT = re.compile(
    r"^\W*(scanned\s+by|اسکن|ناشر|انتشارات|نشر\s|ترجمه|ترجمهٔ|مترجم|گردآوری|تألیف|تالیف|نوشته|نوشتهٔ|ویراستار|ویرایش|"
    r"به\s*کوشش|حروفچینی|صفحه\s*آرایی|طراح|لیتوگرافی|شابک|تیراژ|چاپ\s*(اول|دوم|سوم|:))",
    re.IGNORECASE,
)
DIGIT = re.compile("[0-9۰-۹٠-٩]")
DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
WEB = re.compile(r"www\.|https?://|\.(com|ir|org|net)\b|@\w", re.IGNORECASE)
# letters that differ only by their dots look alike to the reader: the same running header misread on different
# pages keeps its dotless skeleton
SKELETON = str.maketrans(
    {
        **dict.fromkeys("بپتثنیيئى", "ٮ"),
        **dict.fromkeys("جچحخ", "ح"),
        **dict.fromkeys("دذ", "د"),
        **dict.fromkeys("رزژ", "ر"),
        **dict.fromkeys("سش", "س"),
        **dict.fromkeys("صض", "ص"),
        **dict.fromkeys("طظ", "ط"),
        **dict.fromkeys("عغ", "ع"),
        **dict.fromkeys("فق", "ف"),
        **dict.fromkeys("کكگ", "ک"),
        **dict.fromkeys("آأإ", "ا"),
    }
)


def letters_key(text: str) -> str:
    """Text without digits, spaces and punctuation: the same running header on two pages gives the same key."""
    return re.sub(r"[0-9۰-۹٠-٩\s\W]", "", text or "")


def fix_book(pages: Sequence[Page]) -> None:
    fix_roles(pages)
    mark_credits(pages)
    mark_running_headers(pages)
    mark_section_numbers(pages)
    for p in pages:
        p.pairs = [(a, b) for a, b in p.pairs if p.lines[a].role == Role.POETRY and p.lines[b].role == Role.POETRY]


def fix_roles(pages: Sequence[Page]) -> Counter:
    """(1) a short number-only line at the very top or bottom of a page is the page number (decorated numbers such as
    '= 25' were taken for footnotes); (2) in books whose footnotes are 'English term - number', such lines in the lower
    part of a page are footnotes even when the page layout called them body or poetry (notes in two columns); (3) a
    poetry line holding Latin letters or mostly digits is not verse; (4) in a verse book, a short Persian line between
    couplets is a section title (or a running header when it repeats at the top of pages)."""
    changed: Counter = Counter()
    lines = [line for p in pages for line in p.lines]
    verse_book = sum(line.role == Role.POETRY for line in lines) >= 0.5 * max(1, len(lines))
    top_keys = Counter(k for p in pages for k in {letters_key(x.text) for x in p.lines if x.box[1] / p.height < 0.16})
    english_notes = sum(ENGLISH_NOTE.search(x.text) is not None for x in lines if x.role == Role.FOOTNOTE) >= 3
    for p in pages:
        in_entry = {i for e in p.entries for i in e}
        for i, line in enumerate(p.lines):
            if i in in_entry:
                continue
            t = line.text.strip()
            y0, y1 = line.box[1] / p.height, line.box[3] / p.height
            if (
                line.role in (Role.FOOTNOTE, Role.BODY, Role.OTHER, Role.CAPTION, Role.HEADING)
                and NUMBER_LINE.match(t)
                and (y1 > 0.88 or y0 < 0.08)
            ):
                line.role = Role.PAGE_NUMBER
                changed["page number"] += 1
            elif (
                english_notes
                and line.role in (Role.BODY, Role.POETRY, Role.OTHER)
                and y0 > 0.6
                and ENGLISH_NOTE.search(t)
            ):
                line.role = Role.FOOTNOTE
                changed["footnote"] += 1
            elif line.role == Role.POETRY and (re.search("[A-Za-z]", t) or _digit_share(t) >= 0.3):
                line.role = Role.BODY
                changed["not verse"] += 1
        if verse_book:
            for i, line in enumerate(p.lines):
                t = line.text.strip()
                narrow = (line.box[2] - line.box[0]) / p.width < 0.45
                if (
                    line.role == Role.BODY
                    and i not in in_entry
                    and len(re.findall(PERSIAN_LETTER, t)) >= 3
                    and "*" not in t
                    and narrow
                    and len(t) < 60
                ):
                    if top_keys[letters_key(t)] >= 3 and line.box[1] / p.height < 0.16:
                        line.role = Role.HEADER
                        changed["header"] += 1
                    else:
                        line.role = Role.HEADING
                        changed["section title"] += 1
    return changed


def is_credit(text: str) -> bool:
    t = text.strip()
    return len(t) < 60 and (CREDIT.match(t) is not None or WEB.search(t) is not None)


def mark_credits(pages: Sequence[Page]) -> int:
    """Credit lines (scanned by, publisher, translator, a web address) are never headings. One that repeats on
    several pages is a scanner's stamp or a site's watermark, not part of the book: it is dropped, with any heading
    or picture text stuck to it (the rest of the stamp)."""
    repeats = Counter(k for p in pages for k in {letters_key(x.text) for x in p.lines if is_credit(x.text)})
    changed = 0
    for p in pages:
        for line in p.lines:
            if not is_credit(line.text) or line.role in (Role.HEADER, Role.PAGE_NUMBER, Role.OTHER):
                continue
            if repeats[letters_key(line.text)] >= 2:
                line.role = Role.OTHER
                changed += 1
                for other in p.lines:
                    if other.role in (Role.HEADING, Role.FIGURE_TEXT) and _touches(other, line):
                        other.role = Role.OTHER
                        changed += 1
            elif line.role == Role.HEADING:
                line.role = Role.BODY
                line.start = True
                changed += 1
    return changed


def mark_running_headers(pages: Sequence[Page], min_pages: int = 3) -> int:
    """Short lines in the top or bottom band of the page that repeat, give or take misread dots, on >= min_pages
    pages are running headers or footers ('12 / Author', the chapter title). Page numbers are ignored when comparing.
    A repeated title is a header when the layout already called some of its copies one, or when it hardly ever
    appears away from the page edges (a numbered heading such as 'Poem 12' turns up everywhere on the page)."""
    clusters: list[_Cluster] = []
    away: list[str] = []  # short lines inside the page
    for k, p in enumerate(pages):
        top, bottom, h = _edge_rows(p)
        in_entry = {i for e in p.entries for i in e}
        for i, line in enumerate(p.lines):
            key = letters_key(line.text).translate(SKELETON)
            if len(key) < 2 or len(line.text) > 60 or line.box[2] - line.box[0] > 0.6 * p.width or i in in_entry:
                continue
            # running heads are set small: a chapter title opening the page is taller than the text
            if id(line) not in top | bottom or line.box[3] - line.box[1] > 1.4 * h:
                away.append(key)
            elif line.role != Role.POETRY:
                cluster = next((c for c in clusters if c.matches(key)), None)
                if cluster is None:
                    clusters.append(cluster := _Cluster(key))
                cluster.lines.append(line)
                cluster.pages.append(k)
    changed = 0
    for c in clusters:
        if len(set(c.pages)) < min_pages:
            continue
        if any(x.role == Role.HEADER for x in c.lines) or 3 * sum(map(c.matches, away)) < len(c.lines):
            for n, x in enumerate(c.lines):
                # the chapter title on the chapter's first page comes before the headers that repeat it, and
                # carries no page number
                opens_chapter = (
                    n == 0 and x.role == Role.HEADING and c.pages[1] > c.pages[0] and not DIGIT.search(x.text)
                )
                if x.role in (Role.BODY, Role.HEADING, Role.OTHER, Role.CAPTION) and not opens_chapter:
                    x.role = Role.HEADER
                    changed += 1
    return changed


class _Cluster:
    """Lines that read alike once dots are ignored."""

    def __init__(self, skeleton: str) -> None:
        self.skeleton = skeleton
        self.lines: list[Line] = []
        self.pages: list[int] = []  # page index of each line

    def matches(self, key: str) -> bool:
        m = SequenceMatcher(None, key, self.skeleton)
        return m.real_quick_ratio() >= 0.75 and m.ratio() >= 0.75


def mark_section_numbers(pages: Sequence[Page]) -> int:
    """Sections that open with a bare number on its own line ('1', '2', ... with space around, inside the page) are
    headings, once the book shows such numbers going up. Page numbers, list items and contents rows don't qualify:
    they sit at the page edge, run on into text, or have their own role."""
    found: list[tuple[int, Line]] = []
    for p in pages:
        in_entry = {i for e in p.entries for i in e}
        _, bottom, _ = _edge_rows(p)
        heights = sorted(x.box[3] - x.box[1] for x in p.lines if x.role == Role.BODY) or [1]
        h = heights[len(heights) // 2]
        for i, line in enumerate(p.lines):
            m = SECTION_NUMBER.match(line.text)
            if (
                m
                and i not in in_entry
                and id(line) not in bottom
                and line.role in (Role.BODY, Role.HEADING)
                and line.box[2] - line.box[0] < 3 * h
                and _set_apart(p, line, h)
            ):
                found.append((int(m.group(1).translate(DIGITS)), line))
    rising = sum(b > a for (a, _), (b, _) in zip(found, found[1:]))
    if len(found) < 2 or rising < 0.5 * (len(found) - 1):
        return 0
    for _, line in found:
        line.role = Role.HEADING
        line.start = True
    return len(found)


def _edge_rows(p: Page) -> tuple[set[int], set[int], float]:
    """ids of the lines with no text above them, and of those with no text below them, in their own column (where
    running headers, footers and page numbers sit: measured from the text, since scans have wide, uneven margins and
    the two pages of a spread start at different heights); and the typical line height."""
    if not p.lines:
        return set(), set(), 1.0
    heights = sorted(x.box[3] - x.box[1] for x in p.lines)
    h = heights[len(heights) // 2]

    def over(a: Line, b: Line) -> bool:  # b is above a, in the same column
        overlap = min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])
        return overlap > 0 and b.box[3] <= a.box[1] + 0.3 * h

    first = {id(a) for a in p.lines if not any(over(a, b) for b in p.lines if b is not a)}
    last = {id(b) for b in p.lines if not any(over(a, b) for a in p.lines if a is not b)}
    return first, last, h


def _set_apart(p: Page, line: Line, h: float) -> bool:
    """No running text right above or below the line (within half a line height); a heading next to it is fine."""
    for other in p.lines:
        if other is line or other.role not in (Role.BODY, Role.POETRY, Role.FOOTNOTE):
            continue
        overlap = min(line.box[2], other.box[2]) - max(line.box[0], other.box[0])
        gap = max(other.box[1] - line.box[3], line.box[1] - other.box[3])
        if overlap > -2 * h and gap < 0.5 * h:
            return False
    return True


def _touches(a: Line, b: Line) -> bool:
    h = max(a.box[3] - a.box[1], b.box[3] - b.box[1])
    overlap = min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])
    gap = max(a.box[1] - b.box[3], b.box[1] - a.box[3])
    return overlap > 0 and gap < 0.5 * h


def _digit_share(text: str) -> float:
    return len(re.findall("[0-9۰-۹٠-٩]", text)) / max(1, len(text.replace(" ", "")))
