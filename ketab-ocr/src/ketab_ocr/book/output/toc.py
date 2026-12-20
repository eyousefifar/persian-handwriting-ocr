"""Table of contents from the headings, nested by chapter words or section numbers."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape

from .render import Heading

PERSIAN_LETTER = re.compile("[ء-يپچژکگی]")
BARE_NUMBER = re.compile(r"[0-9۰-۹٠-٩]{1,3}[.\-]?")
SECTION_NUMBER = re.compile(r"^\s*((?:[0-9۰-۹٠-٩]{1,2}\s*[-–.]\s*){1,4})")
CHAPTER_WORD = re.compile(r"^\s*(باب|فصل|بخش|دفتر|جلد|کتاب)\s")


@dataclass
class TocEntry:
    href: str
    text: str
    level: int  # 1..3


def chunk_file(k: int) -> str:
    return f"p{k:04d}.xhtml"


def table_of_contents(headings: Sequence[Heading], n_chunks: int) -> list[TocEntry]:
    """Short headings only (a long 'heading' is usually a misread line); a list of pages when there are none."""
    repeats = Counter(h.text.strip() for h in headings)
    keep = [h for h in headings if _is_toc_worthy(h.text.strip(), repeats)]
    if not keep:
        return [TocEntry(chunk_file(k), str(k + 1), 1) for k in range(n_chunks)]
    by_chapter = sum(CHAPTER_WORD.match(h.text.strip()) is not None for h in keep) >= 2
    out: list[TocEntry] = []
    seen_chapter = False
    for h in keep:
        t = h.text.strip()
        href = f"{chunk_file(h.chunk)}#{h.anchor}"
        minor = BARE_NUMBER.fullmatch(t) is not None or (repeats[t] >= 2 and len(t) < 12)  # "2", or a repeated "Story"
        if by_chapter:  # "Chapter ..." headings are level 1, the rest go under them
            is_chapter = CHAPTER_WORD.match(t) is not None
            level = 1 if is_chapter or not seen_chapter else 2
            seen_chapter |= is_chapter
        else:
            numbered = SECTION_NUMBER.match(t)
            if minor:
                level = 2 if seen_chapter else 1
            elif numbered:  # "1-2-3-" section numbers give the depth
                level = min(3, len(re.findall("[0-9۰-۹٠-٩]{1,2}", numbered.group(1))))
            else:
                level = 1
            seen_chapter |= not minor
        out.append(TocEntry(href, t, level))
    return out


def _is_toc_worthy(t: str, repeats: Counter) -> bool:
    if not 1 <= len(t) <= 120:
        return False
    if repeats[t] >= 2 and len(t) < 40 and t.endswith((":", "：")):  # "Answer:", "Program output:" labels
        return False
    if re.fullmatch(r"[A-Za-z]?[0-9.,]+", t):
        return False
    return (
        len(PERSIAN_LETTER.findall(t)) >= 2
        or BARE_NUMBER.fullmatch(t) is not None
        or re.search("[A-Za-z]{3}", t) is not None
    )


def nav_html(entries: Sequence[TocEntry]) -> str:
    """Nested <ol>; a level never goes more than one step deeper than the one before."""
    s, depth = "<ol>", 1
    for k, e in enumerate(entries):
        level = max(1, min(e.level, depth + 1 if k else 1))
        while depth < level:
            s = s[: -len("</li>")] + "<ol>"  # open a sub-list inside the previous item
            depth += 1
        while depth > level:
            s += "</ol></li>"
            depth -= 1
        s += f'<li><a href="{e.href}">{escape(e.text)}</a></li>'
    while depth > 1:
        s += "</ol></li>"
        depth -= 1
    return s + "</ol>"
