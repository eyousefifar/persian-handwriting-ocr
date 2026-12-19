"""MR3z4: word crops and line crops cut out of annotated handwritten pages.

One page is one unit of work. Its word boxes are clamped to the page and filtered, and every word that passes
is saved as a crop. The boxes are then chained into rows by vertical overlap, and every unbroken stretch of a
row becomes one line crop, read right to left.

Labels come from `text_raw`, the annotators' own transcription. The dataset's `text` column is normalized
with hazm and drifts from the ink: it inserts ZWNJ where the writer joined the letters and drops diacritics
the writer did put down. A scan that is byte-identical to an earlier page is skipped: the dataset ships 31
scans twice, 19 of them under two different splits."""

from __future__ import annotations

import csv
import hashlib
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from PIL import Image

from .parallel import map_pool
from .split import SPLITS
from .text import has_letter, is_persian, normalize_text
from .tsv import relative

WORDS, LINES = "mr3z4_words", "mr3z4_lines"
SPLIT_FILES = {"train": "train.csv", "val": "validation.csv", "test": "test.csv"}

MAX_WORD_LENGTH = 30
MIN_WORD_SIDE = 3  # px, after clamping to the page
MIN_WORD_AREA = 30  # px²
MIN_ASPECT, MAX_ASPECT = 1 / 20, 20  # width / height
MIN_PAGE_PERSIAN_SHARE = 0.5  # a page with a smaller share of Persian words is skipped
ROW_OVERLAP = 0.5  # boxes on one row overlap vertically by this share of the shorter one at least
MAX_WORD_GAP = 2.0  # line heights: a wider gap between neighbours starts a new line
MIN_LINE_WORDS = 2
LINE_PAD = 0.04  # of the line's height, added on every side


@dataclass(slots=True)
class Word:
    name: str  # the dataset's sample_id
    text: str
    x1: int
    y1: int
    x2: int
    y2: int
    kept: bool  # the label passed the filters: it becomes a word crop and can be part of a line

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


def prepare(data_dir: Path, out_dir: Path, limit: int | None, workers: int, log):
    base = data_dir.parent
    source = data_dir / "mr3z4"
    pages = read_pages(source / "data")
    if limit is not None:
        pages = pages[:limit]

    scans = [source / "raw" / "pages" / f"{page_id}.jpg" for page_id, _, _ in pages]
    digests = map_pool(file_digest, scans, workers, "mr3z4 page hashes", log)
    first_copy, unique, repeats = {}, [], defaultdict(list)
    for (page_id, split, rows), digest in zip(pages, digests):
        if digest in first_copy:
            repeats[first_copy[digest]].append(page_id)
        else:
            first_copy[digest] = page_id
            unique.append((page_id, split, rows))
    for kept, again in repeats.items():
        log(f"mr3z4: {', '.join(again)} repeat the scan of {kept} and are skipped")

    results = map_pool(partial(_crop_page, source=source, out_dir=out_dir), unique, workers, "mr3z4 pages", log)
    word_files, line_files = {split: [] for split in SPLITS}, {split: [] for split in SPLITS}
    word_pages, line_pages = Counter(), Counter()
    pages_stats, dropped_words, dropped_lines = Counter(), Counter(), Counter()
    for (page_id, split, rows), result in zip(unique, results):
        pages_stats["annotations"] += len(rows)
        pages_stats.update(result["pages"])
        dropped_words.update(result["dropped_words"])
        dropped_lines.update(result["dropped_lines"])
        word_pages[split] += bool(result["words"])
        line_pages[split] += bool(result["lines"])
        word_files[split] += [(f"{relative(out_dir, base)}/{WORDS}/{split}/{name}", text) for name, text in result["words"]]
        line_files[split] += [(f"{relative(out_dir, base)}/{LINES}/{split}/{name}", text) for name, text in result["lines"]]

    common = {"source": relative(source, base), "unit": "page"}
    words_summary = {
        **common,
        "label_column": "text_raw",
        "filter": {
            "characters": "Persian letters, ZWNJ, Persian or Latin digits, diacritics, common punctuation",
            "max_length": MAX_WORD_LENGTH,
            "min_side_px": MIN_WORD_SIDE,
            "min_area_px2": MIN_WORD_AREA,
            "aspect_ratio": [MIN_ASPECT, MAX_ASPECT],
            "min_page_persian_share": MIN_PAGE_PERSIAN_SHARE,
        },
        "pages": {"given": len(pages), "unique": len(unique), "repeated_scans_skipped": sum(map(len, repeats.values())), **pages_stats},
        "splits": {split: {"samples": len(word_files[split]), "pages": word_pages[split]} for split in SPLITS},
        "dropped": dict(dropped_words),
    }
    lines_summary = {
        **common,
        "lines": {"min_words": MIN_LINE_WORDS, "max_word_gap_line_heights": MAX_WORD_GAP, "padding_of_height": LINE_PAD},
        "splits": {split: {"samples": len(line_files[split]), "pages": line_pages[split]} for split in SPLITS},
        "dropped": dict(dropped_lines),
    }
    return [(WORDS, word_files, words_summary), (LINES, line_files, lines_summary)]


def read_pages(data_dir: Path) -> list[tuple[str, str, list]]:
    """[(page_id, split, rows)] in page order, the rows as (sample_id, text_raw, x, y, x2, y2)."""
    pages: dict[str, list] = defaultdict(list)
    splits = {}
    for split, file in SPLIT_FILES.items():
        with open(data_dir / file, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                box = tuple(int(row[key]) for key in ("x", "y", "x2", "y2"))
                pages[row["page_id"]].append((row["sample_id"], row["text_raw"], *box))
                splits[row["page_id"]] = split
    return [(page_id, splits[page_id], rows) for page_id, rows in sorted(pages.items())]


def file_digest(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def page_words(rows, width: int, height: int, stats: Counter) -> list[Word]:
    """The boxes of one page, clamped to it, that are big enough to be a word, each with its normalized label.

    A box whose label fails the filters stays in the list with `kept=False`: it is not saved as a word crop,
    but it separates its neighbours and rows are chained through it."""
    words = []
    for name, text, x1, y1, x2, y2 in rows:
        text = normalize_text(text)
        reason = None
        if not is_persian(text):
            reason = "non_persian"
        elif not has_letter(text) and not any(ch.isdigit() for ch in text):
            reason = "no_letter_or_digit"  # isolated ":" / "." is not a useful word crop
        elif not 1 <= len(text) <= MAX_WORD_LENGTH:
            reason = "length"
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
        w, h = x2 - x1, y2 - y1
        if w < MIN_WORD_SIDE or h < MIN_WORD_SIDE or w * h < MIN_WORD_AREA or not MIN_ASPECT <= w / h <= MAX_ASPECT:
            if reason is None:
                stats["bad_geometry"] += 1
            continue
        stats["kept" if reason is None else reason] += 1
        words.append(Word(name, text, x1, y1, x2, y2, reason is None))
    return words


def drop_reannotations(words: list[Word], stats: Counter) -> list[Word]:
    """Remove a word that repeats an earlier one: the same text (with a letter or digit in it), the two boxes
    overlapping by at least half of the narrower one in both directions. Some lines were annotated twice; the
    first annotation is kept."""
    kept = []
    for word in words:
        if word.kept and any(ch.isalnum() for ch in word.text) and any(
            other.kept and other.text == word.text and _same_place(other, word) for other in kept
        ):
            stats["duplicate_annotation"] += 1
        else:
            kept.append(word)
    return kept


def _same_place(a: Word, b: Word) -> bool:
    return min(a.x2, b.x2) - max(a.x1, b.x1) >= ROW_OVERLAP * min(a.width, b.width) and (
        min(a.y2, b.y2) - max(a.y1, b.y1) >= ROW_OVERLAP * min(a.height, b.height)
    )


def find_lines(words: list[Word], line_height: float) -> list[list[Word]]:
    """Every unbroken stretch of kept words on a page, each ordered right to left, the lines top to bottom.

    A row is a chain: each box joins the nearest box on its right that overlaps it vertically by at least
    `ROW_OVERLAP` of the shorter height, which follows a sloping baseline and passes through dropped words.
    Inside a row, a dropped word or a gap wider than `MAX_WORD_GAP` line heights ends the line."""
    max_gap = MAX_WORD_GAP * line_height
    lines = []
    for row in chain_rows(words, max_gap):
        row.sort(key=lambda i: (-(words[i].x1 + words[i].x2), words[i].y1))
        line = []
        for i in row:
            word = words[i]
            if word.kept and line and words[line[-1]].x1 - word.x2 <= max_gap:
                line.append(i)
                continue
            lines.append(line)
            line = [i] if word.kept else []
        lines.append(line)
    lines = [[words[i] for i in line] for line in lines if line]
    lines.sort(key=lambda line: (min(word.y1 for word in line), -max(word.x2 for word in line)))
    return lines


def chain_rows(words: list[Word], max_gap: float) -> list[list[int]]:
    order = sorted(range(len(words)), key=lambda i: words[i].x1)
    parent = list(range(len(words)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for rank, i in enumerate(order):
        a = words[i]
        for j in order[rank + 1 :]:
            b = words[j]
            if b.x1 >= a.x2 + max_gap:
                break
            if min(a.y2, b.y2) - max(a.y1, b.y1) >= ROW_OVERLAP * min(a.height, b.height):
                parent[root(i)] = root(j)
                break
    rows = defaultdict(list)
    for i in range(len(words)):
        rows[root(i)].append(i)
    return list(rows.values())


def _crop_page(page, source: Path, out_dir: Path) -> dict:
    """Cut every word and line of one page; (file name, text) per crop and the counters of what was left out."""
    page_id, split, rows = page
    pages, dropped_words, dropped_lines = Counter(), Counter(), Counter()
    result = {"words": [], "lines": [], "pages": pages, "dropped_words": dropped_words, "dropped_lines": dropped_lines}
    with Image.open(source / "raw" / "pages" / f"{page_id}.jpg") as page_image:
        width, height = page_image.size
        words = drop_reannotations(page_words(rows, width, height, dropped_words), dropped_words)
        persian = [word for word in words if word.kept and has_letter(word.text)]
        if len(persian) < MIN_PAGE_PERSIAN_SHARE * len(rows):  # mostly formulas, English or another language
            pages["skipped_non_persian"] += 1
            dropped_words["on_skipped_pages"] = sum(word.kept for word in words)
            return result
        pages["used"] += 1

        words_dir = out_dir / WORDS / split
        words_dir.mkdir(parents=True, exist_ok=True)
        for word in words:
            if word.kept:
                name = f"{word.name}.png"
                page_image.crop((word.x1, word.y1, word.x2, word.y2)).save(words_dir / name)
                result["words"].append((name, word.text))

        lines_dir = out_dir / LINES / split
        lines_dir.mkdir(parents=True, exist_ok=True)
        line_height = statistics.median(word.height for word in persian)
        for line in find_lines(words, line_height):
            if sum(has_letter(word.text) for word in line) < MIN_LINE_WORDS:
                dropped_lines["fewer_words_than_min"] += 1
                dropped_lines["words_in_them"] += len(line)
                continue
            pad = max(1, round(LINE_PAD * (max(word.y2 for word in line) - min(word.y1 for word in line))))
            box = (
                max(0, min(word.x1 for word in line) - pad),
                max(0, min(word.y1 for word in line) - pad),
                min(width, max(word.x2 for word in line) + pad),
                min(height, max(word.y2 for word in line) + pad),
            )
            name = f"{page_id}_l{len(result['lines']):03d}.png"
            page_image.crop(box).save(lines_dir / name)
            result["lines"].append((name, " ".join(word.text for word in line)))
    return result
