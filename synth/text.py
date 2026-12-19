"""Text for the generator: label normalization, lexicons, real line corpora (MPHD, DastKhat), line composition.

Everything that becomes a label goes through :func:`normalize`, so a label is always in one canonical form:

- NFKC, then NFC (presentation forms such as ``ﻻ`` become their base characters);
- Arabic variants -> Persian: ``ي`` -> ``ی``, ``ك`` -> ``ک``; every non-ASCII digit -> Persian digit
  (Arabic-Indic, full-width, ...). ASCII digits are kept: they are the "Latin digits" variant of the label;
- every kind of space is one space; zero-width and bidi control characters are removed;
- one ZWNJ between letters is kept (``کتاب‌ها``), runs collapse, and a ZWNJ at a word edge or next to a
  space is dropped (MPHD lines that were cut at a ZWNJ start with one);
- diacritics keep their base: a combining mark that lost its letter is removed, never drawn on a dotted circle.
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .fonts import ROOT, ZWNJ

DEFAULT_LEXICONS = (ROOT / "words" / "jadijadi_words.txt", ROOT / "words" / "shahind_big.txt")
DEFAULT_CORPORA = (ROOT / "data" / "mphd" / "MPHD_v2", ROOT / "data" / "dastkhat" / "data" / "metadata.csv")

PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
# Harakat that may be added to a bare letter (the label gets the mark too, so it stays exact).
VOWELS = "َُِّْ"                       # fatha, damma, kasra, sukun, shadda
FATHA_ONLY = frozenset("اآأإءأةىدذرزژو")   # carriers on which only fatha reads naturally
LINE_ENDS = (".", "،", "!", "؟", ":")
LINE_SOURCES = ("corpus", "vocab", "lexicon")   # real lines / corpus words in free order / lexicon words
SOURCE_MIX = (0.35, 0.30, 0.35)


def _is_letter(code: int) -> bool:
    return unicodedata.category(chr(code)) == "Lo"


def _is_mark(code: int) -> bool:
    return unicodedata.category(chr(code)) in ("Mn", "Mc")


_ARABIC = [*range(0x0600, 0x0900), *range(0xFB50, 0xFF00)]
LETTERS = frozenset(chr(c) for c in _ARABIC if _is_letter(c))       # Arabic-script base letters
MARKS = frozenset(chr(c) for c in _ARABIC if _is_mark(c))           # Arabic-script combining marks
WORD_CHARS = LETTERS | MARKS | {ZWNJ}
_MARK_STR = "".join(MARKS)
_ZWNJ_RUNS = re.compile(f"{ZWNJ}{{2,}}")


def _build_map() -> dict[int, str]:
    """Code point -> replacement for everything that is not kept verbatim."""
    table = {0x064A: "ی", 0x0643: "ک", 0x0649: "ی", 0x0671: "ا"}   # Arabic YEH/KAF/ALEF MAKSURA/WASLA -> Persian
    table.update({0x0670: "", 0x0653: ""})                     # superscript alef / madda: no reader class
    for code in range(0x3000):
        char, kind = chr(code), unicodedata.category(chr(code))
        if code == 0x200C:
            continue                                                # ZWNJ is meaningful and is handled per token
        if kind == "Cf":
            table[code] = ""                                        # soft hyphen, bidi marks, ZWSP, ZWJ, BOM, isolates
        elif kind in ("Zs", "Cc", "Zl", "Zp"):
            table[code] = char if char.splitlines() else " "          # line breaks survive: they are split on
        elif unicodedata.category(char) == "Nd" and not char.isascii():     # every other digit -> Persian
            table[code] = PERSIAN_DIGITS[int(char)]
    table[0xFEFF] = ""                                                   # zero-width no-break space lies outside that range
    return table


_MAP = _build_map()


def _clean_tokens(line: str) -> list[str]:
    tokens = []
    for token in line.split():
        if ZWNJ in token:
            token = _ZWNJ_RUNS.sub(ZWNJ, token).strip(ZWNJ)
        token = token.lstrip(_MARK_STR)                             # a mark that lost its base
        if token:
            tokens.append(token)
    return tokens


def normalize(text: str) -> str:
    """Canonical label form of one line."""
    return unicodedata.normalize("NFC", " ".join(_clean_tokens(unicodedata.normalize("NFKC", text).translate(_MAP))))


def normalize_lines(text: str) -> list[str]:
    """Canonical label form of every line of a document (the bulk work is done once, on the whole text)."""
    cleaned = unicodedata.normalize("NFKC", text).translate(_MAP)
    return [unicodedata.normalize("NFC", " ".join(tokens)) for tokens in map(_clean_tokens, cleaned.splitlines())]


def is_word(word: str, min_len: int = 2, max_len: int = 24) -> bool:
    """A single Persian word: letters, diacritics and ZWNJ only."""
    return (min_len <= len(word) <= max_len and not set(word) - WORD_CHARS
            and any(c in LETTERS for c in word))


def has_content(token: str) -> bool:
    """Does the token carry a letter or a digit (not only punctuation)?"""
    return any(c in LETTERS or c.isalnum() for c in token)


def add_diacritics(text: str, rng: np.random.Generator, marks: int = 1) -> str:
    """Put `marks` harakat on random letters of one word. The label carries them, so it stays exact."""
    words = text.split()
    eligible = [i for i, w in enumerate(words) if is_word(w)]
    if not eligible:
        return text
    index = eligible[int(rng.integers(len(eligible)))]
    letters = list(words[index])
    positions = [i for i, c in enumerate(letters) if c in LETTERS
                 and (i + 1 == len(letters) or letters[i + 1] not in MARKS)]
    for i in rng.choice(positions, size=min(marks, len(positions)), replace=False):
        letters[int(i)] += VOWELS[0] if letters[int(i)] in FATHA_ONLY else VOWELS[int(rng.integers(len(VOWELS)))]
    words[index] = "".join(letters)
    return " ".join(words)


def load_alphabet(path: str | Path) -> frozenset[str]:
    """Character set the labels must stay inside: a JSON list (the Ketab OCR alphabet) or a text file."""
    raw = Path(path).read_text(encoding="utf-8-sig")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = raw
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    alphabet = frozenset(str(c) for c in data) if isinstance(data, list) else frozenset(raw.replace("\n", "").replace("\r", ""))
    if not alphabet:
        raise SystemExit(f"--alphabet: {path} holds no characters")
    return alphabet


@dataclass
class Lexicon:
    """Unique Persian words from one or more word lists."""

    words: list[str]
    report: dict[str, dict[str, int]]

    @classmethod
    def load(cls, paths=DEFAULT_LEXICONS, charset: frozenset[str] | None = None, min_len: int = 2,
             max_len: int = 24) -> "Lexicon | None":
        words, report, seen = [], {}, set()
        for path in map(Path, paths):
            if not path.exists():
                raise SystemExit(f"--lexicon: {path} does not exist")
            entries = [w for tokens in map(str.split, normalize_lines(path.read_text(encoding="utf-8-sig", errors="ignore")))
                       for w in tokens]
            kept = 0
            for word in entries:
                if word not in seen and is_word(word, min_len, max_len) and not (charset and set(word) - charset):
                    seen.add(word)
                    words.append(word)
                    kept += 1
            report[path.name] = {"tokens_read": len(entries), "new_words": kept}
        return cls(words, report) if words else None

    def sample(self, rng: np.random.Generator, k: int = 1) -> list[str]:
        return [self.words[int(i)] for i in rng.integers(len(self.words), size=k)]

    def draw_unique(self, rng: np.random.Generator, k: int) -> list[str]:
        """k distinct words (all of them, shuffled, when k is not smaller than the lexicon)."""
        k = min(k, len(self.words))
        return [self.words[int(i)] for i in rng.choice(len(self.words), size=k, replace=False)]


def _texts_in(obj) -> list[str]:
    """Every transcription in decoded JSON: an MPHD writer file, or text under a text-like key."""
    if isinstance(obj, dict):
        if "text1" in obj and "text2" in obj:
            return [t for k in ("text1", "text2") for t in obj[k]["lines"]["text"]]
        for key in ("text", "label", "transcription", "sentence"):
            if key in obj:
                return obj[key] if isinstance(obj[key], list) else [obj[key]]
        return []
    if isinstance(obj, list):
        return [t for item in obj for t in _texts_in(item)]
    return []


def read_lines(path: Path) -> list[str]:
    """Raw lines of one corpus source: a folder of MPHD JSON files, a DastKhat CSV, a JSON file, or a text file."""
    if path.is_dir():
        return [t for file in sorted(path.rglob("*.json")) for t in _texts_in(json.loads(file.read_text(encoding="utf-8")))]
    if path.suffix.lower() == ".json":
        return _texts_in(json.loads(path.read_text(encoding="utf-8")))
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            column = next((c for c in ("text", "label", "transcription", "sentence") if c in (reader.fieldnames or [])), None)
            if column is None:
                raise SystemExit(f"--corpus: {path} has no text / label / transcription / sentence column")
            return [row[column] for row in reader]
    return path.read_text(encoding="utf-8-sig", errors="ignore").splitlines()


@dataclass
class Corpus:
    """Real text as it was written on the forms: whole lines, and the tokens with their frequencies."""

    lines: list[str]
    vocab: list[str]
    probs: np.ndarray
    report: dict[str, dict[str, int]]

    @classmethod
    def load(cls, paths=DEFAULT_CORPORA, charset: frozenset[str] | None = None, min_words: int = 3) -> "Corpus | None":
        lines, report, seen = [], {}, set()
        for path in map(Path, paths):
            if not path.exists():
                raise SystemExit(f"--corpus: {path} does not exist")
            raw = read_lines(path)
            kept = 0
            for line in normalize_lines("\n".join(raw)):
                tokens = line.split()
                if (line not in seen and sum(map(has_content, tokens)) >= min_words
                        and not (charset and set(line) - charset)):
                    seen.add(line)
                    lines.append(line)
                    kept += 1
            report[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = {
                "lines_read": len(raw), "kept_lines": kept}
        if not lines:
            return None
        counts = Counter(t for line in lines for t in line.split())
        vocab = sorted(counts)
        return cls(lines, vocab, np.array([counts[t] for t in vocab], np.float64) / sum(counts.values()), report)

    def window(self, rng: np.random.Generator, min_words: int, max_words: int) -> str | None:
        """A real line, or a random stretch of it when it is longer than `max_words` words."""
        tokens = self.lines[int(rng.integers(len(self.lines)))].split()
        if len(tokens) > max_words:
            k = int(rng.integers(min_words, max_words + 1))
            start = int(rng.integers(0, len(tokens) - k + 1))
            tokens = tokens[start:start + k]
        while tokens and not has_content(tokens[0]):               # never start a line on a dangling "،" or ")"
            tokens = tokens[1:]
        return " ".join(tokens) if sum(map(has_content, tokens)) >= min_words else None

    def tokens(self, rng: np.random.Generator, k: int) -> list[str]:
        return [self.vocab[int(i)] for i in rng.choice(len(self.vocab), size=k, p=self.probs)]


def number_token(rng: np.random.Generator) -> str:
    """A number as it shows up in notes (a year, an amount, a code), usually in Persian digits."""
    value = (int(rng.integers(1300, 1500)), int(rng.integers(1, 10_000)), int(rng.integers(10_000, 1_000_000)))[int(rng.integers(3))]
    digits = PERSIAN_DIGITS if rng.random() < 0.8 else "0123456789"
    return "".join(digits[int(d)] for d in str(value))


def compose_line(rng: np.random.Generator, source: str, lexicon: Lexicon | None, corpus: Corpus | None,
                 min_words: int = 3, max_words: int = 10, num_prob: float = 0.12, punct_prob: float = 0.25) -> tuple[str, str]:
    """One line of 3..10 words and the source it came from: a real corpus line, corpus words, or lexicon words."""
    if source == "mix":
        available = [s for s, has in zip(LINE_SOURCES, (corpus, corpus, lexicon)) if has is not None]
        weights = np.array([w for s, w in zip(LINE_SOURCES, SOURCE_MIX) if s in available], np.float64)
        source = available[int(rng.choice(len(available), p=weights / weights.sum()))]
    if source == "corpus":
        for _ in range(500):
            if (line := corpus.window(rng, min_words, max_words)) is not None:
                return line, "corpus"
        raise RuntimeError("the corpus has no usable line of min_words..max_words words")
    k = int(rng.integers(min_words, max_words + 1))
    tokens = corpus.tokens(rng, k) if source == "vocab" else lexicon.sample(rng, k)
    while tokens and not has_content(tokens[0]):
        tokens = tokens[1:]
    while len(tokens) < min_words:
        tokens += (corpus.tokens(rng, 1) if source == "vocab" else lexicon.sample(rng, 1))
    if source == "lexicon":
        if rng.random() < num_prob:
            tokens[int(rng.integers(len(tokens)))] = number_token(rng)
        if rng.random() < punct_prob:
            tokens.append(LINE_ENDS[int(rng.integers(len(LINE_ENDS)))])
    return " ".join(tokens), source
