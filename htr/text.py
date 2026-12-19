"""Label text: the normalization every dataset goes through, and the character classes that define "Persian-only"."""

from __future__ import annotations

import re
import unicodedata

ZWNJ = "\u200c"

# The 32-letter Persian alphabet, آ, the hamza forms Persian orthography uses (أ ء ؤ ئ) and ۀ. Arabic-only
# letters (ة إ ى), Urdu letters and tatweel are not Persian, so a word carrying one is not Persian either.
PERSIAN_LETTERS = frozenset("اآأبپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیءؤئۀ")
PERSIAN_DIGITS = frozenset("۰۱۲۳۴۵۶۷۸۹")
LATIN_DIGITS = frozenset("0123456789")
# Combining marks (short vowels, tanvin, shadda, sukun, hamza) that a writer may put on a letter.
DIACRITICS = frozenset("\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0653\u0654\u0655\u0670")
# Punctuation of running text. Operators (+ = < > ^ _ |) are math and stay out.
PUNCTUATION = frozenset(".,:;!?،؛؟«»()[]…-–—/'٬٫٪%")

PERSIAN_CHARS = PERSIAN_LETTERS | PERSIAN_DIGITS | LATIN_DIGITS | DIACRITICS | PUNCTUATION | {ZWNJ}

_YEH_KAF = str.maketrans({"ي": "ی", "ك": "ک"})
_WHITESPACE = re.compile(r"\s+")
# ZWNJ at either end of a label or next to a space: nothing in the ink shows it.
_DANGLING_ZWNJ = re.compile(r"(?:^|(?<=\s))\u200c+|\u200c+(?=\s|$)")


def normalize_text(text: str) -> str:
    """NFC, Arabic yeh/kaf -> Persian, control characters dropped, whitespace collapsed to single spaces.

    ZWNJ survives where it separates letters inside a word; at the edges or beside a space it has no visible
    counterpart and is dropped."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(ch for ch in text if ch == ZWNJ or not unicodedata.category(ch).startswith("C"))
    text = _WHITESPACE.sub(" ", text.translate(_YEH_KAF)).strip()
    return _DANGLING_ZWNJ.sub("", text)


def is_persian(text: str) -> bool:
    """True when a label is made only of Persian letters, ZWNJ, Persian or Latin digits, diacritics, common
    punctuation and spaces: nothing English, math or LaTeX in it."""
    return all(ch == " " or ch in PERSIAN_CHARS for ch in text)


def has_letter(text: str) -> bool:
    return any(ch in PERSIAN_LETTERS for ch in text)
