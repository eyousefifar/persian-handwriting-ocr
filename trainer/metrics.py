"""Error rates of recognised lines: CER, WER and exact lines, overall and per source.

CER is the Levenshtein distance between a line and what the reader made of it, summed over the lines and divided by
the number of characters; WER is the same over words (the characters between blanks).
"""

from __future__ import annotations

from dataclasses import dataclass

import editdistance


@dataclass
class _Counts:
    lines: int = 0
    characters: int = 0
    character_errors: int = 0
    words: int = 0
    word_errors: int = 0
    exact: int = 0

    def rates(self) -> dict[str, float | int]:
        return {
            "lines": self.lines,
            "characters": self.characters,
            "cer": self.character_errors / max(self.characters, 1),
            "wer": self.word_errors / max(self.words, 1),
            "sequence_accuracy": self.exact / max(self.lines, 1),
        }


class ErrorRates:
    """Distances summed over the lines seen, in all and by source."""

    def __init__(self):
        self.total = _Counts()
        self.by_source: dict[str, _Counts] = {}

    def add(self, reference: str, hypothesis: str, source: str) -> int:
        """Count one line; returns its character distance."""
        distance = editdistance.eval(reference, hypothesis)
        for counts in (self.total, self.by_source.setdefault(source, _Counts())):
            counts.lines += 1
            counts.characters += len(reference)
            counts.character_errors += distance
            counts.words += len(reference.split())
            counts.word_errors += editdistance.eval(reference.split(), hypothesis.split())
            counts.exact += reference == hypothesis
        return distance

    def rates(self) -> dict:
        """CER, WER and exact-line rate over all the lines, and the same for each source."""
        return {**self.total.rates(), "sources": {name: counts.rates() for name, counts in sorted(self.by_source.items())}}
