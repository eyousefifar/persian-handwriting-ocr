"""Character statistics of the prepared tables, and the alphabet they are measured against."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def load_alphabet(path: Path) -> set[str]:
    """The characters a reader can output, from the model's alphabet file (a JSON list, one string per symbol)."""
    return set(json.loads(path.read_text(encoding="utf-8")))


def char_stats(rows: list[tuple[str, str]], alphabet: set[str]) -> dict:
    """How many samples and characters a table has, which characters how often, and how much of it `alphabet`
    spells: `alphabet_coverage` is the share of characters it knows, `outside_alphabet` the rest with counts."""
    counts = Counter("".join(text for _, text in rows))
    total = sum(counts.values())
    outside = {ch: n for ch, n in counts.items() if ch not in alphabet}
    return {
        "chars": total,
        "distinct_chars": len(counts),
        "alphabet_coverage": round(1 - sum(outside.values()) / total, 4) if total else 1.0,
        "outside_alphabet": outside,
        "char_counts": dict(counts.most_common()),
    }
