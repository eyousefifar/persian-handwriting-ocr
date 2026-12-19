"""The prepared tables: `image_path<TAB>text`, one row per sample, paths relative to the project root."""

from __future__ import annotations

import csv
import os
from pathlib import Path

from .split import SPLITS

CROP_SUFFIXES = (".png", ".jpg")


def relative(path: Path, base: Path) -> str:
    """`path` as seen from `base`, with forward slashes: the form every image_path in the tables has."""
    return os.path.relpath(path, base).replace(os.sep, "/")


def write_tsv(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for image_path, text in rows:
            f.write(f"{image_path}\t{text}\n")


def read_tsv(path: Path) -> list[tuple[str, str]]:
    """The rows of a table as (image path, label). A row with another number of columns is an error."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    bad = [number for number, row in enumerate(rows, 1) if len(row) != 2]
    if bad:
        raise ValueError(f"{path}: lines {bad[:5]} do not have exactly 2 columns")
    return [(row[0], row[1]) for row in rows]


def clear_table(table_dir: Path) -> None:
    """Remove what an earlier run left in a table folder: its TSVs and the crops inside the split folders."""
    for split in SPLITS:
        tsv = table_dir / f"{split}.tsv"
        if tsv.exists():
            tsv.unlink()
        folder = table_dir / split
        if folder.is_dir():
            for file in folder.iterdir():
                if file.is_file() and file.suffix.lower() in CROP_SUFFIXES:
                    file.unlink()
