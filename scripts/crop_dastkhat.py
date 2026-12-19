"""Crop the printed prompt and the form border off the DastKhat sentence images.

DastKhat ships one sentence handwritten at the top of a small form and a printed prompt below it.  The HTR
reader is a line reader: training it on the whole form teaches it to read the prompt as if it were part of the
label.  This script keeps the tallest ink band (the handwriting), merges the diacritic/descender bands next to
it, and writes a clean 48 px line crop plus a TSV in the usual `<image><TAB><text>` format.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


def bands(mask: np.ndarray, min_gap: int = 15) -> list[tuple[int, int]]:
    rows = (mask > 0).sum(1) > max(2, 0.01 * mask.shape[1])
    runs: list[list[int]] = []
    start = None
    for i, value in enumerate(rows):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(rows)])
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= min_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def crop(gray: np.ndarray) -> np.ndarray | None:
    h, w = gray.shape
    border = max(2, int(0.06 * min(h, w)))
    inner = gray[border : h - border, border : w - border]
    _, mask = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    found = bands(mask)
    if not found:
        return None
    top, bottom = max(found, key=lambda ab: ab[1] - ab[0])
    # Include a diacritic/descender band touching the main band, but never the small printed prompt far below.
    for a, b in found:
        if a != top and 0 <= a - bottom <= 12:
            bottom = max(bottom, b)
    pad_y = max(3, int(0.18 * (bottom - top)))
    y0, y1 = max(0, top - pad_y), min(inner.shape[0], bottom + pad_y)
    cols = np.flatnonzero((mask[y0:y1] > 0).any(0))
    if not len(cols):
        return None
    pad_x = max(4, int(0.04 * (cols[-1] - cols[0] + 1)))
    x0, x1 = max(0, cols[0] - pad_x), min(inner.shape[1], cols[-1] + pad_x)
    return inner[y0:y1, x0:x1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data/prepared/dastkhat"))
    parser.add_argument("--out", default=str(ROOT / "data/prepared/dastkhat_crop"))
    args = parser.parse_args()
    out = Path(args.out)
    for split in SPLITS:
        src = Path(args.data) / f"{split}.tsv"
        if not src.is_file():
            continue
        rows = []
        for line in src.read_text(encoding="utf-8").splitlines():
            image, _, text = line.partition("\t")
            source = Path(image) if Path(image).is_absolute() else ROOT / image
            with Image.open(source) as im:
                gray = np.asarray(im.convert("L"))
            cut = crop(gray)
            if cut is None:
                continue
            target = out / split / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(cut).save(target)
            rows.append((str(target.relative_to(ROOT)), text))
        (out / f"{split}.tsv").write_text("".join(f"{a}\t{b}\n" for a, b in rows), encoding="utf-8")
        print(split, len(rows))


if __name__ == "__main__":
    main()
