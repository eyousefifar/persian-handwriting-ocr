"""Render POH-Db online strokes into offline Persian word/line images.

POH-Db is real human handwriting captured as InkML strokes (x, y, pressure, time).  This script turns the
WordGroup / WordGroup2 / WordGroup3 / NumberGroup writepads into labelled line images.  Each writepad has a
known number of ground-truth lines; the strokes are in writing order, so a small dynamic program partitions the
stroke sequence into that many lines (minimising vertical spread).  The result is real human handwriting, not a
font.

    .venv/bin/python scripts/render_poh.py --limit 200 --workers 8
    .venv/bin/python scripts/render_poh.py --workers 8
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from htr.text import normalize_text  # noqa: E402

TYPES = ("WordGroup", "WordGroup2", "WordGroup3", "NumberGroup")
NS = "{http://www.w3.org/2003/InkML}"


def load_ground_truth(root: Path) -> dict[tuple[str, str], list[str]]:
    """(type, truth id) -> the lines of that writepad."""
    out: dict[tuple[str, str], list[str]] = {}
    for kind in TYPES:
        folder = root / "GroundTruths" / kind
        for path in folder.glob("*.xml"):
            try:
                import xml.etree.ElementTree as ET

                tree = ET.parse(path)
            except Exception:
                continue
            for text in tree.getroot().iter("text"):
                lines = [(line.text or "").strip() for line in text.iter("line")]
                lines = [normalize_text(line) for line in lines if line and line.strip()]
                if lines:
                    out[(kind, text.attrib.get("id", ""))] = lines
    return out


def parse_ink(path: Path):
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    meta = {}
    for element in root.iter():
        if element.tag.split("}")[-1] == "annotationXML":
            for child in element:
                meta[child.tag.split("}")[-1]] = (child.text or "").strip()
    strokes = []
    for trace in root.iter(NS + "trace"):
        points = []
        for raw in (trace.text or "").split(","):
            values = raw.split()
            if len(values) >= 3:
                try:
                    points.append((float(values[0]), float(values[1]), float(values[2])))
                except ValueError:
                    pass
        if len(points) >= 2:
            strokes.append(points)
    return meta, strokes


def partition(strokes: list[list[tuple[float, float, float]]], k: int) -> list[list[list[tuple[float, float, float]]]]:
    """Split the time-ordered strokes into k contiguous groups with low vertical spread.

    A writer fills one line, then moves down; a contiguous partition is therefore the right model.  The cost of
    a group is its vertical variance; the DP is O(n^2 k), and n is at most a few hundred.
    """
    n = len(strokes)
    if k <= 0 or n < k:
        return []
    ys = np.array([np.mean([p[1] for p in s]) for s in strokes])
    cost = np.full((n + 1, n + 1), np.inf)
    for i in range(n):
        for j in range(i + 1, n + 1):
            segment = ys[i:j]
            cost[i, j] = float(np.var(segment) * len(segment))
    dp = np.full((k + 1, n + 1), np.inf)
    back = np.zeros((k + 1, n + 1), dtype=np.int32)
    dp[0, 0] = 0.0
    for g in range(1, k + 1):
        for j in range(g, n + 1):
            for i in range(g - 1, j):
                value = dp[g - 1, i] + cost[i, j]
                if value < dp[g, j]:
                    dp[g, j] = value
                    back[g, j] = i
    groups = []
    j = n
    for g in range(k, 0, -1):
        i = int(back[g, j])
        groups.append(strokes[i:j])
        j = i
    groups.reverse()
    groups.sort(key=lambda group: np.mean([p[1] for s in group for p in s]))
    return groups


def render(strokes: list[list[tuple[float, float, float]]], height: int = 48) -> np.ndarray | None:
    points = [p for stroke in strokes for p in stroke]
    if not points:
        return None
    a = np.array(points)
    x0, x1, y0, y1 = a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max()
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    scale = 4.0 * height / max(1.0, y1 - y0)
    width = max(2, int(round(3.0 * scale)))  # ~3 px after the 4x downsample
    canvas_w = int(math.ceil((x1 - x0) * scale)) + 4 * width + 8
    canvas_h = int(math.ceil((y1 - y0) * scale)) + 4 * width + 8
    image = Image.new("L", (canvas_w, canvas_h), 255)
    draw = ImageDraw.Draw(image)
    for stroke in strokes:
        line = [
            (int((x - x0) * scale) + 2 * width + 4, int((y - y0) * scale) + 2 * width + 4)
            for x, y, _ in stroke
        ]
        if len(line) >= 2:
            draw.line(line, fill=0, width=width, joint="curve")
    arr = np.asarray(image)
    ink = arr < 128
    if not ink.any():
        return None
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    arr = arr[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    # Resize to the reader's line height, keeping the aspect ratio.
    h, w = arr.shape
    new_w = max(8, min(1600, int(round(w * height / h))))
    arr = cv2.resize(arr, (new_w, height), interpolation=cv2.INTER_AREA)
    return arr


def degrade(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light paper/ink/scan variation; labels are untouched."""
    paper = int(rng.integers(238, 255))
    image = (arr.astype(np.float32) / 255.0 * (paper / 255.0) * 255.0).astype(np.uint8)
    image = cv2.GaussianBlur(image, (0, 0), float(rng.uniform(0.0, 0.7)))
    if rng.random() < 0.5:
        noise = rng.normal(0, rng.uniform(1, 5), image.shape)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(rng.integers(55, 95))])
        if ok:
            image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT / "data/pohdb"))
    parser.add_argument("--out", default=str(ROOT / "data/poh_rendered"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    gt = load_ground_truth(root)
    print("ground-truth writepads:", len(gt))

    jobs = []
    for kind in TYPES:
        for path in sorted((root / "Writepads" / kind).glob("*.inkml")):
            jobs.append((kind, path))
    if args.limit:
        jobs = jobs[: args.limit]

    alphabet = set(json.loads((ROOT / "models/coreml/v9_alphabet.json").read_text(encoding="utf-8")))
    writers: dict[str, list[tuple[Path, str]]] = defaultdict(list)
    skipped = defaultdict(int)
    for kind, path in jobs:
        try:
            meta, strokes = parse_ink(path)
        except Exception:
            skipped["corrupt"] += 1
            continue
        truth = gt.get((kind, meta.get("truthId", "")))
        if not truth:
            skipped["no_truth"] += 1
            continue
        groups = partition(strokes, len(truth))
        if len(groups) != len(truth):
            skipped["partition"] += 1
            continue
        for index, (group, label) in enumerate(zip(groups, truth)):
            if not label or any(ch not in alphabet for ch in label):
                skipped["alphabet"] += 1
                continue
            image = render(group)
            if image is None:
                skipped["empty"] += 1
                continue
            rng = np.random.default_rng([args.seed, len(writers), len(truth), index])
            image = degrade(image, rng)
            writer = meta.get("writerId", "unknown")
            writers[writer].append((path, label, image))

    # Writer-disjoint 70/15/15 split.
    ordered = sorted(writers)
    random.Random(args.seed).shuffle(ordered)
    n = len(ordered)
    n_val, n_test = round(0.15 * n), round(0.15 * n)
    split_of = {w: "train" for w in ordered[: n - n_val - n_test]}
    split_of.update({w: "val" for w in ordered[n - n_val - n_test : n - n_test]})
    split_of.update({w: "test" for w in ordered[n - n_test :]})

    counts = defaultdict(int)
    for writer, items in writers.items():
        split = split_of.get(writer, "train")
        folder = out / split
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for path, label, image in items:
            name = f"{path.parent.name}_{path.stem}_{len(rows):04d}.png"
            target = folder / name
            cv2.imwrite(str(target), image)
            rows.append((str(target.relative_to(ROOT)), label))
            counts[split] += 1
        with (out / f"{split}.tsv").open("a", encoding="utf-8") as handle:
            for a, b in rows:
                handle.write(f"{a}\t{b}\n")
    print("rendered", dict(counts), "skipped", dict(skipped))


if __name__ == "__main__":
    main()
