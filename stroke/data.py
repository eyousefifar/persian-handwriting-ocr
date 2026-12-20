"""POH-Db InkML -> relative pen offsets for the text-to-stroke model.

    .venv/bin/python -m stroke.data --out stroke/cache/poh_strokes.pt               # every writepad (about a minute)
    .venv/bin/python -m stroke.data --out stroke/cache/poh_strokes.pt --writepads 700  # a seeded subset

A WordGroup / WordGroup2 / WordGroup3 writepad is a few written lines in one InkML file: strokes in time order,
each point (x, y, pressure).  `GroundTruths/<kind>/*.xml` holds the text of each line (one word per line for
WordGroup, two- and three-word phrases for the others).  Three steps:

1. Lines.  Strokes are split into lines with the x-reset rule of `scripts/build_poh_text.py`: a new line starts
   when a stroke's centre lies more than 20% of the width to the right of, and 1.5% of the height below, the
   previous stroke's centre.  That rule was tuned on multi-word Text lines, which all begin at the right margin;
   a single short word often starts no further right than the line above ended, so when the rule's line count
   disagrees with the ground truth the writepad falls back to the count-aware partition of `scripts/render_poh.py`
   (contiguous stroke groups with the least vertical spread), the convention the reader's POH lines were built
   with.  A writepad is dropped when its lines cannot be aligned either way, or when one of its lines is a
   fragment (too small for a line, or holding a pen-up move longer than four line heights): strokes were then
   traded with a neighbouring line and every label of the writepad is suspect.
2. Normalisation.  The writepad's line height (median bounding-box height of its lines) becomes 30 units; every
   stroke is resampled at one unit of arc length (lightly smoothed) and begins with a pen-up waypoint carrying
   the jump from the end of the previous stroke.  A line is a (T, 5) float array of relative pen offsets
   (dx, dy, pen, pressure, end): `pen` is 0 on a waypoint and 1 on a drawn point, `pressure` is 0..1 (0 on a
   waypoint), `end` is 1 on the last point only.
3. Vocabulary.  The characters of the kept lines plus `<eos>` (ends every text the model is conditioned on) and
   `<unk>`; writers are the `annotationXML` writer ids.

The cache is a dict: `config`, `lines` (id, kind, writepad, writer index, text, points as float16, how its
writepad was aligned), `vocab`, `writers` and `stats`.
"""

from __future__ import annotations

import argparse
import multiprocessing
import random
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from htr.text import normalize_text  # noqa: E402
from render_poh import partition  # noqa: E402

KINDS = ("WordGroup", "WordGroup2", "WordGroup3")
NS = "{http://www.w3.org/2003/InkML}"
CHANNELS = ("X", "Y", "F")  # traceFormat channels read: position and pressure
LINE_UNITS = 30.0  # the writepad's line height, in units; one resampling step is one unit
MAX_JUMP = 4 * LINE_UNITS  # a longer pen-up move inside a line means a stroke of another line slipped in
MIN_HEIGHT = LINE_UNITS / 4  # a "line" lower than this is a few strokes split off from its neighbours
SMOOTH_SIGMA = 1.0  # steps, applied to the resampled stroke
EOS, UNK = "<eos>", "<unk>"
POINT = 5  # dx, dy, pen, pressure, end


# ---- reading


def load_truths(root: Path, kind: str) -> dict[str, list[str]]:
    """Ground-truth id -> the text of its lines, normalized like every other label in the repo."""
    out: dict[str, list[str]] = {}
    for path in sorted((root / "GroundTruths" / kind).glob("*.xml")):
        try:
            tree = ET.parse(path)
        except ET.ParseError:
            continue
        for text in tree.getroot().iter("text"):
            lines = [normalize_text(line.text or "") for line in text.iter("line")]
            lines = [line for line in lines if line]
            if lines:
                out[text.attrib.get("id", "")] = lines
    return out


def parse_inkml(path: Path) -> tuple[dict, list[np.ndarray]]:
    """The writepad's annotations and its strokes in file (time) order, each an (n, 3) array of x, y, pressure."""
    root = ET.parse(path).getroot()
    names = [channel.attrib.get("name") for channel in root.iter(NS + "channel")]
    columns = [names.index(name) for name in CHANNELS]
    meta = {}
    for element in root.iter():
        if element.tag.split("}")[-1] == "annotationXML":
            meta = {child.tag.split("}")[-1]: (child.text or "").strip() for child in element}
    strokes = []
    for trace in root.iter(NS + "trace"):
        points = []
        for raw in (trace.text or "").split(","):
            values = raw.split()
            if len(values) > max(columns):
                try:
                    x, y, pressure = (float(values[c]) for c in columns)
                except ValueError:
                    continue
                points.append([x, y, min(max(pressure, 0.0), 1.0)])  # a few devices report pressure above 1
        if points:
            strokes.append(np.array(points, dtype=np.float64))
    return meta, strokes


# ---- lines


def reset_lines(strokes: list[np.ndarray]) -> list[list[int]]:
    """The x-reset rule of scripts/build_poh_text.py: stroke indices per line, in writing order."""
    centres = np.array([[s[:, 0].mean(), s[:, 1].mean()] for s in strokes])
    boxes = np.array([[s[:, 0].min(), s[:, 0].max(), s[:, 1].min(), s[:, 1].max()] for s in strokes])
    if len(strokes) < 2:
        return [list(range(len(strokes)))]
    width = boxes[:, 1].max() - boxes[:, 0].min()
    height = boxes[:, 3].max() - boxes[:, 2].min()
    lines, current = [], [0]
    for i in range(1, len(strokes)):
        dx, dy = centres[i] - centres[i - 1]
        if dx > 0.20 * width and dy > 0.015 * height:
            lines.append(current)
            current = [i]
        else:
            current.append(i)
    lines.append(current)
    return lines


def split_lines(strokes: list[np.ndarray], count: int) -> tuple[list[list[np.ndarray]], str] | None:
    """The strokes of each of the writepad's `count` lines, top to bottom, and how they were aligned."""
    groups = reset_lines(strokes)
    if len(groups) == count:
        return [[strokes[i] for i in group] for group in groups], "reset"
    parts = partition(strokes, count)  # [] when there are fewer strokes than lines
    return (parts, "dp") if parts else None


# ---- normalisation


def resample(stroke: np.ndarray, step: float) -> np.ndarray:
    """Points every `step` of arc length along a stroke, first and last points kept; a dot becomes two equal
    points.  Steps end up between half and one and a half units long."""
    distances = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(stroke[:, :2], axis=0).T))])
    if distances[-1] < 1e-9:
        return np.stack([stroke[0], stroke[-1]])
    at = np.arange(0.0, distances[-1], step)
    if len(at) > 1 and distances[-1] - at[-1] <= 0.5 * step:
        at[-1] = distances[-1]  # a short tail joins the last step
    else:
        at = np.append(at, distances[-1])  # [0, length] for a dot or a stroke shorter than a step
    return np.stack([np.interp(at, distances, stroke[:, c]) for c in range(stroke.shape[1])], axis=1)


def smooth(points: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along a resampled stroke; the ends stay where they are."""
    if len(points) < 3 or sigma <= 0:
        return points
    radius = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(points, ((radius, radius), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(points.shape[1])], axis=1)


def line_offsets(strokes: list[np.ndarray], step: float) -> np.ndarray:
    """The (T, 5) relative pen offsets of one line: dx, dy, pen, pressure, end."""
    rows, pen = [], None
    for stroke in strokes:
        points = smooth(resample(stroke, step), SMOOTH_SIGMA)
        points[:, :2] /= step  # device units -> units of one step
        previous = points[0, :2]
        rows.append([*(previous - pen), 0.0, 0.0, 0.0] if pen is not None else [0.0] * POINT)
        for x, y, pressure in points[1:]:
            rows.append([x - previous[0], y - previous[1], 1.0, pressure, 0.0])
            previous = (x, y)
        pen = points[-1, :2]
    offsets = np.array(rows, dtype=np.float32)
    offsets[-1, 4] = 1.0
    return offsets


def offsets_to_strokes(points: np.ndarray) -> list[list[tuple[float, float, float]]]:
    """The inverse of `line_offsets`, for drawing: absolute strokes of (x, y, pressure); each begins at its
    pen-up waypoint, so a dot is two equal points."""
    x = y = 0.0
    strokes: list[list[tuple[float, float, float]]] = []
    for dx, dy, pen, pressure, _ in points:
        x, y = x + float(dx), y + float(dy)
        if not strokes or pen < 0.5:
            strokes.append([(x, y, float(pressure))])
        else:
            strokes[-1].append((x, y, float(pressure)))
    return strokes


def line_scale(lines: list[list[np.ndarray]]) -> float:
    """Device units per unit: the writepad's median line height over LINE_UNITS."""
    heights = [float(np.ptp(np.concatenate(line)[:, 1])) for line in lines if line]
    return max(float(np.median(heights)), 1e-6) / LINE_UNITS


# ---- building the cache


def _writepad(item: tuple[str, Path]) -> tuple[str, str, list[tuple[int, str, np.ndarray]]]:
    """(kind, path) -> (how it was aligned, writer id, its lines as (index, text, offsets)); no lines when dropped."""
    kind, path = item
    try:
        meta, strokes = parse_inkml(path)
    except (ET.ParseError, ValueError):
        return "unreadable", "", []
    texts = _TRUTHS[kind].get(meta.get("truthId", ""))
    split = split_lines(strokes, len(texts)) if texts and strokes else None
    if not texts or not strokes:
        return "no truth or no ink", "", []
    if split is None:
        return "unaligned", "", []
    groups, how = split
    step = line_scale(groups)
    lines = [(i, text, line_offsets(group, step)) for i, (text, group) in enumerate(zip(texts, groups))]
    if any(_misaligned(points) for _, _, points in lines):
        return "misaligned", "", []
    return how, meta.get("writerId", "unknown").removeprefix("urn:uuid:"), lines


def _misaligned(points: np.ndarray) -> bool:
    """True when a line is too small to be one (under a quarter of the line height high, or under two points
    drawn) or holds a pen-up move longer than MAX_JUMP: its strokes came from the neighbouring lines, so the
    writepad's alignment is off."""
    height = float(np.ptp(np.cumsum(points[:, 1], dtype=np.float64)))
    jumps = np.hypot(points[1:, 0], points[1:, 1])[points[1:, 2] < 0.5]
    return len(points) < 3 or height < MIN_HEIGHT or float(jumps.max(initial=0.0)) > MAX_JUMP


_TRUTHS: dict[str, dict[str, list[str]]] = {}  # set by build() before the workers fork


def build(root: Path, writepads: int | None = None, seed: int = 0, workers: int = 1) -> dict:
    """Every aligned line of the WordGroup, WordGroup2 and WordGroup3 writepads under `root`."""
    global _TRUTHS
    _TRUTHS = {kind: load_truths(root, kind) for kind in KINDS}
    files = [(kind, path) for kind in KINDS for path in sorted((root / "Writepads" / kind).glob("*.inkml"))]
    if writepads:
        files = sorted(random.Random(seed).sample(files, min(writepads, len(files))))
    if workers > 1:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            results = pool.map(_writepad, files, chunksize=16)
    else:
        results = [_writepad(item) for item in files]
    stats: Counter = Counter()
    records, writers, vocab = [], {}, set()
    for (kind, path), (how, writer, lines) in zip(files, results):
        stats[f"{kind}: {how}"] += 1
        if not lines:
            continue
        writers.setdefault(writer, len(writers))
        for index, text, points in lines:
            vocab.update(text)
            records.append(
                {
                    "id": f"{kind}_{path.stem}_{index:02d}",
                    "kind": kind,
                    "writepad": path.stem,
                    "writer": writers[writer],
                    "text": text,
                    "points": torch.from_numpy(points).half(),
                    "how": how,
                }
            )
    points = [len(r["points"]) for r in records]
    q = np.percentile(points, [50, 90, 99, 100]) if points else [0, 0, 0, 0]
    stats.update(
        {
            "lines": len(records),
            "words": sum(len(r["text"].split()) for r in records),
            "writers": len(writers),
            "chars": len(vocab),
            "points/line median": float(q[0]),
            "points/line p90": float(q[1]),
            "points/line p99": float(q[2]),
            "points/line max": float(q[3]),
        }
    )
    return {
        "config": {"root": str(root), "kinds": KINDS, "line_units": LINE_UNITS, "smooth_sigma": SMOOTH_SIGMA,
                   "writepads": writepads, "seed": seed, "workers": workers},
        "lines": records,
        "vocab": sorted(vocab) + [EOS, UNK],
        "writers": list(writers),
        "stats": dict(stats),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT / "data/pohdb")
    parser.add_argument("--out", type=Path, default=ROOT / "stroke/cache/poh_strokes.pt")
    parser.add_argument("--writepads", type=int, help="keep only this many writepads, chosen at random")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8, help="processes parsing writepads")
    args = parser.parse_args(argv)
    cache = build(args.root, args.writepads, args.seed, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, args.out)
    for key, value in cache["stats"].items():
        print(f"{key}: {value}")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
