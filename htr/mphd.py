"""MPHD: the line images and line texts of 500 writer forms.

`MPHD_v2/<writer dir>/<writer dir>.json` holds, for each of the two texts a writer copied, `lines.text` next to
`lines.images`. The image names carry no extension; the files on disk are `.png`. Lines stay where they are:
the table only pairs each one with its text."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

from .images import image_size
from .parallel import map_pool
from .split import SPLITS, writer_splits
from .text import normalize_text
from .tsv import relative

NAME = "mphd"


def prepare(data_dir: Path, out_dir: Path, limit: int | None, workers: int, log):
    base = data_dir.parent
    root = data_dir / "mphd" / "MPHD_v2"
    writer_dirs = sorted(d for d in root.iterdir() if d.is_dir())
    if limit is not None:
        writer_dirs = writer_dirs[:limit]
    forms = map_pool(_load_form, writer_dirs, workers, "mphd writers", log)

    assignment = writer_splits(form[0] for form in forms)
    files = {split: [] for split in SPLITS}
    dropped, heights = Counter(), []
    for writer_id, lines, missing in forms:
        for path in missing:
            log(f"mphd: no image for a line of writer {writer_id}: {path}")
        for path, text, height in lines:
            files[assignment[writer_id]].append((relative(path, base), text))
            heights.append(height)
        dropped["missing_image"] += len(missing)
    summary = {
        "source": relative(root, base),
        "unit": "writer",
        "split": {
            "method": "writer-level 70/15/15: writers ranked by the SHA-256 of their id",
            "writers": dict(Counter(assignment.values())),
        },
        "splits": {split: {"samples": len(files[split])} for split in SPLITS},
        "dropped": dict(dropped),
        "image_height": {"min": min(heights), "median": statistics.median(heights), "max": max(heights)},
    }
    return [(NAME, files, summary)]


def _load_form(writer_dir: Path):
    """(writer id, [(image, text, height)], images the form lists but the folder lacks)."""
    json_path, = writer_dir.glob("*.json")
    form = json.loads(json_path.read_text(encoding="utf-8"))
    lines, missing = [], []
    for text in ("text1", "text2"):
        for label, image in zip(form[text]["lines"]["text"], form[text]["lines"]["images"]):
            label = normalize_text(label)
            if not image.lower().endswith(".png"):
                image += ".png"
            path = writer_dir / image
            if not path.is_file():
                missing.append(path)
            elif label:
                lines.append((path, label, image_size(path)[1]))
    return form["meta"]["writer_id"], lines, missing
