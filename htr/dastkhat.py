"""DastKhat: one scanned sentence per image, with the participant who wrote it.

The HF card promises a train/validation/test split, but `metadata.csv` gives every row the same split. When
that is the case the participants are split here, with the same 70/15/15 rule MPHD gets; either way the
participants of one split never appear in another, which this stage checks."""

from __future__ import annotations

import csv
import shutil
from collections import Counter
from functools import partial
from pathlib import Path

from .images import image_size
from .parallel import map_pool
from .split import SPLITS, writer_splits
from .text import normalize_text
from .tsv import relative

NAME = "dastkhat"
SPLIT_NAMES = {"validation": "val"}  # the card names its held-out split "validation"


def prepare(data_dir: Path, out_dir: Path, limit: int | None, workers: int, log):
    base = data_dir.parent
    source = data_dir / "dastkhat" / "data"
    with open(source / "metadata.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if limit is not None:
        rows = rows[:limit]

    splits = [SPLIT_NAMES.get(row["split"], row["split"]) for row in rows]
    if len(set(splits)) < 2:  # every row in one split is no split at all
        assignment = writer_splits(row["participant_id"] for row in rows)
        splits = [assignment[row["participant_id"]] for row in rows]
        split_source = "derived here, participant-level 70/15/15 (the metadata gives every row one split)"
    else:
        split_source = "metadata split column"
    seen = {}
    for row, split in zip(rows, splits):
        first = seen.setdefault(row["participant_id"], split)
        if first != split:
            raise RuntimeError(f"DastKhat participant {row['participant_id']} is in both {first} and {split}")

    copied = map_pool(partial(_copy_sentence, source=source, table=out_dir / NAME), zip(rows, splits), workers, "dastkhat sentences", log)
    files = {split: [] for split in SPLITS}
    dropped = Counter()
    for (row, split), (path, text) in zip(zip(rows, splits), copied):
        if path is None:
            dropped["missing_image"] += 1
            log(f"dastkhat: no image for sample {row['sample_id']}: {source / row['file_name']}")
        elif text:
            files[split].append((relative(path, base), text))
        else:
            dropped["empty_text"] += 1
    return [
        (
            NAME,
            files,
            {
                "source": relative(source, base),
                "unit": "sentence",
                "split_source": split_source,
                "participant_disjoint": True,
                "splits": {
                    split: {
                        "samples": len(files[split]),
                        "participants": len({row["participant_id"] for row, s in zip(rows, splits) if s == split}),
                    }
                    for split in SPLITS
                },
                "dropped": dict(dropped),
            },
        )
    ]


def _copy_sentence(item, source: Path, table: Path):
    """Copy one sentence image into its split folder: (image, text), or (None, None) when the image is missing."""
    row, split = item
    image = source / row["file_name"]
    if not image.is_file():
        return None, None
    target = table / split / image.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(image, target)
    image_size(target)
    return target, normalize_text(row["text"])
