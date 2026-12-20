"""Layout detector: an RT-DETRv2 model (our fine-tune of Docling's Heron, Apache-2.0) run with ONNX Runtime.

It finds page regions (text, heading, footnote, picture, table, formula, ...). Pictures, tables, formulas and
ornaments become assets; the other regions are hints for the line roles. Post-processing is RT-DETR's: sigmoid
scores, the top 300 (query, class) pairs, boxes from relative centre/size to page pixels.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..._onnx import session
from ..geometry import Box


@dataclass(frozen=True)
class Region:
    label: str
    box: Box
    score: float


class LayoutDetector:
    def __init__(self, model_path: str | Path, *, threshold: float = 0.3, threads: int | None = None):
        self.session = session(model_path, threads)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.labels: list[str] = json.loads(meta["labels"])
        self.size = int(meta.get("input_size", 640))
        self.threshold = threshold

    def detect(self, page: Image.Image) -> list[Region]:
        width, height = page.size
        x = np.asarray(page.convert("RGB").resize((self.size, self.size), Image.BILINEAR), np.float32) / 255.0
        logits, boxes = self.session.run(None, {"image": x.transpose(2, 0, 1)[None]})
        return regions_from_outputs(logits[0], boxes[0], self.labels, width, height, self.threshold)


def regions_from_outputs(
    logits: np.ndarray, boxes: np.ndarray, labels: list[str], width: int, height: int, threshold: float
) -> list[Region]:
    """RT-DETR post-processing: logits [queries, classes], boxes [queries, (cx, cy, w, h) relative] -> regions."""
    n_queries, n_classes = logits.shape
    scores = 1.0 / (1.0 + np.exp(-logits.reshape(-1)))
    top = np.argsort(-scores, kind="stable")[:n_queries]
    cx, cy, w, h = boxes[top // n_classes].T
    corners = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) * [width, height, width, height]
    return [
        Region(labels[int(k % n_classes)], (float(c[0]), float(c[1]), float(c[2]), float(c[3])), float(s))
        for k, c, s in zip(top, corners, scores[top])
        if s > threshold
    ]
