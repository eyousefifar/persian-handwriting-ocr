"""Text line finder: PaddleOCR's PP-OCRv5 mobile detector (DBNet, Apache-2.0) run with ONNX Runtime.

Pre- and post-processing follow PaddleX 3.8 (``DetResizeForTest``, ``NormalizeImage``, ``DBPostProcess``) so the boxes
are the ones the PaddleOCR package gives for the same page.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyclipper

from ..._onnx import session
from ..geometry import Box

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SMALL = 160  # images less tall than this (a few cut-out lines) are enlarged to this height before detection...
MAX_ZOOM = 4.0  # ...by at most this much
MARGIN = 8  # pixels of edge added around a small image first, so lines touching its edge are found whole


@dataclass(frozen=True)
class DBSettings:
    """PaddleX's defaults for PP-OCRv5 mobile det: long side up to 960, DB thresholds, unclip ratio from the model."""

    long_side: int = 960
    threshold: float = 0.3  # pixel probability that counts as text
    box_threshold: float = 0.6  # mean probability inside a box to keep it
    unclip_ratio: float = 1.5  # how far to grow the shrunk text kernel back
    max_candidates: int = 1000
    min_size: int = 3


class TextLineDetector:
    """Finds every text line on a page and returns its axis-aligned box in page pixels."""

    def __init__(self, model_path: str | Path, settings: DBSettings = DBSettings(), threads: int | None = None):
        self.session = session(model_path, threads)
        self.input_name = self.session.get_inputs()[0].name
        self.settings = settings

    def detect(self, gray: np.ndarray) -> list[Box]:
        """``gray``: a page as a 2-D uint8 array. Returns line boxes ``(x0, y0, x1, y1)``.

        A small image (a few lines cut out of a page, a screenshot of a sentence) gets a margin and is enlarged first:
        the detector misses lines that touch the edge and merges or drops lines only a dozen pixels tall."""
        height, width = gray.shape
        if height >= SMALL:
            return self._detect(gray)
        padded = cv2.copyMakeBorder(gray, MARGIN, MARGIN, MARGIN, MARGIN, cv2.BORDER_REPLICATE)
        scale = min(MAX_ZOOM, SMALL / padded.shape[0])
        big = cv2.resize(padded, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1 else padded
        boxes = []
        for b in self._detect(big):
            x0, y0 = max(0.0, b[0] / scale - MARGIN), max(0.0, b[1] / scale - MARGIN)
            x1, y1 = min(float(width), b[2] / scale - MARGIN), min(float(height), b[3] / scale - MARGIN)
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                boxes.append((x0, y0, x1, y1))
        return boxes

    def _detect(self, gray: np.ndarray) -> list[Box]:
        height, width = gray.shape
        prob = self.session.run(None, {self.input_name: preprocess(gray, self.settings.long_side)})[0][0, 0]
        return [_axis_box(q) for q in boxes_from_map(prob, width, height, self.settings)]


def preprocess(gray: np.ndarray, long_side: int) -> np.ndarray:
    """Resize (long side at most ``long_side``, both sides multiples of 32), 3 channels, ImageNet normalisation."""
    h, w = gray.shape
    ratio = long_side / max(h, w) if max(h, w) > long_side else 1.0
    rh = max(int(round(int(h * ratio) / 32) * 32), 32)
    rw = max(int(round(int(w * ratio) / 32) * 32), 32)
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if (rh, rw) != (h, w):
        img = cv2.resize(img, (rw, rh))
    img = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return img.transpose(2, 0, 1)[None].astype(np.float32)


def boxes_from_map(prob: np.ndarray, width: int, height: int, settings: DBSettings = DBSettings()) -> list[np.ndarray]:
    """DBNet post-processing: text-probability map -> quadrilaterals in page pixels."""
    mask = (prob > settings.threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    sx, sy = width / prob.shape[1], height / prob.shape[0]
    out = []
    for contour in contours[: settings.max_candidates]:
        points, short_side = _mini_box(contour)
        if short_side < settings.min_size or _mean_score(prob, points) < settings.box_threshold:
            continue
        points, short_side = _mini_box(_unclip(points, settings.unclip_ratio).reshape(-1, 1, 2))
        if short_side < settings.min_size + 2:
            continue
        points[:, 0] = np.clip(np.round(points[:, 0] * sx), 0, width)
        points[:, 1] = np.clip(np.round(points[:, 1] * sy), 0, height)
        out.append(points.astype(np.int16))
    return out


def _axis_box(quad: np.ndarray) -> Box:
    xs, ys = quad[:, 0].astype(float), quad[:, 1].astype(float)
    return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))


def _mini_box(contour: np.ndarray) -> tuple[np.ndarray, float]:
    """Minimum-area rectangle, corners ordered top-left, top-right, bottom-right, bottom-left."""
    rect = cv2.minAreaRect(contour)
    p = sorted(cv2.boxPoints(rect).tolist(), key=lambda q: q[0])
    left = (p[0], p[1]) if p[1][1] > p[0][1] else (p[1], p[0])  # (top, bottom)
    right = (p[2], p[3]) if p[3][1] > p[2][1] else (p[3], p[2])
    return np.array([left[0], right[0], right[1], left[1]], np.float32), min(rect[1])


def _mean_score(prob: np.ndarray, box: np.ndarray) -> float:
    h, w = prob.shape
    x0 = max(0, min(math.floor(box[:, 0].min()), w - 1))
    x1 = max(0, min(math.ceil(box[:, 0].max()), w - 1))
    y0 = max(0, min(math.floor(box[:, 1].min()), h - 1))
    y1 = max(0, min(math.ceil(box[:, 1].max()), h - 1))
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillPoly(mask, (box - [x0, y0]).reshape(1, -1, 2).astype(np.int32), 1)
    return cv2.mean(prob[y0 : y1 + 1, x0 : x1 + 1], mask)[0]


def _unclip(box: np.ndarray, ratio: float) -> np.ndarray:
    """Grow the shrunk text kernel back to the full line (DBNet's 'unclip')."""
    distance = cv2.contourArea(box) * ratio / cv2.arcLength(box, True)
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(box.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    return np.array(offset.Execute(distance)[0], np.float32)
