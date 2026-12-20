"""Find every line on a page and read it (Ketab OCR, and the English reader for English lines)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from ...ocr import KetabOCR
from ..geometry import Box
from ..models.couplets import CoupletModel
from ..models.english import EnglishReader, looks_english
from ..models.layout_detector import LayoutDetector, Region
from ..models.tables import TableModel
from ..models.text_lines import TextLineDetector
from .boxes import part_overlaps, verse_rows


@dataclass
class Models:
    reader: KetabOCR
    lines: TextLineDetector
    layout: LayoutDetector
    couplets: CoupletModel
    english: EnglishReader | None = None
    tables: TableModel | None = None


@dataclass
class Detections:
    """What the models see on a page, before any layout decision."""

    boxes: list[Box]
    texts: list[str]  # logical order
    visuals: list[str]  # visual order, as the reader saw the line
    english: set[int]  # lines read by the English reader
    regions: list[Region]


def detect(models: Models, gray: Image.Image) -> Detections:
    pixels = np.asarray(gray)
    boxes = part_overlaps(models.lines.detect(pixels), pixels)
    regions = models.layout.detect(gray.convert("RGB"))
    texts, visuals, english = _read(models, pixels, boxes)
    joined = verse_rows(boxes, texts)
    if joined != boxes:  # a page of couplets with half-lines in pieces: read the joined lines
        boxes = joined
        texts, visuals, english = _read(models, pixels, boxes)
    return Detections(boxes, texts, visuals, english, regions)


def line_crop(gray: np.ndarray, b: Box) -> np.ndarray:
    """The line with a margin: 0.3 line heights left and right, 0.1 above and below. Where the image ends first
    (a line touching the edge of a cut-out image), the margin is filled with paper, as the reader saw in training."""
    height, width = gray.shape
    h = max(4.0, b[3] - b[1])
    want = (round(b[0] - 0.3 * h), round(b[1] - 0.1 * h), round(b[2] + 0.3 * h), round(b[3] + 0.1 * h))
    x0, y0, x1, y1 = max(0, want[0]), max(0, want[1]), min(width, want[2]), min(height, want[3])
    crop = gray[y0:y1, x0:x1]
    pad = (y0 - want[1], want[3] - y1, x0 - want[0], want[2] - x1)  # top, bottom, left, right
    if crop.size and any(p > 0 for p in pad):
        paper = int(np.percentile(crop, 90))
        crop = cv2.copyMakeBorder(crop, *(max(0, p) for p in pad), cv2.BORDER_CONSTANT, value=paper)
    return crop


def _read(models: Models, gray: np.ndarray, boxes: list[Box]) -> tuple[list[str], list[str], set[int]]:
    crops = [line_crop(gray, b) for b in boxes]
    reads = models.reader.recognize(crops, split=False) if crops else []  # one detected line per crop
    texts = [r.text for r in reads]
    visuals = [r.visual for r in reads]
    english: set[int] = set()
    if models.english is not None:
        for i, r in enumerate(reads):
            if looks_english(r.visual):
                text, confidence = models.english.read(crops[i])
                if text and confidence > r.confidence:
                    texts[i] = visuals[i] = text
                    english.add(i)
    return texts, visuals, english
