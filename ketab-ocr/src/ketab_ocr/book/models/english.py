"""English lines: a second reader for lines that Ketab OCR read as (mostly) Latin.

Ketab OCR reads ordinary English in Persian books well, but not tiny, blurry English (spec tables, low-resolution
scans). PaddleOCR's English PP-OCRv5 mobile recognizer (Apache-2.0) does better there, so it reads the same crop and
its text is kept when it is surer than ours. Measured on 401 English lines from 71 Persian books: 4.85% -> 4.84%
letters wrong (our reader keeps the lines it reads well); on 100 tiny spec-table lines: 50.5% -> 21.4%.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

from ..._onnx import session

PERSIAN_LETTER = "[ء-يپچژکگی]"
LINE_HEIGHT = 48
MIN_WIDTH = 320
MAX_WIDTH = 3200


def looks_english(text: str) -> bool:
    """At least 3 Latin letters, Latin is >= 70% of the letters, and no Persian word (3+ Persian letters in a row)."""
    latin = len(re.findall("[A-Za-z]", text))
    persian = len(re.findall(PERSIAN_LETTER, text))
    return latin >= 3 and latin >= 0.7 * (latin + persian) and not re.search(PERSIAN_LETTER + "{3}", text)


class EnglishReader:
    def __init__(self, model_path: str | Path, threads: int | None = None):
        self.session = session(model_path, threads)
        self.input_name = self.session.get_inputs()[0].name
        meta = self.session.get_modelmeta().custom_metadata_map
        self.characters = ["", *json.loads(meta["characters"]), " "]  # CTC blank first, space last (PaddleOCR)

    def read(self, gray: np.ndarray) -> tuple[str, float]:
        """One line crop (2-D uint8) -> (text, confidence: mean probability of the kept characters)."""
        probs = self.session.run(None, {self.input_name: _preprocess(gray)})[0][0]
        best, conf = probs.argmax(-1), probs.max(-1)
        keep = np.ones(len(best), bool)
        keep[1:] = best[1:] != best[:-1]
        keep &= best != 0
        text = "".join(self.characters[k] for k in best[keep])
        return text.strip(), float(conf[keep].mean()) if keep.any() else 0.0


def _preprocess(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    width = max(MIN_WIDTH, min(MAX_WIDTH, int(LINE_HEIGHT * w / h)))
    resized_w = min(width, int(math.ceil(LINE_HEIGHT * w / h)))
    img = cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), (resized_w, LINE_HEIGHT)).astype(np.float32)
    out = np.zeros((3, LINE_HEIGHT, width), np.float32)
    out[:, :, :resized_w] = (img.transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
    return out[None]
