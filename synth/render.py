"""Render logical Persian text to ink with Pillow + Raqm.

- Every token (a run of non-space characters: ``کتاب‌ها``, ``۱۴۰۴``, ``«کتاب»``) is shaped by HarfBuzz
  through Raqm with ``direction="rtl", language="fa"``: contextual forms, ZWNJ breaks, stacked diacritics,
  lam-alef ligatures and LTR digits inside RTL text all come from the shaper, never from per-character code.
- Tokens are rasterized once per face at a canonical size (``CANON`` px per em) and only rescaled
  afterwards, so one font object per face serves every style size.
- Ink is composed at ``SCALE`` (4x) the output resolution on a canvas with a fixed baseline row, then
  area-downsampled: 4x4 hi-res pixels become one output pixel (anti-aliasing for free, sub-pixel positions).
- Size: a face's natural size puts the ink of ordinary words (``REFERENCE``) into the canvas, measured per
  face because Nastaliq stacks far higher than Naskh. A sample whose own ink is lower than that is written
  larger, up to ``Canvas.grow`` x, until it fills the canvas: what a tight line crop does when it is scaled
  to a fixed height. All words of a line share one size and the baseline stays on its fixed row.

Canvases (output pixels): words 64x256, long words 64x512; lines 48 x W. The baseline is at row 42 of 64
and row 31 of 48 for every sample.

    >>> renderer = Renderer(FontBank.load())
    >>> ink = renderer.line(["کتاب‌ها", "را", "می‌خوانم"], renderer.bank.faces[0])
    >>> ink.alpha.shape[0], ink.width >= 3 * 40
    (192, True)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from .fonts import FontBank, FontInfo

if not features.check("raqm"):
    raise RuntimeError("this Pillow build has no Raqm: reinstall pillow with libraqm for RTL shaping")

SCALE = 4                                     # hi-res pixels per output pixel
CANON = 152                                   # font px per em at which every face is rasterized
PAD_TOKEN = 3                                 # hi-res pixels kept around a rasterized token
# Ordinary words: ascenders with dots and hamza, alefs, deep descenders. What running text reaches.
REFERENCE = ("دانشگاه", "کتاب", "می‌خوانم", "آمدند", "ترکیب", "مشکل", "دوست", "مدرسه", "صبح", "دیر", "کار", "بسیار",
             "روز", "این", "خوب", "است")


@dataclass(frozen=True)
class Canvas:
    """Output geometry: height, the fixed baseline row, the ink allowed above / below it, how much a sample
    lower than that may be enlarged to fill it."""

    height: int
    baseline: int
    above: float
    below: float
    grow: float


LINE = Canvas(height=48, baseline=31, above=24, below=10.5, grow=1.5)
WORD = Canvas(height=64, baseline=42, above=32, below=14, grow=2.0)
WORD_WIDTHS = (256, 512)                      # short / long word canvas
WORD_PAD = 20                                 # blank columns left and right of a word
LINE_PAD = (12, 16)                           # blank columns: (left, right); 16 on the right as the reader expects
LINE_MAX_WIDTH = 1536
WIDTH_STEP = 8


@dataclass
class Token:
    """One token rasterized at the canonical size: tight ink coverage and where the baseline is."""

    alpha: np.ndarray                         # float32 (h, w) in 0..1
    baseline: float                           # row of the baseline inside alpha

    @property
    def above(self) -> float:
        """Ink above the baseline, in em."""
        return self.baseline / CANON

    @property
    def below(self) -> float:
        """Ink below the baseline, in em."""
        return (self.alpha.shape[0] - self.baseline) / CANON


@dataclass
class Ink:
    """Hi-res ink coverage of a whole sample before any deviation is applied."""

    alpha: np.ndarray                         # float32 (SCALE * height, W) in 0..1
    boxes: list[tuple[int, int, int, int]]    # hi-res (x0, y0, x1, y1) of every word
    em: float                                 # hi-res px per em
    baseline: float                           # hi-res baseline row
    canvas: Canvas
    zoom: float = 1.0                         # applied by augment.warp when the text would not fit

    @property
    def width(self) -> int:
        return self.alpha.shape[1] // SCALE


def resize(alpha: np.ndarray, factor: float) -> np.ndarray:
    """Scale a coverage mask, area filter when shrinking, cubic when (slightly) enlarging."""
    h, w = alpha.shape
    size = (max(1, round(w * factor)), max(1, round(h * factor)))
    interpolation = cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC
    return np.clip(cv2.resize(alpha, size, interpolation=interpolation), 0, 1)


class Renderer:
    """Shapes and rasterizes tokens; one instance per process."""

    def __init__(self, bank: FontBank):
        self.bank = bank
        self._fonts: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._extents: dict[str, tuple[float, float]] = {}

    def font(self, face: FontInfo, size: int) -> ImageFont.FreeTypeFont:
        key = (face.key, size)
        if key not in self._fonts:
            self._fonts[key] = ImageFont.truetype(str(face.path), size, layout_engine=ImageFont.Layout.RAQM)
        return self._fonts[key]

    def extents(self, face: FontInfo) -> tuple[float, float]:
        """(above, below): how far the ink of ordinary words reaches from the baseline, in em."""
        if face.key not in self._extents:
            font, top, bottom = self.font(face, CANON), 0, 0
            for text in REFERENCE:
                if face.renders(text):
                    _, t, _, b = font.getbbox(text, direction="rtl", language="fa", anchor="ls")
                    top, bottom = min(top, t), max(bottom, b)
            self._extents[face.key] = (-top / CANON, bottom / CANON)
        return self._extents[face.key]

    def token(self, face: FontInfo, text: str) -> Token:
        """Rasterize one token (RTL, Persian) into a tight coverage mask."""
        font = self.font(face, CANON)
        left, top, right, bottom = font.getbbox(text, direction="rtl", language="fa", anchor="ls")
        if right <= left or bottom <= top:
            raise ValueError(f"{face.key} draws no ink for {text!r}")
        image = Image.new("L", (right - left + 2 * PAD_TOKEN, bottom - top + 2 * PAD_TOKEN), 0)
        ImageDraw.Draw(image).text((PAD_TOKEN - left, PAD_TOKEN - top), text, font=font, fill=255,
                                   anchor="ls", direction="rtl", language="fa")
        return Token(np.asarray(image, dtype=np.float32) / 255.0, PAD_TOKEN - top)

    def em_for(self, face: FontInfo, canvas: Canvas, tokens: list[Token], size: float) -> float:
        """Output px per em for these tokens: the face's natural size, or larger when their ink is lower,
        never beyond what the canvas allows above and below the baseline."""
        above, below = self.extents(face)
        natural = min(canvas.above * size / above, canvas.below * size / below)
        fit = min(canvas.above * size / max(t.above for t in tokens), canvas.below * size / max(t.below for t in tokens))
        return min(natural * canvas.grow, max(natural, fit))

    @staticmethod
    def _fit(token: Token, factor: float, canvas: Canvas) -> float:
        """Never let one extreme token (stacked marks) leave the canvas: cap its scale by its own ink."""
        h = token.alpha.shape[0]
        cap = (canvas.baseline - 0.05 * canvas.height) * SCALE / max(token.baseline, 1)
        cap = min(cap, (0.95 * canvas.height - canvas.baseline) * SCALE / max(h - token.baseline, 1))
        return min(factor, cap)

    @staticmethod
    def _place(alpha: np.ndarray, patch: np.ndarray, x: int, y: int) -> tuple[int, int]:
        """Max-composite `patch` at (x, y), clipped to the canvas; returns where it landed."""
        h, w = patch.shape
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, alpha.shape[1]), min(y + h, alpha.shape[0])
        if x1 > x0 and y1 > y0:
            region = alpha[y0:y1, x0:x1]
            np.maximum(region, patch[y0 - y:y1 - y, x0 - x:x1 - x], out=region)
        return x0, y0

    def word(self, text: str, face: FontInfo, size: float = 1.0) -> Ink:
        """One word centered on the 64x256 canvas (64x512 when it is long)."""
        token = self.token(face, text)
        factor = self._fit(token, self.em_for(face, WORD, [token], size) * SCALE / CANON, WORD)
        room = [(width - 2 * WORD_PAD) * SCALE / (token.alpha.shape[1] * factor) for width in WORD_WIDTHS]
        canvas = next((i for i, fits in enumerate(room) if fits >= 1), len(WORD_WIDTHS) - 1)   # 256 unless long
        factor *= min(1.0, room[canvas])
        patch = resize(token.alpha, factor)
        width = WORD_WIDTHS[canvas]
        alpha = np.zeros((WORD.height * SCALE, width * SCALE), np.float32)
        x, y = self._place(alpha, patch, round((alpha.shape[1] - patch.shape[1]) / 2),
                           round(WORD.baseline * SCALE - token.baseline * factor))
        return Ink(alpha, [(x, y, x + patch.shape[1], y + patch.shape[0])], factor * CANON, WORD.baseline * SCALE, WORD)

    def line(self, tokens: list[str], face: FontInfo, size: float = 1.0, spacing: float = 0.25,
             lift: list[float] | None = None) -> Ink:
        """Tokens composed right-to-left on one baseline. `lift` is a per-word vertical offset in output px."""
        rendered = [self.token(face, t) for t in tokens]
        em = self.em_for(face, LINE, rendered, size) * SCALE
        factors = [self._fit(t, em / CANON, LINE) for t in rendered]
        pad = sum(LINE_PAD) * SCALE

        def width_of(gap: float) -> int:
            return pad + sum(math.ceil(t.alpha.shape[1] * f) for t, f in zip(rendered, factors)) + round(gap * (len(rendered) - 1))

        gap, zoom = spacing * em, 1.0
        width = width_of(gap)
        if width > LINE_MAX_WIDTH * SCALE:                                   # a very long line is written smaller
            zoom = LINE_MAX_WIDTH * SCALE / width
            factors, gap = [f * zoom for f in factors], gap * zoom
            width = width_of(gap)
        width = math.ceil(width / WIDTH_STEP / SCALE) * WIDTH_STEP * SCALE
        alpha = np.zeros((LINE.height * SCALE, width), np.float32)
        baseline, cursor, boxes = LINE.baseline * SCALE, width - LINE_PAD[1] * SCALE, []
        for i, (token, factor) in enumerate(zip(rendered, factors)):
            patch = resize(token.alpha, factor)
            x = round(cursor) - patch.shape[1]
            y = round(baseline + (lift[i] if lift else 0) * SCALE - token.baseline * factor)
            x, y = self._place(alpha, patch, x, y)
            boxes.append((x, y, x + patch.shape[1], y + patch.shape[0]))
            cursor = x - gap
        return Ink(alpha, boxes, em * zoom, baseline, LINE, zoom)


def downsample(alpha: np.ndarray, canvas: Canvas) -> np.ndarray:
    """Hi-res coverage -> output coverage (exact 4x4 area averaging; width is a multiple of WIDTH_STEP)."""
    return cv2.resize(alpha, (alpha.shape[1] // SCALE, canvas.height), interpolation=cv2.INTER_AREA)
