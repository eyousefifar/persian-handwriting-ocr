"""Line recognizer: image of one printed text line in, Persian text out."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np
from PIL import Image

from ._onnx import session
from .bidi import logical_from_visual

HUB_REPO = "iw4p/ketab-ocr"
DEFAULT_VERSION = "v9"
LINE_HEIGHT = 48  # used when a model does not say which line height it reads
LINE_FINDER = "book/lines.onnx"  # on the Hub, next to the readers
FINDER_INK = 0.6  # the finder's lines are used only when they hold this much of the ink (it found the lines, not bits)
MAX_WIDTH = 1600  # longer lines are squeezed to this width
BATCH_PIXELS = 64 * 1024
PAD_RIGHT = 16  # blank columns after each line, as the model saw in training
FLATTEN = os.environ.get("KETAB_FLATTEN", "1") == "1"
UNEVEN = float(os.environ.get("KETAB_UNEVEN", 40))  # paper brightness range that counts as uneven lighting
# ink is darker than this point between the darkest ink and the paper
INK_LEVEL = float(os.environ.get("KETAB_INK_LEVEL", 0.5))
GROW = float(os.environ.get("KETAB_GROW", 0.3))  # how far (in line heights) stroke edges may widen the box
GAP = float(os.environ.get("KETAB_GAP", 0.15))  # row gaps up to this (in line heights) are inside a line
FAINT = float(os.environ.get("KETAB_FAINT", 100))  # ink-to-paper range below which print counts as faint
THIN = os.environ.get("KETAB_THIN", "1") == "1"  # keep strokes one pixel wide (light web fonts)

ImageLike: TypeAlias = str | Path | Image.Image | np.ndarray


@dataclass(frozen=True)
class Recognition:
    text: str  # logical (reading) order
    visual: str  # left-to-right as printed
    confidence: float  # mean over the letters of the model's probability for each letter (0 when nothing was read)


def hub_config(repo_id: str = HUB_REPO) -> dict:
    """The repo's config.json (default version, model list). The Hub counts a model's downloads by requests for this
    file. Never fails: offline or without the file, an empty dict."""
    try:
        from huggingface_hub import hf_hub_download

        return json.loads(Path(hf_hub_download(repo_id, "config.json")).read_text(encoding="utf-8"))
    except Exception:
        return {}


class KetabOCR:
    """Persian OCR for printed text lines.

    >>> ocr = KetabOCR.from_hub()          # downloads the default model once, then uses the cache
    >>> ocr.read("line.png")
    """

    def __init__(self, model_path: str | Path, threads: int | None = None, lines: str | Path | None = None):
        """``lines``: the line finder (``book/lines.onnx``), used to tell apart lines that touch in an image of several
        lines; without it lines are told apart by the blank rows between them only."""
        self.session = session(model_path, threads)
        self.finder = None
        if lines is not None:
            from .book.models.text_lines import TextLineDetector

            self.finder = TextLineDetector(lines, threads=threads)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.alphabet = json.loads(meta["alphabet"])
        self.version = meta.get("version", "unknown")
        self.line_height = int(meta.get("line_height", LINE_HEIGHT))

    @classmethod
    def from_hub(cls, version: str = DEFAULT_VERSION, repo_id: str = HUB_REPO, **kwargs) -> KetabOCR:
        """Load a model version (e.g. "v9", "v3") from the Hugging Face Hub."""
        from huggingface_hub import hf_hub_download

        hub_config(repo_id)
        if "lines" not in kwargs:
            try:
                kwargs["lines"] = hf_hub_download(repo_id, LINE_FINDER)
            except Exception:  # offline with an older cache: blank rows only
                kwargs["lines"] = None
        return cls(hf_hub_download(repo_id, f"models/{version}.onnx"), **kwargs)

    def read(self, image: ImageLike, crop: bool = True, split: bool = True) -> str:
        """Read the text in an image of a text line. `image` is a path, a PIL image or a numpy array.

        An image holding several lines one above the other is read line by line (lines joined with "\\n");
        `split=False` reads it as one line. `crop=False` uses the image exactly as given.
        """
        return self.read_many([image], crop=crop, split=split)[0]

    def read_many(self, images: Iterable[ImageLike], crop: bool = True, split: bool = True) -> list[str]:
        """Read many images; lines of similar width are batched together."""
        return [r.text for r in self.recognize(images, crop=crop, split=split)]

    def recognize(self, images: Iterable[ImageLike], crop: bool = True, split: bool = True) -> list[Recognition]:
        """Like `read_many`, with the left-to-right string and a confidence for each image."""
        groups: list[range] = []
        inputs: list[np.ndarray] = []
        for image in images:
            gray = to_gray(image)
            crops = line_crops(gray, split, self.finder.detect if self.finder and split else None) if crop else [gray]
            groups.append(range(len(inputs), len(inputs) + len(crops)))
            inputs += [scale_to_height(c, self.line_height) for c in crops]
        lines = self._recognize_lines(inputs)
        results = []
        for g in groups:
            parts = [lines[i] for i in g if lines[i].text]
            if len(g) == 1 or not parts:
                results.append(lines[g[0]] if len(g) == 1 else Recognition("", "", 0.0))
            else:
                results.append(
                    Recognition(
                        "\n".join(r.text for r in parts),
                        "\n".join(r.visual for r in parts),
                        float(np.mean([r.confidence for r in parts])),
                    )
                )
        return results

    def _recognize_lines(self, inputs: list[np.ndarray]) -> list[Recognition]:
        results: list[Recognition] = [Recognition("", "", 0.0)] * len(inputs)
        for batch in _batches(inputs):
            width = _round_up(max(inputs[i].shape[1] for i in batch) + PAD_RIGHT, 4)
            x = np.zeros((len(batch), 1, self.line_height, width), np.float32)
            for row, i in enumerate(batch):
                x[row, 0, :, : inputs[i].shape[1]] = inputs[i]
            widths = np.array([inputs[i].shape[1] for i in batch], np.int64)
            logprobs, lengths = self.session.run(None, {"image": x, "widths": widths})
            for row, i in enumerate(batch):
                visual, confidences = self._decode(logprobs[row, : lengths[row]])
                visual = visual.strip()
                confidence = float(np.mean(confidences)) if confidences else 0.0
                results[i] = Recognition(logical_from_visual(visual).strip(), visual, confidence)
        return results

    def _decode(self, logprobs: np.ndarray) -> tuple[str, list[float]]:
        """Greedy CTC decoding (class 0 is the blank) -> left-to-right string and each letter's peak probability."""
        best = logprobs.argmax(-1)
        probs = np.exp(logprobs.max(-1))
        chars: list[str] = []
        confidences: list[float] = []
        previous = 0
        for k, p in zip(best, probs):
            if k != 0 and k != previous:
                chars.append(self.alphabet[k - 1])
                confidences.append(float(p))
            elif k != 0:
                confidences[-1] = max(confidences[-1], float(p))
            previous = k
        return "".join(chars), confidences


def preprocess(image: ImageLike, crop: bool = True, line_height: int = LINE_HEIGHT) -> np.ndarray:
    """One line: grayscale, dark text on light paper, cropped like the training lines, scaled to `line_height`;
    ink is 1, paper is 0."""
    gray = to_gray(image)
    if crop:
        gray = line_crops(gray, split=False)[0]
    return scale_to_height(gray, line_height)


def scale_to_height(gray: np.ndarray, line_height: int = LINE_HEIGHT) -> np.ndarray:
    h, w = gray.shape
    new_width = max(8, min(MAX_WIDTH, round(w * line_height / h)))
    resized = cv2.resize(gray, (new_width, line_height), interpolation=cv2.INTER_AREA)
    return 1.0 - resized.astype(np.float32) / 255.0


def to_gray(image: ImageLike) -> np.ndarray:
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return image.astype(np.uint8)
        image = Image.fromarray(image[..., :3].astype(np.uint8))
    return np.asarray(image.convert("L"))


def _paper(gray: np.ndarray) -> np.ndarray:
    """The paper without the text: a wide closing (text strokes are thinner than a third of the image) and a blur."""
    k = max(3, (min(gray.shape) // 3) | 1)
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return cv2.blur(paper, (k, k))


def _stretch(gray: np.ndarray) -> np.ndarray:
    lo, hi = (float(v) for v in np.percentile(gray, (1, 99)))
    if hi - lo < 25:
        return gray
    return np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def _is_dark(gray: np.ndarray) -> bool:
    lo, hi = (float(v) for v in np.percentile(gray, (1, 99)))
    return hi - lo >= 25 and (gray > (lo + hi) / 2).mean() < 0.5  # mostly dark: light text on a dark background


def normalize_contrast(gray: np.ndarray, gentle: bool = False) -> np.ndarray:
    """Dark text on light paper: light text on a dark background is inverted, uneven paper evened out, faint print
    stretched. `gentle` (the image the model reads) evens out and stretches only when the paper is uneven or the
    print faint, since the model was trained on paper with its texture and noise at their natural contrast;
    otherwise (the image used to find the lines) always does both."""
    if min(gray.shape) < 4:
        return gray
    if _is_dark(gray):
        gray = 255 - gray
    if min(gray.shape) >= 8:
        paper = _paper(gray)
        p_lo, p_hi = (float(v) for v in np.percentile(paper, (5, 95)))
        if FLATTEN and (not gentle or p_hi - p_lo > UNEVEN):
            flat = gray.astype(np.float32) / np.maximum(paper.astype(np.float32), 1) * 255
            gray = np.clip(flat, 0, 255).astype(np.uint8)
    lo, hi = (float(v) for v in np.percentile(gray, (1, 99)))
    if not gentle or hi - lo < FAINT:
        gray = _stretch(gray)
    return gray


def _joined(mask: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """The parts of `mask` connected to a seed pixel; falls back to `seeds` when that would flood the image."""
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return seeds
    keep = np.zeros(n, bool)
    keep[np.unique(labels[seeds & mask])] = True
    keep[0] = False
    out = keep[labels] | seeds
    if out.mean() > 0.3 and out.sum() > 3 * max(1, seeds.sum()):  # a pattern joined to the text: not strokes
        return seeds
    return out


def text_bands(ink: np.ndarray) -> list[tuple[int, int]]:
    """Row ranges [top, bottom) that hold a line of text. Thin bands next to a line (dots, vowel marks) join it,
    thin bands farther away are lines of smaller print (or specks, if very thin); a cut-off piece of another
    line at the top or bottom edge is dropped."""
    h, w = ink.shape
    rows = ink.sum(axis=1) > max(1, 0.003 * w)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], rows.astype(np.int8), [0]))))
    runs = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
    if not runs:
        return []
    tallest = max(b - a for a, b in runs)
    joined = [list(runs[0])]  # small gaps are inside a line (between letters, dots and marks), not between lines
    for a, b in runs[1:]:
        if a - joined[-1][1] <= max(1, GAP * tallest):
            joined[-1][1] = b
        else:
            joined.append([a, b])
    runs = [(a, b) for a, b in joined]
    tallest = max(b - a for a, b in runs)
    bands = [[a, b] for a, b in runs if b - a >= 0.4 * tallest]
    lines = []
    for a, b in sorted((r for r in runs if r[1] - r[0] < 0.4 * tallest), key=lambda r: r[0] - r[1]):
        near = min(bands, key=lambda r: max(a - r[1], r[0] - b))
        if max(a - near[1], near[0] - b) <= 0.5 * (near[1] - near[0]):  # dots and marks of the closest line
            near[0], near[1] = min(near[0], a), max(near[1], b)
        elif b - a >= 0.25 * tallest:  # a line of smaller print
            lines.append([a, b])
    bands += lines
    bands.sort()
    full = [r for r in bands if not ((r[0] == 0 or r[1] == h) and r[1] - r[0] < 0.75 * tallest)]
    return [(a, b) for a, b in (full or bands)]


def _ink_in(boxes: list, ink: np.ndarray) -> float:
    """Share of the ink inside the boxes."""
    inside = np.zeros_like(ink)
    for b in boxes:
        inside[int(max(0, b[1])) : int(np.ceil(b[3])), int(max(0, b[0])) : int(np.ceil(b[2]))] = True
    total = int(ink.sum())
    return float((ink & inside).sum()) / total if total else 0.0


def finder_rows(boxes: list, ink: np.ndarray) -> list[tuple[int, int]]:
    """Line boxes -> row ranges [top, bottom): boxes that overlap by half their height are one row; rows less than 0.4
    of the tallest (specks, marks) are dropped; neighbouring rows are cut halfway between them (the finder's boxes of
    touching lines overlap) and trimmed to their ink. A cut-off piece of another line at the top or bottom edge is
    dropped, as in `text_bands`."""
    h = ink.shape[0]
    rows: list[list[float]] = []
    for b in sorted(boxes, key=lambda b: b[1] - b[3]):  # tallest first: specks and marks join the line they sit on
        for r in rows:
            if min(r[1], b[3]) - max(r[0], b[1]) >= 0.5 * min(r[1] - r[0], b[3] - b[1]):
                r[0], r[1] = min(r[0], b[1]), max(r[1], b[3])
                break
        else:
            rows.append([float(b[1]), float(b[3])])
    if not rows:
        return []
    tallest = max(b - a for a, b in rows)
    rows = [r for r in rows if r[1] - r[0] >= 0.4 * tallest]  # a speck or a mark is not a line
    rows.sort()
    rows = [r for r in rows if not ((r[0] <= 1 or r[1] >= h - 1) and r[1] - r[0] < 0.75 * tallest)] or rows
    cuts = [0] + [round((a[1] + b[0]) / 2) for a, b in zip(rows, rows[1:])] + [h]
    out = []
    for (top, bottom), r in zip(zip(cuts, cuts[1:]), rows):
        margin = 0.15 * (r[1] - r[0])  # dots and marks just outside the finder's box, not a neighbour's cut-off piece
        top, bottom = max(top, int(r[0] - margin)), min(bottom, int(np.ceil(r[1] + margin)))
        has = np.flatnonzero(ink[top:bottom].any(axis=1))
        if len(has):
            out.append((top + int(has[0]), top + int(has[-1]) + 1))
    return out


def line_crops(
    gray: np.ndarray, split: bool = True, finder: Callable[[np.ndarray], list] | None = None
) -> list[np.ndarray]:
    """Cut each text line out of an image the way the training lines were cut (margins of about a fifth of the
    line height), after `normalize_contrast`. With `split=False` only the tallest line is kept.

    ``finder`` (image -> line boxes): lines whose ink touches leave no blank row between them; when the finder sees
    more lines than the blank rows show (and its boxes hold most of the ink), its lines are used."""
    g, read = normalize_contrast(gray), normalize_contrast(gray, gentle=True)
    if min(g.shape) < 4 or int(g.max()) - int(g.min()) < 25:
        return [read]
    blurred = cv2.medianBlur(g, 3)
    otsu, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    lo, hi = float(blurred.min()), float(np.percentile(blurred, 99))  # the darkest ink, even when it is a tiny part
    strict, loose = min(otsu, lo + INK_LEVEL * (hi - lo)), min(otsu, lo + 0.8 * (hi - lo))
    ink = blurred <= strict  # the core of the strokes; a patterned background is not ink
    if THIN:  # the blur also removes strokes one pixel wide: take back those joined to a stroke it kept
        ink = _joined(g <= strict, ink)
    soft = _joined(g <= loose, ink) if THIN else blurred <= loose  # stroke edges and light marks, to widen the box
    bands = text_bands(ink)
    if finder is not None and split:
        boxes = finder(g)
        rows = finder_rows(boxes, ink)
        if len(rows) > len(bands) and _ink_in(boxes, ink) >= FINDER_INK:
            bands = rows
    if not bands:
        return [read]
    if not split or len(bands) == 1:
        bands = [max(bands, key=lambda r: r[1] - r[0])]
    height, width = g.shape
    crops = []
    for i, (top, bottom) in enumerate(bands):
        cols = np.flatnonzero(ink[top:bottom].any(axis=0))
        if len(cols) == 0:
            continue
        th = bottom - top
        up = (bands[i - 1][1] + top) // 2 if i > 0 else 0
        down = (bottom + bands[i + 1][0]) // 2 if i + 1 < len(bands) else height
        grow = max(1, round(GROW * th))
        left, right = cols[0], cols[-1] + 1
        need = max(1, 0.003 * (right - left))
        t, b = top, bottom
        while t > max(up, top - grow) and soft[t - 1, left:right].sum() >= need:
            t -= 1
        while b < min(down, bottom + grow) and soft[b, left:right].sum() >= need:
            b += 1
        while left > max(0, cols[0] - grow) and soft[t:b, left - 1].any():
            left -= 1
        while right < min(width, cols[-1] + 1 + grow) and soft[t:b, right].any():
            right += 1
        th = b - t
        pv, ph = max(2, round(0.2 * th)), max(2, round(0.4 * th))
        crops.append(read[max(up, t - pv) : min(down, b + pv), max(0, left - ph) : right + ph])
    return crops or [read]


def trim_margins(gray: np.ndarray, vertical: float = 0.6, horizontal: float = 1.5) -> np.ndarray:
    """Cut blank margins larger than `vertical` / `horizontal` times the text height.

    The model was trained on lines cropped close to the text; very wide margins hurt it,
    normal ones do not, so normal margins are left as they are.
    """
    lo, hi = int(gray.min()), int(gray.max())
    if hi - lo < 40:  # blank or no contrast
        return gray
    ink = gray < (lo + hi) / 2
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    top, bottom, left, right = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    text_height = bottom - top
    pad_v = max(2, int(round(vertical * text_height)))
    pad_h = max(2, int(round(horizontal * text_height)))
    return gray[max(0, top - pad_v) : bottom + pad_v, max(0, left - pad_h) : right + pad_h]


def _batches(inputs: list[np.ndarray]) -> Iterable[list[int]]:
    """Indices grouped by similar width, each group at most BATCH_PIXELS wide in total."""
    order = sorted(range(len(inputs)), key=lambda i: inputs[i].shape[1])
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and (end - start + 1) * inputs[order[end]].shape[1] <= BATCH_PIXELS:
            end += 1
        yield order[start:end]
        start = end


def _round_up(n: int, multiple: int) -> int:
    return -(-n // multiple) * multiple
