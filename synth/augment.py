"""Deviations that turn a font render into something that looks hand-written and scanned.

Geometric, on the 4x ink before downsampling: rotation + slant + zoom-to-fit, elastic warp, baseline wander,
dot and diacritic jitter, stroke thickness and contour roughness through a signed distance transform.
Photometric, on the output pixels: ink colour and flow, bleed, paper (procedural textures, ruled or squared
paper, or blank scans), shadows, perspective, low-resolution resampling, blur, noise, dust, JPEG.

Label-preserving by construction: nothing here may change what the text says.

- No flip, crop, occlusion or erasure. Dots and diacritics move by less than 1 px and are never dropped.
- Warps are smooth and bounded, and the ink is zoomed until it fits inside the canvas with a free margin.
- Blur (sigma <= 1.1 px at 48 px line height) and noise are bounded so the text stays readable.
- Ruled paper is generated in the ink's own coordinates and warped together with it, so the text sits on it.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .render import LINE, LINE_PAD, SCALE, WIDTH_STEP, Ink
from .style import Style

MAX_BLUR = 1.1
WAVELENGTH = 9 * SCALE                 # hi-res px: the slow wobble of a hand writing along a line
MIN_STROKE = 0.05             # of the canvas height: no stroke thinner than this (real lines measure 3..4 px)


@dataclass(frozen=True)
class Paper:
    rgb: tuple[int, int, int]
    grain: float                 # fine per-pixel noise
    mottle: float                # slow blotches


PAPERS = {
    "white": Paper((249, 249, 246), 1.6, 2.5),
    "cream": Paper((247, 240, 221), 2.0, 4.0),
    "yellowed": Paper((236, 224, 188), 2.6, 6.0),
    "recycled": Paper((226, 227, 220), 4.0, 6.0),
    "lined": Paper((250, 250, 248), 1.6, 2.5),
    "grid": Paper((249, 249, 244), 1.6, 2.5),
    "sticky": Paper((250, 232, 140), 2.0, 3.0),
}


@dataclass(frozen=True)
class Rules:
    """Ruled / squared paper: a coverage mask in the ink's hi-res coordinates and the colour of the lines."""

    mask: np.ndarray
    rgb: tuple[int, int, int]


@dataclass(frozen=True)
class Transform:
    """Where the hi-res ink went: dst = center + matrix @ (src - center), then `crop` columns were cut on the left."""

    matrix: np.ndarray
    center: tuple[float, float]
    crop: int

    def points(self, points: list | np.ndarray, final: bool = True) -> np.ndarray:
        pts = np.asarray(points, np.float32)                       # (N, 2) points or (N, 4) boxes
        moved = (pts.reshape(-1, 2) - self.center) @ self.matrix.T + self.center
        moved[:, 0] -= self.crop
        if final:
            moved /= SCALE
        return moved.reshape(pts.shape)


def _field(rng: np.random.Generator, shape: tuple[int, int], cell: float, amplitude: float) -> np.ndarray:
    """Smooth random field in [-amplitude, amplitude]: a coarse random grid stretched over the shape."""
    h, w = shape
    grid = rng.random((max(2, round(h / cell) + 1), max(2, round(w / cell) + 1)), dtype=np.float32) * 2 - 1
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC) * amplitude


def _paste(target: np.ndarray, patch: np.ndarray, x: int, y: int) -> None:
    """Max-composite `patch` at (x, y), clipped to the target."""
    h, w = patch.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, target.shape[1]), min(y + h, target.shape[0])
    if x1 > x0 and y1 > y0:
        region = target[y0:y1, x0:x1]
        np.maximum(region, patch[y0 - y:y1 - y, x0 - x:x1 - x], out=region)


# --------------------------------------------------------------------------------------------
# paper geometry (made before the warp so that it is warped together with the ink)
# --------------------------------------------------------------------------------------------

def paper_structure(shape: tuple[int, int], baseline: float, em: float, rng: np.random.Generator, paper: str) -> Rules | None:
    """Ruled or squared paper under the text; the handwriting rests on the rule just below the baseline."""
    if paper not in ("lined", "grid"):
        return None
    height, width = shape
    mask = np.zeros(shape, np.float32)
    thick = max(2, round(0.045 * em))
    pitch = max(1, round(em * float(rng.uniform(0.85, 1.25))))
    for row in range(round(baseline + 0.16 * em), -1, -pitch):
        top = max(row - thick // 2, 0)
        mask[top:top + thick, :] = 1
    if paper == "grid":
        step = max(1, round(em * float(rng.uniform(0.9, 1.3))))
        for column in range(int(rng.integers(0, step)), width, step):
            mask[:, column:column + thick] = 1
    return Rules(mask, (140, 165, 215) if rng.random() < 0.7 else (172, 172, 174))


# --------------------------------------------------------------------------------------------
# geometric deviations on the hi-res ink
# --------------------------------------------------------------------------------------------

def warp(ink: Ink, rules: Rules | None, rng: np.random.Generator, style: Style) -> tuple[Ink, Rules | None, Transform]:
    """Rotate, slant and elastically bend the ink (and its paper), zooming it back in when it would not fit.

    Rotation and slant turn about the middle of the baseline, so the baseline row stays where it was.
    """
    height, width = ink.alpha.shape
    center = (width / 2, ink.baseline)
    cos, sin = math.cos(math.radians(style.rotation)), math.sin(math.radians(style.rotation))
    # Keep free what the later steps add: 2 px, the stroke growth, the warp and the wander.
    margin = SCALE * (2.0 + max(style.weight, 0) + style.elastic + style.baseline)
    rows = np.flatnonzero((ink.alpha > 0.02).any(axis=1))
    zoom = 1.0
    if rows.size:
        cols = np.flatnonzero((ink.alpha > 0.02).any(axis=0))
        dx = np.array([cols[0], cols[-1]], np.float32) - center[0]
        dy = np.array([rows[0], rows[-1]], np.float32) - center[1]
        turned = center[1] + sin * dx[:, None] + cos * dy[None, :]      # y of the four ink corners
        up, down = center[1] - turned.min(), turned.max() - center[1]
        zoom = min(1.0,
                   (center[1] - margin) / up if up > center[1] - margin else 1.0,
                   (height - margin - center[1]) / down if down > height - margin - center[1] else 1.0)

    bend = style.elastic * SCALE                                           # hi-res px
    ex = _field(rng, ink.alpha.shape, WAVELENGTH, bend) if bend > 0.2 else None
    ey = _field(rng, ink.alpha.shape, WAVELENGTH, bend) if bend > 0.2 else None
    if style.baseline > 0.05:                                               # the baseline strays and comes back
        x = np.arange(width, dtype=np.float32)
        wander = 0.7 * np.sin(2 * np.pi * x / width * rng.uniform(0.8, 1.6) + rng.uniform(0, 6.283))
        wander += 0.3 * np.sin(2 * np.pi * x / width * rng.uniform(2.5, 4.5) + rng.uniform(0, 6.283))
        ey = (ey if ey is not None else 0) + np.float32(style.baseline * SCALE) * wander[None, :]
    if style.rotation == 0 and style.slant == 0 and zoom == 1 and ex is None and ey is None:
        return ink, rules, Transform(np.eye(2, dtype=np.float32), center, 0)

    # Inverse map: source = center + M @ (target - center) + bending, M = Shear^-1 @ Rotation^-1 / zoom.
    m00, m01 = (cos - style.slant * sin) / zoom, (sin + style.slant * cos) / zoom
    m10, m11 = -sin / zoom, cos / zoom
    dx = (np.arange(width, dtype=np.float32) - center[0])[None, :]
    dy = (np.arange(height, dtype=np.float32) - center[1])[:, None]
    map_x = center[0] + m00 * dx + m01 * dy
    map_y = center[1] + m10 * dx + m11 * dy
    if ex is not None:
        map_x, map_y = map_x + ex, map_y + ey
    elif ey is not None:
        map_y = map_y + ey

    def remap(image: np.ndarray) -> np.ndarray:
        return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    mask = None if rules is None else remap(rules.mask)
    alpha = remap(ink.alpha)
    crop = 0
    if ink.canvas is LINE and zoom < 1:                                    # keep the margins the writer left
        pads = sum(LINE_PAD) * SCALE
        final = min(width, math.ceil(((width - pads) * zoom + pads) / SCALE / WIDTH_STEP) * WIDTH_STEP * SCALE)
        crop = (width - final) // 2
        alpha, mask = alpha[:, crop:crop + final], None if mask is None else mask[:, crop:crop + final]
    forward = zoom * np.array([[cos, -style.slant * cos - sin], [sin, cos - style.slant * sin]], np.float32)
    ink.alpha, ink.zoom = alpha, zoom
    return ink, None if mask is None else Rules(mask, rules.rgb), Transform(forward, center, crop)


def jitter_marks(ink: Ink, boxes: list[tuple[int, int, int, int]], rng: np.random.Generator, style: Style) -> None:
    """Nudge detached dots and diacritics (in place) the way a hurried hand places them. Never drops one."""
    em = ink.em
    reach = int((1.0 - style.neatness) * 0.9 * SCALE)
    if reach < 1 or not boxes:
        return
    mask = (ink.alpha > 0.5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    small = [i for i in range(1, count)
             if stats[i, cv2.CC_STAT_AREA] < 0.09 * em * em and stats[i, 2] < 0.45 * em and stats[i, 3] < 0.45 * em]
    if not small:
        return
    ink_of = [int(mask[y0:y1, x0:x1].sum()) for x0, y0, x1, y1 in boxes]

    def inside(x: float, y: float, box: tuple[int, int, int, int]) -> bool:
        return box[0] <= x < box[2] and box[1] <= y < box[3]

    for i in small:
        x, y, w, h, area = (int(v) for v in stats[i])
        owner = next((k for k, box in enumerate(boxes) if inside(x + w / 2, y + h / 2, box)), None)
        if owner is None or area > 0.3 * ink_of[owner]:           # most of a (tiny) word: it stays
            continue
        piece = ink.alpha[y:y + h, x:x + w] * (labels[y:y + h, x:x + w] == i)
        ink.alpha[y:y + h, x:x + w][labels[y:y + h, x:x + w] == i] = 0
        shift = rng.integers(-reach, reach + 1, 2)
        _paste(ink.alpha, piece, x + int(shift[0]), y + int(shift[1]))


def restroke(ink: Ink, rng: np.random.Generator, style: Style) -> None:
    """Thin or thicken the strokes and roughen their edges through a signed distance transform (in place).
    A readable minimum stroke width is always kept."""
    mask = (ink.alpha > 0.5).astype(np.uint8)
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    signed = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5) - inside      # < 0 inside the ink, in hi-res px
    radius = np.float32(style.weight * SCALE)
    if style.pressure > 0.15:                                           # the pen presses harder and lighter
        radius = radius + style.pressure * 0.30 * SCALE * _field(rng, (1, ink.alpha.shape[1]), 2.5 * ink.em, 1.0)
    if style.neatness < 0.9:                                            # contour roughness
        radius = radius + (1 - style.neatness) * 0.28 * SCALE * _field(rng, ink.alpha.shape, 3, 1.0)
    # No stroke thinner than MIN_STROKE of the canvas height. In a stroke of width w the distance to the edge
    # averages w / 4 for the whole sample and peaks at w / 2 locally, so both the average stroke and the thin
    # connectors of a calligraphic face are brought up to it (a thinning radius is thereby capped).
    minimum = MIN_STROKE * ink.canvas.height * SCALE
    radius = np.maximum(radius, (minimum - 4 * inside.sum() / max(int(mask.sum()), 1)) / 2)
    reach = 2 * math.ceil(minimum / 2) + 1
    widest = 2 * cv2.dilate(inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    radius = np.maximum(radius, (minimum - widest) / 2)
    ink.alpha = np.clip(0.5 - (signed - radius) / 1.6, 0.0, 1.0)


# --------------------------------------------------------------------------------------------
# photometric deviations on the output pixels
# --------------------------------------------------------------------------------------------

def load_scans(folder: str | Path | None) -> list[np.ndarray] | None:
    """Blank paper scans (any image format) to take paper texture from; None when there are none."""
    if not folder or not Path(folder).is_dir():
        return None
    scans = [gray for gray in (cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in sorted(Path(folder).iterdir()))
             if gray is not None and gray.size]
    return scans or None


def _texture(rng: np.random.Generator, paper: Paper, shape: tuple[int, int], scans: list[np.ndarray] | None) -> np.ndarray:
    """Paper as a gray offset field around 0: a blank-scan crop, or slow blotches plus fine grain."""
    h, w = shape
    if scans is not None and rng.random() < 0.5:
        scan = scans[int(rng.integers(len(scans)))].astype(np.float32)
        sh, sw = scan.shape
        if sh < h or sw < w:
            scan = cv2.resize(scan, (max(sw, w), max(sh, h)), interpolation=cv2.INTER_CUBIC)
            sh, sw = scan.shape
        y, x = int(rng.integers(0, sh - h + 1)), int(rng.integers(0, sw - w + 1))
        crop = scan[y:y + h, x:x + w]
        return crop - np.float32(np.median(crop))
    return _field(rng, shape, max(h, 8), paper.mottle) + rng.normal(0, paper.grain, shape).astype(np.float32)


def _perspective(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """A mild keystone (a page photographed not quite flat): corners move by a few pixels at most."""
    h, w = shape
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    moved = corners + rng.uniform(-1, 1, (4, 2)).astype(np.float32) * np.float32([0.08 * h, 0.06 * h]) * rng.uniform(0.3, 1.0)
    return cv2.getPerspectiveTransform(corners, moved)


def _speckle(gray: np.ndarray, rng: np.random.Generator, count: int) -> None:
    """Dust on the scanner glass: a few small dark dots (in place)."""
    h, w = gray.shape
    for _ in range(count):
        cx, cy, radius = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.6, 1.4)
        x0, y0 = int(cx) - 2, int(cy) - 2
        ys, xs = np.ogrid[y0:y0 + 5, x0:x0 + 5]
        disk = (xs - cx) ** 2 + (ys - cy) ** 2 <= radius * radius
        ax, ay = max(x0, 0), max(y0, 0)                             # the part of the window inside the image
        window = gray[ay:y0 + 5, ax:x0 + 5]
        window[disk[ay - y0:ay - y0 + window.shape[0], ax - x0:ax - x0 + window.shape[1]]] -= rng.uniform(40, 120)


def _jpeg(gray: np.ndarray, quality: int) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(gray).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return np.asarray(Image.open(buffer))                          # 8-bit grayscale again


def _stroke_width(alpha: np.ndarray) -> float:
    """Mean stroke width in output px: in a stroke of width w the distance to the edge averages w / 4."""
    mask = (alpha > 0.5).astype(np.uint8)
    return 4 * cv2.distanceTransform(mask, cv2.DIST_L2, 5).sum() / max(int(mask.sum()), 1)


def photometric(alpha: np.ndarray, rules: Rules | None, rng: np.random.Generator, style: Style,
                scans: list[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Ink coverage on paper -> (8-bit grayscale scan, the ink coverage it shows): dark ink on light paper.
    The coverage comes back because the scan steps move it (perspective); it is the truth for the checks."""
    h, w = alpha.shape
    paper = PAPERS[style.paper]
    texture = _texture(rng, paper, alpha.shape, scans)
    image = np.array(paper.rgb, np.float32) * (1.0 + texture[..., None] / 255.0)
    if rules is not None:
        image = image * (1.0 - rules.mask[..., None]) + np.array(rules.rgb, np.float32) * rules.mask[..., None]

    ink = alpha
    if style.bleed > 0.05:                                              # ink spreads into the fibres: a soft
        halo = np.clip(cv2.GaussianBlur(ink, (0, 0), style.bleed) - 0.15, 0, 1) * 0.6   # grey fringe
        ink = np.maximum(ink, halo)                                     # ... that never lightens the core
    if style.pressure > 0.1:                                            # ink flow fades and returns along the line
        ink = ink * (1.0 - style.flow * style.pressure * (_field(rng, (1, w), 24, 1.0) * 0.5 + 0.5))
        grain = 0.15 if style.ink == "pencil" else 0.05                 # a pencil shows the tooth of the paper
        ink = ink * (1.0 - grain * style.pressure * (_field(rng, (h, w), 2, 1.0) * 0.5 + 0.5))
    ink_rgb = np.array(style.rgb, np.float32) * float(rng.uniform(0.9, 1.15))
    image = image * (1.0 - ink[..., None]) + ink_rgb * ink[..., None]
    if style.shadow > 0:                                                # uneven lighting, a hand's shadow
        shade = _field(rng, (h, w), max(h, 8) * 1.2, 1.0) * 0.5 + 0.5
        image = image * (1.0 - style.shadow * shade)[..., None]
    gray = image @ np.float32([0.299, 0.587, 0.114])

    if rng.random() < 0.5:                                              # the page is not quite flat
        matrix, size = _perspective(rng, gray.shape), (w, h)

        def tilt(plane: np.ndarray) -> np.ndarray:
            return cv2.warpPerspective(plane, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        gray, ink = tilt(gray), tilt(ink)
    if style.soft < 1:                                                  # photographed at a lower resolution
        small = cv2.resize(gray, None, fx=style.soft, fy=style.soft, interpolation=cv2.INTER_AREA)
        gray = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if style.blur > 0.15:                                               # never more than the strokes can take
        sigma = min(style.blur, MAX_BLUR, 0.4 * _stroke_width(ink), 0.3 * MIN_STROKE * h)
        gray = cv2.GaussianBlur(gray, (0, 0), sigma)
    gray = gray + rng.normal(0.0, style.noise, (h, w)).astype(np.float32)
    if style.dust:
        _speckle(gray, rng, style.dust)
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    return (_jpeg(gray, style.jpeg) if style.jpeg else gray), np.clip(ink, 0, 1)
