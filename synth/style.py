"""Pseudo-writer styles.

A :class:`Style` says how one sample is written: font, size, slant, stroke weight, word spacing, baseline
wander, ink colour, paper, neatness and pen pressure, plus the scan deviations derived from them
(rotation, elastic warp, blur, noise, JPEG, shadow, bleed).

- Deterministic per sample: a style is a pure function of the generator seed and the sample seed, and the
  sample seed is written to the metadata.
- Consistent within a line: one sample = one line = one style; every word of the line is drawn with it.
- Consistent per writer: writer ``w`` has a fixed hand (font family, slant, ink, paper, neatness, ...)
  derived from (generator seed, w); his lines differ only by small per-sample jitter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .fonts import FontBank, FontInfo

# How much of the data each kind of typeface gets: everyday handwriting is Naskh-like; the calligraphic
# faces are a minority on purpose (they are far from running handwriting).
CATEGORY_WEIGHTS = {"naskh": 0.60, "hand": 0.16, "nastaliq": 0.12, "ruqaa": 0.05, "display": 0.07}
INKS = {"black": (30, 30, 34), "blue": (24, 46, 150), "blue-black": (30, 34, 96), "pencil": (84, 84, 88)}
INK_WEIGHTS = {"black": 0.55, "blue": 0.24, "blue-black": 0.08, "pencil": 0.13}
PAPER_WEIGHTS = {"white": 0.46, "cream": 0.16, "yellowed": 0.08, "recycled": 0.10, "lined": 0.10, "grid": 0.05, "sticky": 0.05}
ROTATION = {"line": (0.2, 0.6), "word": (1.5, 4.0)}       # (std, cap) in degrees


@dataclass(frozen=True)
class Style:
    """How one sample is written and scanned (lengths are final-resolution pixels)."""

    seed: int
    writer: int
    font: str                # key of the curated face
    size: float              # 1.0 = the natural size for the canvas
    slant: float             # horizontal shear; > 0 leans the letter tops to the right
    weight: float            # stroke radius added (> 0 = thicker)
    spacing: float           # word gap in em
    baseline: float          # baseline wander amplitude
    ink: str                 # black | blue | blue-black | pencil
    paper: str               # white | cream | yellowed | recycled | lined | grid | sticky | scan
    neatness: float          # 0 = messy, 1 = neat
    pressure: float          # 0 = even stroke, 1 = strong width and flow variation
    rotation: float          # degrees
    elastic: float           # elastic warp amplitude
    blur: float              # Gaussian sigma
    noise: float             # sensor noise sigma
    jpeg: int                # JPEG quality, 0 = not recompressed
    shadow: float            # illumination loss at the darkest point, 0..0.18
    bleed: float             # ink spread into the paper (sigma)
    soft: float              # < 1 = resampled from a lower resolution
    flow: float              # ink opacity variation along the line
    dust: int                # dark specks on the scan

    @property
    def rgb(self) -> tuple[int, int, int]:
        return INKS[self.ink]

    def as_dict(self) -> dict:
        return asdict(self)


def _pick(weights: dict[str, float], rng: np.random.Generator) -> str:
    names = list(weights)
    return names[int(rng.choice(len(names), p=np.array(list(weights.values())) / sum(weights.values())))]


class StyleBank:
    """Samples styles for a generator seed from a font bank."""

    def __init__(self, fonts: FontBank, seed: int, writers: int = 256):
        self.fonts, self.seed, self.writers = fonts, seed, writers
        self.by_category = {c: fonts.in_category(c) for c in CATEGORY_WEIGHTS}
        self.category_weights = {c: w for c, w in CATEGORY_WEIGHTS.items() if self.by_category[c]}
        if not self.category_weights:
            raise ValueError("no usable fonts after the family filter")
        self._writers: dict[int, tuple[FontInfo, dict]] = {}

    def face(self, key: str) -> FontInfo:
        return self.fonts.by_key[key]

    def writer(self, writer: int) -> tuple[FontInfo, dict]:
        """The fixed hand of pseudo-writer `writer`: its face and the base values of the style."""
        if writer not in self._writers:
            rng = np.random.default_rng([self.seed, 1, writer])
            neatness = float(rng.uniform(0.25, 1.0)) ** 0.7
            faces = self.by_category[_pick(self.category_weights, rng)]
            self._writers[writer] = faces[int(rng.integers(len(faces)))], {
                "size": float(rng.uniform(0.94, 1.06)),
                "slant": float(np.clip(rng.normal(0.04, 0.10), -0.22, 0.30)),
                "weight": float(np.clip(rng.normal(0.05, 0.20), -0.30, 0.75)),
                "spacing": float(rng.uniform(0.14, 0.38)),
                "baseline": float(rng.uniform(0, 1.2) * (1.7 - neatness)),
                "ink": _pick(INK_WEIGHTS, rng),
                "paper": _pick(PAPER_WEIGHTS, rng),
                "neatness": neatness,
                "pressure": float(rng.uniform(0, 1)),
            }
        return self._writers[writer]

    def sample(self, seed: int, text: str, kind: str) -> Style:
        """The style of one sample. A writer keeps his own face unless it cannot draw `text`."""
        rng = np.random.default_rng(seed)
        writer = int(rng.integers(self.writers))
        face, base = self.writer(writer)
        if not face.renders(text):
            candidates = self.fonts.faces_for(text)
            if not candidates:
                raise ValueError(f"no curated font can draw {text!r}")
            face = candidates[int(rng.integers(len(candidates)))]
        messy = 1.0 - base["neatness"]
        std, cap = ROTATION[kind]
        return Style(
            seed=seed, writer=writer,
            font=face.key,
            size=base["size"] * float(rng.uniform(0.96, 1.04)),
            slant=float(np.clip(base["slant"] + rng.normal(0, 0.03), -0.25, 0.33)),
            weight=float(np.clip(base["weight"] + rng.normal(0, 0.08), -0.35, 0.9)),
            spacing=base["spacing"], baseline=base["baseline"], ink=base["ink"], paper=base["paper"],
            neatness=base["neatness"], pressure=float(np.clip(base["pressure"] + rng.normal(0, 0.1), 0, 1)),
            rotation=float(np.clip(rng.normal(0, std), -cap, cap)),
            elastic=float(messy * rng.uniform(0.3, 1.0)),
            blur=0.0 if rng.random() < 0.45 else float(rng.uniform(0.1, 0.6 + 0.5 * messy)),
            noise=float(rng.uniform(0, 2.0 + 2.0 * messy)),
            jpeg=0 if rng.random() < 0.45 else int(rng.integers(40, 96)),
            shadow=0.0 if rng.random() < 0.55 else float(rng.uniform(0.04, 0.18)),
            bleed=float(rng.uniform(0, 0.7) * (0.5 + messy)),
            soft=1.0 if rng.random() < 0.85 else float(rng.uniform(0.75, 0.9)),
            flow=float(rng.uniform(0.03, 0.15)),
            dust=int(rng.poisson(1.0)),
        )
