"""Text lines to train and evaluate the reader on.

A source is a TSV file with one line per image, `<image path><TAB>text` (a relative path is looked up next to the TSV, then
in the project root, the folder that holds trainer/); a folder that holds `labels.tsv` is a source too.

    image -> a line cut and scaled the way ketab-ocr reads it (48 px high, ink = 1) [-> light augmentation]
          -> batches of lines about as wide as each other, padded to the widest one plus 16 blank px

A training line's target is its text as classes in the order the line shows them (`ketab_ocr.bidi.visual_label`); the
blank (class 0) is never a target. Lines with characters the reader has no class for are left out, and so are lines
too narrow for their text (CTC needs a frame per character, and one more after each doubled one).

Batching: lines go into width buckets and a batch is drawn from one bucket, at most `batch_pixels` pixels (lines x the
bucket's width). Every line is preprocessed once and kept in RAM when the whole set fits in `preload_bytes`, so a small
real set oversampled next to a large synthetic one is not read from disk again and again.
"""

from __future__ import annotations

import os
import random
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler

from ketab_ocr.bidi import visual_label
from ketab_ocr.ocr import MAX_WIDTH, PAD_RIGHT, preprocess

from trainer.model import STRIDE

# OpenCV on one thread in every process: its worker threads do not survive the fork that starts a loader process, and
# a child that then calls OpenCV waits for them forever.
cv2.setNumThreads(1)

ROOT = Path(__file__).resolve().parents[1]

BUCKET_EDGES = (64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, MAX_WIDTH)
SPLIT_NAMES = {"train", "val", "valid", "validation", "test", "dev", "labels"}  # a generic file name: the folder names the source
HEADER_NAMES = {"image_path", "image", "path", "file", "file_name", "filename"}


# ---- sources


@dataclass(frozen=True)
class Source:
    """A TSV of lines and, for training, its weight: how many times each of its lines is presented per epoch."""

    name: str
    tsv: Path
    weight: float = 1.0


def parse_source(spec: str) -> Source:
    """`PATH` or `PATH:WEIGHT`: a TSV file, or a folder with labels.tsv."""
    path, _, tail = spec.rpartition(":")
    weight = 1.0
    if path:
        try:
            weight = float(tail)
            spec = path
        except ValueError:  # "C:\\lines\\train.tsv", or simply no weight
            pass
    tsv = Path(spec)
    if tsv.is_dir():
        tsv = tsv / "labels.tsv"
    if not tsv.is_file():
        raise ValueError(f"{spec} is neither a TSV file nor a folder with labels.tsv")
    if not weight > 0:
        raise ValueError(f"{spec}: a weight has to be positive, not {tail}")
    folder = tsv.parent.name
    return Source(folder if tsv.stem.lower() in SPLIT_NAMES and folder else tsv.stem, tsv, weight)


@dataclass(frozen=True)
class Row:
    path: Path
    text: str


def read_tsv(tsv: Path) -> list[Row]:
    """The lines of a source; the text is in NFC without blanks at its ends."""
    rows, first = [], True
    for number, line in enumerate(tsv.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        path, tab, text = line.partition("\t")
        if not tab:
            raise ValueError(f"{tsv}:{number}: no tab between the image path and the text")
        if first:  # the first row may name the columns
            first = False
            if path.strip().lower() in HEADER_NAMES:
                continue
        image = Path(path.strip())
        if not image.is_absolute():
            beside_tsv = tsv.parent / image
            image = beside_tsv if beside_tsv.exists() else ROOT / image
        rows.append(Row(image, unicodedata.normalize("NFC", text.strip())))
    return rows


def hold_out(rows: list[Row], share: float, seed: int, key: str) -> tuple[list[Row], list[Row]]:
    """Split a source's rows into training rows and `share` held-out ones, a random choice fixed by the seed and key."""
    if share <= 0 or len(rows) < 2:
        return rows, []
    order = list(range(len(rows)))
    random.Random(f"{seed}:{key}").shuffle(order)
    cut = min(len(rows) - 1, max(1, round(len(rows) * share)))
    train, held = sorted(order[cut:]), sorted(order[:cut])
    return [rows[i] for i in train], [rows[i] for i in held]


# ---- samples


@dataclass(frozen=True)
class Sample:
    """One line: its image and text, and to train with its target as classes in visual order (`None` when the text has
    characters the reader has no class for). `width` is the image's width at the reader's line height, read from its
    header: it only decides which lines share a batch."""

    path: Path
    text: str
    source: str
    target: tuple[int, ...] | None
    width: int


def starts_ltr(text: str) -> bool:
    """Whether the first strong character of the text reads left to right (Latin text in a Persian line)."""
    for ch in text:
        kind = unicodedata.bidirectional(ch)
        if kind in ("R", "AL"):
            return False
        if kind == "L":
            return True
    return False


def _width(path: Path, line_height: int) -> int:
    with Image.open(path) as image:
        w, h = image.size
    return max(8, min(MAX_WIDTH, round(w * line_height / h)))


def _widths(rows: list[Row], line_height: int) -> np.ndarray:
    """Width of every image at `line_height` from its header alone (an image with margins gets narrower once cut)."""
    threads = min(16, os.cpu_count() or 1)
    with ThreadPoolExecutor(threads) as pool:
        widths = pool.map(lambda row: _width(row.path, line_height), rows, chunksize=max(1, len(rows) // (8 * threads)))
        return np.fromiter(widths, np.int64, len(rows))


def training_samples(
    rows: list[Row], index: dict[str, int], line_height: int, source: str, unknown: str = "skip"
) -> tuple[list[Sample], dict]:
    """Rows -> the lines the reader can learn from, and what was left out: how many had no text or too few frames for
    it, and which characters without a class were in how many of them. A line with such a character is left out
    (`unknown="skip"`) or the character is left out of its target (`"strip"`)."""
    samples, left_out, missing = [], Counter(), Counter()
    for row, width in zip(rows, _widths(rows, line_height)):
        if not row.text:
            left_out["empty"] += 1
            continue
        visual = visual_label(row.text, base=0 if starts_ltr(row.text) else 1)
        unknown_here = set(visual) - index.keys()
        if unknown_here and unknown == "skip":
            missing.update(unknown_here)
            left_out["unknown character"] += 1
            continue
        target = tuple(index[ch] for ch in visual if ch in index)
        doubled = sum(a == b for a, b in zip(target, target[1:]))
        if not target:
            left_out["empty"] += 1
        elif (width + STRIDE - 1) // STRIDE < len(target) + doubled:  # too narrow to spell the text out
            left_out["too narrow"] += 1
        else:
            samples.append(Sample(row.path, row.text, source, target, width))
    return samples, {"left_out": left_out, "unknown_characters": missing}


def evaluation_samples(rows: list[Row], line_height: int, source: str) -> list[Sample]:
    """Every line: characters the reader has no class for stay in the text, where they count as errors."""
    return [Sample(row.path, row.text, source, None, width) for row, width in zip(rows, _widths(rows, line_height))]


# ---- reading and changing a line


class Augment:
    """Light changes that leave a line readable: a little wider, sheared, tilted or shifted; heavier, fainter, thicker
    or thinner ink; blur; noise; specks. Applied to the scaled line (ink = 1, paper = 0); the text does not change."""

    def __call__(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if rng.random() < 0.5:
            image = _move(image, rng)
        if rng.random() < 0.3:
            image = image**rng.uniform(0.7, 1.4)  # heavier or lighter ink
        if rng.random() < 0.2:
            image = image * rng.uniform(0.6, 0.95)  # faint ink
        if rng.random() < 0.2:
            image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.3, 1.0))
        if rng.random() < 0.2:
            image = image + rng.normal(0.0, rng.uniform(0.01, 0.06), image.shape).astype(np.float32)
        if rng.random() < 0.3:  # thicker or thinner strokes
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            image = cv2.dilate(image, kernel) if rng.random() < 0.5 else cv2.erode(image, kernel)
        if rng.random() < 0.15:  # specks of dirt
            image = image.copy()
            for _ in range(int(rng.integers(1, 5))):
                x, y = int(rng.integers(image.shape[1])), int(rng.integers(image.shape[0]))
                cv2.circle(image, (x, y), 1, float(rng.uniform(0.5, 1.0)), -1)
        return np.clip(image, 0.0, 1.0)


def _move(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A little wider or narrower, sheared, tilted or shifted; the height stays."""
    h, w = image.shape
    scale, shear, tilt = rng.uniform(0.92, 1.08), rng.uniform(-0.03, 0.03), rng.uniform(-0.01, 0.01)
    move = np.array([[scale, shear, rng.uniform(-3, 3)], [scale * tilt, 1.0, rng.uniform(-1.5, 1.5)]], np.float32)
    size = (max(8, round(w * scale)), h)
    return cv2.warpAffine(image, move, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


class LineDataset(Dataset):
    """The lines by index. `index = epoch * len(self) + i` (WidthBatches folds the epoch in) says which epoch's
    augmentation to apply, so a line changes from one epoch to the next in whichever process reads it."""

    def __init__(self, samples, line_height: int, crop: bool = True, augment: Augment | None = None, seed: int = 0):
        self.samples = list(samples)
        self.line_height = line_height
        self.crop = crop
        self.augment = augment
        self.seed = seed
        self.preloaded, self.ram_bytes = False, 0
        self._cache: list[np.ndarray | None] = [None] * len(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, code: int) -> tuple[np.ndarray, Sample]:
        epoch, i = divmod(int(code), len(self))
        sample = self.samples[i]
        image = self._cache[i] if self.preloaded else self._read(i)
        if self.augment is not None:
            image = self.augment(image, np.random.default_rng([self.seed, epoch, i]))
        return image, sample

    def _read(self, i: int) -> np.ndarray:
        sample = self.samples[i]
        try:
            return preprocess(sample.path, crop=self.crop, line_height=self.line_height)
        except OSError as error:  # a missing, truncated or empty image
            raise ValueError(f"{sample.source}: cannot read {sample.path}: {error}") from error

    def preload(self, max_bytes: int) -> None:
        """Preprocess every line once, into RAM the loader processes share (they are forked after this) - only when all
        the lines fit in `max_bytes`."""
        need = sum(4 * self.line_height * sample.width for sample in self.samples)
        if max_bytes <= 0 or not self.samples or need > max_bytes:
            return

        def read(i: int) -> tuple[int, np.ndarray]:
            image = self._read(i)
            image.flags.writeable = False
            return i, image

        threads = min(16, os.cpu_count() or 1)
        with ThreadPoolExecutor(threads) as pool:
            for i, image in pool.map(read, range(len(self.samples)), chunksize=max(1, len(self.samples) // (8 * threads))):
                self._cache[i] = image
                self.ram_bytes += image.nbytes
        self.preloaded = True


def _one_thread(_):
    """In a loader process: OpenCV and torch on one thread each, as several processes read lines side by side."""
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def _stack(images: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """Lines -> (batch, 1, height, width) with 16 blank px after the widest one, and each line's width."""
    width = -(-(max(image.shape[1] for image in images) + PAD_RIGHT) // STRIDE) * STRIDE
    x = np.zeros((len(images), 1, images[0].shape[0], width), np.float32)
    for row, image in enumerate(images):
        x[row, 0, :, : image.shape[1]] = image
    return torch.from_numpy(x), torch.tensor([image.shape[1] for image in images], dtype=torch.int64)


def collate_train(items: list[tuple[np.ndarray, Sample]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> images, widths, targets (all in one row) and target lengths."""
    x, widths = _stack([image for image, _ in items])
    targets = torch.tensor([c for _, sample in items for c in sample.target], dtype=torch.int64)
    return x, widths, targets, torch.tensor([len(sample.target) for _, sample in items], dtype=torch.int64)


def collate_eval(items: list[tuple[np.ndarray, Sample]]) -> tuple[torch.Tensor, torch.Tensor, list[Sample]]:
    """-> images, widths and the samples, with the text to compare against."""
    x, widths = _stack([image for image, _ in items])
    return x, widths, [sample for _, sample in items]


# ---- batches


class WidthBatches(Sampler[list[int]]):
    """The batches of one epoch: each from a single width bucket, at most `max_pixels` pixels (lines x the bucket's
    width), in a random order. Indices are `epoch * lines + i`, so a line is augmented differently in every epoch and an
    epoch can be replayed after a resume. `groups` are (dataset indices of a source, its weight): a source's lines are
    presented `weight` times per epoch, each line as evenly as that allows."""

    def __init__(self, dataset: LineDataset, groups, max_pixels: int, seed: int, shuffle: bool = True):
        self.count = len(dataset)
        self.widths = np.array([sample.width for sample in dataset.samples], np.int64)
        self.groups, self.max_pixels, self.seed, self.shuffle = groups, max_pixels, seed, shuffle
        self.batches: list[list[int]] = []
        for members, weight in groups:
            if not len(members):
                raise ValueError("a source without lines cannot be presented")
            if not round(weight * len(members)):
                raise ValueError(f"weight {weight} presents no line of a source with {len(members)} lines")

    def set_epoch(self, epoch: int) -> None:
        """Plan the epoch: has to precede `len()` and `iter()`."""
        rng = np.random.default_rng([self.seed, epoch])
        picked = []
        for members, weight in self.groups:
            count = round(weight * len(members))
            shuffles = [rng.permutation(members) for _ in range(-(-count // len(members)))]
            picked.append(np.concatenate(shuffles)[:count])
        picked = np.concatenate(picked)
        codes = picked + epoch * self.count
        buckets = np.searchsorted(BUCKET_EDGES, self.widths[picked], side="left")
        batches = []
        for bucket in np.unique(buckets):
            group = codes[buckets == bucket]
            if self.shuffle:
                rng.shuffle(group)
            size = max(1, self.max_pixels // (BUCKET_EDGES[bucket] + PAD_RIGHT))
            batches += [group[start : start + size].tolist() for start in range(0, len(group), size)]
        if self.shuffle:
            batches = [batches[k] for k in rng.permutation(len(batches))]
        self.batches = batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


# ---- loaders


@dataclass(frozen=True)
class LineOptions:
    """How lines are read and batched."""

    line_height: int
    batch_pixels: int = 64 * 1024
    workers: int = 0
    crop: bool = True
    augment: bool = False
    preload_bytes: int = 512 * 2**20
    seed: int = 0


class Lines(NamedTuple):
    """A dataset, its batch plan and the loader reading it."""

    dataset: LineDataset
    batches: WidthBatches
    loader: DataLoader


def line_loader(dataset: LineDataset, batches: WidthBatches, collate, workers: int = 0) -> DataLoader:
    return DataLoader(
        dataset,
        batch_sampler=batches,
        collate_fn=collate,
        num_workers=workers,
        persistent_workers=workers > 0,
        prefetch_factor=2 if workers else None,
        worker_init_fn=_one_thread,
        pin_memory=torch.cuda.is_available(),
    )


def training_lines(sources: list[Source], samples: list[list[Sample]], options: LineOptions) -> Lines:
    """The training loader over the samples of every source: `sources[i]` presents `samples[i]` its weight times."""
    dataset = LineDataset(
        [sample for group in samples for sample in group],
        options.line_height,
        crop=options.crop,
        augment=Augment() if options.augment else None,
        seed=options.seed,
    )
    dataset.preload(options.preload_bytes)
    groups, start = [], 0
    for source, group in zip(sources, samples):
        groups.append((np.arange(start, start + len(group), dtype=np.int64), source.weight))
        start += len(group)
    batches = WidthBatches(dataset, groups, options.batch_pixels, options.seed)
    return Lines(dataset, batches, line_loader(dataset, batches, collate_train, options.workers))


def evaluation_lines(samples: list[Sample], options: LineOptions) -> Lines:
    """The evaluation loader: every line once, no augmentation."""
    dataset = LineDataset(samples, options.line_height, crop=options.crop)
    dataset.preload(options.preload_bytes)
    batches = WidthBatches(dataset, [(np.arange(len(samples), dtype=np.int64), 1.0)], options.batch_pixels, 0, shuffle=False)
    batches.set_epoch(0)
    return Lines(dataset, batches, line_loader(dataset, batches, collate_eval, 0 if dataset.preloaded else options.workers))
