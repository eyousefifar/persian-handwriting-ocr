"""What the fastdecode tools measure on: the benchmark subsets, their posteriors, and their error rates.

The benchmark is three test sets as `trainer.eval_lm` reads them: MPHD test (754 lines), POH Text test (1261) and the
first 500 MR3z4 lines.  The reader's posteriors (log-probabilities per frame) are computed once and kept in
`_cache/`, so decoding experiments do not read images again.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from ketab_ocr.bidi import logical_from_visual  # noqa: E402
from trainer.data import LineOptions, Sample, evaluation_lines, evaluation_samples, read_tsv  # noqa: E402
from trainer.metrics import ErrorRates  # noqa: E402
from trainer.model import LoadedReader  # noqa: E402

CACHE = ROOT / "fastdecode" / "_cache"
# (source, TSV, lines or None for all of it)
BENCH = (
    ("mphd", "data/prepared/mphd/test.tsv", None),
    ("poh_text", "data/poh_text/test.tsv", None),
    ("mr3z4_lines", "data/prepared/mr3z4_lines/test.tsv", 500),
)


@dataclass
class Lines:
    """A benchmark subset: its samples, in TSV order, and (once read) the reader's posteriors per line."""

    name: str
    samples: list[Sample]
    pieces: list[np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.samples)


def load_sets(specs=BENCH, line_height: int = 48) -> list[Lines]:
    """The benchmark subsets (or the `(name, tsv, limit)` given), without posteriors."""
    sets = []
    for name, tsv, limit in specs:
        rows = read_tsv(ROOT / tsv if not Path(tsv).is_absolute() else Path(tsv))[:limit]
        sets.append(Lines(name, evaluation_samples(rows, line_height, name)))
    return sets


def posteriors(reader: LoadedReader, lines: Lines, batch_pixels: int = 256 * 1024, device: str | None = None,
               cache: bool = True) -> list[np.ndarray]:
    """float32 (frames, classes) log-probabilities of every line of `lines`, in its order; kept in `_cache/`."""
    path = CACHE / f"{reader.version}_{lines.name}_{len(lines)}.npz"
    if cache and path.exists():
        with np.load(path) as saved:
            frames, lengths = saved["frames"], saved["lengths"]
        bounds = np.cumsum([0, *lengths])
        return [frames[a:b] for a, b in zip(bounds, bounds[1:])]
    loader = evaluation_lines(lines.samples, LineOptions(reader.line_height, batch_pixels, 8, crop=False))
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    reader.model.to(device).eval()
    pieces: list[np.ndarray | None] = [None] * len(lines)
    with torch.no_grad():
        for indices, (x, widths, _) in zip(loader.batches, loader.loader):
            logprobs, lengths = reader.model(x.to(device, non_blocking=True), widths.to(device, non_blocking=True))
            logprobs, lengths = logprobs.float().cpu().numpy(), lengths.cpu().numpy()
            for row, index in enumerate(indices):
                pieces[index] = logprobs[row, : lengths[row]].copy()
    done = [p for p in pieces if p is not None]
    assert len(done) == len(lines), "some lines were not read"
    if cache:
        CACHE.mkdir(exist_ok=True)
        np.savez(path, frames=np.concatenate(done), lengths=np.fromiter((len(p) for p in done), np.int32, len(done)))
    return done


def texts_logical(texts: list[str]) -> list[str]:
    """Decoder texts (visual order) -> the logical, stripped text the metrics compare."""
    return [logical_from_visual(" ".join(text.split())).strip() for text in texts]


def rates(samples: list[Sample], texts: list[str]) -> dict:
    """CER/WER of `texts` (logical order) against the samples, overall and per source (`trainer.metrics.ErrorRates`)."""
    error = ErrorRates()
    for sample, text in zip(samples, texts):
        error.add(sample.text, text, sample.source)
    return error.rates()

