"""Read rendered lines with the ketab-htr ONNX reader on the CPU (greedy CTC) and score them against their text.

    .venv/bin/python -m stroke.recognize stroke/samples/smoke/labels.tsv

`labels.tsv` holds `image_path<TAB>text` per line.  Images are passed as they are (48 px high, ink dark on light
paper, as `scripts/render_poh.py` renders them) with the 16 blank columns the reader saw after each line in
training.  Reported: CER (edit distance summed over the lines / characters), the share of lines read exactly, and
`predictions.tsv` with what was read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import editdistance
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ketab_ocr.bidi import logical_from_visual  # noqa: E402

READER = ROOT / "models/handwriting/ketab-htr-v7.onnx"
PAD_RIGHT = 16  # blank columns after each line, as in ketab-ocr's reader
STRIDE = 4  # px of line per prediction
BATCH_PIXELS = 64 * 1024  # lines x width per batch


class Reader:
    """The ONNX line reader: `image` (B, 1, 48, 4k) with ink = 1 and `widths` (B,) in, log-probs out."""

    def __init__(self, path: Path | str = READER):
        options = ort.SessionOptions()
        options.log_severity_level = 3  # errors only
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.alphabet: list[str] = json.loads(meta["alphabet"])
        self.line_height = int(meta.get("line_height", 48))
        self.version = meta.get("version", "unknown")

    def read(self, images: list[np.ndarray]) -> list[str]:
        """Greedy CTC reading of grayscale line images, in reading order."""
        texts = [""] * len(images)
        for batch in _batches([image.shape[1] for image in images]):
            width = -(-(max(images[i].shape[1] for i in batch) + PAD_RIGHT) // STRIDE) * STRIDE
            x = np.zeros((len(batch), 1, self.line_height, width), np.float32)
            for row, i in enumerate(batch):
                x[row, 0, :, : images[i].shape[1]] = 1.0 - images[i].astype(np.float32) / 255.0
            widths = np.array([images[i].shape[1] for i in batch], np.int64)
            logprobs, lengths = self.session.run(None, {"image": x, "widths": widths})
            for row, i in enumerate(batch):
                best = logprobs[row, : lengths[row]].argmax(-1)
                keep = np.concatenate([[True], (best[1:] != best[:-1])]) & (best != 0)
                texts[i] = logical_from_visual("".join(self.alphabet[k - 1] for k in best[keep])).strip()
        return texts


def _batches(widths: list[int]) -> list[list[int]]:
    """Line indices grouped so that a batch holds at most BATCH_PIXELS (lines x widest line)."""
    order = sorted(range(len(widths)), key=lambda i: widths[i])
    batches: list[list[int]] = []
    for i in order:
        if batches and (len(batches[-1]) + 1) * max(widths[batches[-1][-1]], widths[i]) <= BATCH_PIXELS:
            batches[-1].append(i)
        else:
            batches.append([i])
    return batches


def load_labels(path: Path) -> list[tuple[Path, str]]:
    """`(image, text)` rows of a labels.tsv; paths are relative to the file's folder."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        name, tab, text = line.partition("\t")
        if tab and text:
            rows.append((path.parent / name, text))
    return rows


def error_rates(references: list[str], hypotheses: list[str]) -> dict:
    """CER over all the lines, and the share of lines read exactly."""
    errors = sum(editdistance.eval(ref, hyp) for ref, hyp in zip(references, hypotheses))
    characters = sum(len(ref) for ref in references)
    exact = sum(ref == hyp for ref, hyp in zip(references, hypotheses))
    return {"lines": len(references), "characters": characters, "cer": errors / max(characters, 1), "exact": exact / max(len(references), 1)}


def evaluate(rows: list[tuple[Path, str]], reader: Reader) -> tuple[dict, list[str]]:
    """Read every image of `rows` and score it against its text."""
    images = [np.asarray(Image.open(path).convert("L")) for path, _ in rows]
    read = reader.read(images)
    return error_rates([text for _, text in rows], read), read


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--reader", type=Path, default=READER)
    parser.add_argument("--dump", type=Path, help="TSV to write for every line: image, text, what was read")
    args = parser.parse_args(argv)
    reader = Reader(args.reader)
    rates, read = evaluate(load_labels(args.labels), reader)
    print(f"{reader.version}: {rates['lines']} lines, CER {100 * rates['cer']:.2f}%, exact {100 * rates['exact']:.1f}%")
    if args.dump:
        args.dump.write_text(
            "".join(f"{path}\t{text}\t{hyp}\n" for (path, text), hyp in zip(load_labels(args.labels), read)), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
