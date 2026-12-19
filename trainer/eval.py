"""Read labelled lines with a reader and measure it: character error rate (CER), word error rate (WER) and exact
lines, per source and overall.

    .venv/bin/python -m trainer.eval --weights models/pytorch/v9.safetensors --data data/prepared/mphd/test.tsv
    .venv/bin/python -m trainer.eval --weights runs/mphd/best.safetensors --data a.tsv --data a_folder --dump preds.tsv

Each --data is a TSV file (one `image_path<TAB>text` per line) or a folder with `labels.tsv`. CER is the edit distance
between a line and what the reader made of it, summed over the lines and divided by the number of characters; WER is
the same over words. Lines keep characters the reader has no class for: they count as errors. --dump writes
`source<TAB>image<TAB>text<TAB>read<TAB>distance` for every line.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

if __package__ in (None, ""):  # run as a script: python trainer/eval.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trainer.data import LineOptions, evaluation_lines, evaluation_samples, parse_source, read_tsv
from trainer.metrics import ErrorRates
from trainer.model import decode, load_reader

ROOT = Path(__file__).resolve().parents[1]


def pick_device(name: str | None) -> torch.device:
    """--device, or the best one there is: cuda, then mps, then the cpu."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate(model, alphabet: list[str], loader, device: torch.device, records: list | None = None) -> dict:
    """Read every line of `loader` (trainer.data.evaluation_lines) in eval mode and full precision.

    Returns the rates (trainer.metrics.ErrorRates.rates) with the seconds it took and the lines per second. `records`,
    when given, receives (sample, text read, character distance) for every line.
    """
    was_training = model.training
    model.eval()
    rates, start = ErrorRates(), time.perf_counter()
    with torch.no_grad():
        for x, widths, samples in loader:
            logprobs, lengths = model(x.to(device, non_blocking=True), widths.to(device, non_blocking=True))
            for sample, text in zip(samples, decode(logprobs, lengths, alphabet)):
                distance = rates.add(sample.text, text, sample.source)
                if records is not None:
                    records.append((sample, text, distance))
    if was_training:
        model.train()
    seconds = time.perf_counter() - start
    return {**rates.rates(), "seconds": seconds, "lines_per_second": rates.total.lines / max(seconds, 1e-9)}


def table(rates: dict) -> str:
    rows = [*rates["sources"].items(), ("all", rates)]
    lines = [f"{'source':<16}{'lines':>8}{'chars':>9}{'CER':>9}{'WER':>9}{'exact':>8}"]
    for name, r in rows:
        exact = 100 * r["sequence_accuracy"]
        lines.append(f"{name:<16}{r['lines']:>8}{r['characters']:>9}{100 * r['cer']:>8.2f}%{100 * r['wer']:>8.2f}%{exact:>7.1f}%")
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=ROOT / "models/pytorch/v9.safetensors", help="reader to evaluate")
    parser.add_argument("--data", action="append", required=True, metavar="PATH", help="TSV of lines or a folder with labels.tsv; repeatable")
    parser.add_argument("--limit", type=int, help="at most this many lines per source")
    parser.add_argument("--batch-pixels", type=int, default=64 * 1024, help="pixels (lines x width) per batch")
    parser.add_argument("--workers", type=int, default=0, help="processes reading lines beside the device")
    parser.add_argument("--no-crop", action="store_true", help="scale lines as they are instead of cutting them like ketab-ocr does when it reads")
    parser.add_argument("--device", help="cuda, mps or cpu (default: the best there is)")
    parser.add_argument("--dump", type=Path, help="TSV to write for every line: source, image, text, what was read, distance")
    parser.add_argument("--json", type=Path, help="also write the rates to this file")
    args = parser.parse_args(argv)

    reader = load_reader(args.weights)
    device = pick_device(args.device)
    reader.model.to(device)
    samples = []
    for spec in args.data:
        source = parse_source(spec)
        samples += evaluation_samples(read_tsv(source.tsv)[: args.limit], reader.line_height, source.name)
    lines = evaluation_lines(samples, LineOptions(reader.line_height, args.batch_pixels, args.workers, crop=not args.no_crop))
    records = []
    rates = evaluate(reader.model, reader.alphabet, lines.loader, device, records)
    print(table(rates))
    print(f"{rates['lines']} lines in {rates['seconds']:.1f} s ({rates['lines_per_second']:.0f} lines/s) on {device}")
    if args.dump:
        args.dump.write_text("".join(f"{s.source}\t{s.path}\t{s.text}\t{text}\t{d}\n" for s, text, d in records), encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(rates, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
