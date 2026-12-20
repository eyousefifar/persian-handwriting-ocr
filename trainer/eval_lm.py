"""Evaluate a reader with CTC beam search and an optional word-level KenLM.

The reader emits visual order; labels and the LM are visual order too.  `--lm` is an ARPA file whose tokens
are visual-order Persian words (see `scripts/build_word_lm.py`); `--alpha`/`--beta` weight the LM and the
length bonus.  Without `--lm` this is plain beam search.

    .venv/bin/python -m trainer.eval_lm --weights models/handwriting/ketab-htr-v2.safetensors \
        --data data/prepared/mphd/test.tsv --lm models/handwriting/word3.arpa --alpha 0.5 --beta 4.0 --workers 8
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import sys
import time
from pathlib import Path

import torch
from pyctcdecode import build_ctcdecoder

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ketab_ocr.bidi import logical_from_visual
from trainer.data import LineOptions, evaluation_lines, evaluation_samples, parse_source, read_tsv
from trainer.eval import pick_device, table
from trainer.metrics import ErrorRates
from trainer.model import load_reader

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=ROOT / "models/handwriting/ketab-htr-v2.safetensors")
    parser.add_argument("--data", action="append", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-pixels", type=int, default=64 * 1024)
    parser.add_argument("--workers", type=int, default=0, help="reading workers; beam uses --decode-workers")
    parser.add_argument("--decode-workers", type=int, default=0, help="process pool for beam search (0 = sequential)")
    parser.add_argument("--no-crop", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--lm", type=Path, help="word-level ARPA LM")
    parser.add_argument("--alpha", type=float, default=0.5, help="LM weight")
    parser.add_argument("--beta", type=float, default=4.0, help="length bonus")
    parser.add_argument("--unk-score-offset", type=float, default=-1.0)
    parser.add_argument("--beam-width", type=int, default=50)
    parser.add_argument("--beam-prune-logp", type=float, default=-10.0)
    parser.add_argument("--token-min-logp", type=float, default=-5.0)
    parser.add_argument("--dump", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)

    logging.getLogger("pyctcdecode").setLevel(logging.ERROR)
    reader = load_reader(args.weights)
    device = pick_device(args.device)
    reader.model.to(device).eval()
    samples = []
    for spec in args.data:
        source = parse_source(spec)
        samples += evaluation_samples(read_tsv(source.tsv)[: args.limit], reader.line_height, source.name)
    loader = evaluation_lines(samples, LineOptions(reader.line_height, args.batch_pixels, args.workers, crop=not args.no_crop))
    labels = [""] + list(reader.alphabet)
    decoder = build_ctcdecoder(
        labels,
        str(args.lm) if args.lm else None,
        alpha=args.alpha,
        beta=args.beta,
        unk_score_offset=args.unk_score_offset,
    )
    pool = multiprocessing.get_context("fork").Pool(args.decode_workers) if args.decode_workers > 0 else None
    rates, records, start = ErrorRates(), [], time.perf_counter()
    with torch.no_grad():
        for x, widths, batch in loader.loader:
            logprobs, lengths = reader.model(x.to(device, non_blocking=True), widths.to(device, non_blocking=True))
            lp = logprobs.float().cpu().numpy()
            ln = lengths.cpu().numpy()
            pieces = [lp[i, : ln[i]] for i in range(len(batch))]
            if pool is None:
                texts = [decoder.decode(p, beam_width=args.beam_width, beam_prune_logp=args.beam_prune_logp,
                                        token_min_logp=args.token_min_logp) for p in pieces]
            else:
                texts = decoder.decode_batch(pool, pieces, beam_width=args.beam_width,
                                             beam_prune_logp=args.beam_prune_logp, token_min_logp=args.token_min_logp)
            for sample, visual in zip(batch, texts):
                text = logical_from_visual(visual).strip()
                distance = rates.add(sample.text, text, sample.source)
                records.append((sample, text, distance))
            print(f"\r{rates.total.lines}/{len(samples)}", end="", flush=True)
    if pool is not None:
        pool.close()
        pool.join()
    print()
    result = {**rates.rates(), "seconds": time.perf_counter() - start,
              "lines_per_second": rates.total.lines / max(time.perf_counter() - start, 1e-9)}
    print(table(result))
    print(f"{result['lines']} lines in {result['seconds']:.1f} s ({result['lines_per_second']:.0f} lines/s), "
          f"lm={args.lm}, alpha={args.alpha}, beta={args.beta}, beam={args.beam_width}")
    if args.dump:
        args.dump.write_text("".join(f"{s.source}\t{s.path}\t{s.text}\t{t}\t{d}\n" for s, t, d in records), encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
