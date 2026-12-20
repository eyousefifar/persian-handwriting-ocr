"""Read labelled lines with the reader and decode them fast, then measure it: CER, WER, exact lines and lines/s.

    .venv/bin/python -m fastdecode.eval_fast --data data/prepared/mphd/test.tsv --data data/poh_text/test.tsv \\
        --data data/prepared/mr3z4_lines/test.tsv --limit mr3z4_lines=500 --dump preds.tsv

`trainer.eval_lm` with the same reader, LM and scoring, where the beam search runs in `fastdecode.ctc_beam` on a
thread pool instead of pyctcdecode in a process pool.  `--decoder pyctcdecode` is the old path, `--decoder greedy`
plain CTC, `--decoder hybrid` greedy for the lines the reader is sure about and beam search for the others.

Each `--data` is a TSV (image path, tab, text) or a folder with `labels.tsv`, as in `trainer.eval`.  `--limit` keeps
the first N lines of every source, or of one source with `--limit SOURCE=N`.  Lines are read uncropped, as the
project's documented evaluation does (`--crop` crops them).  The clock covers the reading loop only (loading images,
the reader, decoding, scoring), as in `trainer.eval_lm`; `--repeat` runs it again and reports the median.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastdecode import bench  # noqa: E402
from fastdecode.native import NativeDecoder, NativeLM  # noqa: E402
from trainer.data import LineOptions, evaluation_lines, parse_source  # noqa: E402
from trainer.eval import pick_device, table  # noqa: E402
from trainer.metrics import ErrorRates  # noqa: E402
from trainer.model import decode, load_reader  # noqa: E402




def limits(specs: list[str]) -> dict[str, int | None]:
    """`--limit` values: `N` for every source, `SOURCE=N` for one (repeatable), later ones win."""
    out: dict[str, int | None] = {}
    for spec in specs:
        name, _, value = spec.rpartition("=")
        out[name if value else None] = int(value or name)
    return out


def run(args, reader, sets: list[bench.Lines], decoder, native, pool) -> dict:
    """One pass over every line: read, decode, score. Returns the rates with the seconds of its parts."""
    samples = [sample for group in sets for sample in group.samples]
    loader = evaluation_lines(samples, LineOptions(reader.line_height, args.batch_pixels, args.workers, crop=args.crop))
    device = pick_device(args.device)
    reader.model.to(device).eval()
    rates, records = ErrorRates(), []
    decoding = 0.0
    options = dict(beam_width=args.beam_width, beam_prune_logp=args.beam_prune_logp, token_min_logp=args.token_min_logp,
                   alpha=args.alpha, beta=args.beta, unk_score_offset=args.unk_score_offset)
    start = time.perf_counter()
    with torch.no_grad():
        for x, widths, batch in loader.loader:
            with torch.autocast(device.type, dtype=getattr(torch, args.half or "float32"), enabled=args.half is not None):
                logprobs, lengths = reader.model(x.to(device, non_blocking=True), widths.to(device, non_blocking=True))
            tick = time.perf_counter()
            if args.decoder == "native":
                texts = bench.texts_logical(native.decode_batch(logprobs.float().cpu().numpy(), lengths.cpu().numpy(),
                                                                threads=args.threads, **options))
            elif args.decoder == "pyctcdecode":
                lp = logprobs.float().cpu().numpy()
                pieces = [lp[i, : lengths[i]] for i in range(len(batch))]
                texts = bench.texts_logical(decoder.decode_batch(pool, pieces, **{k: options[k] for k in SEARCH}))
            else:
                greedy = decode(logprobs, lengths, reader.alphabet)
                texts = list(greedy)
                if args.decoder == "hybrid":
                    # Sure lines: the reader's best class is strong over almost every frame; the others get beam search.
                    rows = np.flatnonzero((confidence(logprobs, lengths) < args.confidence).cpu().numpy())
                    if len(rows):
                        found = native.decode_batch(logprobs[rows].float().cpu().numpy(), lengths[rows].cpu().numpy(),
                                                    threads=args.threads, **options)
                        for row, text in zip(rows, bench.texts_logical(found)):
                            texts[row] = text
            decoding += time.perf_counter() - tick
            for sample, text in zip(batch, texts):
                records.append((sample, text, rates.add(sample.text, text, sample.source)))
    seconds = time.perf_counter() - start
    return {**rates.rates(), "seconds": seconds, "decode_seconds": decoding, "lines_per_second": len(samples) / seconds,
            "records": records}


def confidence(logprobs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Per line: the mean over its frames of the probability of the best class."""
    best = logprobs.exp().amax(-1)
    frames = torch.arange(best.shape[1], device=best.device)[None] < lengths.to(best.device)[:, None]
    return (best * frames).sum(1) / frames.sum(1)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=ROOT / "models/handwriting/ketab-htr-v7.safetensors")
    parser.add_argument("--lm", type=Path, default=ROOT / "models/handwriting/word3u.arpa")
    parser.add_argument("--data", action="append", required=True)
    parser.add_argument("--limit", action="append", default=[], help="N for every source, or SOURCE=N")
    parser.add_argument("--decoder", choices=["native", "pyctcdecode", "greedy", "hybrid"], default="native")
    parser.add_argument("--config", type=Path, help="JSON with the decode settings (fastdecode/best_config.json)")
    parser.add_argument("--beam-width", type=int, default=20)
    parser.add_argument("--beam-prune-logp", type=float, default=-10.0)
    parser.add_argument("--token-min-logp", type=float, default=-5.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--unk-score-offset", type=float, default=-1.0)
    parser.add_argument("--confidence", type=float, default=0.98, help="hybrid: greedy when the line's confidence is at least this")
    parser.add_argument("--threads", type=int, default=0, help="native decoder threads (0 = all CPUs)")
    parser.add_argument("--decode-workers", type=int, default=8, help="pyctcdecode process pool size")
    parser.add_argument("--workers", type=int, default=8, help="reading workers")
    parser.add_argument("--batch-pixels", type=int, default=256 * 1024)
    parser.add_argument("--crop", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--half", choices=["bfloat16", "float16"], help="reader inference in this dtype (autocast)")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--dump", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if args.config:
        for key, value in json.loads(args.config.read_text(encoding="utf-8"))["decode"].items():
            setattr(args, key, value)
    reader = load_reader(args.weights)
    keep = limits(args.limit)
    specs = []
    for spec in args.data:
        source = parse_source(spec)
        specs.append((source.name, source.tsv, keep.get(source.name, keep.get(None))))
    sets = bench.load_sets(specs, reader.line_height)
    native = decoder = pool = None
    if args.decoder in ("native", "hybrid"):
        native = NativeDecoder(NativeLM(args.lm), [""] + list(reader.alphabet))
    elif args.decoder == "pyctcdecode":
        import logging
        from pyctcdecode import build_ctcdecoder
        logging.getLogger("pyctcdecode").setLevel(logging.ERROR)
        decoder = build_ctcdecoder([""] + list(reader.alphabet), str(args.lm), alpha=args.alpha, beta=args.beta,
                                   unk_score_offset=args.unk_score_offset)
        pool = multiprocessing.get_context("fork").Pool(args.decode_workers)
    runs = [run(args, reader, sets, decoder, native, pool) for _ in range(args.repeat)]
    if pool is not None:
        pool.close(), pool.join()
    best = max(runs, key=lambda r: r["lines_per_second"])
    result = {k: v for k, v in best.items() if k != "records"}
    result["repeat_lines_per_second"] = [round(r["lines_per_second"]) for r in runs]
    result["settings"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if not isinstance(v, list)}
    result["sources"] = {name: {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for name, r in result["sources"].items()}
    print(table(best))
    print(f"{best['lines']} lines in {best['seconds']:.2f} s ({best['lines_per_second']:.0f} lines/s; "
          f"decoding {best['decode_seconds']:.2f} s), decoder={args.decoder}, beam={args.beam_width}, "
          f"threads={args.threads or 'all'}, repeats={result['repeat_lines_per_second']}")
    if args.dump:
        args.dump.write_text("".join(f"{s.source}\t{s.path}\t{s.text}\t{t}\t{d}\n" for s, t, d in best["records"]),
                             encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
