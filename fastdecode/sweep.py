"""The decoding benchmark: lines/s and CER of many decoder settings on the cached posteriors of the benchmark subsets.

    .venv/bin/python -m fastdecode.sweep [--threads 16] [--pyctcdecode-workers 8 16] [--repeats 2]

Decoding only (the posteriors are in `_cache/`; `fastdecode.validate` puts them there), so the numbers are the
decoder's own throughput: `pyctcdecode` in a forked process pool, as `trainer.eval_lm` runs it, against the native
decoder on threads.  Every setting is run `--repeats` times over all the lines and its fastest run is kept.  The
results go to `_cache/sweep.json` and `_cache/sweep.md`; the fastest native setting whose overall CER is within
`--tolerance` (absolute) of the default (pyctcdecode, beam 50) is saved as `best_config.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastdecode import bench  # noqa: E402
from fastdecode.native import NativeDecoder, NativeLM  # noqa: E402
from trainer.model import load_reader  # noqa: E402

WEIGHTS = ROOT / "models/handwriting/ketab-htr-v7.safetensors"
ARPA = ROOT / "models/handwriting/word3u.arpa"
BEAMS = (3, 5, 8, 10, 20, 50)
PRUNES = (-10.0, -6.0, -4.0)
MIN_LOGPS = (-5.0, -3.0, -2.0)
DEFAULT = dict(beam_width=50, beam_prune_logp=-10.0, token_min_logp=-5.0)
CHUNK = 64  # lines per decode call, about what the reader yields at --batch-pixels 256K
CACHE = bench.CACHE


def timed(decode, pieces: list, repeats: int, **setting) -> tuple[list[str], float]:
    best = None
    for _ in range(repeats):
        start = time.perf_counter()
        texts = [text for at in range(0, len(pieces), CHUNK) for text in decode(pieces[at : at + CHUNK], **setting)]
        seconds = time.perf_counter() - start
        if best is None or seconds < best[1]:
            best = (texts, seconds)
    return best[0], len(pieces) / best[1]


def reference() -> dict[str, str]:
    """pyctcdecode's beam-50 texts by image path (`_cache/ref_*.tsv`, written by `_cache/baseline.sh`)."""
    texts = {}
    for name in ("ref_mphd_poh.tsv", "ref_mr3.tsv"):
        if (CACHE / name).exists():
            for line in (CACHE / name).read_text(encoding="utf-8").splitlines():
                row = line.split("\t")
                texts[row[1]] = row[3]
    return texts


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=0, help="native decoder threads (0 = all CPUs)")
    parser.add_argument("--pyctcdecode-workers", type=int, nargs="*", default=[8])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--tolerance", type=float, default=0.001, help="allowed CER increase over the default, absolute")
    parser.add_argument("--skip-pyctcdecode", action="store_true")
    parser.add_argument("--skip-native", action="store_true")
    args = parser.parse_args(argv)
    logging.getLogger("pyctcdecode").setLevel(logging.ERROR)
    reader = load_reader(WEIGHTS)
    labels = [""] + list(reader.alphabet)
    sets = bench.load_sets()
    pieces, samples = [], []
    for group in sets:
        pieces += bench.posteriors(reader, group)
        samples += group.samples
    ref = {path: text for path, text in reference().items()}
    results = []

    def record(name, setting, speed, texts):
        logical = bench.texts_logical(texts)
        rates = bench.rates(samples, logical)
        cer = {group.name: rates["sources"][group.name]["cer"] for group in sets}
        agree = statistics.fmean(a == ref.get(str(s.path)) for a, s in zip(logical, samples))
        row = {"decoder": name, **setting, "lines_per_second": round(speed), "cer_all": rates["cer"],
               **{f"cer_{k}": v for k, v in cer.items()}, "same_as_reference": agree, "lines": len(pieces)}
        results.append(row)
        print(f"{name:<12} beam={setting['beam_width']:<3} prune={setting['beam_prune_logp']:<5} "
              f"min_logp={setting['token_min_logp']:<4} {setting.get('workers', setting.get('threads', '?')):>3}w "
              f"{speed:>8.0f} lines/s  CER all {100 * rates['cer']:6.2f}%  mphd {100 * cer['mphd']:5.2f}%  "
              f"poh {100 * cer['poh_text']:6.2f}%  mr3 {100 * cer['mr3z4_lines']:5.2f}%  same as ref {100 * agree:5.1f}%",
              flush=True)

    if not args.skip_native:
        native = NativeDecoder(NativeLM(ARPA), labels)
        threads = args.threads or os.cpu_count()
        for beam in BEAMS:
            for prune in PRUNES:
                for min_logp in MIN_LOGPS:
                    setting = dict(beam_width=beam, beam_prune_logp=prune, token_min_logp=min_logp, threads=threads)
                    texts, speed = timed(native.decode, pieces, args.repeats, **setting)
                    record("native", setting, speed, texts)
        for threads in (1, 2, 4, 8, 12, 16):  # thread scaling at the default search settings
            setting = dict(threads=threads, **DEFAULT)
            texts, speed = timed(native.decode, pieces, args.repeats, **setting)
            record("native", setting, speed, texts)
        native.close()
    if not args.skip_pyctcdecode:
        from pyctcdecode import build_ctcdecoder
        decoder = build_ctcdecoder(labels, str(ARPA), alpha=0.5, beta=4.0, unk_score_offset=-1.0)
        grid = [{**DEFAULT, "beam_width": b} for b in BEAMS]
        grid += [{**DEFAULT, "beam_prune_logp": p} for p in PRUNES[1:]] + [{**DEFAULT, "token_min_logp": m} for m in MIN_LOGPS[1:]]
        for workers in args.pyctcdecode_workers:
            pool = multiprocessing.get_context("fork").Pool(workers) if workers > 0 else None
            for search in grid:
                setting = dict(workers=workers, **search)
                if pool:
                    decode = lambda p, **s: decoder.decode_batch(pool, p, **s)  # noqa: E731
                else:
                    decode = lambda p, **s: [decoder.decode(x, **s) for x in p]  # noqa: E731
                texts, speed = timed(decode, pieces, max(1, args.repeats - 1), **search)
                record("pyctcdecode", setting, speed, texts)
            if pool:
                pool.close(), pool.join()

    CACHE.mkdir(exist_ok=True)
    (CACHE / "sweep.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["| decoder | beam | prune | min_logp | workers/threads | lines/s | CER all | CER MPHD | CER POH | CER MR3 | same as default |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r['decoder']} | {r['beam_width']} | {r['beam_prune_logp']} | {r['token_min_logp']} | "
                     f"{r.get('workers', r.get('threads'))} | {r['lines_per_second']} | {100 * r['cer_all']:.2f}% | "
                     f"{100 * r['cer_mphd']:.2f}% | {100 * r['cer_poh_text']:.2f}% | {100 * r['cer_mr3z4_lines']:.2f}% | "
                     f"{100 * r['same_as_reference']:.1f}% |")
    (CACHE / "sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    default = [r for r in results if r["decoder"] == "pyctcdecode" and all(r[k] == v for k, v in DEFAULT.items())]
    grid = [r for r in results if r["decoder"] == "native" and r.get("threads") in (None, args.threads or os.cpu_count())]
    baseline = default[0]["cer_all"] if default else min(r["cer_all"] for r in results)
    safe = [r for r in grid if r["cer_all"] <= baseline + args.tolerance]
    if safe:
        best = max(safe, key=lambda r: r["lines_per_second"])
        config = {"decode": {k: best[k] for k in ("beam_width", "beam_prune_logp", "token_min_logp", "alpha", "beta", "unk_score_offset")
                             if k in best},
                  "measured": {k: best[k] for k in ("lines_per_second", "cer_all", "cer_mphd", "cer_poh_text", "cer_mr3z4_lines", "same_as_reference")},
                  "rule": f"fastest native setting with overall CER within {args.tolerance} of pyctcdecode beam 50 ({100 * baseline:.2f}%)"}
        config["decode"].setdefault("alpha", 0.5), config["decode"].setdefault("beta", 4.0), config["decode"].setdefault("unk_score_offset", -1.0)
        (ROOT / "fastdecode" / "best_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"best: {json.dumps(config['decode'])} -> {best['lines_per_second']} lines/s, CER {100 * best['cer_all']:.2f}%")


if __name__ == "__main__":
    main()
