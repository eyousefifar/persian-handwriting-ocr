"""Generate synthetic Persian handwriting: words (64x256, long words 64x512) and lines (48 x W).

    .venv/bin/python -m synth.generate --out synth/out/demo --num-words 300 --num-lines 100 --workers 8 --seed 1
    .venv/bin/python -m synth.verify synth/out/demo

Text comes from word lists (``--lexicon``) and from real handwritten-form text (``--corpus``: MPHD JSON,
DastKhat CSV). The text of every sample is planned in the parent; each sample's style and deviations are a
pure function of ``--seed`` and the sample index, so a run is bit-identical whatever the number of workers,
and every sample carries its seed in the metadata.

Output folder:

    words/w_000000.png, lines/l_000000.png   grayscale, dark ink on light paper
    labels.tsv                               "<image path><TAB><text>", one row per sample (the format
                                             ketab-ocr's train/finetune.py reads)
    words.tsv, lines.tsv                     the same rows per kind
    words.jsonl, lines.jsonl                 label, style, font, writer, seed, word boxes, checks
    summary.json, coverage.tsv               what was generated and which characters it covers
    contact_sheet_words.png, contact_sheet_lines.png
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")          # workers are forked; BLAS threads would hang them

import argparse
import hashlib
import json
import multiprocessing
import shutil
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import augment, contact_sheet
from .augment import Rules
from .fonts import DEFAULT_ROOTS, ROOT, FontBank, coverage_summary
from .render import Renderer, WORD_WIDTHS, downsample
from .style import StyleBank
from .text import DEFAULT_CORPORA, DEFAULT_LEXICONS, LINE_SOURCES, Corpus, Lexicon, add_diacritics, compose_line, is_word, load_alphabet

MAX_ATTEMPTS = 6                      # a new style is drawn each time a sample fails the blank / clipped check
GENERATED = ("labels.tsv", "words.tsv", "lines.tsv", "words.jsonl", "lines.jsonl", "summary.json", "coverage.tsv",
             "contact_sheet_words.png", "contact_sheet_lines.png")
_G: dict = {}                         # per process: config, renderer, styles, blank scans, output folder


@dataclass(frozen=True)
class Config:
    seed: int
    alphabet: frozenset[str] | None
    line_source: str
    min_words: int
    max_words: int
    diacritics: float


def sample_seed(seed: int, kind: str, index: int, attempt: int = 0) -> int:
    """The seed of one sample (and of each retry after a failed check)."""
    return int.from_bytes(hashlib.blake2b(f"{seed}:{kind}:{index}:{attempt}".encode(), digest_size=4).digest(), "big")


def inspect(alpha: np.ndarray) -> tuple[bool, dict]:
    """Blank / clipped check on the final ink coverage: enough ink, and none on the border."""
    ink = alpha > 0.3
    share = float(ink.mean())
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if rows.size == 0:
        return False, {"ink": 0.0}
    clipped = rows[0] == 0 or rows[-1] == ink.shape[0] - 1 or cols[0] == 0 or cols[-1] == ink.shape[1] - 1
    check = {"ink": round(share, 4), "top": int(rows[0]), "bottom": int(rows[-1]),
             "left": int(cols[0]), "right": int(cols[-1])}
    return (0.004 <= share <= 0.5 and not clipped), check


def compose(kind: str, text: str, style, rng: np.random.Generator):
    """Ink of one sample on its hi-res canvas, plus its paper when it has rules or a grid."""
    renderer, face = _G["renderer"], _G["styles"].face(style.font)
    if kind == "word":
        ink = renderer.word(text, face, style.size)
    else:
        tokens = text.split()
        lift = [float(rng.uniform(-1, 1)) * (1 - style.neatness) * 0.9 for _ in tokens]   # words sit a little off
        ink = renderer.line(tokens, face, style.size, style.spacing, lift)
    return ink, augment.paper_structure(ink.alpha.shape, ink.baseline, ink.em, rng, style.paper)


def draw(kind: str, text: str, seed: int) -> tuple[np.ndarray, dict] | None:
    """One sample from its seed; None when it fails the blank / clipped check."""
    rng = np.random.default_rng(seed)
    style = _G["styles"].sample(seed, text, kind)
    ink, rules = compose(kind, text, style, rng)
    ink, rules, transform = augment.warp(ink, rules, rng, style)
    boxes = [tuple(int(round(v)) for v in box) for box in transform.points(ink.boxes, final=False)]
    augment.jitter_marks(ink, boxes, rng, style)
    augment.restroke(ink, rng, style)
    alpha = downsample(ink.alpha, ink.canvas)
    ok, check = inspect(alpha)
    if not ok:
        return None
    if rules is not None:
        rules = Rules(downsample(rules.mask, ink.canvas), rules.rgb)
    image, coverage = augment.photometric(alpha, rules, rng, style, _G["scans"])
    if not (core := coverage > 0.5).any():                             # the ink needs a clearly dark core
        return None
    grays = image[core]
    if np.percentile(grays, 20) > 110 or grays.mean() > 150:
        return None
    check["ink_gray"], check["ink_gray_p20"] = int(grays.mean()), int(np.percentile(grays, 20))
    face = _G["styles"].face(style.font)
    meta = {
        "text": text, "words": text.split(), "seed": seed, "writer": style.writer, "style": style.as_dict(),
        "font": {"key": face.key, "family": face.family, "style": face.style, "weight": face.weight,
                 "category": face.category, "license": face.license, "path": _relative(face.path)},
        "height": image.shape[0], "width": image.shape[1], "baseline": ink.canvas.baseline,
        "long": kind == "word" and image.shape[1] == WORD_WIDTHS[1], "zoom": round(float(ink.zoom), 4),
        "boxes": [[int(round(v)) for v in box] for box in transform.points(ink.boxes, final=True)],
        "check": check,
    }
    return image, meta


def _relative(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def render_sample(job: tuple[str, int, str, str]) -> dict:
    """Worker entry: draw, check, save, and return the metadata of one sample."""
    kind, index, text, source = job
    name = f"{'w' if kind == 'word' else 'l'}_{index:06d}"
    file = f"{'words' if kind == 'word' else 'lines'}/{name}.png"
    for attempt in range(MAX_ATTEMPTS):
        made = draw(kind, text, sample_seed(_G["config"].seed, kind, index, attempt))
        if made is not None:
            break
        print(f"{name}: attempt {attempt + 1} failed the ink check, drawing a new style", file=sys.stderr)
    else:
        raise RuntimeError(f"{name}: no readable render of {text!r} after {MAX_ATTEMPTS} styles")
    image, meta = made
    Image.fromarray(image, "L").save(_G["out"] / file)
    meta.update(id=name, kind=kind, file=file, source=source, attempts=attempt + 1)
    return meta


def _init_worker(bank: FontBank, config: Config, scans: list[np.ndarray] | None, out: Path) -> None:
    """Per process: one OpenCV thread, own font caches."""
    cv2.setNumThreads(1)
    _G.update(config=config, renderer=Renderer(bank), styles=StyleBank(bank, config.seed), scans=scans, out=out)


# --------------------------------------------------------------------------------------------
# planning (in the parent: the text of every sample is fixed before any worker starts)
# --------------------------------------------------------------------------------------------

def _decorate(text: str, rng: np.random.Generator, config: Config) -> str:
    """Add harakat to one word of some samples (when the alphabet allows them)."""
    if rng.random() >= config.diacritics:
        return text
    marked = add_diacritics(text, rng)
    return marked if not (config.alphabet and set(marked) - config.alphabet) else text


def plan_words(config: Config, rng: np.random.Generator, lexicon: Lexicon | None, corpus: Corpus | None,
               bank: FontBank, count: int) -> list[tuple[str, str]]:
    """`count` distinct lexicon words (corpus words when the list is too short), all drawable by some face."""
    words: list[str] = []
    if lexicon:
        words += [w for w in lexicon.draw_unique(rng, len(lexicon.words)) if bank.drawable(w)][:count]
    if len(words) < count and corpus:
        extra = [t for t in corpus.vocab if is_word(t) and bank.drawable(t)]
        if extra:
            words += [extra[int(i)] for i in rng.integers(len(extra), size=count - len(words))]
    return [(text, "lexicon") for text in words]


def plan_lines(config: Config, rng: np.random.Generator, lexicon: Lexicon | None, corpus: Corpus | None,
               bank: FontBank, count: int) -> list[tuple[str, str]]:
    lines = []
    while len(lines) < count:
        text, source = compose_line(rng, config.line_source, lexicon, corpus, config.min_words, config.max_words)
        if bank.drawable(text):
            lines.append((text, source))
    return lines


def write_tsv(path: Path, records: list[dict]) -> None:
    path.write_text("".join(f"{r['file']}\t{r['text']}\n" for r in records), encoding="utf-8")


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def coverage_table(records: dict[str, list[dict]]) -> tuple[dict[str, Counter], list[tuple]]:
    """Character counts per kind, and one row (char, code point, name, counts...) per character, common first."""
    counts = {kind: Counter("".join("".join(r["words"]) for r in recs)) for kind, recs in records.items()}
    chars = sorted(set().union(*counts.values()) if counts else set(), key=lambda c: (-sum(n[c] for n in counts.values()), c))
    table = [(c, f"U+{ord(c):04X}", unicodedata.name(c, "?"), *[counts[k][c] for k in records]) for c in chars]
    return counts, table


def _prepare_out(out: Path, clean: bool) -> None:
    if out.exists() and any(out.iterdir()):
        unknown = [p.name for p in out.iterdir() if p.name not in GENERATED and p.name not in ("words", "lines")]
        if unknown:
            raise SystemExit(f"--out {out} holds files this generator did not make ({', '.join(unknown[:3])}); use another folder")
        if not clean:
            raise SystemExit(f"--out {out} is not empty; pass --clean to replace its previous run")
        for name in ("words", "lines"):
            shutil.rmtree(out / name, ignore_errors=True)
        for name in GENERATED:
            (out / name).unlink(missing_ok=True)
    (out / "words").mkdir(parents=True, exist_ok=True)
    (out / "lines").mkdir(parents=True, exist_ok=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "synth" / "out" / "run")
    parser.add_argument("--num-words", type=int, default=0, help="isolated words (64x256, long ones 64x512)")
    parser.add_argument("--num-lines", type=int, default=0, help="lines of --min-words..--max-words words (48 x W)")
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fonts", type=Path, nargs="+", default=list(DEFAULT_ROOTS), help="folders searched for .ttf / .otf")
    parser.add_argument("--families", nargs="+", metavar="NAME", help="keep only these families (default: every usable one)")
    parser.add_argument("--lexicon", type=Path, nargs="+", default=list(DEFAULT_LEXICONS), help="word lists, one word per line")
    parser.add_argument("--corpus", type=Path, nargs="+", default=list(DEFAULT_CORPORA),
                        help="MPHD folder, DastKhat CSV, JSON or text files with line transcriptions")
    parser.add_argument("--alphabet", type=Path, help="JSON list or text file: keep every label inside this character set")
    parser.add_argument("--line-source", choices=["mix", *LINE_SOURCES], default="mix",
                        help="mix = real corpus lines + corpus words + lexicon words")
    parser.add_argument("--min-words", type=int, default=3)
    parser.add_argument("--max-words", type=int, default=10)
    parser.add_argument("--diacritics", type=float, default=0.05, help="share of samples that get harakat on one word")
    parser.add_argument("--paper-dir", type=Path, help="blank paper scans to take paper texture from")
    parser.add_argument("--no-contact-sheet", action="store_true")
    parser.add_argument("--clean", action="store_true", help="replace a previous run in --out")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.num_words < 0 or args.num_lines < 0 or not 1 <= args.min_words <= args.max_words:
        raise SystemExit("need --num-words / --num-lines >= 0 and 1 <= --min-words <= --max-words")
    started = time.time()

    bank = FontBank.load(args.fonts, only=args.families)
    config = Config(seed=args.seed, alphabet=load_alphabet(args.alphabet) if args.alphabet else None,
                    line_source=args.line_source, min_words=args.min_words, max_words=args.max_words,
                    diacritics=args.diacritics)
    lexicon = Lexicon.load(args.lexicon, config.alphabet)
    corpus = Corpus.load(args.corpus, config.alphabet, args.min_words)
    if lexicon is None and corpus is None:
        raise SystemExit("no usable text: check --lexicon / --corpus")
    rng = np.random.default_rng([args.seed, 0xC0FFEE])                          # plans the text of every sample
    plan: list[tuple[str, int, str, str]] = []
    for kind, count, planner in (("word", args.num_words, plan_words), ("line", args.num_lines, plan_lines)):
        planned = planner(config, rng, lexicon, corpus, bank, count)
        if len(planned) < count:
            raise SystemExit(f"could only plan {len(planned)} of {count} {kind}s from this text")
        plan += [(kind, index, _decorate(text, rng, config), source) for index, (text, source) in enumerate(planned)]

    _prepare_out(args.out, args.clean)
    scans = augment.load_scans(args.paper_dir)
    _init_worker(bank, config, scans, args.out)
    records: dict[str, list[dict]] = {"word": [], "line": []}
    if args.workers > 1 and len(plan) > 1:
        with multiprocessing.Pool(min(args.workers, len(plan)), _init_worker, (bank, config, scans, args.out)) as pool:
            for meta in pool.imap(render_sample, plan, chunksize=4):
                records[meta["kind"]].append(meta)
    else:
        for job in plan:
            records[job[0]].append(render_sample(job))
    seconds = time.time() - started

    words, lines = records["word"], records["line"]
    everything = words + lines
    write_tsv(args.out / "labels.tsv", everything)
    for kind, name in (("word", "words"), ("line", "lines")):
        write_tsv(args.out / f"{name}.tsv", records[kind])
        write_jsonl(args.out / f"{name}.jsonl", records[kind])
    per_char, table = coverage_table({"words": words, "lines": lines})
    (args.out / "coverage.tsv").write_text("char\tcodepoint\tname\twords\tlines\n" + "".join(
        f"{c}\t{code}\t{name}\t{w}\t{l}\n" for c, code, name, w, l in table), encoding="utf-8")

    def sizes(recs: list[dict]) -> dict:
        return {"count": len(recs), "bytes": sum((args.out / r["file"]).stat().st_size for r in recs),
                "heights": sorted({r["height"] for r in recs}),
                "widths": dict(sorted(Counter(r["width"] for r in recs).items()))}

    def count(getter) -> dict:
        return dict(sorted(Counter(getter(r) for r in everything).items()))

    used = set(per_char["words"]) | set(per_char["lines"])
    alphabet = None
    if config.alphabet:
        alphabet = {"path": str(args.alphabet), "size": len(config.alphabet), "seen": len(config.alphabet & used),
                    "unseen": "".join(sorted(config.alphabet - used)), "outside": "".join(sorted(used - config.alphabet))}
    sheets = [] if args.no_contact_sheet else [p.name for p in contact_sheet.save_sheets(args.out, bank, words, lines)]
    summary = {
        "seed": args.seed, "workers": args.workers, "seconds": round(seconds, 2),
        "samples_per_second": round(len(plan) / max(seconds, 1e-6), 1),
        "samples": len(plan), "retried_samples": sum(r["attempts"] > 1 for r in everything),
        "draws": sum(r["attempts"] for r in everything), "zoomed_out": sum(r["zoom"] < 1 for r in everything),
        "ink_fraction": {"min": min(r["check"]["ink"] for r in everything), "max": max(r["check"]["ink"] for r in everything)} if plan else {},
        "words": {**sizes(words), "long": sum(r["long"] for r in words),
                  "sources": dict(Counter(r["source"] for r in words))},
        "lines": {**sizes(lines), "sources": dict(Counter(r["source"] for r in lines)),
                  "words_per_line": dict(sorted(Counter(len(r["words"]) for r in lines).items()))},
        "fonts_used": count(lambda r: r["font"]["key"]), "categories": count(lambda r: r["font"]["category"]),
        "papers": count(lambda r: r["style"]["paper"]), "inks": count(lambda r: r["style"]["ink"]),
        "writers": len({r["writer"] for r in everything}),
        "lexicon": {"words": len(lexicon.words) if lexicon else 0, "report": lexicon.report if lexicon else {}},
        "corpus": {"lines": len(corpus.lines) if corpus else 0, "vocab": len(corpus.vocab) if corpus else 0,
                   "report": corpus.report if corpus else {}},
        "alphabet": alphabet,
        "characters": {"distinct": len(table), "per_kind": {k: len(v) for k, v in per_char.items()}},
        "fonts": {"roots": [str(p) for p in args.fonts], "curated": coverage_summary(bank.faces), "report": bank.report},
        "contact_sheets": sheets,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    print(f"{len(words)} words, {len(lines)} lines in {seconds:.1f}s ({summary['samples_per_second']}/s) "
          f"with {args.workers} worker(s) -> {args.out}")
    if words:
        print(f"  words: {', '.join(f'{w}x{h}' for w, h in summary['words']['widths'].items() for h in summary['words']['heights'])}, "
              f"{summary['words']['bytes'] / 1e6:.2f} MB ({summary['words']['long']} long)")
    if lines:
        widths = list(summary["lines"]["widths"])
        print(f"  lines: 48 x {min(widths)}..{max(widths)} px, {summary['lines']['bytes'] / 1e6:.2f} MB")
    note = f", alphabet {alphabet['seen']}/{alphabet['size']} characters seen" if alphabet else ""
    print(f"  {len(bank.faces)} font faces / {summary['fonts']['curated']['families']} families, "
          f"{len(table)} distinct characters{note}")


if __name__ == "__main__":
    main()
