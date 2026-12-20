"""Sample strokes for arbitrary words, render them, read them back and score them (CPU only).

    .venv/bin/python -m stroke.generate --checkpoint stroke/checkpoint.pt --out stroke/samples/smoke \
        --words "سلام" "کتاب" "دستخط" --samples 4 --temperature 0.7
    .venv/bin/python -m stroke.generate ... --words-file stroke/eval_words.txt --count 100 --reference 200

Every word is drawn `--samples` times, each in the style of a writer of the checkpoint (seeded).  The strokes
go to `strokes.jsonl` (the relative offsets), the images to `images/*.png`, the `image<TAB>word` rows to
`labels.tsv`.  Images are 48 px high and come from `render_pressure`: the geometry of `scripts/render_poh.py`'s
`render` (4x canvas, cropped to the ink, area-resized) with every segment as wide as the pen's pressure;
`--renderer helper` calls that function itself, which draws a constant 3 px and ignores pressure.
`models/handwriting/ketab-htr-v7.onnx` reads every image on the CPU; the CER and exact-match rate against the
words go to `metrics.json` (for words the training lines contain and for the others, separately) and
`contact_sheet.png` shows every sample with what was read under it.  `--reference N` also renders N real lines
of writers held out of training: the ceiling the generated words are compared with.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from htr.split import writer_splits  # noqa: E402
from render_poh import render  # noqa: E402
from stroke.data import EOS, UNK, offsets_to_strokes  # noqa: E402
from stroke.model import Config, StrokeModel  # noqa: E402
from stroke.recognize import Reader, error_rates  # noqa: E402

HEIGHT = 48  # px, the reader's line height
SUPER = 4  # canvas pixels per output pixel before the area resize
PEN_WIDTH = 2.0  # px at 48 for a pressure of 0.5: a segment is drawn PEN_WIDTH * (0.5 + pressure) wide
FONT = ROOT / "fonts/vazirmatn-v33.003/fonts/ttf/Vazirmatn-Regular.ttf"
MAX_POINTS = 1500


# ---- rendering


def _crop_and_resize(canvas: np.ndarray, height: int) -> np.ndarray | None:
    """Crop a canvas to its ink and area-resize it to `height` rows, as `scripts/render_poh.py` does."""
    ink = canvas < 128
    if not ink.any():
        return None
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    image = canvas[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    h, w = image.shape
    return cv2.resize(image, (max(8, min(1600, round(w * height / h))), height), interpolation=cv2.INTER_AREA)


def render_pressure(strokes: list[list[tuple[float, float, float]]], height: int = HEIGHT, base: float = PEN_WIDTH):
    """A `height`-px line image of absolute strokes (x, y, pressure), every segment as wide as the pen's pressure.

    The geometry is that of `scripts/render_poh.py`'s `render`: a 4x canvas, the ink cropped, an area resize.
    A stroke of one point (a dot) is a disc of the pen's width."""
    points = np.array([p for stroke in strokes for p in stroke], dtype=np.float64)
    x0, x1, y0, y1 = points[:, 0].min(), points[:, 0].max(), points[:, 1].min(), points[:, 1].max()
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    scale = SUPER * height / (y1 - y0)
    margin = 2 * math.ceil(base * 1.5 * SUPER) + 4
    canvas = Image.new("L", (math.ceil((x1 - x0) * scale) + 2 * margin + 8, math.ceil((y1 - y0) * scale) + 2 * margin + 8), 255)
    draw = ImageDraw.Draw(canvas)
    for stroke in strokes:
        at = [((x - x0) * scale + margin + 4, (y - y0) * scale + margin + 4) for x, y, _ in stroke]
        widths = [max(1, round(base * (0.5 + p) * SUPER)) for _, _, p in stroke] * (1 if len(at) > 1 else 2)
        for (ax, ay), (bx, by), wa, wb in zip(at, at[1:], widths[:-1], widths[1:]):
            draw.line([(ax, ay), (bx, by)], fill=0, width=max(wa, wb))
        for (x, y), w in zip(at, widths):  # round joins and caps
            draw.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=0)
    return _crop_and_resize(np.asarray(canvas), height)


def render_helper(strokes: list[list[tuple[float, float, float]]], height: int = HEIGHT, base: float = PEN_WIDTH):
    """`scripts/render_poh.py`'s `render` as it is; it draws nothing for a stroke under two points, so a dot
    is given a second point next to it."""
    expanded = [s if len(s) > 1 else [s[0], (s[0][0] + 1e-3, s[0][1], s[0][2])] for s in strokes]
    return render(expanded, height)


RENDERERS = {"pressure": render_pressure, "helper": render_helper}


def render_all(records: list[dict], renderer) -> None:
    """Draw every record's relative offsets into its `image` (None when there is nothing to draw)."""
    for r in records:
        r["image"] = renderer(offsets_to_strokes(r["points"]))


# ---- sampling and reading


def load_checkpoint(path: Path) -> tuple[StrokeModel, dict]:
    """The trained model (on the CPU, in eval mode) and the rest of the checkpoint."""
    checkpoint = torch.load(path, weights_only=False)
    model = StrokeModel(Config(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def sample(model: StrokeModel, requests: list[tuple[str, int]], char: dict, temperature: float, seed: int) -> list[dict]:
    """A record (text, writer index, offsets) per request, drawn together."""
    text = torch.zeros(len(requests), max(len(t) for t, _ in requests) + 1, dtype=torch.long)
    for i, (t, _) in enumerate(requests):
        ids = torch.tensor([char.get(c, char[UNK]) for c in t] + [char[EOS]])
        text[i, : len(ids)] = ids
    lengths = torch.tensor([len(t) + 1 for t, _ in requests])
    writers = torch.tensor([w for _, w in requests])
    sequences = model.sample(text, lengths, writers, temperature, MAX_POINTS, torch.Generator().manual_seed(seed))
    return [{"text": t, "writer": w, "points": p.numpy(), "truncated": len(p) >= MAX_POINTS} for (t, w), p in zip(requests, sequences)]


def reference_lines(cache: dict, count: int, seed: int, renderer, reader: Reader, folder: Path) -> dict:
    """Render `count` real lines of writers held out of training, read them and score them against their text."""
    held_out = writer_splits(cache["writers"])
    rows = random.Random(seed).sample([r for r in cache["lines"] if held_out[cache["writers"][r["writer"]]] == "test"], count)
    records = [{"text": r["text"], "points": r["points"].float().numpy()} for r in rows]
    render_all(records, renderer)
    records = [r for r in records if r["image"] is not None]
    read = reader.read([r["image"] for r in records])
    folder.mkdir(parents=True, exist_ok=True)
    for n, (r, text) in enumerate(zip(records, read)):
        Image.fromarray(r["image"]).save(folder / f"{n:04d}.png")
    (folder / "labels.tsv").write_text("".join(f"{n:04d}.png\t{r['text']}\n" for r in records), encoding="utf-8")
    (folder / "predictions.tsv").write_text("".join(f"{r['text']}\t{t}\n" for r, t in zip(records, read)), encoding="utf-8")
    return error_rates([r["text"] for r in records], read)


# ---- outputs


def contact_sheet(by_word: dict[str, list[dict]], path: Path, blocks: int = 3, rows: int = 30) -> None:
    """A row per word: the word, up to four samples and what the reader read under each (blue when read
    exactly, red otherwise), in at most `blocks` columns of at most `rows` words."""
    font, small = ImageFont.truetype(str(FONT), 22), ImageFont.truetype(str(FONT), 15)
    cell_w, cell_h, word_w = 230, 150, 190
    block_w = word_w + 4 * cell_w
    per_block = min(rows, math.ceil(len(by_word) / blocks))
    image = Image.new("RGB", (math.ceil(len(by_word) / per_block) * block_w, per_block * cell_h), "white")
    draw = ImageDraw.Draw(image)
    for n, (word, samples) in enumerate(by_word.items()):
        x0, y0 = (n // per_block) * block_w, (n % per_block) * cell_h
        draw.line([(x0, y0), (x0 + block_w, y0)], fill="#dddddd")
        draw.text((x0 + word_w - 8, y0 + cell_h // 2), word, fill="black", font=font, anchor="rm", direction="rtl", language="fa")
        for k, sample in enumerate(samples[:4]):
            x = x0 + word_w + k * cell_w
            if sample["image"] is not None:
                gray = Image.fromarray(sample["image"])
                gray = gray.resize((min(cell_w - 10, round(gray.width * 72 / gray.height)), 72), Image.LANCZOS)
                image.paste(gray, (x + (cell_w - gray.width) // 2, y0 + 30))
            exact = sample["read"] == sample["text"]
            draw.text((x + cell_w // 2, y0 + 118), sample["read"] or "·", fill="#1565c0" if exact else "#c62828",
                      font=small, anchor="mm", direction="rtl", language="fa")
    image.save(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "stroke/checkpoint.pt")
    parser.add_argument("--data", type=Path, default=ROOT / "stroke/cache/poh_strokes.pt", help="the cache, for --reference")
    parser.add_argument("--out", type=Path, default=ROOT / "stroke/samples/smoke")
    parser.add_argument("--words", nargs="*", help="words to draw")
    parser.add_argument("--words-file", type=Path, help="a word list to draw --count words from")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--samples", type=int, default=4, help="samples per word")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--renderer", choices=RENDERERS, default="pressure")
    parser.add_argument("--reference", type=int, default=0, help="also render this many real lines of held-out writers")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args(argv)

    model, checkpoint = load_checkpoint(args.checkpoint)
    vocab, char, writers = checkpoint["vocab"], {c: i for i, c in enumerate(checkpoint["vocab"])}, checkpoint["writers"]
    if args.words_file:
        listed = [w.strip() for w in args.words_file.read_text(encoding="utf-8-sig").splitlines() if w.strip()]
        words = random.Random(args.seed).sample(listed, min(args.count, len(listed)))
    else:
        words = args.words or ["سلام", "کتاب", "دستخط", "ایران", "دانشگاه"]
    unknown = {c for w in words for c in w} - set(vocab)
    words = [w for w in words if not set(w) - set(vocab)]
    rng = random.Random(args.seed)
    # sample only writers the model was trained on: held-out writer embeddings never saw a gradient
    writer_choices = checkpoint.get("train_writers") or list(range(len(writers)))
    requests = [(w, rng.choice(writer_choices)) for w in words for _ in range(args.samples)]
    records = []
    for at in range(0, len(requests), args.batch):
        records += sample(model, requests[at : at + args.batch], char, args.temperature, args.seed + at)
    renderer, reader = RENDERERS[args.renderer], Reader()
    render_all(records, renderer)
    scored = [r for r in records if r["image"] is not None]
    for r, text in zip(scored, reader.read([r["image"] for r in scored])):
        r["read"] = text
    for r in records:
        r.setdefault("read", "")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "images").mkdir(exist_ok=True)
    for n, r in enumerate(scored):
        Image.fromarray(r["image"]).save(args.out / "images" / f"{n:04d}.png")
    (args.out / "labels.tsv").write_text("".join(f"images/{n:04d}.png\t{r['text']}\n" for n, r in enumerate(scored)), encoding="utf-8")
    with (args.out / "strokes.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({"text": r["text"], "writer": writers[r["writer"]], "points": len(r["points"]), "truncated": r["truncated"],
                                "read": r.get("read", ""), "offsets": np.round(r["points"], 3).tolist()}, ensure_ascii=False) + "\n")
    trained = set(checkpoint.get("words", []))
    metrics = {"renderer": args.renderer, "temperature": args.temperature, "words": len(words), "samples": len(records),
               "undrawn": len(records) - len(scored), "truncated": sum(r["truncated"] for r in records)}
    if unknown:
        metrics["characters without a class"] = "".join(sorted(unknown))
    for name, seen in (("all", None), ("trained words", True), ("unseen words", False)):
        rows = [r for r in scored if seen is None or (r["text"] in trained) == seen]
        if rows:
            metrics[name] = error_rates([r["text"] for r in rows], [r["read"] for r in rows])
    if args.reference:
        metrics["reference: real lines of held-out writers"] = reference_lines(
            torch.load(args.data, weights_only=False), args.reference, args.seed, renderer, reader, args.out / "reference")
    by_word: dict[str, list[dict]] = {}
    for r in records:
        by_word.setdefault(r["text"], []).append(r)
    (args.out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    contact_sheet(by_word, args.out / "contact_sheet.png")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
