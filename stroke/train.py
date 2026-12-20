"""Train the stroke model on the cached POH-Db lines.

    .venv/bin/python -m stroke.train --data stroke/cache/poh_strokes.pt --out stroke/checkpoint.pt \
        --lines 4500 --steps 3000 --batch 64

Writers are split with `htr.split.writer_splits`: the validation loss is measured on writers that are never
trained on.  `--lines` keeps that many training lines, chosen at random; the vocabulary is the characters of
those lines.  Batches are bucketed by length, the recurrent layers run in bfloat16 on a GPU and the loss in
float32.  The checkpoint holds the model, its config, the vocabulary, the writer ids and the loss history.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from htr.split import writer_splits  # noqa: E402
from stroke.data import EOS, UNK, POINT  # noqa: E402
from stroke.model import Config, StrokeModel, loss  # noqa: E402


class Lines:
    """The training and validation lines of a cache, tokenized and split by writer."""

    def __init__(self, cache: dict, train_lines: int, val_lines: int, seed: int):
        writers = cache["writers"]
        split = writer_splits(writers)
        rng = random.Random(seed)
        self.vocab, self.char = None, None

        def pick(name):
            rows = [r for r in cache["lines"] if split[writers[r["writer"]]] == name]
            return rng.sample(rows, min(len(rows), train_lines if name == "train" else val_lines))

        self.train, self.val = pick("train"), pick("val")
        chars = sorted(set("".join(r["text"] for r in self.train)))
        self.vocab = chars + [EOS, UNK]
        self.char = {c: i for i, c in enumerate(self.vocab)}

    def encode(self, r: dict) -> dict:
        """A cache record -> text ids (with `<eos>`), points (T, 5) float32 and the writer index."""
        return {
            "text": torch.tensor([self.char.get(c, self.char[UNK]) for c in r["text"]] + [self.char[EOS]]),
            "points": r["points"].float(),
            "writer": r["writer"],
        }


def collate(rows: list[dict], device) -> dict:
    """Pad a batch: text (B, L) with its lengths, points (B, T, 5) with its lengths, writers (B,)."""
    text = torch.zeros(len(rows), max(len(r["text"]) for r in rows), dtype=torch.long)
    points = torch.zeros(len(rows), max(len(r["points"]) for r in rows), POINT)
    for i, r in enumerate(rows):
        text[i, : len(r["text"])] = r["text"]
        points[i, : len(r["points"])] = r["points"]
    return {
        "text": text.to(device),
        "lengths": torch.tensor([len(r["text"]) for r in rows], device=device),
        "points": points.to(device),
        "point_lengths": torch.tensor([len(r["points"]) for r in rows], device=device),
        "writer": torch.tensor([r["writer"] for r in rows], device=device),
    }


def batches(rows: list[dict], batch: int, pool: int, rng: random.Random) -> list[list[dict]]:
    """Length-bucketed batches: each shuffled pool of `pool` batches is sorted by length before being cut."""
    order = rng.sample(range(len(rows)), len(rows))
    out = []
    for start in range(0, len(rows), batch * pool):
        chunk = sorted(order[start : start + batch * pool], key=lambda i: len(rows[i]["points"]))
        out += [[rows[i] for i in chunk[at : at + batch]] for at in range(0, len(chunk), batch)]
    rng.shuffle(out)
    return out


def lr_at(step: int, steps: int, warmup: int, peak: float, floor: float) -> float:
    """Linear warmup, then cosine decay to `floor`."""
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return floor + (peak - floor) * 0.5 * (1 + np.cos(np.pi * t))


@torch.no_grad()
def evaluate(model: StrokeModel, rows: list[dict], device, batch: int) -> float:
    """Teacher-forced mean loss per point over `rows`, in eval mode."""
    model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["points"]))
    total, seen = 0.0, 0
    for at in range(0, len(order), batch):
        part = [rows[i] for i in order[at : at + batch]]
        b = collate(part, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(b["text"], b["lengths"], b["writer"], b["points"])
        total += loss(out, b["points"], b["point_lengths"], model.cfg.mixtures).item() * len(part)
        seen += len(part)
    model.train()
    return total / max(seen, 1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "stroke/cache/poh_strokes.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "stroke/checkpoint.pt")
    parser.add_argument("--lines", type=int, default=4500, help="training lines, chosen at random")
    parser.add_argument("--val-lines", type=int, default=400)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    cache = torch.load(args.data, weights_only=False)
    lines = Lines(cache, args.lines, args.val_lines, args.seed)
    train = [lines.encode(r) for r in lines.train]
    val = [lines.encode(r) for r in lines.val]
    writers = cache["writers"]
    points_per_char = sum(len(r["points"]) for r in train) / sum(len(r["text"]) + 1 for r in train)  # +1: <eos>
    cfg = Config(vocab_size=len(lines.vocab), writers=len(writers), points_per_char=points_per_char)
    model = StrokeModel(cfg).to(device)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters; {len(train)} training lines "
          f"({len({r['writer'] for r in lines.train})} writers, {len(lines.vocab)} characters, {points_per_char:.1f} points per character), "
          f"{len(val)} validation lines ({len({r['writer'] for r in lines.val})} writers); {device}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    rng = random.Random(args.seed)
    history, queue, running = [], None, []
    points_seen, start = 0, time.perf_counter()
    model.train()

    def save() -> None:
        """The checkpoint with everything generate.py needs; written after every validation so that an
        interrupted run still leaves usable weights."""
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "config": cfg.dict(),
                "vocab": lines.vocab,
                "writers": writers,
                "train_writers": sorted({r["writer"] for r in lines.train}),
                "words": sorted({w for r in lines.train for w in r["text"].split()}),
                "line_units": cache["config"]["line_units"],
                "history": history,
                "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            },
            args.out,
        )

    for step in range(args.steps):
        if not queue:
            queue = batches(train, args.batch, 50, rng)
        batch = collate(queue.pop(), device)
        lr = lr_at(step, args.steps, args.warmup, args.lr, args.lr * 0.05)
        for group in optimizer.param_groups:
            group["lr"] = lr
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(batch["text"], batch["lengths"], batch["writer"], batch["points"])
        nll = loss(out, batch["points"], batch["point_lengths"], cfg.mixtures)
        optimizer.zero_grad(set_to_none=True)
        nll.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        optimizer.step()
        running.append(nll.item())
        points_seen += int(batch["point_lengths"].sum())
        if (step + 1) % args.log_every == 0 or step == 0:
            rate = points_seen / (time.perf_counter() - start)
            print(f"step {step + 1:5d}  loss {np.mean(running):.4f}  lr {lr:.2e}  grad {norm:.2f}  {rate:,.0f} points/s", flush=True)
            history.append({"step": step + 1, "train": float(np.mean(running)), "lr": lr})
            running, points_seen, start = [], 0, time.perf_counter()
        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            val_loss = evaluate(model, val, device, args.batch)
            history.append({"step": step + 1, "val": val_loss})
            print(f"step {step + 1:5d}  validation loss {val_loss:.4f}", flush=True)
            save()
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")
    print(json.dumps([h for h in history if "val" in h]))


if __name__ == "__main__":
    main()
