"""Fine-tune the ketab-ocr reader on text lines with CTC.

    .venv/bin/python -m trainer.train --data data/prepared/mphd/train.tsv --out runs/mphd
    .venv/bin/python -m trainer.train --data data/prepared/mphd/train.tsv:30 --data data/prepared/synth \\
        --val data/prepared/mphd/val.tsv --epochs 20 --lr 1e-4 --augment --out runs/mixed

Each --data is a TSV file (one `image_path<TAB>text` per line) or a folder with `labels.tsv`; `PATH:WEIGHT` presents
that source's lines WEIGHT times per epoch. Without --val, --val-share of every source is held out. The reader starts
from --init (the released v9); every weight is trained, batch norm included.

Training: batches of at most --batch-pixels pixels of lines about as wide as each other; CTC on the GPU; bf16 autocast;
AdamW; a cosine learning rate with warmup; gradient clipping; --accumulate batches per optimizer step. After every
epoch (and every --val-steps steps) the held-out lines are read and the model with the lowest character error rate is
kept.

The run folder gets best.safetensors (the best weights: --init goes on from them), best.onnx (for ketab-ocr), last.pt
(--resume continues from it) and the TensorBoard log.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

if __package__ in (None, ""):  # run as a script: python trainer/train.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trainer.data import (
    LineOptions,
    evaluation_lines,
    evaluation_samples,
    hold_out,
    parse_source,
    read_tsv,
    training_lines,
    training_samples,
)
from trainer.eval import evaluate, pick_device
from trainer.export import export_onnx
from trainer.model import LoadedReader, Reader, class_index, load_reader, save_reader

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "models/pytorch/v9.safetensors"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data",
        action="append",
        required=True,
        metavar="PATH[:WEIGHT]",
        help="TSV of lines (image_path<TAB>text) or a folder with labels.tsv, to train on; repeatable. "
        "PATH:WEIGHT presents its lines WEIGHT times per epoch (default 1)",
    )
    parser.add_argument(
        "--val", action="append", metavar="PATH", help="TSV (or folder) of held-out lines to validate on; repeatable. Default: a share of every --data is held out"
    )
    parser.add_argument("--out", type=Path, required=True, help="run folder: best.safetensors, best.onnx, last.pt, TensorBoard")
    parser.add_argument("--init", type=Path, default=DEFAULT_WEIGHTS, help="reader to start from (default: models/pytorch/v9.safetensors)")
    parser.add_argument("--resume", type=Path, help="continue the run in last.pt (weights, optimizer, step, epoch); the other arguments describe the run as before")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-pixels", type=int, default=64 * 1024, help="pixels (lines x width) per batch: 64k takes about 2.2 GB in bf16; 32k is the most that fits in 8 GB in fp32")
    parser.add_argument("--limit", type=int, help="at most this many lines per source (smoke tests)")
    parser.add_argument("--max-steps", type=int, help="stop after this many optimizer steps (smoke tests)")
    parser.add_argument("--lr", type=float, default=3e-4, help="peak learning rate of the cosine schedule")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay on convolutions and linear layers (none on norms and biases)")
    parser.add_argument("--warmup", type=float, default=0.05, help="share of the steps spent raising the learning rate to --lr")
    parser.add_argument("--clip", type=float, default=1.0, help="gradient norm clipped to this; 0 leaves the gradients alone")
    parser.add_argument("--accumulate", type=int, default=1, help="batches per optimizer step")
    parser.add_argument("--amp", choices=("auto", "bf16", "fp16", "off"), default="auto", help="mixed precision; auto: bf16 where the device has it")
    parser.add_argument("--augment", action="store_true", help="lightly augment the training lines")
    parser.add_argument("--no-crop", action="store_true", help="scale lines as they are instead of cutting them like ketab-ocr does when it reads (15x faster to read; for lines already cut that way)")
    parser.add_argument("--unknown", choices=("skip", "strip"), default="skip", help="a line with a character the reader has no class for: skip it, or leave the character out of its target")
    parser.add_argument("--val-share", type=float, default=0.1, help="share of each source held out when --val is not given (0: no validation)")
    parser.add_argument("--val-steps", type=int, default=0, help="validate every this many optimizer steps, besides after every epoch")
    parser.add_argument("--preload-mb", type=int, default=512, help="RAM in MB for lines preprocessed once, when the whole set fits in it; 0 reads every line from disk each time")
    parser.add_argument("--workers", type=int, default=4, help="processes reading lines beside the device")
    parser.add_argument("--log-every", type=int, default=10, help="optimizer steps between two log lines")
    parser.add_argument("--device", help="cuda, mps or cpu (default: the best there is)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_pixels, args.accumulate, args.log_every) < 1:
        parser.error("--epochs, --batch-pixels, --accumulate and --log-every have to be at least 1")
    if args.workers < 0 or args.clip < 0 or not 0 <= args.warmup < 1 or not 0 <= args.val_share < 1:
        parser.error("--workers and --clip cannot be negative; --warmup and --val-share are shares from 0 up to (warmup) or past (val-share) 1")
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def amp_dtype(choice: str, device: torch.device) -> torch.dtype | None:
    """--amp -> the autocast dtype (None: full precision)."""
    if choice == "auto":
        choice = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "off"
    return {"off": None, "bf16": torch.bfloat16, "fp16": torch.float16}[choice]


def param_groups(model, weight_decay: float) -> list[dict]:
    """Weight decay for the weights of convolutions and linear layers (ndim > 1), none for norms and biases."""
    return [
        {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": weight_decay},
        {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0},
    ]


class CtcLoss:
    """CTC per line. It runs on the device when it passes a check against the CPU there: on CUDA it takes a
    millisecond, where ketab-ocr's own fine-tune script copies every batch to the CPU (a sync and ten). The CUDA
    kernels take float32 only, so the log-probabilities are cast first. A line too narrow for its text has an infinite
    loss: it counts as 0 and is reported, not silently dropped."""

    def __init__(self, device: torch.device):
        # zero_infinity=True: an unreachable line (text longer than the frames can spell) must not poison the
        # whole batch's gradients with NaN. The data loader already counts those lines; this is a second guard.
        self.loss = nn.CTCLoss(blank=0, zero_infinity=True, reduction="none")
        self.where = device if device.type != "cpu" and self._matches_cpu(device) else torch.device("cpu")

    def __call__(self, logprobs, lengths, targets, target_lengths) -> tuple[torch.Tensor, torch.Tensor]:
        """-> each line's loss over its target length (0 where the text does not fit the line), and how many of those."""
        logprobs = logprobs.float().transpose(0, 1).contiguous().to(self.where)  # (time, batch, classes)
        loss = self.loss(logprobs, targets.to(self.where), lengths.to(self.where), target_lengths.to(self.where))
        unreachable = torch.isinf(loss)
        return loss.masked_fill(unreachable, 0.0) / target_lengths.to(self.where), unreachable.sum()

    @staticmethod
    def _loss_and_gradient(logprobs, lengths, targets, target_lengths, device) -> tuple[torch.Tensor, torch.Tensor]:
        logprobs = logprobs.to(device).requires_grad_(True)
        loss = nn.CTCLoss(blank=0, reduction="none")(
            logprobs.transpose(0, 1), targets.to(device), lengths.to(device), target_lengths.to(device)
        )
        loss.sum().backward()
        return loss.detach().cpu(), logprobs.grad.detach().cpu()

    @classmethod
    def _matches_cpu(cls, device: torch.device) -> bool:
        """Compare the loss and its gradient on `device` with the CPU's, on a small random batch of different line
        and text lengths."""
        generator = torch.Generator().manual_seed(0)
        batch, frames, classes = 8, 64, 40
        logprobs = torch.log_softmax(torch.randn(batch, frames, classes, generator=generator), -1)
        lengths = torch.tensor([64, 40, 30, 64, 12, 50, 20, 64])
        target_lengths = torch.tensor([20, 10, 14, 5, 10, 3, 9, 1])
        targets = torch.randint(1, classes, (int(target_lengths.sum()),), generator=generator)
        try:
            loss, gradient = cls._loss_and_gradient(logprobs, lengths, targets, target_lengths, device)
        except (RuntimeError, NotImplementedError):  # this build has no CTC for the device
            return False
        reference, reference_gradient = cls._loss_and_gradient(logprobs, lengths, targets, target_lengths, torch.device("cpu"))
        return bool(
            torch.allclose(loss, reference, atol=1e-2, rtol=1e-3)
            and torch.allclose(gradient, reference_gradient, atol=1e-4, rtol=1e-2)
        )


def atomic(write, path: Path) -> None:
    """`write` to a temporary file next to `path`, then move it over: an interrupted save leaves the old file whole."""
    temporary = path.with_name(path.name + ".tmp")
    write(temporary)
    os.replace(temporary, path)


def left_out(report: dict) -> str:
    """What training_samples left out of a source, in words."""
    counts = report["left_out"]
    if not counts:
        return "nothing left out"
    parts = [f"{n} {reason}" for reason, n in counts.most_common()]
    if report["unknown_characters"]:
        characters = ", ".join(f"{ch} {n}" for ch, n in report["unknown_characters"].most_common(10))
        parts = [f"{part} [{characters}]" if part.endswith("unknown character") else part for part in parts]
    return "left out " + ", ".join(parts)


class Trainer:
    """One run: the reader, the optimizer, the lines and the counters."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.out = Path(args.out)
        self.device = pick_device(args.device)
        self.dtype = amp_dtype(args.amp, self.device)
        self.resume_state = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
        if self.resume_state:
            state = self.resume_state
            model = Reader(**state["config"])
            model.load_state_dict(state["model"])
            self.reader = LoadedReader(model, state["alphabet"], state["line_height"], state["version"])
            self.version = state["version"]
        else:
            self.reader = load_reader(args.init)
            self.version = f"{self.reader.version}-{self.out.name}"
        self.clock, self.epoch_paused = time.perf_counter(), 0.0
        self.step, self.epoch, self.skip = 0, 0, 0
        self.total_lines, self.train_seconds = 0, 0.0

    @contextmanager
    def paused(self):
        """Validation and checkpoints are not training time: the lines per second stay honest."""
        start = time.perf_counter()
        yield
        pause = time.perf_counter() - start
        self.clock += pause
        self.epoch_paused += pause

    def run(self) -> None:
        args = self.args
        self.out.mkdir(parents=True, exist_ok=True)
        set_seed(args.seed)
        model = self.reader.model.to(self.device)
        parameters = sum(p.numel() for p in model.parameters()) / 1e6
        print(
            f"reader {self.reader.version}: {len(self.reader.alphabet)} characters, {self.reader.line_height} px lines, "
            f"{parameters:.1f} M parameters on {self.device}; autocast {self.dtype or 'off'}",
            flush=True,
        )
        self.ctc = CtcLoss(self.device)
        print(f"CTC loss on {self.ctc.where}", flush=True)
        self._data()
        self.optimizer = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.lr, fused=self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.dtype == torch.float16 and self.device.type == "cuda")
        self._resume()
        self.train.batches.set_epoch(self.epoch)
        steps_per_epoch = -(-len(self.train.batches) // args.accumulate)
        self.total_steps = min(args.epochs * steps_per_epoch, args.max_steps or math.inf)
        warmup = min(round(args.warmup * self.total_steps), max(self.total_steps - 1, 0))

        def cosine(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(1.0, self.total_steps - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, cosine, last_epoch=-1 if self.step == 0 else self.step)
        self.best = self._best_so_far()
        self.writer = SummaryWriter(str(self.out))
        print(
            f"training: {len(self.train.dataset)} lines, {len(self.train.batches)} batches an epoch, "
            f"{self.total_steps} optimizer steps of {args.accumulate} batches, warmup {warmup}",
            flush=True,
        )
        if self.val and not self.resume_state:
            print("held-out lines before training:", flush=True)
            with self.paused():
                self.validate()
        while self.epoch < args.epochs and not (args.max_steps and self.step >= args.max_steps):
            complete = self.train_epoch(self.skip)
            self.skip = 0
            with self.paused():
                if self.val:
                    self.validate()
                if complete:
                    self.checkpoint(self.epoch + 1, 0)
                else:
                    self.checkpoint(self.epoch, self.consumed)
            if not complete:
                break
            self.epoch += 1
        if self.best is None:  # nothing to choose by: the last weights are the run's
            save_reader(model, self.reader.alphabet, self.reader.line_height, self.out / "best.safetensors", self.version)
        best = "none" if self.best is None else f"{100 * self.best:.2f}%"
        peak = f", peak {torch.cuda.max_memory_allocated(self.device) / 2**30:.2f} GiB of GPU memory" if self.device.type == "cuda" else ""
        print(
            f"done: {self.step} steps, {self.total_lines} lines in {self.train_seconds:.0f} s of training "
            f"({self.total_lines / max(self.train_seconds, 1e-9):.0f} lines/s{peak}); best CER {best} -> {self.out / 'best.safetensors'}",
            flush=True,
        )
        result = export_onnx(self.out / "best.safetensors", self.out / "best.onnx", self.version)
        print(f"{self.out / 'best.onnx'}: {result['exporter']} exporter, ONNX Runtime within {result['max_abs_diff']:.1e} of PyTorch", flush=True)
        self.writer.close()

    def _resume(self) -> None:
        """Continue where last.pt stopped: optimizer, step, epoch, place in the epoch, random numbers."""
        state = self.resume_state
        if state:
            self.optimizer.load_state_dict(state["optimizer"])
            self.scaler.load_state_dict(state["scaler"])
            self.epoch, self.step, self.skip = state["epoch"], state["step"], state["batch_in_epoch"]
            torch.set_rng_state(state["rng"])
            if state["cuda_rng"] is not None and self.device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"], self.device)

    def _best_so_far(self):
        """The CER to beat: none without held-out lines; else infinity, or the resumed run's - from its checkpoint, or
        from best.json when the run stopped between saving its best model and its checkpoint."""
        if not self.val:
            return None
        if not self.resume_state:
            return math.inf
        saved = self.args.resume.with_name("best.json")
        best = math.inf if self.resume_state["best"] is None else self.resume_state["best"]
        return min(best, json.loads(saved.read_text(encoding="utf-8"))["cer"]) if saved.is_file() else best

    def _data(self) -> None:
        args, reader = self.args, self.reader
        sources = [parse_source(spec) for spec in args.data]
        index = class_index(reader.alphabet)
        sets, held_out = [], []
        for source in sources:
            rows = read_tsv(source.tsv)[: args.limit]
            rows, held = (rows, []) if args.val else hold_out(rows, args.val_share, args.seed, source.name)
            samples, report = training_samples(rows, index, reader.line_height, source.name, args.unknown)
            if not samples:
                raise ValueError(f"{source.name}: no line to train on, {left_out(report)}")
            print(
                f"data {source.name} ({source.tsv}, weight {source.weight}): {len(samples)} lines, {len(held)} held out; {left_out(report)}",
                flush=True,
            )
            sets.append(samples)
            held_out += evaluation_samples(held, reader.line_height, source.name)
        for spec in args.val or []:
            source = parse_source(spec)
            held_out += evaluation_samples(read_tsv(source.tsv)[: args.limit], reader.line_height, source.name)
        options = LineOptions(
            reader.line_height,
            args.batch_pixels,
            args.workers,
            crop=not args.no_crop,
            augment=args.augment,
            preload_bytes=args.preload_mb * 2**20,
            seed=args.seed,
        )
        self.train = training_lines(sources, sets, options)
        self.val = evaluation_lines(held_out, options) if held_out else None
        if self.train.dataset.preloaded:
            print(f"training lines preprocessed once and kept in RAM: {self.train.dataset.ram_bytes / 2**20:.0f} MB", flush=True)

    def train_epoch(self, skip: int) -> bool:
        """Read one epoch from micro-batch `skip` on. False: --max-steps stopped the run inside it."""
        args, model = self.args, self.reader.model
        self.train.batches.set_epoch(self.epoch)
        count = len(self.train.batches)
        loader = iter(self.train.loader)
        for _ in range(skip):
            next(loader)
        model.train()
        self.consumed, self.epoch_micro, self.epoch_lines, self.epoch_paused = skip, 0, 0, 0.0
        self.epoch_loss = torch.zeros((), device=self.ctc.where)
        self.log_reset()
        start, window = time.perf_counter(), []  # window: the batches since the last optimizer step
        for micro in range(skip, count):
            self.consumed = micro + 1
            x, widths, targets, target_lengths = next(loader)
            with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype is not None):
                logprobs, lengths = model(x.to(self.device, non_blocking=True), widths.to(self.device, non_blocking=True))
            loss, unreachable = self.ctc(logprobs, lengths, targets, target_lengths)
            mean = loss.mean()
            self.epoch_loss, self.epoch_micro = self.epoch_loss + mean.detach(), self.epoch_micro + 1
            self.epoch_lines, self.total_lines = self.epoch_lines + len(widths), self.total_lines + len(widths)
            window.append(mean)
            if len(window) < args.accumulate and micro + 1 < count:
                continue
            self.scaler.scale(torch.stack(window).sum() / len(window)).backward()
            window.clear()
            self.scaler.unscale_(self.optimizer)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip if args.clip > 0 else math.inf)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.scheduler.step()
            self.step += 1
            self.log_loss, self.log_grad = self.log_loss + mean.detach(), self.log_grad + grad.detach()
            self.log_narrow, self.log_n, self.log_lines = self.log_narrow + unreachable.detach(), self.log_n + 1, self.log_lines + len(widths)
            if self.step % args.log_every == 0:
                self.log()
            stopping = bool(args.max_steps and self.step >= args.max_steps)
            if args.val_steps and self.step % args.val_steps == 0 and micro + 1 < count and not stopping:
                with self.paused():
                    if self.val:
                        self.validate()
                    self.checkpoint(self.epoch, micro + 1)
            if stopping:  # run() validates and checkpoints on the way out
                break
        seconds = time.perf_counter() - start - self.epoch_paused
        self.train_seconds += seconds
        print(
            f"epoch {self.epoch + 1}: {self.epoch_lines} lines, loss {(self.epoch_loss / max(1, self.epoch_micro)).item():.4f}, "
            f"{self.epoch_lines / max(seconds, 1e-9):.0f} lines/s, {seconds:.1f} s",
            flush=True,
        )
        return self.consumed == count

    def validate(self) -> None:
        rates = evaluate(self.reader.model, self.reader.alphabet, self.val.loader, self.device)
        cer = rates["cer"]
        for tag, value in (("cer", cer), ("wer", rates["wer"]), ("sequence_accuracy", rates["sequence_accuracy"])):
            self.writer.add_scalar(f"val/{tag}", value, self.step)
        for name, r in rates["sources"].items():
            self.writer.add_scalar(f"val/cer/{name}", r["cer"], self.step)
        if cer < self.best:
            self.best = cer
            save_reader(self.reader.model, self.reader.alphabet, self.reader.line_height, self.out / "best.safetensors", self.version)
            summary = {"cer": cer, "wer": rates["wer"], "sequence_accuracy": rates["sequence_accuracy"], "step": self.step, "epoch": self.epoch, "version": self.version}
            atomic(lambda path: path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"), self.out / "best.json")
            note = " (best)"
        else:
            note = ""
        per_source = " | ".join(f"{name} CER {100 * r['cer']:.2f}%" for name, r in rates["sources"].items())
        print(
            f"val epoch {self.epoch + 1} step {self.step}: CER {100 * cer:.2f}%, WER {100 * rates['wer']:.2f}%, "
            f"exact {100 * rates['sequence_accuracy']:.1f}% | {per_source}{note}",
            flush=True,
        )

    def checkpoint(self, epoch: int, batch: int) -> None:
        """last.pt: to go on from epoch `epoch`, micro-batch `batch`."""
        model = self.reader.model
        atomic(
            lambda path: torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "scaler": self.scaler.state_dict(),
                    "alphabet": self.reader.alphabet,
                    "line_height": self.reader.line_height,
                    "config": model.config,
                    "version": self.version,
                    "epoch": epoch,
                    "batch_in_epoch": batch,
                    "step": self.step,
                    "best": self.best,
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
                },
                path,
            ),
            self.out / "last.pt",
        )

    def log_reset(self) -> None:
        self.clock, self.log_lines, self.log_n = time.perf_counter(), 0, 0
        self.log_loss, self.log_narrow = torch.zeros((), device=self.ctc.where), torch.zeros((), device=self.ctc.where)
        self.log_grad = torch.zeros((), device=self.device)

    def log(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - self.clock
        loss, grad, narrow = (self.log_loss / self.log_n).item(), (self.log_grad / self.log_n).item(), self.log_narrow.item()
        speed, lr = self.log_lines / max(seconds, 1e-9), self.optimizer.param_groups[0]["lr"]
        narrow = f", {narrow:.0f} too narrow for their text" if narrow else ""
        print(
            f"step {self.step}/{self.total_steps} epoch {self.epoch + 1}: loss {loss:.4f}, lr {lr:.2e}, "
            f"grad norm {grad:.2f}, {speed:.0f} lines/s{narrow}",
            flush=True,
        )
        for tag, value in (("loss", loss), ("learning_rate", lr), ("grad_norm", grad), ("lines_per_second", speed)):
            self.writer.add_scalar(f"train/{tag}", value, self.step)
        self.log_reset()


def main(argv=None) -> None:
    args = parse_args(argv)
    Trainer(args).run()


if __name__ == "__main__":
    main()
