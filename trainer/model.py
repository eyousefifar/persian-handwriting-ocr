"""The ketab-ocr line reader and its weights.

`Reader` is the network ketab-ocr reads text lines with: a CNN stem over the line (48 px high, ink = 1), a Transformer
encoder over its columns and a CTC head with one prediction per 4 px, left to right. A `.safetensors` file holds the
weights and, as metadata, everything needed to rebuild it: `config` (the Reader arguments), `alphabet` (one character
per class, class 0 being the CTC blank), `line_height` and `version`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, safe_open, save_file

from ketab_ocr.bidi import logical_from_visual

STRIDE = 4  # px of line per prediction


# ---- model (same layout as the released weights; copied from ketab-ocr/train/finetune.py)


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.GELU(),
            nn.Conv2d(c, c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.a(x))


class Reader(nn.Module):
    """CNN over the line image -> Transformer over its columns -> one character (or blank) per 4 px, left to right."""

    def __init__(self, n_classes, d=256, layers=6, heads=4, dropout=0.1):
        super().__init__()
        self.config = dict(n_classes=n_classes, d=d, layers=layers, heads=heads, dropout=dropout)
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 96, 3, 2, 1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            Res(96),
            nn.Conv2d(96, 128, 3, (2, 1), 1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            Res(128),
        )
        self.proj = nn.Linear(128 * 6, d)
        self.pos = nn.Conv1d(d, d, 9, padding=4, groups=d)
        layer = nn.TransformerEncoderLayer(
            d, heads, 4 * d, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x, widths):
        """x: (B, 1, 48, W), ink = 1; widths: (B,). Returns log-probs (B, T, C) and valid lengths (B,)."""
        f = self.stem(x)
        b, c, h, t = f.shape
        z = self.proj(f.permute(0, 3, 1, 2).reshape(b, t, c * h))
        z = z + self.pos(z.transpose(1, 2)).transpose(1, 2)
        lengths = ((widths + 3) // 4).clamp(max=t)
        mask = torch.arange(t, device=x.device)[None] >= lengths.to(x.device)[:, None]
        z = self.enc(z, src_key_padding_mask=mask)
        return self.head(self.norm(z)).log_softmax(-1), lengths


class LoadedReader(NamedTuple):
    model: Reader
    alphabet: list[str]
    line_height: int
    version: str


# ---- weights


def load_reader(weights: str | Path) -> LoadedReader:
    """Build the Reader a .safetensors file describes: the released `models/pytorch/v9.safetensors`, or one this
    trainer saved."""
    with safe_open(weights, "pt") as f:
        meta = f.metadata() or {}
        for key in ("config", "alphabet"):
            if key not in meta:
                raise ValueError(f"{weights} is not a reader: its metadata has no '{key}'")
        config, alphabet = json.loads(meta["config"]), json.loads(meta["alphabet"])
        line_height, version = int(meta.get("line_height", 48)), meta.get("version", "unknown")
        state = {key: f.get_tensor(key) for key in f.keys()}
    model = Reader(**config)
    model.load_state_dict(state)
    return LoadedReader(model, alphabet, line_height, version)


def save_reader(
    model: Reader, alphabet: list[str], line_height: int, path: str | Path, version: str = "finetuned"
) -> None:
    """Write the weights with their metadata, in the format of the released file: ketab-ocr's own fine-tune script
    and this trainer (`--init`) both continue from it."""
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}  # a copy: the model stays put
    save_file(
        state,
        str(path),
        metadata={
            "alphabet": json.dumps(alphabet, ensure_ascii=False),
            "version": version,
            "line_height": str(line_height),
            "config": json.dumps(model.config),
        },
    )


def class_index(alphabet: list[str]) -> dict[str, int]:
    """Character -> output class (the blank is 0, the alphabet starts at 1)."""
    return {ch: i + 1 for i, ch in enumerate(alphabet)}


# ---- decoding


def decode(logprobs: torch.Tensor, lengths: torch.Tensor, alphabet: list[str]) -> list[str]:
    """Greedy CTC decoding of the reader's output: the text of each line, in reading order.

    logprobs: (batch, time, classes) in visual (left-to-right) order; lengths: (batch,) how many frames each line has.
    A frame counts when its class is not the blank and differs from the class of the frame before it.
    """
    best = logprobs.argmax(-1).cpu().numpy()
    first = np.ones_like(best, dtype=bool)
    first[:, 1:] = best[:, 1:] != best[:, :-1]
    keep = first & (best != 0) & (np.arange(best.shape[1]) < lengths.cpu().numpy()[:, None])
    characters = np.asarray([""] + list(alphabet))
    return [logical_from_visual("".join(characters[b][k])).strip() for b, k in zip(best, keep)]
