"""Fine-tune Ketab OCR on your own text lines and export an ONNX model the library can load.

    pip install -r train/requirements.txt
    python train/finetune.py --data my_lines --out my-model.onnx

`my_lines/labels.tsv` has one line per image: `<image file name><TAB><text>`.
Images are single printed text lines, like the ones the library reads.

    from ketab_ocr import KetabOCR
    ocr = KetabOCR("my-model.onnx")
"""

import argparse
import json
import random
import unicodedata
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from ketab_ocr.bidi import logical_from_visual, visual_label
from ketab_ocr.ocr import HUB_REPO, MAX_WIDTH, PAD_RIGHT, preprocess

# ---- model (same layout as the released weights)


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


def load_base(base, repo_id):
    """A released version ("v9") from the Hub, or a local .safetensors file from an earlier fine-tune."""
    path = base if base.endswith(".safetensors") else hf_hub_download(repo_id, f"pytorch/{base}.safetensors")
    with safe_open(path, "pt") as f:
        meta = f.metadata()
    config, alphabet = json.loads(meta["config"]), json.loads(meta["alphabet"])
    model = Reader(**config)
    model.load_state_dict(load_file(path))
    return model, alphabet, int(meta.get("line_height", 48))


# ---- data


def load_lines(folder, alphabet, line_height):
    """labels.tsv -> [(image array, target indices, text)]; lines with unknown characters are skipped."""
    folder = Path(folder)
    index = {ch: i + 1 for i, ch in enumerate(alphabet)}  # 0 is the CTC blank
    lines, unknown = [], {}
    for row in (folder / "labels.tsv").read_text(encoding="utf-8").splitlines():
        if not row.strip():
            continue
        name, text = row.split("\t", 1)
        text = unicodedata.normalize("NFC", text.strip())
        visual = visual_label(text, base=0 if _starts_ltr(text) else 1)
        missing = {ch for ch in visual if ch not in index}
        if missing:
            for ch in missing:
                unknown[ch] = unknown.get(ch, 0) + 1
            continue
        image = preprocess(folder / name, line_height=line_height)
        if (image.shape[1] + 3) // 4 < len(visual) + 1:  # too narrow to spell the text out
            continue
        lines.append((image, [index[ch] for ch in visual], text))
    if unknown:
        print(f"skipped lines with characters the model does not know: {''.join(sorted(unknown))}")
    return lines


def _starts_ltr(text):
    for ch in text:
        kind = unicodedata.bidirectional(ch)
        if kind in ("R", "AL"):
            return False
        if kind == "L":
            return True
    return False


def batches(lines, max_pixels, shuffle):
    """Lines of similar width together, each batch at most `max_pixels` (lines x width)."""
    order = sorted(range(len(lines)), key=lambda i: lines[i][0].shape[1])
    groups, current = [], []
    for i in order:
        width = lines[i][0].shape[1]
        if current and (len(current) + 1) * width > max_pixels:
            groups.append(current)
            current = []
        current.append(i)
    if current:
        groups.append(current)
    if shuffle:
        random.shuffle(groups)
    return groups


def collate(lines, ids, line_height):
    width = -(-(max(lines[i][0].shape[1] for i in ids) + PAD_RIGHT) // 4) * 4
    x = np.zeros((len(ids), 1, line_height, width), np.float32)
    for row, i in enumerate(ids):
        x[row, 0, :, : lines[i][0].shape[1]] = lines[i][0]
    widths = torch.tensor([lines[i][0].shape[1] for i in ids])
    targets = torch.tensor([c for i in ids for c in lines[i][1]])
    target_lengths = torch.tensor([len(lines[i][1]) for i in ids])
    return torch.from_numpy(x), widths, targets, target_lengths


# ---- training


def decode(logprobs, lengths, alphabet):
    texts = []
    for best, n in zip(logprobs.argmax(-1).cpu().numpy(), lengths.tolist()):
        chars, previous = [], 0
        for k in best[:n]:
            if k != previous and k != 0:
                chars.append(alphabet[k - 1])
            previous = k
        texts.append(logical_from_visual("".join(chars)).strip())
    return texts


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (ca != cb))
    return row[-1]


@torch.no_grad()
def char_error_rate(model, lines, alphabet, line_height, device, max_pixels):
    model.eval()
    errors = total = 0
    for ids in batches(lines, max_pixels, shuffle=False):
        x, widths, _, _ = collate(lines, ids, line_height)
        logprobs, lengths = model(x.to(device), widths.to(device))
        for i, text in zip(ids, decode(logprobs, lengths, alphabet)):
            errors += edit_distance(text, lines[i][2])
            total += len(lines[i][2])
    model.train()
    return errors / max(total, 1)


def save(model, alphabet, line_height, path, name):
    """Write the .onnx model for the library and a .safetensors copy to fine-tune further."""
    meta = {"alphabet": json.dumps(alphabet, ensure_ascii=False), "version": name, "line_height": str(line_height)}
    model = model.cpu().eval()
    weights = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(
        weights, str(Path(path).with_suffix(".safetensors")), metadata={**meta, "config": json.dumps(model.config)}
    )

    x, widths = torch.zeros(2, 1, line_height, 512), torch.tensor([512, 300])
    batch = torch.export.Dim("batch", min=1, max=1024)
    width4 = torch.export.Dim("width4", min=2, max=MAX_WIDTH // 4)
    program = torch.onnx.export(
        model,
        (x, widths),
        input_names=["image", "widths"],
        output_names=["logprobs", "lengths"],
        dynamic_shapes={"x": {0: batch, 3: 4 * width4}, "widths": {0: batch}},
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    program.save(path)
    proto = onnx.load(path)
    for key, value in meta.items():
        prop = proto.metadata_props.add()
        prop.key, prop.value = key, value
    onnx.save(proto, path)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Ketab OCR on your own text lines.")
    parser.add_argument("--data", required=True, help="folder with labels.tsv and the line images")
    parser.add_argument("--out", required=True, help="where to write the fine-tuned .onnx model")
    parser.add_argument("--base", default="v9", help="version to start from (default: v9) or a .safetensors file")
    parser.add_argument("--repo", default=HUB_REPO)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val", type=float, default=0.1, help="share of lines held out to measure progress")
    parser.add_argument("--max-pixels", type=int, default=32 * 1024, help="lines x width per batch")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    model, alphabet, line_height = load_base(args.base, args.repo)
    model.to(device).train()
    lines = load_lines(args.data, alphabet, line_height)
    random.shuffle(lines)
    n_val = max(1, int(len(lines) * args.val))
    val, train = lines[:n_val], lines[n_val:]
    print(f"{len(train)} training lines, {len(val)} held out, device {device}")

    best = char_error_rate(model, val, alphabet, line_height, device, args.max_pixels)
    print(f"before: {100 * best:.2f}% character errors on the held-out lines")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        groups = batches(train, args.max_pixels, shuffle=True)
        for ids in groups:
            x, widths, targets, target_lengths = collate(train, ids, line_height)
            logprobs, lengths = model(x.to(device), widths.to(device))
            # CTC runs on the CPU: not every GPU backend supports it
            loss = F.ctc_loss(
                logprobs.transpose(0, 1).float().cpu(),
                targets,
                lengths.cpu(),
                target_lengths,
                blank=0,
                zero_infinity=True,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        cer = char_error_rate(model, val, alphabet, line_height, device, args.max_pixels)
        print(f"epoch {epoch}: loss {total / max(len(groups), 1):.3f}, {100 * cer:.2f}% character errors")
        if cer < best:
            best, best_state = cer, {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    save(model, alphabet, line_height, args.out, name=f"{Path(args.base).stem}-finetuned")
    print(f"saved {args.out} ({100 * best:.2f}% character errors on the held-out lines)")


if __name__ == "__main__":
    main()
