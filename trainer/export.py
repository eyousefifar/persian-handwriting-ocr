"""Export a reader to the ONNX file ketab-ocr loads: batch and width are dynamic; the alphabet, the line height and
the version travel as metadata.

    .venv/bin/python -m trainer.export --weights runs/mphd/best.safetensors --out runs/mphd/best.onnx

Inputs: `image` (batch, 1, line height, width) float32 with ink = 1 and 16 blank px after the line, and `widths`
(batch) int64. Outputs: `logprobs` (batch, width / 4, classes) and `lengths` (batch).

With `onnxscript` installed the torch.export-based exporter ketab-ocr ships with is used; without it the older
TorchScript exporter, on a version of the reader written for it (DynamicReader). Either way the file is checked with
the ONNX checker, and ONNX Runtime is compared with the PyTorch model on several batch sizes and widths.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

if __package__ in (None, ""):  # run as a script: python trainer/export.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ketab_ocr.ocr import MAX_WIDTH

from trainer.model import STRIDE, Reader, load_reader

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ("image", "widths")
OUTPUTS = ("logprobs", "lengths")
CHECK_SHAPES = ((1, 64), (2, 512), (3, 1001), (7, MAX_WIDTH))  # (batch, width): 1001 is not a multiple of 4


class DynamicReader(nn.Module):
    """The reader for the TorchScript exporter. That exporter keeps the shapes of intermediate tensors as they were in
    the example (a graph traced on 2 x 512 px then fails on any other batch or width), so here every shape comes from
    the input image and the Transformer layers are written out. Numerically this is the reader."""

    def __init__(self, reader: Reader):
        super().__init__()
        self.reader = reader

    def forward(self, x, widths):
        reader = self.reader
        b, t = x.shape[0], (x.shape[3] + 3) // 4  # one frame per 4 px
        f = reader.stem(x)
        z = reader.proj(f.permute(0, 3, 1, 2).reshape(b, t, reader.proj.in_features))
        z = z + reader.pos(z.transpose(1, 2)).transpose(1, 2)
        lengths = ((widths + 3) // 4).clamp(max=t)
        padded = torch.arange(t, device=x.device)[None] >= lengths.to(x.device)[:, None]
        for layer in reader.enc.layers:
            z = z + _attend(layer.self_attn, layer.norm1(z), padded, b, t)
            z = z + layer.linear2(layer.activation(layer.linear1(layer.norm2(z))))
        return reader.head(reader.norm(z)).log_softmax(-1), lengths


def _attend(attn: nn.MultiheadAttention, x, padded, b: int, t: int):
    """Self-attention of one Transformer layer as it runs in eval mode; the padded frames get no weight."""
    q, k, v = torch.nn.functional.linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, -1)
    width = attn.embed_dim // attn.num_heads
    q, k, v = (u.reshape(b, t, attn.num_heads, width).transpose(1, 2) for u in (q, k, v))
    scores = q @ k.transpose(-1, -2) * width**-0.5
    scores = torch.where(padded[:, None, None, :], float("-inf"), scores)
    out = (torch.softmax(scores, -1) @ v).transpose(1, 2).reshape(b, t, attn.embed_dim)
    return attn.out_proj(out)


def export_onnx(weights: str | Path, out: str | Path, version: str | None = None, opset: int = 18) -> dict:
    """Write the reader in `weights` (a .safetensors file) to `out` as ONNX. Returns which exporter ran and how far
    ONNX Runtime's probabilities strayed from PyTorch's."""
    loaded = load_reader(weights)
    model = loaded.model.eval()
    metadata = {
        "alphabet": json.dumps(loaded.alphabet, ensure_ascii=False),
        "version": version or loaded.version,
        "line_height": str(loaded.line_height),
        "config": json.dumps(model.config),
    }
    x = torch.zeros(2, 1, loaded.line_height, 512)
    widths = torch.tensor([512, 300])
    if importlib.util.find_spec("onnxscript"):
        batch, columns = torch.export.Dim("batch", min=1, max=1024), torch.export.Dim("columns", min=2, max=MAX_WIDTH // STRIDE)
        exporter = "torch.export"
        module, options = model, {
            "dynamic_shapes": {"x": {0: batch, 3: STRIDE * columns}, "widths": {0: batch}},
            "dynamo": True,
            "external_data": False,
        }
    else:
        # In eval mode, so that the exporter (it sets the mode back to the module's own when it is done) leaves the
        # PyTorch model in eval mode too: the reference below is computed with it.
        axes = {"image": {0: "batch", 3: "width"}, "widths": {0: "batch"}, "logprobs": {0: "batch", 1: "time"}, "lengths": {0: "batch"}}
        exporter = "torchscript"
        module, options = DynamicReader(model).eval(), {"dynamic_axes": axes, "dynamo": False}
    torch.onnx.export(
        module, (x, widths), str(out), input_names=list(INPUTS), output_names=list(OUTPUTS), opset_version=opset, **options
    )
    proto = onnx.load(str(out))
    for key, value in metadata.items():
        prop = proto.metadata_props.add()
        prop.key, prop.value = key, value
    onnx.save(proto, str(out))
    onnx.checker.check_model(str(out), full_check=True)
    return {"exporter": exporter, **check_with_runtime(str(out), model, loaded.line_height)}


def check_with_runtime(path: str, model, line_height: int) -> dict:
    """ONNX Runtime against the PyTorch model on a few shapes: the largest gap between their probabilities."""
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    gap = 0.0
    for batch, width in CHECK_SHAPES:
        x = torch.rand(batch, 1, line_height, width)
        widths = torch.randint(1, width + 1, (batch,))
        with torch.no_grad():
            reference, reference_lengths = model(x, widths)
        logprobs, lengths = session.run(None, {"image": x.numpy(), "widths": widths.numpy()})
        if not np.array_equal(lengths, reference_lengths.numpy()):
            raise RuntimeError(f"ONNX Runtime reads other lengths than PyTorch for a batch of {batch} x {width} px")
        gap = max(gap, float(np.abs(np.exp(logprobs) - np.exp(reference.numpy())).max()))
    return {"max_abs_diff": gap}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=ROOT / "models/pytorch/v9.safetensors", help="reader to export")
    parser.add_argument("--out", type=Path, help="where to write the .onnx (default: next to the weights, of the same name)")
    parser.add_argument("--version", help="version name in the file's metadata (default: the weights')")
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args(argv)
    out = args.out or args.weights.with_suffix(".onnx")
    result = export_onnx(args.weights, out, args.version, args.opset)
    print(f"{out}: {out.stat().st_size / 2**20:.1f} MB, {result['exporter']} exporter, ONNX Runtime within {result['max_abs_diff']:.1e} of PyTorch")


if __name__ == "__main__":
    main()
