#!/usr/bin/env python3
"""Run EasyOCR (fa + ar) — CPU by default; optional GPU if free."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMAGES, append_metric, gpu_mem_mib, load_gt, save_output, score_text, timed_run  # noqa: E402

ENGINE = "easyocr_fa"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true", help="Use CUDA if available")
    args = ap.parse_args()

    print(f"=== {ENGINE} gpu={args.gpu} ===", flush=True)
    gt = load_gt()
    try:
        import easyocr
        import torch

        use_gpu = bool(args.gpu and torch.cuda.is_available())
        reader = easyocr.Reader(["fa", "ar", "en"], gpu=use_gpu, verbose=False)
        device = "cuda" if use_gpu else "cpu"
    except Exception as e:
        append_metric({"engine": ENGINE, "status": "error", "error": str(e)[:2000]})
        print(f"init error: {e}", flush=True)
        return

    mem0 = gpu_mem_mib()
    print(f"  device={device} gpu={mem0}", flush=True)

    for img in IMAGES:
        stem = img.stem

        def run(img=img):
            result = reader.readtext(str(img), detail=0, paragraph=True)
            if isinstance(result, list):
                return "\n".join(str(x) for x in result)
            return str(result)

        tr = timed_run(run)
        if tr["error"]:
            append_metric(
                {
                    "engine": ENGINE,
                    "image": img.name,
                    "stem": stem,
                    "status": "error",
                    "error": tr["error"][:2000],
                    "seconds": tr["seconds"],
                    "device": device,
                }
            )
            print(f"  {stem}: ERROR {tr['error'][:200]}", flush=True)
            continue
        text = tr["result"] or ""
        path = save_output(ENGINE, stem, text)
        sc = score_text(stem, text, gt)
        row = {
            "engine": ENGINE,
            "image": img.name,
            "stem": stem,
            "status": "ok",
            "device": device,
            "seconds": tr["seconds"],
            "gpu_before_mib": (tr["gpu_before"] or {}).get("used_mib"),
            "gpu_after_mib": tr["peak_used_mib"],
            "output": str(path),
            "chars": len(text),
            **sc,
        }
        append_metric(row)
        print(
            f"  {stem}: hits={sc['hit_count']}/{sc['needle_count']} "
            f"ratio={sc['hit_ratio']} t={tr['seconds']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
