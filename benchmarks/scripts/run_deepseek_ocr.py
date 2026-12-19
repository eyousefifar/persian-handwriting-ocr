#!/usr/bin/env python3
"""Run DeepSeek-OCR (official API). Use .venvs/deepseek (transformers 4.46.3)."""
from __future__ import annotations

import gc
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMAGES, append_metric, gpu_mem_mib, load_gt, save_output, score_text, timed_run  # noqa: E402

MODEL_ID = "deepseek-ai/DeepSeek-OCR"
ENGINE = "deepseek_ocr"


def free_cuda():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def main() -> None:
    print(f"=== {ENGINE} ===", flush=True)
    free_cuda()
    gt = load_gt()

    import torch
    from transformers import AutoModel, AutoTokenizer

    print(
        f"  torch={torch.__version__} cuda={torch.cuda.is_available()} "
        f"free={gpu_mem_mib().get('free_mib')}",
        flush=True,
    )
    import transformers

    print(f"  transformers={transformers.__version__}", flush=True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        # Prefer eager — flash-attn often missing on consumer installs
        try:
            model = AutoModel.from_pretrained(
                MODEL_ID,
                trust_remote_code=True,
                use_safetensors=True,
                torch_dtype=torch.bfloat16,
                _attn_implementation="eager",
            )
        except TypeError:
            model = AutoModel.from_pretrained(
                MODEL_ID,
                trust_remote_code=True,
                use_safetensors=True,
                torch_dtype=torch.bfloat16,
            )
        model = model.eval().cuda().to(torch.bfloat16)
    except Exception as e:
        append_metric(
            {
                "engine": ENGINE,
                "status": "error",
                "error": f"{type(e).__name__}: {e}"[:2000],
                "gpu_after_mib": gpu_mem_mib().get("used_mib"),
            }
        )
        print(f"  load error: {e}", flush=True)
        return

    print(f"  loaded used={gpu_mem_mib().get('used_mib')} MiB", flush=True)
    prompt = "<image>\nFree OCR. "
    # Small modes first for 8GB
    modes = [
        {"name": "tiny", "base_size": 512, "image_size": 512, "crop_mode": False},
        {"name": "small", "base_size": 640, "image_size": 640, "crop_mode": False},
        {"name": "gundam", "base_size": 1024, "image_size": 640, "crop_mode": True},
    ]

    with tempfile.TemporaryDirectory(prefix="dsocr_") as tmp:
        out_dir = Path(tmp)
        for img in IMAGES:
            stem = img.stem
            text = used_mode = last_err = used_tr = None
            for mode in modes:
                free_cuda()

                def run(img=img, mode=mode):
                    # eval_mode=True makes infer() return the decoded string
                    res = model.infer(
                        tokenizer,
                        prompt=prompt,
                        image_file=str(img),
                        output_path=str(out_dir),
                        base_size=mode["base_size"],
                        image_size=mode["image_size"],
                        crop_mode=mode["crop_mode"],
                        save_results=False,
                        test_compress=False,
                        eval_mode=True,
                    )
                    if res is None:
                        return ""
                    return res if isinstance(res, str) else str(res)

                tr = timed_run(run)
                if tr["error"]:
                    last_err = tr["error"]
                    print(
                        f"  {stem} mode={mode['name']}: ERROR {tr['error'][:180]}",
                        flush=True,
                    )
                    if "OutOfMemory" not in (tr["error"] or ""):
                        continue
                    continue
                text = tr["result"] or ""
                used_mode = mode["name"]
                used_tr = tr
                break

            if text is None:
                append_metric(
                    {
                        "engine": ENGINE,
                        "image": img.name,
                        "stem": stem,
                        "status": "error",
                        "error": (last_err or "all modes failed")[:2000],
                        "gpu_after_mib": gpu_mem_mib().get("used_mib"),
                    }
                )
                continue

            path = save_output(ENGINE, stem, text)
            sc = score_text(stem, text, gt)
            append_metric(
                {
                    "engine": ENGINE,
                    "image": img.name,
                    "stem": stem,
                    "status": "ok",
                    "device": "cuda",
                    "model": MODEL_ID,
                    "mode": used_mode,
                    "seconds": used_tr["seconds"],
                    "gpu_before_mib": (used_tr["gpu_before"] or {}).get("used_mib"),
                    "gpu_after_mib": used_tr["peak_used_mib"],
                    "output": str(path),
                    "chars": len(text),
                    **sc,
                }
            )
            print(
                f"  {stem}: hits={sc['hit_count']}/{sc['needle_count']} "
                f"ratio={sc['hit_ratio']} t={used_tr['seconds']}s mode={used_mode}",
                flush=True,
            )

    del model
    free_cuda()


if __name__ == "__main__":
    main()
