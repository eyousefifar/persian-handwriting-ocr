#!/usr/bin/env python3
"""Run dots.ocr via HF. Use .venvs/dots (transformers 4.5x, not 5.x)."""
from __future__ import annotations

import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMAGES, append_metric, gpu_mem_mib, load_gt, save_output, score_text, timed_run  # noqa: E402

# Load from local snapshot if present (avoids dots.ocr module-name issues)
MODEL_CANDIDATES = [
    # Prefer local renamed copy if created
    str(Path(__file__).resolve().parents[1] / ".cache" / "DotsOCR"),
    "rednote-hilab/dots.ocr",
]
ENGINE = "dots_ocr"


def free_cuda():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def resize_for_vram(pil_image, max_side: int = 1024):
    w, h = pil_image.size
    m = max(w, h)
    if m <= max_side:
        return pil_image
    scale = max_side / m
    return pil_image.resize((max(1, int(w * scale)), max(1, int(h * scale))))


def ensure_local_dots() -> str | None:
    """Materialize weights under a path without '.' in the name."""
    root = Path(__file__).resolve().parents[1]
    dest = root / ".cache" / "DotsOCR"
    if (dest / "config.json").exists():
        return str(dest)
    # symlink/copy from HF hub snapshot
    hub = root / ".cache" / "hf" / "hub" / "models--rednote-hilab--dots.ocr"
    snaps = list((hub / "snapshots").glob("*")) if (hub / "snapshots").exists() else []
    if not snaps:
        return None
    snap = snaps[0]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return str(dest)
    try:
        dest.symlink_to(snap, target_is_directory=True)
        print(f"  linked {dest} -> {snap}", flush=True)
        return str(dest)
    except Exception as e:
        print(f"  link failed: {e}", flush=True)
        return None


def run_one(model, processor, pil_image, max_side: int = 896):
    import torch

    pil_image = resize_for_vram(pil_image, max_side=max_side)
    # Official-style simple OCR prompt
    prompt = "Extract the text content from this image."
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text], images=[pil_image], return_tensors="pt")
    device = next(model.parameters()).device
    # Drop keys that some generate paths reject
    drop = set()
    inputs = {
        k: (v.to(device) if hasattr(v, "to") else v)
        for k, v in inputs.items()
        if k not in drop
    }
    with torch.inference_mode():
        try:
            out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        except ValueError as e:
            # retry without mm_token_type_ids if rejected
            if "mm_token_type_ids" in str(e) or "model_kwargs" in str(e):
                inputs.pop("mm_token_type_ids", None)
                inputs.pop("token_type_ids", None)
                out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
            else:
                raise
    if "input_ids" in inputs:
        gen = out[:, inputs["input_ids"].shape[1] :]
    else:
        gen = out
    return processor.batch_decode(gen, skip_special_tokens=True)[0]


def main() -> None:
    print(f"=== {ENGINE} ===", flush=True)
    free_cuda()
    gt = load_gt()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoProcessor

    print(
        f"  torch={torch.__version__} transformers={transformers.__version__} "
        f"free={gpu_mem_mib().get('free_mib')}",
        flush=True,
    )

    local = ensure_local_dots()
    candidates = ([local] if local else []) + [
        c for c in MODEL_CANDIDATES if c != local
    ]

    model = processor = mid = None
    last_err = None
    for cand in candidates:
        free_cuda()
        print(f"  loading {cand}", flush=True)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                cand,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
            )
            processor = AutoProcessor.from_pretrained(cand, trust_remote_code=True)
            mid = cand
            break
        except Exception as e:
            last_err = f"{cand}: {type(e).__name__}: {e}"
            print(f"  load failed: {last_err[:300]}", flush=True)
            free_cuda()
            model = processor = None

    if model is None:
        append_metric(
            {
                "engine": ENGINE,
                "status": "error",
                "error": (last_err or "load failed")[:2000],
                "gpu_after_mib": gpu_mem_mib().get("used_mib"),
            }
        )
        return

    print(f"  loaded {mid} used={gpu_mem_mib().get('used_mib')}", flush=True)
    from PIL import Image

    for img in IMAGES:
        stem = img.stem
        pil = Image.open(img).convert("RGB")
        text = last_err = used_side = used_secs = used_gpu = None
        for max_side in (896, 768, 640, 512):
            free_cuda()

            def run(pil=pil, max_side=max_side):
                return run_one(model, processor, pil, max_side=max_side)

            tr = timed_run(run)
            if tr["error"]:
                last_err = tr["error"]
                print(f"  {stem} side={max_side}: ERROR {tr['error'][:160]}", flush=True)
                if "OutOfMemory" not in (tr["error"] or ""):
                    break
                continue
            text = tr["result"] or ""
            used_side = max_side
            used_secs = tr["seconds"]
            used_gpu = tr
            break

        if text is None:
            append_metric(
                {
                    "engine": ENGINE,
                    "image": img.name,
                    "stem": stem,
                    "status": "error",
                    "error": (last_err or "failed")[:2000],
                    "model": mid,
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
                "model": mid,
                "max_side": used_side,
                "seconds": used_secs,
                "gpu_before_mib": (used_gpu["gpu_before"] or {}).get("used_mib"),
                "gpu_after_mib": used_gpu["peak_used_mib"],
                "output": str(path),
                "chars": len(text),
                **sc,
            }
        )
        print(
            f"  {stem}: hits={sc['hit_count']}/{sc['needle_count']} "
            f"ratio={sc['hit_ratio']} t={used_secs}s side={used_side} chars={len(text)}",
            flush=True,
        )
        preview = text.replace("\n", " | ")[:200]
        print(f"    preview: {preview}", flush=True)

    del model, processor
    free_cuda()


if __name__ == "__main__":
    main()
