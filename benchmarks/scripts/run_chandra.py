#!/usr/bin/env python3
"""Run Chandra OCR 2 full BF16 then 4-bit on benchmark images."""
from __future__ import annotations

import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMAGES, append_metric, gpu_mem_mib, load_gt, save_output, score_text, timed_run  # noqa: E402

MODEL_ID = "datalab-to/chandra-ocr-2"


def free_cuda():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def extract_markdown(result) -> str:
    try:
        from chandra.output import parse_markdown

        raw = getattr(result, "raw", None) or str(result)
        try:
            return parse_markdown(raw)
        except Exception:
            return raw
    except Exception:
        return getattr(result, "raw", None) or str(result)


def run_mode(engine: str, load_kwargs: dict, label: str) -> bool:
    """Return True if model loaded and at least one image ran without OOM-at-load."""
    print(f"=== {engine} ({label}) ===", flush=True)
    free_cuda()
    import torch
    from PIL import Image

    gt = load_gt()
    mem_before_load = gpu_mem_mib()
    print(f"  GPU before load: {mem_before_load}", flush=True)

    try:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **load_kwargs)
        model.eval()
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
            processor.tokenizer.padding_side = "left"
        model.processor = processor
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        print(f"  LOAD FAILED: {msg}", flush=True)
        append_metric(
            {
                "engine": engine,
                "status": "oom_or_load_error" if "out of memory" in msg.lower() or "OOM" in msg else "load_error",
                "error": msg[:2000],
                "gpu_before_load_mib": mem_before_load.get("used_mib"),
                "gpu_after_mib": gpu_mem_mib().get("used_mib"),
            }
        )
        free_cuda()
        return False

    # generation helpers
    generate = None
    try:
        from chandra.model.hf import generate_hf
        from chandra.model.schema import BatchInputItem

        def generate(pil):
            batch = [BatchInputItem(image=pil, prompt_type="ocr_layout")]
            return generate_hf(batch, model)[0]

    except Exception:
        try:
            from chandra.model.schema import BatchInputItem
            from chandra.model.hf import generate_hf as ghf

            def generate(pil):
                batch = [BatchInputItem(image=pil, prompt_type="ocr")]
                return ghf(batch, model)[0]

        except Exception as e_api:
            # manual HF vision chat fallback
            def generate(pil):
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": pil},
                            {
                                "type": "text",
                                "text": "Extract all text from this document image exactly. Preserve layout as markdown.",
                            },
                        ],
                    }
                ]
                inputs = processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
                with torch.inference_mode():
                    out = model.generate(**inputs, max_new_tokens=2048)
                # decode new tokens only if possible
                try:
                    in_len = inputs["input_ids"].shape[-1]
                    gen = out[0][in_len:]
                    return type("R", (), {"raw": processor.decode(gen, skip_special_tokens=True)})()
                except Exception:
                    return type("R", (), {"raw": processor.batch_decode(out, skip_special_tokens=True)[0]})()

            print(f"  Using HF fallback generate ({e_api})", flush=True)

    mem_after_load = gpu_mem_mib()
    print(f"  GPU after load: {mem_after_load}", flush=True)

    ok_any = False
    for img in IMAGES:
        stem = img.stem
        print(f"  {img.name} ...", flush=True)
        mem0 = gpu_mem_mib()
        pil = Image.open(img).convert("RGB")

        def _run():
            return generate(pil)

        tr = timed_run(_run)
        text = ""
        status = "ok"
        if tr["error"]:
            err_l = tr["error"].lower()
            status = "oom" if "out of memory" in err_l else "error"
            text = tr["error"]
            print(f"    ERROR: {tr['error'][:500]}", flush=True)
        else:
            text = extract_markdown(tr["result"])
            ok_any = True

        path = save_output(engine, stem, text)
        sc = score_text(stem, text, gt) if status == "ok" else {}
        append_metric(
            {
                "engine": engine,
                "image": img.name,
                "stem": stem,
                "status": status,
                "device": label,
                "seconds": tr["seconds"],
                "gpu_before_mib": mem0.get("used_mib"),
                "gpu_after_mib": tr["peak_used_mib"],
                "gpu_after_load_mib": mem_after_load.get("used_mib"),
                "output": str(path),
                "chars": len(text),
                **sc,
            }
        )
        print(
            f"    {status} {tr['seconds']}s hits={sc.get('hit_count')}/{sc.get('needle_count')} gpu={tr['peak_used_mib']}MiB",
            flush=True,
        )
        if status == "oom":
            # stop further images for this mode
            break

    del model
    free_cuda()
    return ok_any or True  # loaded successfully


def main():
    import torch

    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}", flush=True)

    # Full BF16
    free_cuda()
    full_ok = run_mode(
        "chandra_bf16",
        {
            "dtype": torch.bfloat16,
            "device_map": "auto",
            "trust_remote_code": True,
        },
        "bf16",
    )

    free_cuda()

    # 4-bit
    try:
        from transformers import BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        run_mode(
            "chandra_4bit",
            {
                "quantization_config": bnb,
                "device_map": "auto",
                "trust_remote_code": True,
            },
            "4bit",
        )
    except Exception as e:
        print(f"4-bit path failed: {e}", flush=True)
        append_metric({"engine": "chandra_4bit", "status": "error", "error": str(e)})

    free_cuda()
    print("Chandra runs complete.", flush=True)


if __name__ == "__main__":
    main()
