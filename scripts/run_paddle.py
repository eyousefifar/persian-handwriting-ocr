#!/usr/bin/env python3
"""Run PaddleOCR (classic arabic/fa + optional VL) on benchmark images."""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

# allow importing common from same dir
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMAGES, append_metric, gpu_mem_mib, load_gt, save_output, score_text, timed_run  # noqa: E402


def extract_paddle_text(result) -> str:
    lines: list[str] = []
    for res in result:
        # PaddleOCR 3.x OCRResult-like objects
        if hasattr(res, "get"):
            d = res
        elif hasattr(res, "json"):
            d = res.json
            if callable(d):
                d = d()
        elif isinstance(res, dict):
            d = res
        else:
            d = getattr(res, "__dict__", {})

        # nested under 'res'
        if isinstance(d, dict) and "res" in d and isinstance(d["res"], dict):
            d = d["res"]

        texts = None
        if isinstance(d, dict):
            texts = d.get("rec_texts") or d.get("rec_text")
        if texts is None and hasattr(res, "rec_texts"):
            texts = res.rec_texts
        if texts is None:
            # older API: list of [box, (text, score)]
            try:
                if isinstance(res, list):
                    for item in res:
                        if isinstance(item, (list, tuple)) and len(item) >= 2:
                            t = item[1][0] if isinstance(item[1], (list, tuple)) else item[1]
                            lines.append(str(t))
                    continue
            except Exception:
                pass
            lines.append(str(res))
            continue

        if isinstance(texts, str):
            lines.append(texts)
        else:
            lines.extend(str(t) for t in texts)
    return "\n".join(lines)


def run_classic() -> None:
    engine = "paddleocr_arabic"
    print(f"=== {engine} ===", flush=True)
    from paddleocr import PaddleOCR

    device = "gpu:0"
    try:
        ocr = PaddleOCR(
            text_recognition_model_name="arabic_PP-OCRv5_mobile_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            device=device,
        )
        device_note = "gpu:0"
    except Exception as e:
        print(f"GPU init failed ({e}); trying CPU", flush=True)
        ocr = PaddleOCR(
            text_recognition_model_name="arabic_PP-OCRv5_mobile_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            device="cpu",
        )
        device_note = "cpu"

    gt = load_gt()
    # warmup
    if IMAGES:
        try:
            ocr.predict(str(IMAGES[0]))
        except Exception:
            pass

    for img in IMAGES:
        stem = img.stem
        print(f"  {img.name} ...", flush=True)
        mem0 = gpu_mem_mib()

        def _run():
            return ocr.predict(str(img))

        tr = timed_run(_run)
        text = ""
        status = "ok"
        if tr["error"]:
            status = "error"
            text = tr["error"]
            print(f"    ERROR: {tr['error']}", flush=True)
        else:
            try:
                text = extract_paddle_text(tr["result"])
            except Exception as e:
                status = "parse_error"
                text = f"{e}\n{traceback.format_exc()}"
        path = save_output(engine, stem, text)
        sc = score_text(stem, text, gt) if status == "ok" else {}
        row = {
            "engine": engine,
            "image": img.name,
            "stem": stem,
            "status": status,
            "device": device_note,
            "seconds": tr["seconds"],
            "gpu_before_mib": mem0.get("used_mib"),
            "gpu_after_mib": tr["peak_used_mib"],
            "output": str(path),
            "chars": len(text),
            **sc,
        }
        append_metric(row)
        print(f"    {status} {tr['seconds']}s hits={sc.get('hit_count')}/{sc.get('needle_count')} gpu={tr['peak_used_mib']}MiB", flush=True)


def run_vl() -> None:
    engine = "paddleocr_vl"
    print(f"=== {engine} ===", flush=True)
    gt = load_gt()
    try:
        from paddleocr import PaddleOCRVL  # type: ignore
    except Exception:
        try:
            from paddleocr import PPStructureV3  # unlikely
            print("PaddleOCRVL not available; skipping VL", flush=True)
            append_metric(
                {
                    "engine": engine,
                    "status": "skipped",
                    "error": "PaddleOCRVL import not available in this paddleocr build",
                }
            )
            return
        except Exception as e:
            append_metric({"engine": engine, "status": "skipped", "error": str(e)})
            return

    try:
        model = PaddleOCRVL(device="gpu:0")
        device_note = "gpu:0"
    except Exception as e:
        print(f"VL GPU failed ({e}); trying CPU", flush=True)
        try:
            model = PaddleOCRVL(device="cpu")
            device_note = "cpu"
        except Exception as e2:
            append_metric({"engine": engine, "status": "error", "error": str(e2)})
            return

    for img in IMAGES:
        stem = img.stem
        print(f"  {img.name} ...", flush=True)
        mem0 = gpu_mem_mib()

        def _run():
            return model.predict(str(img))

        tr = timed_run(_run)
        text = ""
        status = "ok"
        if tr["error"]:
            status = "error"
            text = tr["error"]
        else:
            try:
                text = extract_paddle_text(tr["result"])
                if not text.strip():
                    text = str(tr["result"])
            except Exception as e:
                status = "parse_error"
                text = str(e)
        path = save_output(engine, stem, text)
        sc = score_text(stem, text, gt) if status == "ok" else {}
        append_metric(
            {
                "engine": engine,
                "image": img.name,
                "stem": stem,
                "status": status,
                "device": device_note,
                "seconds": tr["seconds"],
                "gpu_before_mib": mem0.get("used_mib"),
                "gpu_after_mib": tr["peak_used_mib"],
                "output": str(path),
                "chars": len(text),
                **sc,
            }
        )
        print(f"    {status} {tr['seconds']}s hits={sc.get('hit_count')}/{sc.get('needle_count')}", flush=True)


def main():
    run_classic()
    # VL is optional and heavier
    try:
        run_vl()
    except Exception as e:
        print(f"VL skipped: {e}", flush=True)
        append_metric({"engine": "paddleocr_vl", "status": "error", "error": str(e)})


if __name__ == "__main__":
    main()
