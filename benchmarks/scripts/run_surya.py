#!/usr/bin/env python3
"""Run Surya OCR on benchmark images (batch size 1 for 8GB VRAM)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMAGES, append_metric, gpu_mem_mib, load_gt, save_output, score_text, timed_run  # noqa: E402


def _strip_html(html: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", html, flags=re.I)
    text = re.sub(r"</p\s*>", "\n", text, flags=re.I)
    text = re.sub(r"</div\s*>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def page_to_text(page) -> str:
    """Extract plain text from Surya PageOCRResult (0.14–0.21 APIs)."""
    lines: list[str] = []

    # 0.21+: blocks with html
    blocks = getattr(page, "blocks", None)
    if blocks is None and isinstance(page, dict):
        blocks = page.get("blocks")
    if blocks:
        for b in blocks:
            html = getattr(b, "html", None)
            if html is None and isinstance(b, dict):
                html = b.get("html") or b.get("text") or ""
            if html:
                t = _strip_html(str(html))
                if t:
                    lines.append(t)
        if lines:
            return "\n".join(lines)

    # older: text_lines
    text_lines = getattr(page, "text_lines", None)
    if text_lines is None and isinstance(page, dict):
        text_lines = page.get("text_lines", [])
    if text_lines:
        for line in text_lines:
            t = getattr(line, "text", None)
            if t is None and isinstance(line, dict):
                t = line.get("text", "")
            if t:
                lines.append(str(t))
        if lines:
            return "\n".join(lines)

    return str(page)


def build_predict_fn():
    """Return (predict_fn, api_note) for the installed surya generation."""
    errors: list[str] = []

    # Surya 0.21+: VLM full-page OCR via SuryaInferenceManager
    try:
        from surya.inference import SuryaInferenceManager
        from surya.recognition import RecognitionPredictor

        manager = SuryaInferenceManager()
        rec = RecognitionPredictor(manager)

        def predict_fn(images):
            return rec(images, full_page=True)

        return predict_fn, "0.21 full_page VLM"
    except Exception as e:
        errors.append(f"vlm={type(e).__name__}: {e}")

    # Mid API: foundation + detection + recognition
    try:
        from surya.foundation import FoundationPredictor
        from surya.recognition import RecognitionPredictor
        from surya.detection import DetectionPredictor

        foundation = FoundationPredictor()
        rec = RecognitionPredictor(foundation)
        det = DetectionPredictor()

        def predict_fn(images):
            return rec(images, det_predictor=det)

        return predict_fn, "foundation+recognition"
    except Exception as e:
        errors.append(f"mid={type(e).__name__}: {e}")

    # Classic run_ocr (surya-ocr ~0.6–0.9)
    try:
        from surya.ocr import run_ocr
        from surya.model.detection.model import load_model as load_det, load_processor as load_det_proc
        from surya.model.recognition.model import load_model as load_rec

        try:
            from surya.model.recognition.model import load_processor as load_rec_proc
        except ImportError:
            from surya.model.recognition.processor import load_processor as load_rec_proc

        det_model = load_det()
        det_proc = load_det_proc()
        rec_model = load_rec()
        rec_proc = load_rec_proc()
        langs = ["fa", "en", "ar"]

        def predict_fn(images):
            return run_ocr(images, [langs] * len(images), det_model, det_proc, rec_model, rec_proc)

        return predict_fn, "classic run_ocr"
    except Exception as e:
        errors.append(f"classic={type(e).__name__}: {e}")

    raise RuntimeError("Surya API import failed: " + " | ".join(errors))


def run_surya() -> None:
    engine = "surya"
    print(f"=== {engine} ===", flush=True)
    from PIL import Image

    try:
        predict_fn, api_note = build_predict_fn()
    except Exception as e:
        append_metric({"engine": engine, "status": "error", "error": str(e)[:2000]})
        print(f"Surya import failed: {e}", flush=True)
        return

    gt = load_gt()
    print(f"  API: {api_note}", flush=True)

    for img in IMAGES:
        stem = img.stem
        print(f"  {img.name} ...", flush=True)
        mem0 = gpu_mem_mib()
        pil = Image.open(img).convert("RGB")

        def _run():
            return predict_fn([pil])

        tr = timed_run(_run)
        text = ""
        status = "ok"
        if tr["error"]:
            status = "error"
            text = tr["error"]
            print(f"    ERROR: {tr['error']}", flush=True)
        else:
            preds = tr["result"] or []
            parts = [page_to_text(page) for page in preds]
            text = "\n".join(p for p in parts if p)

        path = save_output(engine, stem, text)
        sc = score_text(stem, text, gt) if status == "ok" else {}
        append_metric(
            {
                "engine": engine,
                "image": img.name,
                "stem": stem,
                "status": status,
                "device": "cuda",
                "api": api_note,
                "seconds": tr["seconds"],
                "gpu_before_mib": mem0.get("used_mib"),
                "gpu_after_mib": tr["peak_used_mib"],
                "output": str(path),
                "chars": len(text),
                **sc,
            }
        )
        print(
            f"    {status} {tr['seconds']}s hits={sc.get('hit_count')}/{sc.get('needle_count')} gpu={tr['peak_used_mib']}MiB",
            flush=True,
        )


if __name__ == "__main__":
    run_surya()
