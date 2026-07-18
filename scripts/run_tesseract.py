#!/usr/bin/env python3
"""Run Tesseract OCR (Persian/Arabic) on CPU — no GPU."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import IMAGES, append_metric, load_gt, save_output, score_text, timed_run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TESSDATA = ROOT / ".cache" / "tessdata"
ENGINE = "tesseract_fas"


def main() -> None:
    print(f"=== {ENGINE} ===", flush=True)
    gt = load_gt()
    if not TESSDATA.exists() or not (TESSDATA / "fas.traineddata").exists():
        append_metric(
            {
                "engine": ENGINE,
                "status": "error",
                "error": f"Missing fas.traineddata in {TESSDATA}",
            }
        )
        print("missing tessdata", flush=True)
        return

    # eng may still be in system path; use both dirs if needed
    # Prefer local fas/ara + system eng via TESSDATA_PREFIX of local only if eng present
    # Copy eng symlink if missing
    eng_src = Path("/usr/share/tesseract-ocr/5/tessdata/eng.traineddata")
    eng_dst = TESSDATA / "eng.traineddata"
    if eng_src.exists() and not eng_dst.exists():
        try:
            eng_dst.symlink_to(eng_src)
        except Exception:
            pass

    langs = "fas+ara+eng"
    for img in IMAGES:
        stem = img.stem

        def run(img=img):
            cmd = [
                "tesseract",
                str(img),
                "stdout",
                "-l",
                langs,
                "--tessdata-dir",
                str(TESSDATA),
                "--psm",
                "6",
            ]
            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True)
            return out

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
            "device": "cpu",
            "seconds": tr["seconds"],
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
