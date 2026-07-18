#!/usr/bin/env python3
"""Shared helpers for OCR benchmarks."""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
IMAGES = sorted(ROOT.glob("photo_*.jpg"))
BENCH = ROOT / "benchmarks"
GT_PATH = Path(__file__).resolve().parent / "ground_truth.json"
METRICS = BENCH / "metrics.jsonl"


def gpu_mem_mib() -> dict[str, int | None]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        used, total, free = [int(x.strip()) for x in out.split(",")]
        return {"used_mib": used, "total_mib": total, "free_mib": free}
    except Exception:
        return {"used_mib": None, "total_mib": None, "free_mib": None}


def normalize_digits(s: str) -> str:
    table = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
    s = s.translate(table)
    s = s.replace("٬", ",").replace("،", ",")
    return s


def score_text(stem: str, text: str, gt: dict) -> dict[str, Any]:
    info = gt.get(stem, {})
    needles = info.get("must_contain_any", [])
    norm = normalize_digits(text)
    hits = []
    for n in needles:
        nn = normalize_digits(n)
        if n in text or nn in norm or n in norm:
            hits.append(n)
    # amount: strip separators and look for digit sequences
    amounts_ok = []
    for a in info.get("key_amounts", []):
        digits = re.sub(r"\D", "", normalize_digits(a))
        if digits and digits in re.sub(r"\D", "", norm):
            amounts_ok.append(a)
    names_ok = [n for n in info.get("key_names", []) if n in text]
    score = 0.0
    if needles:
        score = len(hits) / len(needles)
    return {
        "hit_count": len(hits),
        "needle_count": len(needles),
        "hit_ratio": round(score, 3),
        "hits": hits,
        "amounts_found": amounts_ok,
        "names_found": names_ok,
    }


def append_metric(row: dict[str, Any]) -> None:
    BENCH.mkdir(parents=True, exist_ok=True)
    with METRICS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_output(engine: str, stem: str, text: str) -> Path:
    out_dir = BENCH / engine
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}.txt"
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    return path


def load_gt() -> dict:
    return json.loads(GT_PATH.read_text(encoding="utf-8"))


def timed_run(fn):
    t0 = time.perf_counter()
    mem0 = gpu_mem_mib()
    err = None
    result = None
    try:
        result = fn()
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    t1 = time.perf_counter()
    mem1 = gpu_mem_mib()
    return {
        "result": result,
        "error": err,
        "seconds": round(t1 - t0, 3),
        "gpu_before": mem0,
        "gpu_after": mem1,
        "peak_used_mib": mem1.get("used_mib"),
    }
