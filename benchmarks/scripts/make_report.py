#!/usr/bin/env python3
"""Aggregate metrics.jsonl into benchmarks/report.md."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
METRICS = BENCH / "metrics.jsonl"
REPORT = BENCH / "report.md"


def main():
    rows = []
    if METRICS.exists():
        for line in METRICS.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    by_engine: dict[str, list] = defaultdict(list)
    for r in rows:
        by_engine[r.get("engine", "unknown")].append(r)

    lines = []
    lines.append("# OCR Benchmark Report")
    lines.append("")
    lines.append("Hardware: NVIDIA GeForce RTX 3080 Laptop GPU (8 GB VRAM)")
    lines.append("")
    lines.append("Images: 3 Persian bank receipts in project root.")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Engine | Status | Avg sec/img | Peak GPU MiB | Mean hit ratio | Amounts | Names |")
    lines.append("|--------|--------|-------------|--------------|----------------|---------|-------|")

    rankings = []
    for eng, erows in sorted(by_engine.items()):
        img_rows = [r for r in erows if r.get("image")]
        if not img_rows:
            st = erows[0].get("status", "?")
            err = erows[0].get("error", "")[:80]
            lines.append(f"| `{eng}` | {st} | — | — | — | — | — |")
            if err:
                lines.append(f"|  | _{err}_ | | | | | |")
            continue
        secs = [r["seconds"] for r in img_rows if isinstance(r.get("seconds"), (int, float))]
        gpus = [r["gpu_after_mib"] for r in img_rows if r.get("gpu_after_mib") is not None]
        ratios = [r["hit_ratio"] for r in img_rows if isinstance(r.get("hit_ratio"), (int, float))]
        amounts = sum(len(r.get("amounts_found") or []) for r in img_rows)
        names = sum(len(r.get("names_found") or []) for r in img_rows)
        statuses = {r.get("status") for r in img_rows}
        st = ",".join(sorted(statuses))
        avg_s = round(sum(secs) / len(secs), 2) if secs else "—"
        peak = max(gpus) if gpus else "—"
        mean_h = round(sum(ratios) / len(ratios), 3) if ratios else "—"
        lines.append(f"| `{eng}` | {st} | {avg_s} | {peak} | {mean_h} | {amounts} | {names} |")
        if ratios:
            rankings.append((mean_h if isinstance(mean_h, float) else 0, eng, avg_s, peak))

    lines.append("")
    lines.append("## Ranking by ground-truth hit ratio")
    lines.append("")
    rankings.sort(reverse=True)
    if rankings:
        for i, (h, eng, avg_s, peak) in enumerate(rankings, 1):
            lines.append(f"{i}. **{eng}** — hit_ratio={h}, avg_time={avg_s}s, peak_vram={peak} MiB")
    else:
        lines.append("_No scored image runs yet._")

    lines.append("")
    lines.append("## Per-image detail")
    lines.append("")
    for eng, erows in sorted(by_engine.items()):
        lines.append(f"### {eng}")
        lines.append("")
        for r in erows:
            if not r.get("image"):
                lines.append(f"- status={r.get('status')} error={r.get('error', '')[:200]}")
                continue
            lines.append(
                f"- **{r['image']}**: status={r.get('status')} time={r.get('seconds')}s "
                f"hits={r.get('hit_count')}/{r.get('needle_count')} "
                f"amounts={r.get('amounts_found')} names={r.get('names_found')} "
                f"gpu={r.get('gpu_after_mib')}MiB"
            )
            out = r.get("output")
            if out and Path(out).exists():
                preview = Path(out).read_text(encoding="utf-8", errors="replace")[:400].replace("\n", " | ")
                lines.append(f"  - preview: `{preview}`")
        lines.append("")

    lines.append("## Recommendation (this machine + these images)")
    lines.append("")
    lines.append("- **Best local quality:** `chandra_4bit` (~5.4 GB VRAM, ~45s/image). Correct amounts, names, and tracking codes.")
    lines.append("- **Best free cloud API:** `ocrspace_e3_fas` / `ocrspace_e3_auto` (~4–5s/image, no GPU). Near-Chandra quality on these receipts; use a free API key for real use (demo key is rate-limited). Privacy: bank receipts go off-machine.")
    lines.append("- **Best local speed/fit:** `surya` classic 0.8.x on CUDA (~4 GB, ~1s/image). Good amounts; Farsi names often Arabic presentation forms.")
    lines.append("- **OK CPU baseline:** `easyocr_fa` (~6s/image). Better names than Paddle; amounts often wrong.")
    lines.append("- **Weak CPU:** `paddleocr_arabic`, `tesseract_fas` — readable labels only on clean UI.")
    lines.append("- **Does not fit / incompatible here:** `chandra_bf16` OOM; `dots.ocr` loads (~6.1 GB) but broken gen on transformers 5.x (needs vLLM); `deepseek_ocr` needs transformers~4.46 venv; Surya 2/vLLM too heavy; `paddleocr_vl` missing deps; `glm-ocr` unusable Farsi.")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- Hit ratio counts substring matches against a small ground-truth needle list (names, amounts, codes).")
    lines.append("- Persian/Western digit variants are normalized for amount checks.")
    lines.append("- Round 2: CPU + cloud APIs ran in parallel; GPU models ran sequentially.")
    lines.append("- Paddle stack: `paddlepaddle` 3.2.0 CPU + `paddleocr` 3.7.")
    lines.append("- Surya stack: `surya-ocr==0.8.3` + torch 2.6 cu124.")
    lines.append("- Chandra: `datalab-to/chandra-ocr-2` via transformers + bitsandbytes 4-bit NF4.")
    lines.append("- OCR.space: free demo key `helloworld` or env `OCR_SPACE_API_KEY`; Engine 3 + language=fas or auto.")
    lines.append("- dots.ocr / DeepSeek-OCR weights are cached under `.cache/hf` for a future pinned-transformers/vLLM retry.")
    lines.append("")

    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
