"""Batch-review handwriting images against candidate transcriptions with the OMP VLM (glm-5.4).

Input: a TSV with `<id><TAB><image_path><TAB><candidate_text>` (no header).
For every batch of 8 lines a contact sheet is built, the VLM is asked to decide whether each candidate
matches its line, and the answers are written as JSONL.  The VLM is a reviewer/verifier, not a transcriber:
never use its prose as a label; use the `match` verdict to keep, drop or escalate a candidate.

    .venv/bin/python scripts/vlm_batch_review.py --input reports/vlm_review/poh_hard.tsv \
        --out reports/vlm_review/poh_hard_results.jsonl --workdir /tmp/vlm_review_poh
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def sheet(items: list[tuple[str, str, str]], path: Path) -> None:
    width, height = 1500, 100
    image = Image.new("RGB", (width, height * len(items)), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    for i, (ident, image_path, _) in enumerate(items):
        with Image.open(image_path) as source:
            line = source.convert("L")
        scale = 76 / line.height
        line = line.resize((max(1, int(line.width * scale)), 76))
        if line.width > width - 90:
            line = line.resize((width - 90, 76))
        image.paste(line.convert("RGB"), (70, i * height + 12))
        draw.text((5, i * height + 38), ident, fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def call_omp(sheet_path: Path, cands_path: Path, out_path: Path, log_path: Path, max_time: int) -> None:
    prompt = (
        f"Read {sheet_path} (handwritten Persian lines numbered on the left) and {cands_path} "
        f"(candidate transcriptions keyed by id). For each id decide whether the candidate matches the image "
        f"exactly enough (letters, word spacing, ZWNJ). Write a JSON list [{{\"id\":\"...\",\"match\":true/false,"
        f"\"confidence\":0-1,\"brief\":\"...\"}}] to {out_path}. Use only the read and write tools. "
        f"No essay. One candidate may be deliberately wrong."
    )
    command = [
        "omp", "-p", "--model", "glm-5.4", "--thinking", "low",
        "--auto-approve", "--approval-mode", "yolo", "--cwd", str(ROOT), "--max-time", str(max_time), prompt,
    ]
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=max_time + 30, check=False)


def parse(out_path: Path, ids: list[str]) -> list[dict]:
    if not out_path.is_file():
        return []
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(data, dict):
        data = data.get("results") or data.get("items") or [data]
    if not isinstance(data, list):
        return []
    by_id = {str(row.get("id")): row for row in data if isinstance(row, dict)}
    return [by_id[i] for i in ids if i in by_id]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-time", type=int, default=180)
    parser.add_argument("--limit", type=int, help="at most this many rows")
    parser.add_argument("--retries", type=int, default=1)
    args = parser.parse_args()

    rows = []
    for line in args.input.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        ident, image_path, candidate = parts[0], parts[1], "\t".join(parts[2:])
        path = Path(image_path)
        if not path.is_absolute():
            path = ROOT / path
        if path.is_file():
            rows.append((ident, str(path), candidate))
    if args.limit:
        rows = rows[: args.limit]
    args.workdir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.is_file():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    with args.out.open("a", encoding="utf-8") as handle:
        for start in range(0, len(rows), args.batch_size):
            batch = [row for row in rows[start : start + args.batch_size] if row[0] not in done]
            if not batch:
                continue
            tag = f"b{start // args.batch_size:04d}"
            sheet_path = args.workdir / f"sheet_{tag}.png"
            cands_path = args.workdir / f"cands_{tag}.json"
            out_path = args.workdir / f"out_{tag}.json"
            log_path = args.workdir / f"log_{tag}.txt"
            sheet(batch, sheet_path)
            cands_path.write_text(json.dumps([{"id": i, "text": c} for i, _, c in batch], ensure_ascii=False, indent=1), encoding="utf-8")
            out_path.unlink(missing_ok=True)
            ids = [row[0] for row in batch]
            got = []
            for attempt in range(args.retries + 1):
                if out_path.exists():
                    out_path.unlink()
                try:
                    call_omp(sheet_path, cands_path, out_path, log_path, args.max_time)
                except Exception as error:
                    print("omp error", tag, error, file=sys.stderr)
                got = parse(out_path, ids)
                if len(got) == len(ids):
                    break
                time.sleep(1)
            for row in got:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            missing = [i for i in ids if i not in {r["id"] for r in got}]
            print(f"{tag}: {len(got)}/{len(ids)} reviewed, missing={missing}", flush=True)


if __name__ == "__main__":
    main()
