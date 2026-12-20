"""Recover exact line labels for POH-Db Text writepads by aligning HTR candidates to the paragraph.

For each writepad the ground-truth paragraph is known.  The written lines are a partition of its words in
order.  A joint dynamic program finds the partition maximizing word-similarity between each line's HTR
candidate and the corresponding ground-truth substring, so the line label is copied from the paragraph
(not from the noisy HTR output).
"""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from htr.text import normalize_text  # noqa: E402

def sub_cost(a: str, b: str) -> float:
    if a == b: return 0.0
    return max(0.0, 1.0 - fuzz.ratio(a, b) / 100.0)

def segment_cost(cand: list[str], gold: list[str]) -> float:
    n, m = len(cand), len(gold)
    dp = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1): dp[i, 0] = i
    for j in range(1, m + 1): dp[0, j] = j
    for i in range(1, n + 1):
        ci = cand[i - 1]
        for j in range(1, m + 1):
            dp[i, j] = min(dp[i - 1, j] + 1.0, dp[i, j - 1] + 1.0, dp[i - 1, j - 1] + sub_cost(ci, gold[j - 1]))
    return float(dp[n, m])

def align(cands: list[list[str]], gold: list[str]):
    k, m = len(cands), len(gold)
    if k == 0 or k > m: return None
    inf = 1e18
    dp = np.full((k + 1, m + 1), inf); back = np.zeros((k + 1, m + 1), dtype=np.int32)
    dp[0, 0] = 0.0
    for i in range(k):
        cand = cands[i]
        for b in range(i + 1, m + 1):
            best, best_a = inf, -1
            for a in range(i, b):
                if dp[i, a] >= inf: continue
                v = dp[i, a] + segment_cost(cand, gold[a:b])
                if v < best: best, best_a = v, a
            dp[i + 1, b] = best; back[i + 1, b] = best_a
    if dp[k, m] >= inf: return None
    bounds, b = [], m
    for i in range(k, 0, -1):
        a = int(back[i, b]); bounds.append((a, b)); b = a
    bounds.reverse()
    return bounds, float(dp[k, m])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poh-text", default=str(ROOT / "data/poh_text"))
    ap.add_argument("--candidates", default=str(ROOT / "data/poh_text/candidates.dump.tsv"))
    ap.add_argument("--max-cost-per-word", type=float, default=0.75)
    args = ap.parse_args()
    base = Path(args.poh_text)
    meta = [json.loads(l) for l in (base / "meta.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_pad = defaultdict(list)
    for r in meta: by_pad[r["writepad"]].append(r)
    cand = {}
    for line in Path(args.candidates).read_text(encoding="utf-8").splitlines():
        p = line.split("\t")
        if len(p) >= 4:
            cand[str(Path(p[1]).resolve())] = p[3].strip()
    labels = []
    for pad, rows in by_pad.items():
        rows = sorted(rows, key=lambda r: r["line_index"])
        cands = [normalize_text(cand.get(str((ROOT / r["image"]).resolve()), "")).split() for r in rows]
        gold = normalize_text(rows[0]["gt"]).split()
        res = align(cands, gold)
        if res is None: continue
        bounds, cost = res
        if cost / max(1, len(gold)) > args.max_cost_per_word: continue
        for r, (a, b) in zip(rows, bounds):
            label = " ".join(gold[a:b])
            if not label: continue
            labels.append({**r, "label": label, "align_cost": cost / max(1, len(gold)), "align_a": a, "align_b": b,
                           "candidate": " ".join(cands[rows.index(r)])})
    with (base / "labels.jsonl").open("w", encoding="utf-8") as f:
        for r in labels: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from htr.tsv import write_tsv
    for split in ("train", "val", "test"):
        rows = [(r["image"], r["label"]) for r in labels if r["split"] == split]
        write_tsv(base / f"{split}.tsv", rows)
        print(split, len(rows))
    costs = [r["align_cost"] for r in labels]
    print("kept", len(labels), "of", len(meta), "lines; cost quantiles", np.quantile(costs, [0.5, 0.9, 0.99]).round(3))

if __name__ == "__main__":
    main()
