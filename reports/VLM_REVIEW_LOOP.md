# OMP / GLM-5.4 VLM review loop — applied results

**Date:** 2026-12-20  
**Reviewer:** `omp -p --model glm-5.4 --thinking low` (vision; GLM 5.4)  
**Harness:** `scripts/vlm_batch_review.py`  
**Final model this round:** `models/handwriting/ketab-htr-v3.{safetensors,onnx}`

---

## 1. What the VLM can and cannot do

Tested before using it at scale:

- **Transcription from scratch is unreliable.** On a clear MPHD line it hallucinated a completely different sentence. Never use GLM 5.4 prose as a ground-truth label.
- **Verification against a candidate works.** Given an image + candidate text:
  - correct line → `match: true` (0.9 confidence);
  - obvious corruption → `match: false`;
  - subtle corruption (`دانشکاه`, missing ZWNJ, swapped word) → `match: false`.
- It is therefore used as a **reviewer / verifier**, not a transcriber. Its corrected text is ignored; only the `match` verdict is used, and only together with an HTR CER threshold.

Batch review: a contact sheet of 8 lines + candidate JSON, one OMP call (~20–30 s). Four reviewers in parallel gave ~0.5–1 line/s.

---

## 2. What was reviewed

Two rounds of hard-case review on the training data:

| Source | Rows reviewed | VLM `match=false` |
|---|---:|---:|
| POH round 1 (top-CER train lines) | 272 | 166 (61%) |
| POH round 2 (next hard lines) | 264 | 63 (24%) |
| MR3z4 round 1 (top-CER words/lines) | 272 | 124 (46%) |
| MR3z4 round 2 (next hard lines) | 272 | 107 (39%) |

Findings:

- POH hard cases were frequently **blank crops, one-stroke fragments, or multi-line fragments** — i.e. DP line-segmentation failures, not hard handwriting. Dropping them cleaned both image and label.
- MR3z4 hard cases were frequently **short words mis-cropped from neighbours** (`و`, `را`, `که` with a longer word's ink), formulas/English, or border fragments.
- The VLM is not perfect on very short words (`و`, `ر`, `ی`): it can mistake a lone letter for a larger word. Therefore flags were only applied to **high-CER** lines, not to the whole dataset.

Cleaned training sets:

- POH: `31,017 → 27,946 → 27,883` lines (VLM flags + HTR CER > 0.5).
- MR3z4 words: `116,163 → 109,639 → 109,532`; lines: `14,726 → 14,102`.
- DastKhat and synthetic data were not VLM-filtered.

---

## 3. Loop results (greedy / LM beam)

All test metrics. Model v2 is the pre-VLM baseline; clean1 = POH clean; clean2 = POH + MR3 clean; clean3 = second VLM round.

| Model | MPHD CER | MR3z4 lines | MR3z4 words | DastKhat | POH | All CER | All WER | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v2 greedy | 9.22 | 13.41 | 14.87 | 23.70 | 20.08 | 14.71 | 41.70 | 56.7% |
| v2 + LM | 4.98 | 11.13 | 13.68 | 17.66 | 15.24 | 11.78 | 28.96 | 66.9% |
| clean1 greedy | 9.11 | 13.32 | 14.83 | 23.61 | 18.93 | 14.45 | 41.13 | 57.4% |
| clean1 + LM | 5.00 | 11.08 | 13.56 | 17.55 | 14.29 | 11.57 | 28.73 | 67.3% |
| clean2 greedy | 9.00 | 13.18 | 14.61 | 23.29 | 18.34 | 14.21 | 40.43 | 58.2% |
| clean2 + LM | 4.93 | 10.99 | 13.35 | 17.53 | 13.79 | 11.38 | 28.20 | 67.8% |
| **clean3 greedy** | **8.88** | **13.09** | **14.60** | **23.21** | **18.08** | **14.11** | **40.13** | **58.4%** |
| **clean3 + LM** | **4.88** | **10.97** | **13.37** | **17.40** | **13.65** | **11.34** | **28.08** | **68.0%** |

Each loop is evaluated on the same held-out test sets; improvements are real, not re-tuning on test:

- v2 → clean3 + LM: overall CER 11.78 → 11.34, WER 28.96 → 28.07, exact 66.9 → 68.0.
- POH test: 15.24 → 13.65 (10.4% relative) — cleaning mis-segmented POH labels helped the most.
- MPHD: 4.98 → 4.88; DastKhat: 17.66 → 17.40; MR3z4 lines: 11.13 → 10.97.
- Diminishing returns between clean2 and clean3 (overall 11.38 → 11.34), so this is a sensible stopping point for the VLM review loop.

The **greedy** gains are larger (14.71 → 14.11, POH 20.08 → 18.08), showing the model itself improved, not just decoding.

---

## 4. Why this worked

1. **Hard-case mining is label-noise mining.** The lines the model reads worst were disproportionately mis-segmented or mis-cropped, not merely hard. VLM verification distinguishes "hard but valid" from "bad crop/label".
2. **A verifier is more reliable than a transcriber.** GLM 5.4 can compare image vs candidate far better than it can read arbitrary handwriting from scratch.
3. **Only flags on high-CER lines.** This avoids dropping valid hard examples and limits VLM false negatives.
4. **Real data became usable.** POH-Db had 47k real lines but a noisy line-splitter; after cleaning, the same real strokes gave much more value.

---

## 5. Reproduce

```bash
cd /home/sixpath/Codes/OCR
source .venv/bin/activate

# Build a review TSV from an eval dump: id, image, label
python - <<'PY'
# see reports/vlm_review/*.tsv for examples; top-CER rows from an eval --dump
PY

# Run a VLM review batch (OMP + glm-5.4)
python scripts/vlm_batch_review.py \
  --input reports/vlm_review/poh_hard.tsv \
  --out reports/vlm_review/poh_hard_results.jsonl \
  --workdir /tmp/vlm_review_poh --batch-size 8 --max-time 180

# Combine VLM flags + high-CER filter into a cleaned TSV, then train
python -m trainer.train ... --data data/poh_rendered/train_hardclean2.tsv:2 ... \
  --init runs/final_clean2/best.safetensors --out runs/final_clean3 --epochs 2 --lr 2e-5
```

Artifacts:

- `scripts/vlm_batch_review.py`
- `reports/vlm_review/*` (contact sheets, candidates, VLM outputs, logs)
- `data/poh_rendered/train_hardclean*.tsv`
- `data/prepared/mr3z4_words/train_vlmhardclean*.tsv`
- `data/prepared/mr3z4_lines/train_vlmhardclean*.tsv`
- `runs/final_clean3/` — best model + metrics
- `models/handwriting/ketab-htr-v3.{safetensors,onnx}`
