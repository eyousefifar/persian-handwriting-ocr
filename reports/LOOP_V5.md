# Loop v5 — more VLM cleaning + POH Text-aware LM

**Date:** 2026-12-20  
**Best model:** `models/handwriting/ketab-htr-v5.{safetensors,onnx}`  
**Best LM:** `models/handwriting/word3u.arpa`  
**Decoder:** `alpha=0.5`, `beta=4.0`, `beam_width=50`, `unk_score_offset=-1.0`

---

## 1. VLM review, round 3

GLM-5.4 (OMP, `--thinking low`) reviewed more top-CER training lines using `scripts/vlm_batch_review.py`:

| Set | Reviewed | `match=false` |
|---|---:|---:|
| POH Text top-CER | 272 | 200 (73.5%) |
| DastKhat top-CER | 272 | 49 (18.0%) |
| POH Text, next hard | 272 | 95 (34.9%) |
| MR3z4, next hard | 272 | 101 (37.1%) |

High-CER POH Text lines were overwhelmingly **label/segmentation failures** (blank/fragment/multi-line crops or mismatched paragraph segment): 200/272 false. DastKhat flags were crop/template remnants. As before the VLM was used as a verifier only; its text was never used as a label.

Cleaned sets:

- POH Text train: `7,031 → 6,847` (VLM flags) `→ 6,342` (CER ≤ 0.5) `→ 6,247` (round 3 flags).
- DastKhat train: `1,890 → 1,841 → 1,614`.
- MR3z4 words: `109,532 → 109,431` (round 3 flags); lines unchanged at 14,102.
- POH WordGroup train: 27,883 (round 2).

## 2. Model loop: v5 and v6

Trained from v4 for 2 epochs; 702,929 effective lines/epoch, ~1,837 lines/s, LR 2e-5, with POH Text weight 6 and cleaned Dast/MR3/POH.

| Test | v4 + word3t | **v5 + word3u** | v6 + word3u |
|---|---:|---:|---:|
| MPHD | 4.82 | **4.70** | 4.70 |
| MR3z4 lines | 10.89 | **10.73** | 10.80 |
| MR3z4 words | 13.25 | 13.36 | 13.48 |
| DastKhat | 17.39 | 17.01 | **16.68** |
| POH WordGroup | 13.60 | **12.73** | 12.74 |
| POH Text | 22.91 | 21.27 | **21.01** |
| All 6 sets CER | 12.31 | **11.98** | 11.99 |
| All 6 WER | 29.23 | 28.76 | **28.75** |
| Exact lines | 67.0% | **67.2%** | 67.1% |
| 5-set CER (excl. Text) | 11.26 | **11.06** | 11.10 |

v5 is the best single model overall. v6 is slightly better on DastKhat and POH Text but slightly worse on MR3z4/overall, so v5 is shipped.

Greedy v5 (no LM): 6-set all **14.91% CER**, 41.50% WER, 57.5% exact.

### LM word3u

`word3u.arpa` adds **POH Text train + val** labels to the visual-order word trigram (26 MB, 444k words). On v4 alone it moved POH Text 22.91 → 22.80; combined with the v5 model it reaches 21.27.

## 3. Final v5 metrics (41,243 test lines)

| Test | Lines | CER | WER | Exact |
|---|---:|---:|---:|---:|
| MPHD | 754 | **4.70** | 15.74 | 38.7% |
| MR3z4 lines | 3,297 | **10.73** | 29.67 | 29.9% |
| MR3z4 words | 26,276 | **13.36** | 28.24 | 73.1% |
| DastKhat cropped | 420 | **17.01** | 35.35 | 35.0% |
| POH WordGroup | 9,235 | **12.73** | 30.00 | 73.1% |
| POH Text | 1,261 | **21.27** | 43.85 | 27.2% |
| **All** | **41,243** | **11.98** | **28.76** | **67.2%** |

## 4. Artifacts

- `models/handwriting/ketab-htr-v5.{safetensors,onnx}`
- `models/handwriting/word3u.arpa`
- `models/handwriting/decoder.json`
- `runs/final_v5/test_lm_metrics.json`, `test_lm_preds.tsv`
- `runs/final_v6/` (Dast/POH-Text variant)
- `data/poh_text/train_clean_v3.tsv`
- `data/prepared/dastkhat_crop/train_hardclean.tsv`
- `data/prepared/mr3z4_*/train_vlmhardclean3.tsv`
- `reports/vlm_review/*` (all contact sheets, candidates, VLM verdicts, logs)

## 5. Next

- The VLM loop is now diminishing on POH Text (round 2: 73% flags, round 3: 35% flags) but still improving; another round can be run.
- A larger/neural LM or document-level context is the next big lever.
- Text-to-stroke on POH InkML remains the route to arbitrary actual handwriting.
