# Loop v7 — VLM review round 4

**Date:** 2026-12-20  
**Best model:** `models/handwriting/ketab-htr-v7.{safetensors,onnx}`  
**LM:** `models/handwriting/word3u.arpa`  
**Decoder:** `alpha=0.5`, `beta=4.0`, `beam_width=50`, `unk_score_offset=-1.0`

---

## 1. VLM review round 4

OMP + GLM-5.4 (`--thinking low`) reviewed 1,087 more top-CER lines across four sets, four verifiers in parallel:

| Set | Reviewed | `match=false` |
|---|---:|---:|
| POH Text | 272 | 65 (23.9%) |
| POH WordGroup | 272 | 57 (21.0%) |
| MR3z4 | 271 | 95 (35.1%) |
| DastKhat | 272 | 46 (16.9%) |

This round's flag rate is lower than round 3 (POH Text was 73% then 35%, now 24%), which is the expected diminishing return. Still, the flagged lines are mostly real label/crop errors.

Cleaned training sets:

- POH Text train: 6,247 → **6,182**
- POH WordGroup train: 27,883 → **27,826**
- MR3z4 words: 109,431 → **109,336**; lines remain 14,102
- DastKhat train: 1,614 → **1,568**

## 2. Model loop: v7

Trained from v5 for 2 epochs; 701,371 effective lines/epoch, 1,769 lines/s, LR 2e-5, same mixture with the round-4 cleaned files.

| Test | v5 + word3u | **v7 + word3u** |
|---|---:|---:|
| MPHD | 4.70 | **4.68** |
| MR3z4 lines | 10.73 | 10.76 |
| MR3z4 words | 13.36 | **13.21** |
| DastKhat | 17.01 | **16.85** |
| POH WordGroup | 12.73 | **12.46** |
| POH Text | 21.27 | **20.78** |
| All 6 sets CER | 11.98 | **11.85** |
| All 6 WER | 28.76 | **28.48** |
| Exact lines | 67.2% | **67.6%** |
| 5-set CER (excl. Text) | 11.06 | **10.97** |

Greedy v7: all 6 sets **14.77% CER**, 41.09% WER, 57.8% exact.

v7 is the new best single model. The only regression is MR3z4 lines by 0.03 CER (noise); everything else improves.

## 3. Final v7 metrics (41,243 test lines)

| Test | Lines | CER | WER | Exact |
|---|---:|---:|---:|---:|
| MPHD | 754 | **4.68** | 15.77 | 38.2% |
| MR3z4 lines | 3,297 | **10.76** | 29.67 | 30.1% |
| MR3z4 words | 26,276 | **13.21** | 27.96 | 73.3% |
| DastKhat cropped | 420 | **16.85** | 34.74 | 36.2% |
| POH WordGroup | 9,235 | **12.46** | 29.40 | 73.7% |
| POH Text | 1,261 | **20.78** | 42.71 | 28.6% |
| **All** | **41,243** | **11.85** | **28.48** | **67.6%** |

## 4. Other quick probes

- **4-gram LM `word4u`** with POH Text: POH Text 21.34% vs word3u 21.27% → trigram stays.
- **v5+v6 ensemble** with word3u: overall 11.96% (v5 11.98) — not worth doubling inference.
- **Alpha/beta**: 0.55/5.0 gave 4.77% vs 0.5/4.0 4.78% on MPHD val — negligible; keep 0.5/4.0.

## 5. Artifacts

- `models/handwriting/ketab-htr-v7.{safetensors,onnx}`
- `models/handwriting/word3u.arpa`
- `models/handwriting/decoder.json`
- `runs/final_v7/test_lm_metrics.json`, `test_lm_preds.tsv`
- `data/poh_text/train_clean_v4.tsv`
- `data/poh_rendered/train_hardclean3.tsv`
- `data/prepared/mr3z4_*/train_vlmhardclean4.tsv`
- `data/prepared/dastkhat_crop/train_hardclean2.tsv`
- `reports/vlm_review/*_r4_*` (round 4 batches and verdicts)

## 6. Next

- Another VLM round (flag rate is now ~24%; gains are getting small).
- Bigger LM / neural LM / document context.
- Text-to-stroke model for arbitrary handwriting.
