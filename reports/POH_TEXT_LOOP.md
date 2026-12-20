# POH Text loop — sentence-level real handwriting + LM upgrade

**Date:** 2026-12-20  
**New model:** `models/handwriting/ketab-htr-v4.{safetensors,onnx}`  
**New LM:** `models/handwriting/word3t.arpa` (word trigram + POH Text train labels)  
**Decoder settings:** `alpha=0.5`, `beta=4.0`, `beam_width=50`, `unk_score_offset=-1.0`

---

## 1. What was added

POH-Db has **Text writepads**: 2,937 paragraphs written by 227 writers (10–30 words each), in real online strokes. They were not used before because the paragraph is multi-line and only the full paragraph text is known.

`scripts/build_poh_text.py`:
- segments strokes on the pen's x-reset at line breaks (new line starts right and below);
- renders each line at 48 px;
- keeps writepads with at most 8 lines;
- writes 9,767 line images from 2,765 writepads, split by writer: **7,265 train / 1,223 val / 1,279 test**.

`scripts/align_poh_text.py`:
- gets HTR candidates for each line (v3 + word LM);
- runs a **joint dynamic program** that partitions the known paragraph words among the written lines, maximising word similarity between each line candidate and its paragraph substring;
- copies the label from the ground-truth paragraph, not from the noisy HTR output;
- keeps 9,685 / 9,767 lines (cost threshold 0.75); training uses cost ≤ 0.65 → **7,031 train lines**.

This is how the line labels stay exact even when the HTR candidate is poor: the paragraph is known, the line order is known, and the DP recovers the boundaries.

### VLM audit of POH Text labels

GLM-5.4 was used only as a verifier (image + derived label):

| Sample | VLM match=true |
|---|---:|
| 96 random POH Text lines | 78 (81%) |
| 96 highest-alignment-cost lines | 64 (67%) |

So most derived labels are correct; cost is higher on the hard tail. VLM was not used to transcribe or rewrite labels.

---

## 2. Model loop

Fine-tuned from `clean3` for 2 epochs, 693k effective lines/epoch, ~1,840 lines/s, with POH Text train (`train_clean.tsv`, weight 4) added to the existing mixture.

| Test | v3 greedy | final_text greedy | v3 + word3 LM | final_text + word3 LM |
|---|---:|---:|---:|---:|
| MPHD | 8.88 | 8.92 | 4.88 | 4.83 |
| MR3z4 lines | 13.09 | 13.13 | 10.97 | 10.92 |
| MR3z4 words | 14.60 | 14.60 | 13.37 | 13.27 |
| DastKhat | 23.21 | 23.03 | 17.40 | 17.40 |
| POH WordGroup | 18.08 | 17.99 | 13.65 | 13.64 |
| **POH Text** | 27.95 | **26.73** | 26.03 | **25.24** |
| 5-set CER (excl. Text) | 11.34 | — | 11.34 | **11.29** |

POH Text improves at both greedy and LM decode; the existing five sets are flat to slightly better.

---

## 3. LM loop: word3t

`scripts/build_word_lm.py` now optionally adds POH Text **train** labels to the visual-order word trigram. Result: `models/handwriting/word3t.arpa` (26 MB; 438k words).

| Test | final_text + word3 | final_text + word3t |
|---|---:|---:|
| MPHD | 4.83 | **4.82** |
| MR3z4 lines | 10.92 | **10.89** |
| MR3z4 words | 13.27 | **13.25** |
| DastKhat | 17.40 | **17.39** |
| POH WordGroup | 13.64 | **13.60** |
| **POH Text** | 25.24 | **22.91** |
| All 6 sets CER / WER / exact | 12.55 / 30.09 / 66.7% | **12.31 / 29.23 / 67.0%** |
| 5-set CER (excl. Text) | 11.29 | **11.26** |

POH Text improves strongly (25.24 → 22.91 CER, WER 56.25 → 46.88, exact 14.2% → 24.3%); every other set improves slightly or stays flat.

---

## 4. Final v4 metrics (6 test sets, 41,243 lines)

| Test | Lines | CER | WER | Exact |
|---|---:|---:|---:|---:|
| MPHD | 754 | **4.82** | 15.92 | 38.6% |
| MR3z4 lines | 3,297 | **10.89** | 29.77 | 29.7% |
| MR3z4 words | 26,276 | **13.25** | 28.00 | 73.3% |
| DastKhat cropped | 420 | **17.39** | 36.13 | 34.8% |
| POH WordGroup | 9,235 | **13.60** | 31.46 | 72.2% |
| POH Text | 1,261 | **22.91** | 46.88 | 24.3% |
| **All** | **41,243** | **12.31** | **29.23** | **67.0%** |

Greedy (no LM): all 6 sets 15.24 CER, 42.03 WER, 57.2% exact.

---

## 5. Reproduce

```bash
cd /home/sixpath/Codes/OCR
source .venv/bin/activate

# POH Text
python scripts/build_poh_text.py
python -m trainer.eval_lm --weights models/handwriting/ketab-htr-v3.safetensors \
  --data data/poh_text/all.tsv --lm models/handwriting/word3.arpa --alpha 0.5 --beta 4.0 \
  --decode-workers 8 --no-crop --dump data/poh_text/candidates.dump.tsv
python scripts/align_poh_text.py

# Train v4
python -m trainer.train ... --data data/poh_text/train_clean.tsv:4 ... \
  --init runs/final_clean3/best.safetensors --out runs/final_text --epochs 2 --lr 2e-5

# LM with POH Text train labels
python scripts/build_word_lm.py --out models/handwriting/word3t.arpa --order 3 --max-words 400000

# Decode
python -m trainer.eval_lm --weights models/handwriting/ketab-htr-v4.safetensors \
  --data data/prepared/mphd/test.tsv \
  --data data/prepared/mr3z4_lines/test.tsv \
  --data data/prepared/mr3z4_words/test.tsv \
  --data data/prepared/dastkhat_crop/test.tsv \
  --data data/poh_rendered/test.tsv \
  --data data/poh_text/test.tsv \
  --lm models/handwriting/word3t.arpa --alpha 0.5 --beta 4.0 --decode-workers 8 --no-crop
```

Artifacts:

- `models/handwriting/ketab-htr-v4.{safetensors,onnx}`
- `models/handwriting/word3t.arpa`
- `models/handwriting/decoder.json`
- `runs/final_text/test_lm_metrics_final.json`
- `runs/final_text/test_lm_preds_word3t.tsv`
- `data/poh_text/` (lines, labels, splits, candidates)
- `reports/vlm_review/poh_text_*` (VLM audit)

---

## 6. Next

- VLM-review the highest-cost POH Text lines and retrain (another cleaning round).
- Increase POH Text weight / use more writers; it is now the main new real-sentence source.
- A larger LM or neural rescoring; word3t still only 26 MB.
- Text-to-stroke model on POH (Text + WordGroup InkML) for arbitrary text.
