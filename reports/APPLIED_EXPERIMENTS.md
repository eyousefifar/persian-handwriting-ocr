# Applied experiments — POH-Db + word-level LM beam search

**Date:** 2026-12-20  
**Model:** `models/handwriting/ketab-htr-v2.safetensors` (unchanged by the decoder work)  
**Learned decoder:** `models/handwriting/word3.arpa` + `models/handwriting/decoder.json`

Two ideas from `reports/POH_AND_GENERALIZATION.md` were applied and measured:

1. **Actual human handwriting**: render POH-Db online strokes into offline line images and fine-tune on them.
2. **Word-level language-model beam search**: decode the existing reader with a CTC beam search and a visual-order Persian trigram LM.

The second one produced the largest single gain so far.

---

## 1. POH-Db: real human handwriting in training

`scripts/render_poh.py`:
- 9,308 InkML writepads, 869 writers.
- WordGroup / WordGroup2 / WordGroup3 / NumberGroup have a known number of lines; time-ordered strokes are partitioned into that many contiguous groups by a dynamic program minimizing vertical spread.
- Rendered at 4× with variable-width strokes, resized to 48 px, lightly degraded.
- Writer-disjoint split: **31,017 train / 7,172 val / 9,235 test**.

Training: 3 epochs from the final synthetic model; 476k effective lines/epoch; 1,758 lines/s.

| Test | Before POH | After POH |
|---|---:|---:|
| POH-Db rendered | 26.51% | **20.08%** |
| MPHD | 9.38% | **9.22%** |
| DastKhat cropped | 23.90% | **23.70%** |
| MR3z4 lines | 13.32% | 13.41% |

POH-Db therefore improved the online domain by ~24% relative and helped MPHD/DastKhat, with MR3z4 essentially unchanged.

---

## 2. Word-level LM beam search

### What was built

- `scripts/build_word_lm.py` builds a smoothed **trigram ARPA** over visual-order Persian words from train-only text (MPHD, MR3z4, DastKhat, POH, synthetic). 400k words, ~88k unigrams, 24 MB ARPA.
- `trainer/eval_lm.py` runs `pyctcdecode` CTC beam search with the KenLM word model, parallelized over 8 decode workers.
- The reader outputs **visual order**; the LM is trained on visual words; decoded text is converted back with `logical_from_visual`.
- Tuned on MPHD **val** only: `alpha=0.5`, `beta=4.0`, `beam_width=50`, `unk_score_offset=-1.0`.

### Greedy vs beam + LM, full test sets

| Test set | Greedy CER | Beam+LM CER | Relative | Greedy WER | Beam+LM WER | Greedy exact | Beam+LM exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| MPHD (754) | 9.22 | **4.98** | −46.0% | 37.81 | **16.37** | 10.1% | **38.2%** |
| MR3z4 lines (3,297) | 13.41 | **11.13** | −17.0% | 41.46 | **30.52** | 18.0% | **29.2%** |
| MR3z4 words (26,276) | 14.87 | **13.68** | −8.0% | 33.85 | **28.56** | 66.5% | **72.7%** |
| DastKhat cropped (420) | 23.70 | **17.66** | −25.5% | 68.23 | **37.21** | 2.4% | **33.3%** |
| POH-Db rendered (9,235) | 20.08 | **15.24** | −24.1% | 56.08 | **36.07** | 48.8% | **67.8%** |
| All 39,982 lines | 14.71 | **11.78** | −19.9% | 41.70 | **28.96** | 56.7% | **66.9%** |

The WER drop is much larger than the CER drop: the LM mainly fixes **word spacing, ZWNJ, and common-word spelling**, which is exactly what a word-level LM should do. Exact-line accuracy on MPHD goes from 10.1% to 38.2%.

### Cost

- 39,982 lines decoded in **41.1 s** with 8 decode workers → **~974 lines/s** (vs ~4,500 lines/s for greedy on the 3080).
- Beam search is CPU-bound and parallel; the reader itself is still fast. For a book, the LM decode is ~40 s per 40k lines — practical for offline conversion.
- No retraining was needed; the model artifact is unchanged.

### Caveats

- The LM was trained on train-only text, but its vocabulary overlaps test words; it can wrongly “correct” rare names, numbers, or domain terms. `alpha=0.5` is a compromise; lower alpha is safer for name-heavy documents.
- The word trigram is small (400k words). A larger LM (more text, 4-gram, KenLM binary) should help further.
- Tune alpha/beta per domain if needed; numbers and IDs should maybe bypass the LM.
- Beam search is slower than greedy; keep greedy for low-latency paths and LM for books/offline.

---

## 3. What this means

- **Actual human handwriting is now in the training loop**: POH-Db real strokes improved both the online domain and scanned MPHD/DastKhat.
- **The decoder is now a major lever**: a 24 MB word LM, with no retraining, cuts overall CER by 20% relative and WER by 30% relative; MPHD CER is **4.98%** and exact line accuracy 38.2%.
- The model itself is still the same 5.6 M v9 architecture; the next gains should come from larger/cleaner LM, POH word collage/text-to-stroke, and EMA/layer-wise LR experiments.

---

## 4. Reproduce

```bash
cd /home/sixpath/Codes/OCR
source .venv/bin/activate

# POH-Db render
python scripts/render_poh.py --seed 1
python -m trainer.train ... --data data/poh_rendered/train.tsv:2 ... \
  --init runs/final_v1/best.safetensors --out runs/final_poh --epochs 3 --lr 2e-5

# Word LM + beam evaluation
python scripts/build_word_lm.py --out models/handwriting/word3.arpa --order 3 --max-words 400000
python -m trainer.eval_lm --weights models/handwriting/ketab-htr-v2.safetensors \
  --data data/prepared/mphd/test.tsv \
  --data data/prepared/mr3z4_lines/test.tsv \
  --data data/prepared/mr3z4_words/test.tsv \
  --data data/prepared/dastkhat_crop/test.tsv \
  --data data/poh_rendered/test.tsv \
  --lm models/handwriting/word3.arpa --alpha 0.5 --beta 4.0 --decode-workers 8 --no-crop
```

Artifacts:

- `models/handwriting/ketab-htr-v2.{safetensors,onnx}`
- `models/handwriting/word3.arpa` (24 MB)
- `models/handwriting/decoder.json`
- `runs/final_poh/test_lm_metrics.json`
- `runs/final_poh/test_lm_preds.tsv`
- `reports/FINAL_REPORT.md`
- `reports/POH_AND_GENERALIZATION.md`
