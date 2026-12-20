# Ketab HTR — final run report

**Date:** 2026-12-20  
**Model:** `models/handwriting/ketab-htr-v7.{safetensors,onnx}` + `word3u.arpa` + `charlm2.pt`  
**Base:** Ketab OCR v9 reader (5.6 M parameters, CNN + 6-layer Transformer, CTC, 48 px lines)  
**GPU:** RTX 3080 Laptop, 8 GB  
**Task:** Persian handwritten line recognition, plus a synthetic handwriting data engine.

---

## 1. Result

The reader was fine-tuned from v9 on real Persian handwriting and a large procedurally generated handwriting corpus.

Character error rate (CER, %, lower is better), measured on held-out **test** data:

| Test set | v9 zero-shot | Greedy v7 | Word LM v7 | **+ char-LM rerank** | v9 → final |
|---|---:|---:|---:|---:|---:|
| MPHD (writer-disjoint, 754 lines) | 37.11 | 8.65 | 4.68 | **4.60** | **−87.6%** |
| MR3z4 lines (3,297 lines) | 42.54 | 12.91 | 10.76 | **10.49** | **−75.3%** |
| MR3z4 words (26,276 crops) | 55.53 | 14.50 | 13.21 | **12.96** | **−76.7%** |
| DastKhat cropped (420 sentences) | 45.93 | 22.67 | 16.85 | **16.59** | **−63.9%** |
| POH WordGroup rendered (9,235 lines) | 48.54 | 16.88 | 12.46 | **11.85** | **−75.6%** |
| POH Text rendered (1,261 lines) | 49.24 | 25.06 | 20.78 | **20.35** | **−58.7%** |
| All 41,243 lines | — | 14.77 | 11.85 | **11.55** | — |
| 5 sets excluding POH Text | — | — | 10.97 | **10.68** | — |
| New larger POH Text test (1,333 lines) | — | 23.83 | 19.30 | **18.92** | — |

The synthetic data adds a further **12.6% relative** CER reduction over the real-only fine-tune. POH-Db real online strokes, four rounds of OMP/GLM-5.4 VLM review, POH Text sentence lines, a POH-Text-aware word LM and a 14.4M-parameter neural character LM reranker then improved every domain. The final quality pipeline (`ketab-htr-v7` + `word3u.arpa` beam 50 + `charlm2.pt` rerank, gamma 0.45) gets **4.60% CER on MPHD**, **11.55% CER / 26.83% WER / 69.0% exact lines** over all 41,243 test lines; the 5 non-Text sets are 10.68% CER. The expanded POH Text benchmark (2,883 writepads / 11,481 lines) gives **18.92% CER / 39.07% WER / 34.7% exact**, and the expanded-POH v8 model did not beat v7 on test. See `reports/LOOP_V8.md`, `reports/STROKE_PROTOTYPE.md`, `fastdecode/README.md`, and the earlier loops `reports/LOOP_V7.md`, `reports/LOOP_V5.md`, `reports/VLM_REVIEW_LOOP.md`, `reports/POH_TEXT_LOOP.md`, `reports/APPLIED_EXPERIMENTS.md`.

WER also falls, but remains higher than CER because Persian handwriting spacing and ZWNJ are hard. With the final reranker, WER is 15.53% on MPHD, 27.89% on MR3z4 lines, 26.50% on MR3z4 words, 34.07% on DastKhat, 26.48% on POH WordGroup and 40.43% on POH Text.

**Fast decoding and generation additions:** the native C++ `fastdecode/` decoder reproduces pyctcdecode beam search at ~35× decode speed (7,604 lines/s at beam 50; 9,896 lines/s at prune −6 with +0.06 CER; 1,241 lines/s end-to-end bf16, reader-bound). The `stroke/` prototype learns a conditional POH InkML stroke generator and renders arbitrary words, but free-running samples are still noisy (94.7% reader CER vs 11.7% for real held-out lines).

### Word-level LM beam search

The model is unchanged, but decoding with a visual-order word trigram (`models/handwriting/word3.arpa`, built from train-only text) and `pyctcdecode` beam search changes the result substantially. `alpha=0.5`, `beta=4.0`, `beam_width=50`, tuned on MPHD val only.

| Test set | Greedy CER | Beam+LM CER | Greedy WER | Beam+LM WER | Exact greedy → LM |
|---|---:|---:|---:|---:|---:|
| MPHD | 9.22 | **4.98** | 37.81 | **16.37** | 10.1% → **38.2%** |
| MR3z4 lines | 13.41 | **11.13** | 41.46 | **30.52** | 18.0% → **29.2%** |
| MR3z4 words | 14.87 | **13.68** | 33.85 | **28.56** | 66.5% → **72.7%** |
| DastKhat cropped | 23.70 | **17.66** | 68.23 | **37.21** | 2.4% → **33.3%** |
| POH-Db rendered | 20.08 | **15.24** | 56.08 | **36.07** | 48.8% → **67.8%** |
| All 39,982 lines | 14.71 | **11.78** | 41.70 | **28.96** | 56.7% → **66.9%** |

The LM mainly fixes word spacing, ZWNJ and common-word spelling. It is slower than greedy (~974 lines/s vs ~4,500 lines/s with 8 decode workers) but practical for offline conversion. Details and caveats: `reports/APPLIED_EXPERIMENTS.md`.

---

## 2. Data acquired

| Dataset | What was used | Notes |
|---|---|---|
| **MPHD v2** | 3,521 train / 746 val / 754 test lines; 500 writers | real, clean line labels, writer-disjoint split |
| **MR3z4** | 1,115 pages; **116,138** train word crops, **14,639** train line crops | real; labels from `text_raw`, filtered to Persian, punctuation-only boxes dropped, duplicate scans removed |
| **DastKhat** | 2,786 sentences, 145 participants | real; the form prompt was cropped off (uncropped CER 46.5%, cropped 23.9%) |
| **POH-Db** | 9,308 online InkML writepads → **47,424 rendered lines**, 869 writers | real human strokes; writer-disjoint 31,017 / 7,172 / 9,235 |
| **Fonts** | 269 TTF/OTF files; 42–49 usable faces / 13–15 families in the synthetic runs | OFL / open fonts (Vazirmatn, Mikhak, Tanha, Sahel, Estedad, Samim, Shabnam, Parastoo, Gandom, IranNastaliq, Gulzar, Noto Nastaliq, Aref Ruqaa, Dastkhat) |
| **Word lists** | shahind (~454k unique), masterking32 (494k), jadijadi (19.5k) | for synthetic text and character coverage |
| **Synthetic v1** | 20k words + 20k lines | general font/style mix |
| **Synthetic v2** | 60k words + 60k lines | handwriting-focused families, model alphabet filter |
| **Synthetic v3** | 50k words + 100k lines | handwriting-focused, seed 4 |

Real-data preparation is in `data/prepared/`; synthetic data in `data/synth_v1/`, `data/synth_v2/`, `data/synth_v3/`.

---

## 3. Synthetic handwriting engine

`synth/` generates labeled Persian handwriting from fonts plus procedural deviation, not from a word classifier:

- **Shaping:** Pillow + Raqm (HarfBuzz) for correct RTL, joins, ZWNJ, diacritics, digits, bidi.
- **Pseudo-writer styles:** font, size, slant, weight, spacing, baseline wander, ink, paper, neatness, pressure; consistent within a line.
- **Deviations:** high-resolution render → downsample; shear/rotation, elastic warp, baseline drift, contour/ink variation, dot/diacritic jitter, ink bleed, paper textures, blur, noise, JPEG, perspective, shadows, specks.
- **Text:** lexicon words, MPHD/ DastKhat corpus lines; exact labels; character coverage checked.
- **Output:** 64×256 word canvases (64×512 for long words), 48 px lines, `labels.tsv` + JSONL metadata + contact sheets.
- **Throughput:** ~255 samples/s with 10 workers on this CPU (v3 run: 150k samples in 589 s).

The synthetic images are font-derived, not true human handwriting. They improve the model, but the domain gap remains.

### POH-Db: actual human handwriting

POH-Db was rendered with `scripts/render_poh.py`:

- 9,308 InkML writepads from 869 writers;
- WordGroup / WordGroup2 / WordGroup3 / NumberGroup have a known number of ground-truth lines;
- the time-ordered strokes are partitioned into that many contiguous lines by a small dynamic program that minimises vertical spread;
- each line is rendered with variable-width strokes at 4×, resized to 48 px, and lightly degraded (paper, blur, noise, JPEG);
- writer-disjoint split: **31,017 train / 7,172 val / 9,235 test** lines.

This is **real human stroke data**, not a font. Fine-tuning on it improved the model on POH-Db from **26.51% → 20.08% CER** and also improved MPHD (9.38% → 9.22%) and DastKhat (23.90% → 23.70%), with MR3z4 essentially unchanged (13.32% → 13.41%).

The remaining limit is **arbitrary text**: POH-Db only gives the text that was actually written. The next step is a text-to-stroke model (see `reports/POH_AND_GENERALIZATION.md`) or a POH word-collage line generator.

POH **Text** writepads were also rendered into 9,767 sentence-level line images; exact line labels were recovered by joint word alignment to the known paragraph, and the text-aware LM `word3t.arpa` was built from POH Text train labels. Details: `reports/POH_TEXT_LOOP.md`.

---

## 4. Training pipeline and optimizations

`trainer/` is a new trainer, separate from the upstream `train/finetune.py`:

- **GPU CTC**: cuDNN CTC on CUDA; `zero_infinity=True` prevents a single unreachable line from turning the whole batch into NaN.
- **bf16 autocast**, AdamW, cosine schedule with warmup, gradient clipping, gradient accumulation.
- **Width buckets** and dynamic padding; 48 px height; 16 px right padding.
- **Preprocessing/loading**: TSV sources, optional preload, 4–8 workers, augmentation (affine, shear, ink, blur, noise, specks).
- **Validation**: CER/WER per source, best checkpoint, TensorBoard, resume.
- **ONNX export**: `torch.export` + `onnxscript`, dynamic batch/width, metadata; checked against PyTorch (max abs diff ~1e-6).
- **Measured training throughput:** ~1,785 lines/s on the RTX 3080 Laptop, peak ~2.4 GB VRAM; final run trained 3.1 M line presentations in 1,748 s.

### Training sequence

1. **Real-only baseline:** v9 → MPHD + MR3z4 words/lines + DastKhat; 15 epochs; 135,990 lines/epoch; 3,600 lines/s; best val CER 17.44 (with uncropped DastKhat).
2. **Mixed v1:** baseline + synth_v1 (40k); 8 epochs; test 16.16 overall.
3. **Mixed v2:** mixed_v1 + synth_v2 (120k), real weighted 3/1/2; 8 epochs; MPHD test 10.09, MR3z4 lines 13.71, words 15.23.
4. **Final:** mixed_v2 + DastKhat crop + synth_v3 (150k), real weighted 6/2/4/2, synth 1; 5 epochs (+3 resume); 445,533 effective lines/epoch; 1,785 lines/s; best val CER 13.23; final test MPHD 9.38 (v1).
5. **POH fine-tune (v2):** final v1 + POH-Db rendered (31k train, weight 2); 3 epochs; 476,496 effective lines/epoch; 1,758 lines/s; POH test 26.51 → 20.08; MPHD 9.22; DastKhat 23.70; MR3z4 13.41/14.87.
6. **VLM review loop (v3):** mined top-CER POH/MR3z4 train lines; GLM-5.4 VLM verified image vs candidate in batches; dropped flagged + CER>0.5 lines; two retrain rounds (clean1/2/3). Final `final_clean3`: greedy all 14.11, LM all 11.34; MPHD 4.88; POH 13.65; detailed table in `reports/VLM_REVIEW_LOOP.md`.
7. **POH Text loop (v4):** rendered 2,937 POH Text writepads into 9,767 sentence lines; joint DP aligned HTR candidates to the known paragraph to recover exact line labels; VLM-audited a sample; trained `final_text` 2 epochs; added POH Text train labels to the word LM (`word3t.arpa`). Final v4: MPHD 4.82, all 41,243 lines 12.31 CER / 29.23 WER / 67.0% exact; details in `reports/POH_TEXT_LOOP.md`.
8. **VLM loop 2 (v5):** reviewed 1,088 more top-CER POH Text, DastKhat and MR3z4 lines; dropped VLM-false + CER>0.5; trained v5; added POH Text train+val labels to `word3u.arpa`. Final v5: MPHD 4.70, all 41,243 lines 11.98 CER / 28.76 WER / 67.2% exact; details in `reports/LOOP_V5.md`.
9. **VLM loop 3 (v7):** reviewed 1,087 top-CER lines in POH Text, POH WordGroup, MR3z4 and DastKhat; dropped VLM-false; 2-epoch retrain from v5. Final v7: MPHD 4.68, all 41,243 lines 11.85 CER / 28.48 WER / 67.6% exact; details in `reports/LOOP_V7.md`.

---

## 5. Bugs found and fixed

1. **CTC NaN.** `zero_infinity=False` + a line too narrow for its text produced NaN gradients. Fixed with `zero_infinity=True`; unreachable lines are counted/skipped.
2. **TSV path resolution.** Prepared TSVs store paths relative to the project root; the trainer initially resolved them relative to the TSV. Fixed to try beside the TSV, then the project root.
3. **DastKhat crops deleted.** `prepare_data.py` cleared a table after the stage had written its crops. Moved clearing before the stage.
4. **DastKhat form prompt.** The uncropped image contains a printed prompt; CER 46.5%. `scripts/crop_dastkhat.py` keeps the tallest ink band and drops the prompt; CER 23.9%.
5. **MR3z4 punctuation-only “words”.** Filtered out; labels use `text_raw` to stay closer to the ink.
6. **ONNX dynamic reshape.** The legacy exporter hard-coded the traced width; used `torch.export` + `onnxscript`, checked on multiple shapes.
7. **Synthetic font filter crash.** Empty font categories after `--families` caused `high <= 0`; category weights now only include non-empty categories.
8. **Arabic variants in synthetic labels.** `ى`, `ٱ`, `ٰ`, `ٓ` were mapped/dropped so labels stay inside the reader alphabet.

---

## 6. Artifacts

```
models/handwriting/
  ketab-htr-v7.safetensors     # final reader (v9 + real + synthetic + POH + POH Text + VLM-cleaned data)
  ketab-htr-v7.onnx            # final ONNX, dynamic batch/width, metadata
  word3u.arpa                   # word LM incl. POH Text train+val labels (26 MB)
  word3t.arpa                   # previous word LM (26 MB)
  word3.arpa                    # previous word LM (24 MB)
  decoder.json                  # beam/LM settings (alpha 0.5, beta 4.0)

runs/final_v7/
  best.safetensors / best.onnx # v7 final weights / export
  test_lm_metrics.json
  test_lm_preds.tsv

runs/final_v5/
  best.safetensors / best.onnx # v5 weights

runs/final_text/
  best.safetensors / best.onnx # v4 weights

runs/final_clean3/
  best.safetensors / best.onnx # v3 weights

runs/final_poh/
  best.safetensors / best.onnx # v2 (pre-VLM-clean) weights

runs/final_v1/
  best.safetensors / best.onnx # v1 (pre-POH) weights / export
  last.pt                      # resume state

data/prepared/
  mphd/{train,val,test}.tsv
  mr3z4_words/{train,val,test}.tsv + crops
  mr3z4_lines/{train,val,test}.tsv + crops
  dastkhat_crop/{train,val,test}.tsv + crops

data/synth_v1, synth_v2, synth_v3/
  words/, lines/, labels.tsv, metadata

scripts/prepare_data.py
scripts/crop_dastkhat.py
scripts/render_poh.py
scripts/build_word_lm.py
trainer/eval_lm.py
trainer/        # model, data, train, eval, export
synth/          # fonts, render, style, augment, generate
reports/        # training logs and this report
```

---

## 7. Reproduce

```bash
cd /home/sixpath/Codes/OCR
source .venv/bin/activate

# 1. Real data
python scripts/prepare_data.py --workers 8
python scripts/crop_dastkhat.py

# 2. Synthetic data
python -m synth.generate --out data/synth_v3 --num-words 50000 --num-lines 100000 \
  --workers 10 --seed 4 --clean --alphabet models/coreml/v9_alphabet.json \
  --families Tanha Mikhak Dastkhat Sahel Estedad Samim Shabnam Parastoo Gandom \
  IranNastaliq Gulzar "Noto Nastaliq Urdu" "Aref Ruqaa" --no-contact-sheet

# 3. Train (example final-stage mix)
python -m trainer.train \
  --data data/prepared/mphd/train.tsv:6 \
  --data data/prepared/mr3z4_words/train.tsv:2 \
  --data data/prepared/mr3z4_lines/train.tsv:4 \
  --data data/prepared/dastkhat_crop/train.tsv:2 \
  --data data/synth_v1/labels.tsv:1 \
  --data data/synth_v2/labels.tsv:1 \
  --data data/synth_v3/labels.tsv:1 \
  --val data/prepared/mphd/val.tsv \
  --val data/prepared/mr3z4_lines/val.tsv \
  --val data/prepared/dastkhat_crop/val.tsv \
  --init runs/mixed_v2/best.safetensors --out runs/final_v1 \
  --epochs 5 --batch-pixels 65536 --lr 3e-5 --augment --no-crop --workers 8

# 4. Evaluate
python -m trainer.eval_lm --weights models/handwriting/ketab-htr-v7.safetensors --lm models/handwriting/word3u.arpa --alpha 0.5 --beta 4.0 \
  --data data/prepared/mphd/test.tsv \
  --data data/prepared/mr3z4_lines/test.tsv \
  --data data/prepared/mr3z4_words/test.tsv \
  --data data/prepared/dastkhat_crop/test.tsv \
  --no-crop --batch-pixels 65536 --workers 8
```

---

## 8. Limitations and next steps

- **Font-derived synthetic data is not human handwriting.** It helps, but the next realism jump is POH-Db online strokes (already downloaded) rendered to offline lines, and/or a style-conditioned GAN/diffusion model.
- **MR3z4 labels are noisy.** `text_raw` + filtering helped; human review of a subset would raise the ceiling.
- **DastKhat is still hard (23.9% CER).** The crop removes the prompt, but the form layout and writer style remain; more sentence-level real data would help.
- **One model, not print+handwriting merged.** The print v9 model is untouched; ship `ketab-htr-v7` as a separate handwriting reader.
- **Architecture was kept at v9.** The gains came from data, training, preprocessing, POH-Db and the word-level LM decoder. Next experiments: larger 4-gram/binary LM, EMA weights, layer-wise LR/frozen stem, a small BiLSTM/adapter, POH word collage and a text-to-stroke prototype.
- **ONNX CUDA performance:** ~1,480 lines/s at batch 64 × 512 px on this laptop with CUDA EP; beam+LM decode is ~974 lines/s with 8 CPU workers. TensorRT/FP16 and CUDA graphs are the next performance step.
- **POH-Db is rendered and used** (47k real online lines). VLM review of hard cases cleaned POH/MR3z4; the next step is a text-to-stroke model for arbitrary content, plus POH Text pages.
