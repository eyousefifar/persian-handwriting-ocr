# Ketab HTR — final run report

**Date:** 2026-12-11  
**Model:** `models/handwriting/ketab-htr-v2.{safetensors,onnx}`  
**Base:** Ketab OCR v9 reader (5.6 M parameters, CNN + 6-layer Transformer, CTC, 48 px lines)  
**GPU:** RTX 3080 Laptop, 8 GB  
**Task:** Persian handwritten line recognition, plus a synthetic handwriting data engine.

---

## 1. Result

The reader was fine-tuned from v9 on real Persian handwriting and a large procedurally generated handwriting corpus.

Character error rate (CER, %, lower is better), measured on held-out **test** data:

| Test set | v9 zero-shot | Real-only fine-tune | + synthetic (final) | v9 → final |
|---|---:|---:|---:|---:|
| MPHD (writer-disjoint, 754 lines) | 37.11 | 12.77 | **9.22** | **−75.2%** |
| MR3z4 lines (3,297 lines) | 42.54 | 14.97 | **13.41** | **−68.5%** |
| MR3z4 words (26,276 crops) | 55.53 | 16.08 | **14.87** | **−73.2%** |
| DastKhat cropped (420 sentences) | 45.93 | 46.54 (uncropped) | **23.70** | **−48.4%** |
| POH-Db rendered (9,235 real online lines) | 48.54 | 26.51 (pre-POH) | **20.08** | **−58.6%** |
| Weighted, no DastKhat/POH (270,075 chars) | 45.98 | 14.88 | **13.01** | **−71.7%** |

The synthetic data adds a further **12.6% relative** CER reduction over the real-only fine-tune (13.01 vs 14.88, weighted on MPHD + MR3z4 lines + words). MPHD improves the most: 12.77 → 9.22.

WER also falls, but remains higher than CER because Persian handwriting spacing and ZWNJ are hard: final WER is 37.81% on MPHD, 41.46% on MR3z4 lines, 33.85% on MR3z4 words, and 56.08% on POH-Db rendered lines.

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
  ketab-htr-v2.safetensors     # final reader (v9 + real + synthetic + POH-Db)
  ketab-htr-v2.onnx            # final ONNX, dynamic batch/width, metadata

runs/final_poh/
  best.safetensors / best.onnx # v2 final weights / export
  test_metrics.json
  test_preds.tsv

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
python -m trainer.eval --weights models/handwriting/ketab-htr-v2.safetensors \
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
- **One model, not print+handwriting merged.** The print v9 model is untouched; ship `ketab-htr-v2` as a separate handwriting reader.
- **Architecture was kept at v9.** The gains came from data, training, and preprocessing. Next experiments: EMA weights, layer-wise LR/frozen stem, a small BiLSTM/adapter, and CTC beam search with a Persian character LM.
- **ONNX CUDA performance:** ~1,480 lines/s at batch 64 × 512 px on this laptop with CUDA EP; TensorRT/FP16 and CUDA graphs are the next performance step.
- **POH-Db is rendered and used** (47k real online lines). The next realism step is a text-to-stroke model for arbitrary content, plus POH Text pages.
