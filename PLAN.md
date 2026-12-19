# Ketab OCR: Persian Handwriting Data Engine + High-Performance Inference

**Status:** research + implementation plan  
**Scope:** (1) synthetic Persian handwriting data for HTR fine-tuning, (2) making the reader and the full OCR pipeline dramatically faster on GPU, then porting to target devices.  
**Basis:** the Ketab OCR repository (`iw4p/ketab-ocr`), its v9 model, `train/finetune.py`, the Hugging Face model card, and the public datasets/fonts/tooling listed at the end.

> **Update — decisions locked in:** MPHD/MR3z4 are approved for this work; target GPU is an RTX 3080 8 GB (laptop focus); no new labeled handwriting collection; unlabeled photos may be used for style only. The focused “how” for the learned handwriting generator is in **`HANDWRITING_GENERATION.md`**.

---

## 0. Executive summary

There are two separate problems, and they should be run as two workstreams:

### A. Handwriting data
The model is a **line-level CTC reader**, not a page model. The practical data strategy is a **hybrid synthetic engine**, not a single generator:

1. **Real line data** for truth and validation: MPHD (5,021 lines, 500 writers), DastKhat (1,722 sentences, 69 writers), and line crops derived from MR3z4 pages.
2. **Font-rendered lines** for unlimited vocabulary: dozens of OFL Persian fonts, especially handwriting-like/Nastaliq/Ruqaa faces, rendered through a real shaping engine (HarfBuzz/Raqm), then aggressively augmented.
3. **Word-image collage**: paste real/synthetic word crops (Taha Gorji, 7,391 words × ~55 font-rendered samples; MPHD real word instances) into lines, clustered by writer/style. This is the most realistic cheap source, but vocabulary-limited.
4. **Learned style / online trajectories** (phase 2/3): adapt One-DM/DiffusionPen to Persian, or collect canvas strokes and train a text→stroke model. This is the path to unlimited vocabulary with genuinely human style.

The single most important rule: **do not train on synthetic alone**. Use synthetic to cover vocabulary and styles, but keep real writer-disjoint data in every epoch and validate on real writers. Synthetic data can improve HTR substantially; it can also teach font artifacts and make real CER worse.

### B. Performance
The reader is only 5.6 M parameters, but **parameter count is misleading**: at 48×512 the CNN stem is roughly half the compute, and a line is on the order of **~2–3 GFLOP** (up to ~8–9 GFLOP at width 1600). The full book pipeline also spends time in PDF rasterization, line detection (PP-OCRv5 DBNet), layout (RT-DETR), preprocessing, Python CTC decoding, and I/O.

The highest-leverage order is:

1. **Fix the pipeline before the kernel**: width bucketing, large batches, vectorized CTC decode, no per-line Python loops, no unnecessary CPU↔GPU copies.
2. **TensorRT EP + FP16 + CUDA graphs + engine cache** for NVIDIA.
3. **GPU preprocessing** (page crop/resize/normalize) and a **compact decode head** (argmax + max-prob on GPU, not full log-probs to CPU).
4. **INT8 PTQ/QAT** after accuracy validation.
5. **Custom kernels only after Nsight shows a specific op that stock EPs do not accelerate.**
6. **Architecture/distillation** if you need another 2–3×: the early stem convolutions are the compute hot spot; a depthwise/stride-optimized stem or a distilled student is more valuable than hand-writing CUDA for this model.

Expected order of magnitude on an RTX 4090, reader only, FP16 + batching + TensorRT: **~2,000–10,000 lines/s**; end-to-end clean print **~20–100 pages/s**; single-line latency **~1–5 ms**. On CPU, **~100–300 lines/s** with XNNPACK/INT8 and batching. These are targets to measure, not guarantees.

---

## 1. What the current system actually is

| Property | Value |
|---|---|
| Reader | CNN stem + 6-layer Transformer encoder + linear CTC head |
| Parameters | ~5.6 M |
| Input | one text line, grayscale, 48 px high, ink = 1, paper = 0 |
| Output | CTC log-probs, one prediction every 4 px, visual left-to-right order |
| Classes | 181 characters + CTC blank = 182 (space, Persian letters, ZWNJ, Persian/Latin digits, punctuation, diacritics, some Latin letters) |
| Max width | 1600 px (longer lines squeezed) |
| Training data | rendered print lines (120 fonts + scan damage) + real scanned-book lines |
| Current runtime | ONNX Runtime CPU EP, ~50 lines/s on an Apple M4 CPU |
| License | Apache-2.0 (code + models) |
| Explicit limit | **printed text only, no handwriting** |

### 1.1 Details that matter for the plan

- The alphabet already contains **ZWNJ (U+200C)**, Persian digits, Latin digits/letters, punctuation, and several diacritics. It does **not** contain every Arabic-script variant; `finetune.py` skips lines with unknown characters. Synthetic data must either use only the model alphabet or normalize variants (`ي`→`ی`, `ك`→`ک`, etc.).
- The model reads **visual order** (left-to-right as printed), and `bidi.py` converts back to logical order. A synthetic renderer draws logical RTL text; the CTC target must be `visual_label(text, base=1)`. This is a common source of silent label corruption.
- The input geometry is strict: 48 px high, ~20% vertical margin, 16 px blank right padding, line crop close to the ink. Synthetic samples that ignore this will not transfer.
- The current fine-tune path is a good starting point but is not a production trainer:
  - CTC loss is moved to CPU every batch (`logprobs.transpose(0, 1).float().cpu()`), which forces a GPU sync and kills throughput.
  - No augmentation, no LR schedule, no mixed precision, no `torch.compile`, no DataLoader workers, no gradient accumulation.
  - Only a random line-level holdout; no writer-disjoint test; no print-regression test.
  - No ONNX quantization or device-specific export.
- The HF team already ships **Core ML packages** (FP32). Their own note says **FP16 changed the reader's text on 13 of 200 lines** and broke the layout model. This is a warning: for OCR, FP16 must be validated by CER, not by “it runs.”

---

## 2. Track A — Persian handwriting data

### 2.1 Data landscape

| Source | Level | Size | Real? | License | Best use |
|---|---|---:|---|---|---|
| **MPHD** (`jampour/MPHD`, Zenodo 23557640) | line + full form + chars | 500 writers, 5,021 lines, 75,379 words, 332,800 chars | **Real** | **CC BY-NC-ND 4.0** | Primary real HTR train/val/test; writer-disjoint benchmark |
| **DastKhat** (`MrFarahmand/DastKhat`) | sentence | 69 writers, 1,722 samples, 700 sentences | **Real** | MIT (repo) / CC-BY-4.0 (HF card) | Additional real data; small but permissive |
| **MR3z4/persian-handwriting-ocr** | page + word boxes | 1,115 pages, 216,202 word annotations | **Real** | **CC BY-NC-SA 4.0** | Derive line crops; self-training; noisy GT, needs cleaning |
| **Taha Gorji Persian Word Handwritten** (Kaggle) | word | 7,391 words, ~55 samples/word, 400k images | **Synthetic** (handwriting fonts) | Check Kaggle terms | Word-image style bank / collage; not “real handwriting” |
| **Reza2kn/persian-handwriting-pages-369k** and **3.69M** | page | 369k / 3.69M pages | **Synthetic** (composed from Taha word images + Wikipedia) | CC BY-SA 3.0 + GFDL | Page composition and line-detector pretraining; verify quality |
| **saeid1999/fa-en-ar-handwritten-ocr-v1** | line + word + page | 24,030 line crops (+16,542 augmented), 45 writer personas | **Synthetic** | CC-BY-4.0 | Synthetic validation / style ablations |
| **POH-Db** | online strokes (InkML) | Multi-writer, several writepad types | **Real online** | Check repo/data terms (code AGPL) | Text→stroke generation research; not direct offline images |
| **Persian Pixel** (`Omarrran/Persian_Pixel`) | sentence/paragraph/page | 343k pairs, 7M-word corpus | **Synthetic print** | Card says CC BY-ND 4.0; paper says CC BY-SA 4.0 — verify | Print regression/pretraining, not handwriting |
| **Reza2kn/persian-printed-ocr-3.5m** | line | 3.5M printed pairs | Synthetic/mixed | Aggregated; upstream licenses vary | Optional print replay; check upstream terms |
| Arabic HTR sets (IFN/ENIT, AlexU-Word, AHAWP, IESK-ArDB) | word | ~62k words, 1,400+ writers | Real | Research licenses vary | Arabic-script pretraining / glyph shape prior |

**Important correction to the original post:** the Taha Gorji Kaggle dataset is described by its author as “generated with many different handwritten fonts,” and Reza2kn's pages are composed from those word crops. They are best treated as **synthetic handwriting-style data**, not real human handwriting, until visually verified. This does not make them useless — it makes them a font/style bank, not a source of true writer variability.

### 2.2 The Persian lexicon and text corpus

“Download all Persian words” is the right instinct, but a raw word list is not enough. The model needs **surface forms in context**, with correct spacing, ZWNJ, digits, punctuation, and diacritics.

Useful public lists (verified counts):

| Source | Raw size | Unique after simple dedupe | Notes |
|---|---:|---:|---|
| `shahind/Persian-Words-Database/big.txt` | ~700k lines | ~454k | Many duplicates/inflections; normalize |
| `masterking32/persian-wordlist` | 494,286 words (SQL) | ~494k | Broad vocabulary |
| `jadijadi/persianwords` | 19,564 | 19,564 | Common words, names, stop words |
| Hunspell/Lilak Persian dictionary | ~104k entries | ~104k | Spell-check lexicon; useful for validation |

A practical target is **~0.5–1.5 M surface forms** after:

1. Unicode NFC.
2. Arabic→Persian variant mapping (`ي`→`ی`, `ك`→`ک`, `ة`→`ه` where appropriate; keep `أ`, `إ`, `ؤ` because the model has them).
3. ZWNJ normalization: keep meaningful ZWNJ; do not replace it with space blindly.
4. Digit normalization: keep Persian digits as Persian; generate Latin digits as a separate variant.
5. Dedupe, remove one-character noise, profanity/URLs/emails unless needed.
6. Morphological expansion: plurals (`-ها`, `-های`, `-ان`), possessives (`-ام`, `-ات`, `-اش`), verb prefixes (`می-`, `نمی-`, `ب-`), common verb endings, comparative/superlative, derivational suffixes. Validate generated forms against the lexicon or a language model; do not flood the data with invalid words.
7. Named entities and domain vocabulary: names, cities, countries, organizations, medical/legal/technical terms.
8. Numbers and templates: dates (Persian/Jalali), phone numbers, national IDs, postal codes, prices, percentages, addresses, lists, forms, prescriptions, school notes.

For sentence-level text, use **Persian Wikipedia** (CC BY-SA), public-domain classical texts (careful with the digitization license), and permissively licensed news/text corpora. Avoid building the whole dataset from classical poetry: everyday handwriting is modern prose, forms, notes, and lists.

**Coverage targets**

- ≥ 95% of the top 100k words appear at least once.
- Every Persian letter and every model-alphabet character appears at least 10k times.
- Rare letters (`ژ`, `چ`, `گ`, `پ`, `ئ`, `ة`, `أ`, `إ`, `ؤ`, `آ`) are explicitly oversampled.
- Character bigram/trigram coverage is measured, not assumed.
- OOV evaluation: hold out a set of words never seen in training; synthetic rendering can still cover them, so this tests glyph composition, not memorization.

### 2.3 Synthetic engine architecture

```
corpus/lexicon ──► normalization ──► sampler ──► style spec ──► renderer ──► degradation ──► line composer ──► QC ──► shards / DataLoader
                                                      │
                                          ┌───────────┴───────────┐
                                          │                       │
                                   font style bank          real word bank
                                   (OFL fonts,              (Taha/MPHD crops,
                                    variable axes)           writer clusters)
```

#### Rendering backends: canvas, SVG, Pillow, HarfBuzz

The user-facing question “canvas or SVG?” has a precise answer: **canvas is for collecting strokes; SVG is for storing vector strokes/paths; neither is a good text-shaping engine by itself.** Shape the Persian text with HarfBuzz/Raqm, then render.

| Backend | Shaping | Control | Speed | Best for |
|---|---|---|---|---|
| **Pillow + Raqm** | HarfBuzz/FriBidi via Raqm | line/word level | fastest | bulk synthetic generation |
| **uharfbuzz + freetype-py** | full HarfBuzz | glyph-level (IDs, advances, clusters) | fast | per-glyph warping, precise diacritics, cluster round-trip |
| **Cairo/Pango** | Pango/HarfBuzz | good | medium | high-quality raster, PDF/SVG output |
| **SVG + resvg/Chromium** | renderer-dependent; convert text to paths first | path-level | slower | vector storage, design, variable-width stroke paths |
| **HTML5 Canvas + perfect-freehand** | none (you draw strokes) | stroke-level | interactive | data collection, online trajectories |
| **Headless Chromium** | browser shaping | full CSS/layout | heavy | complex page layouts, browser parity |

Rules:
- For synthetic text, do **not** rely on SVG `<text>` or canvas `fillText` for Persian shaping; browser/font differences can break joins. Convert text to glyph outlines with HarfBuzz, then draw paths.
- For online collection, use **Canvas + Pointer Events** (`pointerdown/move/up`, `pressure`, `tiltX/Y`, `twist`), store `(x, y, t, pressure)` per stroke, and render with a variable-width stroke algorithm (`perfect-freehand` or a custom quadratic-curve pen). Export both JSON (for trajectory models) and SVG (for vector archival).
- SVG is excellent as the **ground-truth vector format** (stroke paths, glyph outlines), but rasterize to 48 px for OCR training.
- Canvas is a drawing surface, not a shaping engine. Use it for collection and interactive previews, not as the source of truth for text layout.

#### Renderer

Use a real shaping engine, not per-character drawing:

- **Pillow + Raqm** is sufficient for a first version: `ImageFont.truetype(..., layout_engine=ImageFont.Layout.RAQM)`, then `draw.text(..., direction="rtl", language="fa")`.
- **HarfBuzz + FreeType** (`uharfbuzz` + `freetype-py`) gives glyph IDs, advances, offsets, and cluster mapping. Use it when you need per-glyph transforms, glyph-level warping, or precise diacritic placement.
- Do **not** combine `arabic_reshaper` with Raqm; that double-shapes the text. If you use `arabic_reshaper` + `python-bidi`, disable Raqm and draw the visual string left-to-right.
- Render at **3–4× target height** (e.g., 144–192 px), then downsample to 48 px with area interpolation. This gives subpixel positioning and realistic antialiasing.
- Use font metrics to place the baseline and ensure ascenders, descenders, dots, and diacritics are inside the 48 px canvas. For Nastaliq, the vertical metrics are deeper; do not reuse Naskh baselines.
- Check font coverage with `fontTools` cmap before rendering. A missing glyph produces tofu or a fallback font, which corrupts the style and sometimes the label. Reject or choose another font.

A minimal, verified example (Pillow 12 + Raqm, rendered correctly in testing):

```python
from PIL import Image, ImageDraw, ImageFont

font = ImageFont.truetype("Dastkhat-Regular.ttf", 192,
                          layout_engine=ImageFont.Layout.RAQM)
text = "می‌خواهم کتاب‌های فارسی را بخوانم."
bbox = font.getbbox(text, direction="rtl", language="fa")
img = Image.new("L", (bbox[2] - bbox[0] + 80, 240), 255)
d = ImageDraw.Draw(img)
d.text((40 - bbox[0], 180), text, font=font, fill=0,
       direction="rtl", language="fa")
img = img.resize((img.width // 4, 60), Image.Resampling.LANCZOS)  # then crop/scale to 48 px
```

#### Style bank

Random font + random augmentation is not enough. Build a **style spec** from real data and sample from it:

- slant (shear), x-height, stroke width, word spacing, baseline curvature, line height, ink darkness/color, pen type, paper type.
- Estimate these from MPHD/DastKhat lines (e.g., stroke width from distance transform, slant from vertical projection/Hough, baseline from the bottom envelope).
- For each synthetic line, sample a style spec from the real distribution, then apply it consistently to the whole line. This is much more realistic than mixing unrelated fonts and transforms per word.
- Keep writer/style identity consistent within a line. Real lines are written by one hand; mixing fonts inside a line teaches the model to ignore style, which is the opposite of what you want.

#### Word-image collage

This is the highest-realism/lowest-cost strategy:

1. Build a bank of real/synthetic word crops: Taha (7,391 words, 400k synthetic-font images), MPHD word crops (~75k real word instances), and any collected data.
2. Cluster crops by writer/style using metadata (MPHD writer IDs) or an image embedding + clustering (for Taha, which has no writer IDs).
3. Sample a cluster and a sequence of words from that cluster's vocabulary.
4. Normalize ink to alpha, scale to a consistent x-height, align baselines (exclude descenders), paste with realistic word spacing, add jitter.
5. For out-of-vocabulary words, render with a font and either (a) accept a style mismatch, or (b) apply a learned style transfer to the target cluster.
6. Add diacritics, punctuation, digits, and line-level degradation.

Limitations: the vocabulary is only ~7k words unless you expand it; words are isolated, so co-articulation across word boundaries is not modeled (Persian words are separated by spaces, so this is acceptable); pasted words can look “cut and paste” if baseline/spacing is not handled carefully.

#### Degradation and augmentation

Apply at the line level, after composing, at 48 px (or at high res then downsample):

**Geometric**
- rotation ±3–4°, shear ±8–12°, scale 0.92–1.08, perspective ±2%
- smooth elastic deformation (low-frequency control grid; keep joins connected)
- baseline drift/curvature (1–3 px), per-word vertical offset ±2 px
- horizontal word jitter, word spacing 0.15–0.4 em
- small crops/padding, scan edge cuts

**Stroke/ink**
- distance-transform-based width modulation (simulate pressure)
- morphological thinning/dilation, ink bleed (blur + threshold)
- ballpoint vs fountain pen vs pencil texture
- opacity/alpha variation, ink color (black, blue-black, brown, faded)
- occasional gaps/skipping (but do not remove dots)

**Paper/scan**
- real paper textures (blank scans, lined/grid/cream/yellowed/recycled)
- illumination gradients, shadows, folds, stains, bleed-through
- Gaussian/motion blur, sensor noise, salt-and-pepper, JPEG artifacts
- downscale-upscale to simulate low resolution
- scanner lines, dust, punch holes, edge shadows

**Label-preserving constraints**
- No horizontal/vertical flip.
- No occlusion or erasure that hides letters/dots.
- No over-blur that makes the text unreadable.
- Elastic deformation must be smooth and bounded; verify visually.
- If you omit diacritics, remove them from the label too. The image and label must match exactly.

#### Line/page composition

- Sample a line length distribution from real data. Most lines 3–10 words; include short (1–2 words) and long (up to 1600 px) tails.
- Target 48 px height with the ink occupying ~60–75% of the height; keep margins.
- Add 16 px blank right padding to match the model's training geometry.
- For detector training, compose full pages with 5–15 lines, known boxes, random margins/columns, and negative regions (doodles, stamps, margins).
- Render RTL with correct bidi for mixed Persian/English/numbers. The CTC target is visual order.

#### Labels and normalization

- Normalize NFC.
- Map unsupported Arabic variants to the model alphabet or skip the sample.
- Compute `visual = visual_label(logical_text, base=1)` for the CTC target.
- Store both logical and visual text in metadata for debugging.
- Round-trip check: shape the text, map glyphs back to clusters, and verify the normalized string matches the intended label. This catches shaping/font fallback bugs.
- Store provenance: font name/license, style spec, corpus source, augmentation seed, generator version. This is essential for debugging and license compliance.

#### Quality control

- **Visual grids**: sample 50–100 lines per font/style; review for clipping, tofu, broken joins, misplaced diacritics.
- **Coverage dashboard**: characters, bigrams, words, lengths, styles, ink/paper.
- **Blank/clipped detector**: reject images with too little ink, ink touching the border, or text height outside a range.
- **Duplicate detection**: perceptual hash; avoid memorizing a small set.
- **Realism classifier**: train a small CNN to distinguish real vs synthetic lines; report AUC. If AUC is ~1.0, the synthetic data is too easy to spot; increase style/degradation diversity. This is a useful metric, not a training objective.
- **Label correctness**: human-review a random sample; use a strong OCR/HTR model only as a sanity check, not as ground truth.
- **Font holdout**: train on N−1 fonts, test on the held-out font. If CER explodes, the model is overfitting to font shapes; add more fonts/warping.
- **Writer holdout**: the only metric that matters for real deployment.

#### Storage and throughput

- On-the-fly generation in DataLoader workers is attractive (infinite data, no disk), but CPU rendering can bottleneck training. Measure: Pillow/Raqm can render a simple line in ~1–5 ms; 8–16 workers give ~2,000–8,000 lines/s.
- For large datasets, pre-generate **WebDataset tar shards** (10k samples/shard) with PNG/JPEG + JSON. 1M lines at 48×512 grayscale is roughly 10–30 GB depending on compression.
- Cache common words (top 10k) as rendered images at multiple styles; compose lines from the cache; render only OOV words. This can be 5–10× faster.
- Use deterministic per-sample seeds; store them. Reproducibility is worth the small metadata cost.

### 2.4 Four generation strategies (and when to use them)

| Strategy | Realism | Vocabulary | Cost | Main risk | Recommendation |
|---|---|---|---|---|---|
| **S0: real only** | highest | tiny | low | overfits 5k lines | Baseline; always the validation truth |
| **S1: font render + aug** | medium | unlimited | low | font artifacts, style collapse | **Start here**; 20–50 fonts, strong aug, style bank |
| **S2: word-image collage + font OOV** | high for seen words | ~7k + OOV | medium | cut-and-paste look, limited vocab | **Add in week 2–3**; cluster by writer/style |
| **S3: learned style transfer / online trajectories** | highest potential | unlimited | high (GPU/research) | content preservation, training instability | Pilot after S1/S2; use for 5–20% of data, not all |

**Recommended first recipe**

- 35% real HTR lines (MPHD/DastKhat/MR3z4-derived), oversampled.
- 30% font-rendered lines (S1), style-bank conditioned.
- 20% word-image collage (S2).
- 10% print replay (v9's domain) to avoid catastrophic forgetting.
- 5% learned/online (S3) once available.

Adjust by measured CER, not by intuition. Keep a fixed real validation set and a print regression set.

### 2.5 Training recipe

#### Stage 0 — baseline (day 1–2)
- Evaluate v9 zero-shot on MPHD test (writer-disjoint) and DastKhat test. Expect a high CER; record it.
- Evaluate on a print regression set (Arshasb/IDPL/scanned books subset) to establish the “don't break print” baseline.
- Profile the fine-tune script: GPU utilization, CTC time, data time.

#### Stage 1 — real fine-tune (week 1–2)
- Start from `pytorch/v9.safetensors`.
- Train on MPHD train + DastKhat train (writer-disjoint), with moderate augmentation.
- Lower LR than a print fine-tune: `1e-4` to `3e-4`, cosine schedule with warmup, AdamW, grad clip 1.0.
- Keep BN trainable; consider separate BN running stats for print vs handwriting later.
- Validate on MPHD val; keep the best by CER. Do not touch test until the end.

#### Stage 2 — add synthetic (week 2–4)
- Add S1 + S2 data with the mixture above.
- Curriculum: easy/clean → medium paper/ink → hard blur/noise. Avoid 100% hard samples.
- Monitor real val CER and print regression every epoch; if print CER degrades, increase print replay or use an adapter.

#### Stage 3 — self-training / active learning (week 4–6)
- Run the model on unlabeled real handwriting pages (e.g., MR3z4 train images, your own scans).
- Keep pseudo-labels only above a confidence threshold; use consistency under augmentation (FixMatch-style) or an ensemble.
- Rank uncertain lines by entropy/confidence; send the top-N to human review. This is the cheapest way to add high-quality real data.
- Re-train with the reviewed data; repeat.

#### Anti-forgetting options
- **Print replay**: 5–10% printed lines in every batch.
- **Domain-specific BatchNorm**: keep separate BN running statistics for print and handwriting; choose at inference by a domain flag. Cheap and effective.
- **LoRA/adapter**: train small adapters on the transformer/linear layers for handwriting, keep the base weights for print; merge or switch at inference. The model is small, so full fine-tune may also work; test both.
- **Two models**: a print model and a handwriting model, selected by a page classifier. Simpler and safer than one model if the domains are very different.

#### Trainer changes (important)
The existing `finetune.py` should be replaced or extended:

- Move CTC to GPU on CUDA. PyTorch `nn.CTCLoss` uses cuDNN for CUDA/FP32; the original CPU fallback is needed for MPS (Apple), not for CUDA. Branch by device: CUDA→GPU CTC, MPS/CPU→CPU CTC. If a backend fails, use `torchaudio.functional.ctc_loss` or a Warp-CTC/Flashlight implementation. Do not do a GPU→CPU copy per batch on CUDA.
- Mixed precision: BF16 (preferred) or FP16 with loss scaling.
- `torch.compile`, `channels_last`, fused AdamW, cudnn benchmark.
- DataLoader with workers, pin memory, persistent workers; or on-the-fly rendering in workers.
- Gradient accumulation for effective batch size; dynamic padding by width bucket.
- LR scheduler (cosine + warmup), early stopping with patience, best checkpoint by CER.
- Validation: CER + WER, per-writer distribution, print regression.
- Export: ONNX with fixed width buckets and dynamic batch; test with ORT; quantize separately.
- Logging: TensorBoard/W&B, sample predictions, confusion matrix, character coverage.

### 2.6 Evaluation protocol

**Splits**
- MPHD official writer-level split: 3,515 train / 767 val / 739 test. Use test once.
- DastKhat official participant split (verify writer-disjoint).
- MR3z4 page-level split; GT is noisy, so use it as a secondary/self-training set, not the primary benchmark.
- Your own collected data: split by writer, not by sample.

**Metrics**
- CER (with and without spaces), WER, sequence accuracy.
- Per-writer CER: mean, median, p90, worst 10 writers.
- Per-character confusion: dots, ZWNJ, diacritics, digits, rare letters.
- Print regression: Arshasb/IDPL/scanned subset; reject a model that degrades print by more than a small threshold (e.g., +0.2% CER).
- OOV word CER: words never seen in training.
- Font holdout CER: held-out font.
- Synthetic-only vs real+synthetic ablation; data-scaling curve (10k, 100k, 1M).
- Realism classifier AUC; visual human review.

**Acceptance gates (suggested)**
- Real writer-disjoint CER improves by ≥30% relative to v9 zero-shot in stage 1; ≥50% after synthetic.
- No print regression beyond +0.2% CER.
- OOV CER within ~1.5× of in-vocabulary CER (otherwise the model memorized words, not glyphs).
- Human review: ≥95% of generated samples legible and correctly labeled.

### 2.7 Line segmentation (the other half of handwriting OCR)

The reader is line-level. Real handwriting pages need a line detector, and the existing `book/lines.onnx` is a print-trained PP-OCRv5 DBNet. Test it zero-shot on MPHD full forms and MR3z4 pages first; do not assume it transfers.

If it is insufficient:
- **Fine-tune a lightweight DBNet/FCENet** on composed pages with exact line boxes (your synthetic composer knows them), MPHD full forms (line images + layout), and MR3z4 pages (group word boxes into lines by baseline).
- **Diacritics and descenders**: expand line boxes vertically; attach dots/marks to the nearest baseline; never cut a diacritic off. Use a baseline estimator (projection/connected components) rather than raw bounding boxes.
- **Touching lines**: generate overlapping/touching lines in synthetic pages; train with them. For inference, use seam carving or a query-based detector if projection fails.
- **Reading order**: RTL, columns, lists, margin notes, arrows. The book reading-order rules are not sufficient for notes; build a separate “notes” layout policy.
- **Metrics**: line detection recall/IoU, plus end-to-end page CER (a perfect reader on bad crops is useless).

Run this in parallel with the line-level HTR work; it should not block the first handwriting reader.

### 2.8 Legal and ethical risks

- **MPHD is CC BY-NC-ND 4.0**: non-commercial, no derivatives. Training a model may be considered a derivative or not; this is legally ambiguous. Using MPHD word crops to build a redistributed “word collage” dataset is even more clearly a derivative use — avoid it unless you have permission. If the product is commercial, do not use MPHD without permission. Use DastKhat (MIT/CC-BY), your own collection, and permissive synthetic fonts for the commercial path.
- **MR3z4 is CC BY-NC-SA 4.0**: non-commercial, share-alike. Its GT is explicitly noisy; human review is required.
- **Reza2kn pages** are CC BY-SA 3.0 + GFDL, but the upstream Kaggle word images have their own terms; verify before redistributing.
- **Fonts**: use OFL fonts where possible; keep the license files. “Free for personal use” fonts are not safe for a commercial product. Generated images from OFL fonts are generally usable, but attribution requirements still apply.
- **Text corpora**: Wikipedia is CC BY-SA; attribute. Classical texts may be public domain, but the digitization/site terms may not be. Do not assume “available online” = “free to use.”
- **Privacy**: handwriting is biometric-adjacent. Collect consent, anonymize writer IDs, and do not release raw personal samples.
- **Bias**: balance age, gender, handedness, education, pen/paper, and writing speed. Report per-group CER.

### 2.9 Six-week execution plan (Track A)

| Week | Deliverable | Gate |
|---|---|---|
| 1 | Data audit; MPHD/DastKhat loaders; baseline CER; renderer PoC; font coverage check | v9 zero-shot CER recorded; 10 fonts render correctly |
| 2 | S1 generator v1 (20–50 fonts, style bank, 20+ augmentations); 100k lines; fine-tune stage 1 | Real val CER improves; visual QC passes |
| 3 | S2 word-collage; 300k mixed lines; train stage 2; print replay | Print regression < +0.2%; real CER improves further |
| 4 | QC dashboard; font holdout; OOV test; tune mixture | OOV/font-holdout gaps understood |
| 5 | Self-training on unlabeled real pages; active-learning sample | Pseudo-label precision high; CER improves |
| 6 | Final train, ONNX export, full benchmark; report | Test CER, print regression, speed baseline |

#### First 7 days (concrete)

| Day | Do | Success check |
|---|---|---|
| 1 | Clone repo; install train deps; evaluate v9 on MPHD/DastKhat test; record zero-shot CER | Baseline numbers + per-writer distribution |
| 2 | Render 10 fonts (OFL) with Pillow/Raqm; check shaping, ZWNJ, dots, diacritics, tofu | Visual grid passes; labels round-trip |
| 3 | Generate 10k clean lines; overfit 100 lines with the trainer | CER on those 100 lines → near 0 (pipeline is correct) |
| 4 | Fine-tune stage 1 on MPHD train (writer-disjoint); validate on MPHD val | Real CER improves vs zero-shot |
| 5 | Add 100k synthetic lines + print replay; train stage 2 | Real CER improves; print CER regression < +0.2% |
| 6 | Benchmark reader on CPU/GPU; add width buckets, vectorized decode | 2–5× reader speed; decode no longer hot |
| 7 | Write a short report: CER, speed, failure cases, next bets | Go/no-go on S2/S3 and TensorRT |

**Debugging checklist**
- Overfit a tiny set first. If the model cannot reach ~0 CER on 100 lines, the bug is in labels, bidi/visual order, preprocessing, or the CTC target lengths.
- Run v9 on a clean rendered Naskh line. If it reads it correctly, the rendering/label pipeline is consistent; if not, check visual order and 48 px geometry.
- Check `len(visual) + 1 <= ceil(width/4)` for every synthetic line; otherwise the CTC target cannot align.
- Check font cmap coverage for every character; reject tofu/fallback.
- Check that the image and label use the same diacritics (if you remove marks from the image, remove them from the label).

---

## 3. Track B — making it fly

### 3.1 Where the time actually goes

For a full book page, the reader is only one stage. Instrument first:

1. PDF rasterization (PyMuPDF/poppler)
2. page preprocessing / grayscale / deskew
3. line detection (PP-OCRv5 mobile DBNet)
4. layout regions (RT-DETRv2 / Heron)
5. reader (CNN + Transformer + CTC)
6. table/couplet/English models (conditional)
7. postprocessing, reading order, EPUB/PDF writing

On a clean page, **line detection and layout can dominate**; on a batch of line crops, the reader dominates. Do not optimize the reader before measuring the pipeline.

### 3.2 Baseline benchmark harness

Create `bench/` with:

- `bench_reader.py`: fixed line set, batch 1 and batched, all provider/quantization variants; report p50/p95 latency, lines/s, CER vs FP32.
- `bench_e2e.py`: 20–50 PDFs/pages; per-stage timers; pages/s, lines/s.
- `profile_ort.py`: ORT profiler + `nsys`/`ncu` commands.
- `make_lines.py`: synthetic lines at widths 128–1600 for shape/throughput tests.
- `report.md`: tables, hardware, driver/CUDA/ORT versions.

Rules: warm up ≥10 iterations; run ≥100 iterations; pin clocks; monitor power/thermal; compare outputs to FP32 on the same 500 lines.

### 3.3 Optimization ladder

| Level | Change | Expected gain | Risk / note |
|---|---|---|---|
| **L0** | Correct provider setup, graph optimization, thread settings, no CPU fallback | 2–10× vs CPU if GPU was unused | Verify `session.get_providers()`; install matching `onnxruntime-gpu` |
| **L1** | Width buckets + large batches + vectorized CTC decode + IOBinding | 2–5× reader; 10–50× decode | Biggest easy win; no accuracy change |
| **L2** | TensorRT EP, FP16, engine/timing cache, CUDA graphs | 1.5–3× vs CUDA EP | FP16 must pass CER; dynamic shapes hurt |
| **L3** | INT8 PTQ/QAT, per-channel, sensitive-op exclusions | 1.5–3× more; 4× smaller | Calibrate on real lines; validate CER |
| **L4** | GPU preprocessing + GPU decode + C++/Rust service | 2–10× end-to-end | Engineering effort; profile first |
| **L5** | Custom kernels (preprocess, CTC, fused stem/attention) | 1.2–2× on hot ops | Only after Nsight proves a bottleneck |
| **L6** | Distilled/optimized architecture (stem, layers, width stride) | 2–3× | Retraining; accuracy risk |

#### L0 — provider setup

Install notes: `onnxruntime-gpu` includes the CUDA EP, but the TensorRT EP also needs NVIDIA TensorRT (and matching CUDA/cuDNN) installed and on `LD_LIBRARY_PATH`. Pin versions; mismatched TensorRT/CUDA is the most common “it silently fell back to CPU” cause. Start with CUDA EP to validate, then add TensorRT.

```python
import onnxruntime as ort

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
so.intra_op_num_threads = 1          # for GPU; let the GPU queue work
so.inter_op_num_threads = 1

providers = [
    ("TensorrtExecutionProvider", {
        "device_id": 0,
        "trt_fp16_enable": True,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": "trt_cache",
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": "trt_cache",
        "trt_cuda_graph_enable": True,
        "trt_builder_optimization_level": 5,
        "trt_max_workspace_size": 2 * 1024**3,
        # use fixed buckets or explicit profiles; see L2
    }),
    ("CUDAExecutionProvider", {
        "device_id": 0,
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_algo_search": "EXHAUSTIVE",
        "cudnn_conv_use_max_workspace": "1",
        "do_copy_in_default_stream": "1",
    }),
]
session = ort.InferenceSession("v9.onnx", so, providers=providers)
print(session.get_providers())  # must show TensorRT/CUDA, not CPU first
```

#### L1 — batching, buckets, decode

- **Width buckets**: 128, 192, 256, 384, 512, 768, 1024, 1280, 1600. Pad each line to the smallest bucket ≥ width+16; batch same-bucket lines.
- **Batch size**: tune by total pixels; e.g., 32–128 lines at 512 px, 8–16 at 1600 px. Larger batches improve GPU utilization but increase latency; choose per use case.
- **Vectorized CTC decode**: replace the per-timestep Python loop:

```python
best = logprobs.argmax(-1)                 # [B, T]
for r in range(B):
    seq = best[r, :lengths[r]]
    changes = np.flatnonzero(np.diff(seq) != 0) + 1
    # take seq at [0] + changes, drop blank (0), map to alphabet
```

- **Compact outputs**: export the model with `ArgMax` + `ReduceMax` (or add a tiny post-head) so the GPU returns token IDs and max probabilities, not `[T, 182]` log-probs. For T=400, that is ~291 KB/line vs ~3 KB/line; at 1,000 lines it is ~291 MB vs ~3 MB of D2H traffic.
- **IOBinding**: bind GPU buffers; avoid H2D/D2H per batch. If using Python, `session.io_binding()` and `OrtValue.ortvalue_from_numpy(..., "cuda")`.
- **No Python per-line loops** in the hot path; process a batch at a time.

#### L2 — TensorRT

- Export ONNX with dynamic batch and width, but build **static engines per bucket** for maximum speed. A dispatcher maps `(batch_bucket, width_bucket)` to an engine.
- Use `trt_fp16_enable=True`; check `trt_dump_subgraphs=True` for fallbacks.
- Use `trt_cuda_graph_enable=True` with fixed shapes/addresses. CUDA graphs remove launch overhead, which matters for a small model.
- Cache engines and timing caches; build offline or on first run.
- If TensorRT does not support an op, it falls back to CUDA/CPU; inspect the partition. LayerNorm can be forced to FP32 with `trt_layer_norm_fp32_fallback` if FP16 changes outputs.
- For dynamic batch, either pad to fixed batch buckets (1, 8, 32, 64) or capture one graph per bucket.

#### L3 — quantization

- **FP16 first**: usually safe, 1.5–2×; validate CER.
- **INT8 PTQ**: `quantize_static` with QDQ, per-channel, entropy calibration on 500–2,000 real lines (handwriting + print). Exclude sensitive ops (LayerNorm, Softmax, final head) if CER degrades.
- **QAT** if PTQ loses too much: fake-quant during fine-tuning, then export.
- For CPU, test dynamic INT8; small models can be slower due to quantize/dequantize overhead. Measure, don't assume.
- For mobile, INT8 is also a size/memory win (~6 MB vs 23 MB), which matters more than raw FLOPs.

#### L4 — GPU preprocessing and fused decode

- Move page→line crops, grayscale, resize, contrast normalization to GPU:
  - NVIDIA DALI for decode/resize/normalize, with external-source boxes.
  - `cv2.cuda` for resize/normalize (watch Python/context overhead).
  - Custom CUDA kernel: page bitmap + line boxes → batch tensor (48×W), fused bilinear resize + normalize. This is a good custom-kernel candidate.
  - PyTorch GPU ops + DLPack/IOBinding to TRT.
- Fuse CTC decode on GPU (argmax + run-length encoding) and transfer compact results.
- Overlap detection and recognition on separate CUDA streams; pipeline pages.

#### L5 — custom kernels (only after profiling)

Likely candidates, in order:
1. Page→line preprocessing kernel.
2. CTC greedy decode kernel.
3. Fused stem conv+BN+GELU (if TRT does not fuse).
4. Fused attention for long lines (T≈400, d=256; TRT may already fuse).

Use Triton for prototyping, CUTLASS for production. But for a 5.6 M model, TRT + CUDA graphs + batching usually gets most of the win; custom kernels are a last 10–30%, not the first 10×.

#### L6 — architecture/distillation

The stem is compute-heavy because the first convolutions run at 24×W and 12×W. Options:
- Depthwise-separable stem, more aggressive early stride, fewer channels.
- Predict every 8 px instead of 4 px (halves T; may hurt accuracy).
- Distill v9 into a smaller student on synthetic+real data (KL on logits + CTC loss).
- Keep v9 for accuracy, ship a “fast” student for mobile/throughput.

This is a separate model variant; do it after the data engine is stable.

### 3.4 Training speed (so you can iterate)

- GPU CTC; BF16; `torch.compile`; `channels_last`; fused AdamW; cudnn benchmark.
- DataLoader workers + on-the-fly rendering or pre-generated shards; pin memory.
- Batch by width; dynamic padding; gradient accumulation.
- Multi-GPU DDP if needed; 5.6 M model fits easily.
- Target: 1M lines/epoch in roughly 10–30 minutes on a modern GPU, depending on the data path; if data loading dominates, cache/collate smarter.

### 3.5 Device matrix

| Platform | Recommended path | Notes |
|---|---|---|
| **NVIDIA GPU** | TensorRT EP + FP16 + CUDA graphs + engine cache; fallback CUDA EP | Best throughput; validate FP16/INT8 CER |
| **Apple Silicon macOS** | Native Core ML `.mlpackage` (already shipped) or ORT CoreML EP | FP32 by default because FP16 changed outputs; test FP16 on your data; ANE prefers fixed shapes |
| **iOS** | Core ML / ORT Mobile + CoreML EP | Batch 1; fixed width buckets; memory limits |
| **Android** | ORT Mobile + XNNPACK; NNAPI or QNN (Qualcomm) | INT8; reduced-op build; thermal throttling; 2–4 threads |
| **Browser** | onnxruntime-web: WebGPU EP (FP16) or WASM SIMD + threads | WebGPU ~80–90% of native in good cases; cache/warm up; fallback WASM |
| **Windows** | DirectML EP (AMD/Intel/NVIDIA) or CUDA/TensorRT for NVIDIA | DirectML is the portable path |
| **x86 CPU** | XNNPACK/oneDNN; OpenVINO for Intel; INT8 | Thread affinity; avoid oversubscription |
| **ARM server** | XNNPACK/ACL; INT8 | NEON; memory bandwidth matters |

### 3.6 Serving / offline architecture

- **Offline book conversion**: page producer → detector → reader batcher → writer. Use multiprocessing for CPU stages, one GPU process for the reader; overlap stages with queues.
- **Online API**: Triton Inference Server (TensorRT backend, dynamic batching) or a custom C++/Rust service with a batch scheduler. Python + FastAPI is fine for low QPS, but the GIL and per-request overhead hurt at high QPS.
- **Model repository**: `reader_fp32.onnx`, `reader_fp16.onnx`, `reader_int8.onnx`, and per-bucket TRT engines; select by device/autotune.
- **Autotune**: run a short benchmark on the target device at startup/first run, choose EP/batch/quantization, cache the result.

### 3.7 Targets and acceptance

| Metric | Baseline | Target |
|---|---|---|
| Reader, CPU (M4) | ~50 lines/s | 100–300 lines/s (XNNPACK/INT8/batch) |
| Reader, RTX 4090, FP16 + TRT + batch | measure | 2,000–10,000 lines/s |
| Single-line latency, GPU | measure | 1–5 ms |
| End-to-end clean print | measure | 20–100 pages/s |
| End-to-end complex/handwriting | measure | 5–20 pages/s |
| Print CER regression | 0 | ≤ +0.2% |
| Handwriting CER | v9 zero-shot baseline | ≥ 50% relative improvement |

### 3.8 Performance risks

- **GPU underutilization**: a small model with batch 1 is launch-bound; use batching/CUDA graphs. `nvidia-smi` utilization is not enough; use Nsight.
- **FP16 accuracy**: OCR is sensitive; validate CER, not just runtime. Keep sensitive ops FP32.
- **TensorRT fallbacks**: check subgraphs; an unsupported op can silently kill performance.
- **Dynamic shapes**: TRT profiles with many widths can cause recompilation/slow kernels; use static buckets.
- **Detector dominance**: optimize detection/layout too; the reader may already be fast enough.
- **Thermal throttling** on mobile/laptops: benchmark sustained, not burst.
- **Browser memory/compilation**: WebGPU shader compilation and model size; quantize and cache.

---

## 4. Combined roadmap

| Phase | Weeks | Track A | Track B | Gate |
|---|---|---|---|---|
| **0. Baseline** | 1 | Data audit, loaders, v9 zero-shot CER, renderer PoC | Pipeline profiling, benchmark harness | Baselines recorded |
| **1. Data v1** | 2–3 | S1 font synth + style bank + aug; 100–300k lines; fine-tune | L0–L1: GPU EP, batching, vectorized decode | Real CER improves; reader 2–5× faster |
| **2. Data v2** | 4–5 | S2 word collage; mixed training; print replay; self-training | L2–L3: TensorRT FP16, CUDA graphs, INT8 experiments | Print regression < +0.2%; 5–10× reader |
| **3. Realism** | 6–8 | S3 diffusion/online pilot; active learning; hard cases | L4: GPU preprocessing, compact decode, service | CER plateau broken; end-to-end 2–5× |
| **4. Devices** | 9–12 | Final data/model freeze; per-device validation | CoreML/NNAPI/QNN/WebGPU ports; quantization; packaging | Accuracy/speed targets per device |
| **5. Flywheel** | ongoing | Collect real data, review uncertain samples, retrain | Autotune, monitor, regress | Continuous improvement |

---

## 5. Concrete repository changes

```
ketab-ocr/
  synth/
    corpus.py        # word lists, Wikipedia, normalization, morphology
    lexicon.py       # dedupe, frequency, coverage, OOV splits
    shape.py         # Raqm/HarfBuzz shaping, bidi, visual labels
    style.py         # StyleSpec from real lines; font/style bank
    render.py        # high-res render, glyph/word warping, SDF thickness
    paper.py         # paper textures, illumination, stains, folds
    degrade.py       # blur/noise/JPEG/scanner/geometric aug
    compose.py       # word collage, line/page composition, boxes
    dataset.py       # PyTorch Dataset, WebDataset shards, labels.tsv
    qc.py            # coverage, duplicates, realism classifier, grids
    cli.py           # generate / audit / export commands
  train/
    finetune_htr.py  # GPU CTC, bf16, compile, schedule, val CER/WER
    mix.py           # domain sampling weights
    export.py        # ONNX buckets, quantization
  bench/
    bench_reader.py
    bench_e2e.py
    profile_ort.py
    make_lines.py
  serve/
    batcher.py       # dynamic batching / width buckets
    trt_dispatch.py  # engine pool per bucket
```

Suggested APIs:

```python
# synth
gen = LineGenerator(fonts=..., corpus=..., styles=..., augment=...)
sample = gen.sample(seed=123)   # image (48xW float32), logical, visual, meta
```

```python
# training mixture
batch = sample_domains({
    "real_htr": 0.35,
    "font_synth": 0.30,
    "word_collage": 0.20,
    "print_replay": 0.10,
    "learned_style": 0.05,
})
```

---

## 6. Decisions needed from you

1. **Commercial or research?** This determines whether MPHD/MR3z4 can be used at all. If commercial, plan on DastKhat + your own collection + OFL fonts; get legal review.
2. **Target hardware**: which GPU (RTX model/VRAM), Apple devices, Android/iOS/browser? The optimization priorities differ.
3. **Accuracy vs speed**: what CER is acceptable for handwriting? What lines/s or pages/s is “super fast”?
4. **Data collection**: can you collect new handwriting via a canvas app? If yes, prioritize online strokes + writer metadata; it changes the long-term strategy.
5. **Print preservation**: must the same model keep v9 print accuracy, or can you ship a separate handwriting model?
6. **Timeline**: 6-week MVP vs 3-month production.

---

## 7. Key recommendations (one page)

1. **Build the synthetic engine around real style, not just fonts.** Font rendering gives vocabulary; word-image collage and style specs give realism; online trajectories/diffusion give the long-term ceiling.
2. **Use MPHD/DastKhat as the truth set, never as a minor mix.** Writer-disjoint validation is the only reliable signal.
3. **Start with S1 + S2, not S3.** Get a 30–50% CER improvement first; then invest in diffusion/online generation.
4. **Fix the trainer before scaling data.** GPU CTC, bf16, `torch.compile`, width buckets, real validation. The current CPU CTC path is a bottleneck.
5. **For speed, batch and bucket before writing kernels.** TensorRT FP16 + CUDA graphs + compact decode + GPU preprocessing will get most of the win.
6. **Measure end-to-end.** The detector/layout/preprocessing may dominate; optimizing only the reader can be disappointing.
7. **Validate FP16/INT8 by CER.** The HF team's own FP16 test changed 13/200 lines; OCR accuracy is sensitive.
8. **Keep print replay and a print regression gate.** Synthetic handwriting can silently destroy print accuracy.
9. **Instrument, then optimize.** Nsight/ORT profiler first; custom CUDA last.
10. **Respect licenses.** MPHD is NC-ND; MR3z4 is NC-SA; fonts and corpora have terms. The cheapest dataset can be the most expensive mistake.

---

## 8. Sources

**Ketab OCR**
- GitHub: https://github.com/iw4p/ketab-ocr
- Model: https://huggingface.co/iw4p/ketab-ocr
- Fine-tune: `train/finetune.py`
- Core ML note (FP16 changed 13/200 lines): HF model card, “Core ML (Apple)” section.

**Handwriting data**
- MPHD: https://github.com/jampour/MPHD · https://zenodo.org/records/23557640 · https://data.mendeley.com/datasets/2fcw6cd9gd
- DastKhat: https://github.com/AmirRezaFarahmand/DastKhat · https://huggingface.co/datasets/MrFarahmand/DastKhat
- MR3z4: https://huggingface.co/datasets/MR3z4/persian-handwriting-ocr
- Taha Gorji: https://www.kaggle.com/datasets/tahagorji/persian-word-handwritten-dataset
- Reza2kn pages: https://huggingface.co/datasets/Reza2kn/persian-handwriting-pages-369k · https://huggingface.co/datasets/Reza2kn/persian-handwriting-pages-3.69m
- saeid1999: https://huggingface.co/datasets/saeid1999/fa-en-ar-handwritten-ocr-v1
- POH-Db: https://github.com/SLTLabAUT/POH-Db
- Persian Pixel: https://arxiv.org/abs/2607.20385 · https://huggingface.co/datasets/Omarrran/Persian_Pixel
- Printed 3.5M: https://huggingface.co/datasets/Reza2kn/persian-printed-ocr-3.5m

**Handwriting generation**
- One-DM: https://arxiv.org/abs/2409.04004 · https://github.com/dailenson/One-DM
- Arabic-One-DM: https://github.com/7abushahla/Arabic-One-DM
- DiffusionPen: https://arxiv.org/abs/2409.06065 · https://github.com/koninik/DiffusionPen
- DiffBrush (line-level): ICCV 2025 paper
- SynthOCR-Gen: https://arxiv.org/abs/2601.16113

**Word lists / corpus**
- https://github.com/shahind/Persian-Words-Database
- https://github.com/masterking32/persian-wordlist
- https://github.com/jadijadi/persianwords
- Persian Wikipedia: https://huggingface.co/datasets/wikimedia/wikipedia

**Fonts**
- https://github.com/alr-rashidi/Awesome-Persian-Fonts
- https://github.com/Open-Typography-Foundation/Persian-Urdu-Nastaliq-Fonts-Archive
- https://github.com/dastyar-io/dastkhat-font
- Google Fonts: Aref Ruqaa, Gulzar, Noto Nastaliq Urdu (OFL)

**Runtime / performance**
- ORT TensorRT EP: https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html
- ORT CUDA EP: https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
- ORT CoreML EP: https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html
- ORT WebGPU EP: https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html
- ORT quantization: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- ONNX Runtime Web: https://onnxruntime.ai/docs/tutorials/web/
