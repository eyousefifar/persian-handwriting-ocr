# Actual Persian handwriting + generalization plan

The hard limit is not “we have no handwriting images” anymore: we now have **POH-Db**, 9,308 real online writepads from 869 writers, rendered into **47,424 real human line images**. This document is about turning that into **arbitrary-text actual handwriting**, and about making the reader generalize instead of memorizing the datasets.

---

## 1. What “actual handwriting” can mean

There are four levels, from most real to most synthetic:

| Level | Source | Can write arbitrary text? | Realism |
|---|---|---|---|
| **A. Real samples** | MPHD, MR3z4, DastKhat, POH-Db | no, only their own text | actual human |
| **B. Real stroke recombination** | POH-Db word/line strokes | combinations of seen words | actual strokes, limited vocabulary |
| **C. Text-to-stroke model** | trained on POH-Db | **yes** | learned human stroke dynamics |
| **D. Style transfer / diffusion** | MPHD/MR3z4/POH offline images | yes | novel styles, content control is hard |

The practical route is **C for the long term, B for the short term, D as a quality upgrade**.

---

## 2. POH-Db is actual human handwriting

`scripts/render_poh.py` turns InkML strokes into offline lines:

- Writepads: `WordGroup` (one word per line), `WordGroup2/3` (2–3 words per line), `NumberGroup` (14 numeric lines).
- Each writepad has a known number of ground-truth lines.
- Strokes are in writing order; a dynamic program partitions them into that many contiguous groups, minimising vertical spread.
- Each group is rendered at 4× with variable-width strokes, resized to 48 px, and lightly degraded (paper, blur, noise, JPEG).
- Writer-disjoint split: **31,017 train / 7,172 val / 9,235 test**.

Fine-tuning on POH-Db improved the reader:

| Test | Before POH | After POH |
|---|---:|---:|
| POH-Db rendered | 26.51% | **20.08%** |
| MPHD | 9.38% | **9.22%** |
| DastKhat cropped | 23.90% | **23.70%** |
| MR3z4 lines | 13.32% | 13.41% |

This is the first genuinely **real-stroke** data in the training mix, and it improved both the online domain and the scanned domain.

---

## 3. How to generate arbitrary actual handwriting

### 3.1 Short term: POH word collage (B)

- Build a bank of POH word images with labels and writer IDs.
- For each line, choose one writer, sample 3–8 words from that writer’s vocabulary, align baselines, compose RTL, add paper/scan.
- Labels are exact; the strokes are actual human strokes.
- Limitation: vocabulary is limited to POH words; no novel words.

This is the quickest way to add **actual human line context** to training. It is analogous to the MR3z4 word collage, but with real online strokes.

### 3.2 Core: text-to-stroke model (C)

Train a model that maps **text → pen trajectory**, conditioned on a writer style.

**Data**

- POH-Db InkML: 9,308 writepads, 869 writers, stroke points `(x, y, pressure, time)`.
- Text writepads give sentence content; WordGroup gives isolated words; WordGroup2/3 give short phrases.
- Split by writer.

**Model**

- Text encoder: character embeddings + Transformer/BiLSTM; Persian characters, ZWNJ, digits.
- Style encoder: writer ID embedding or a few reference strokes.
- Decoder: autoregressive stroke model:
  - output `(Δx, Δy, pen-up/down, pressure)` per point;
  - mixture-density head (Graves-style) or a small diffusion head;
  - stop token.
- 8 GB is enough for a ~10–30 M parameter model at sequence lengths of a few hundred points.

**Training**

- Teacher forcing on real stroke sequences.
- Teacher-forcing + scheduled sampling; avoid exposure bias.
- Augment with affine transforms, resampling, stroke dropout, pressure jitter.
- Condition on writer; hold out writers to test style generalization.
- Loss: Gaussian mixture NLL or diffusion loss + pen state cross-entropy.

**Rendering**

- Render predicted strokes with variable width from pressure/velocity.
- Add paper, ink, scan artifacts.
- Crop to 48 px line height; labels are exact.

**Why this is the right long-term answer**

- It produces **actual-looking human stroke dynamics**, not font outlines.
- It can write **arbitrary text**, including OOV words.
- It can imitate a writer from a few reference strokes (style encoder).
- It is the only route that gives both content freedom and human-like pen motion without new human data.

**Risks**

- Persian cursive joins and dots are hard; character-level models may produce broken joins.
- POH-Db has 47k lines; a stroke model needs careful regularization.
- Content fidelity must be checked with the HTR model; reject bad samples.

### 3.3 Hybrid: font content + POH style transfer

Instead of generating strokes from text directly:

1. Render the target text with a font (correct shaping).
2. Extract the glyph skeleton/centerlines.
3. Use a small model to convert the skeleton into POH-style strokes (slant, pressure, tremor, spacing).
4. Render with variable width.

This keeps Persian shaping correct while learning human stroke dynamics from POH. It is easier than text→stroke from scratch and can be trained as a supervised pair: font skeleton → POH stroke sequence for the same word/line.

### 3.4 Quality upgrade: diffusion/GAN on real offline images

Train a style-conditioned diffusion/GAN on MPHD/MR3z4/POH-rendered word images:

- content: font-rendered word image;
- style: reference word/line;
- output: handwriting image.

This is the One-DM/DiffusionPen route. It can generate novel styles, but content control is harder and 8 GB makes it slow. Use it for a curated style bank, not for millions of samples.

### 3.5 Fallback: procedural font skeleton + POH style statistics

If the learned generator is not ready:

- extract style statistics from POH writers: slant, stroke width, tremor, spacing, baseline, pressure profile;
- apply them to font skeletons with variable-width strokes;
- add paper/scan.

This is not actual human handwriting, but it is closer than plain font rendering and needs no training.

---

## 4. Generalization playbook

### 4.1 Data

- **Writer-disjoint splits everywhere.** MPHD by writer, MR3z4 by page, POH by writer, DastKhat by participant.
- **Style holdout:** train on N−1 writers, test on held-out writers; report mean/median/p90 CER.
- **Real mixture:** POH + MPHD + MR3z4 + DastKhat. Do not let synthetic exceed ~50% of effective samples.
- **Clean MR3z4:** human-review a subset; use `text_raw`; drop math/English/punctuation-only boxes.
- **Pseudo-label unlabeled data:** run the current reader on unlabeled handwriting pages (POH Text, MR3z4 pages, your own photos), keep high-confidence lines, human-review the uncertain ones. This is the cheapest way to add real data.
- **Hard-case mining:** sort real lines by CER/entropy; label the worst 1–2k; repeat.

### 4.2 Training

- **EMA of weights** — cheap, usually 0.2–0.5% CER.
- **Layer-wise LR** — lower LR for the stem, higher for the transformer/head; preserves low-level features.
- **Adapters/LoRA** — train small handwriting adapters while keeping print weights; ship print and handwriting separately.
- **Stronger augmentation** — elastic/perspective, ink/paper, stroke thickness, baseline drift; current trainer augmentation is light.
- **Curriculum** — clean real + easy synthetic first, then noisy/hard samples.
- **Domain-balanced batches** — sample real and synthetic per batch, not per epoch.
- **Distillation** — a larger teacher (ensemble or a VLM pseudo-labeler) can improve a small student.

### 4.3 Decoding

- **CTC beam search + character LM.** Train a character n-gram/KenLM on Persian text in **visual order** (the reader outputs visual order); decode with `pyctcdecode`/KenLM; convert back with `logical_from_visual`. This often fixes spacing/ZWNJ and common letter confusions.
- **Lexicon correction** — for words not in a 100k lexicon, try edit-distance-1 candidates; only accept high-frequency corrections.
- **Ensemble/TTA** — average logits from the final model and a second checkpoint, or small affine test-time augmentations; use for offline book conversion, not latency-critical paths.

### 4.4 Architecture experiments

- **Small BiLSTM/adapter** after the transformer (1 layer, 256 hidden) for sequence context.
- **Higher-resolution stem** or a parallel diacritics branch (handwriting dots are small).
- **Predict every 2 px** instead of 4 px (2× compute; better for dense handwriting).
- **Distil a faster student** for mobile/CPU after accuracy is settled.

Run each as a 2–3 epoch experiment from the current best; keep only if real writer-disjoint CER improves.

### 4.5 Evaluation that tells the truth

- MPHD writer-disjoint test.
- MR3z4 page-disjoint lines and words.
- DastKhat participant-disjoint (cropped).
- POH-Db writer-disjoint rendered test.
- **Unseen-style test:** hold out 50 MPHD writers and 10% of MR3z4 pages; never train on them.
- **OOV test:** words not in the training lexicon.
- **Font holdout:** synthetic fonts not used in training.
- Report CER/WER, per-writer p50/p90, and exact-line rate.

---

## 5. Concrete next experiments

1. **POH word collage** — 20k lines from real POH word crops; add to training; measure MPHD/MR3z4/POH.
2. **POH Text pages** — render multi-line Text writepads; train a page/line segmenter or use them for pseudo-labeling.
3. **EMA + layer-wise LR** — 3 epochs from `ketab-htr-v2`; keep if writer-disjoint CER improves.
4. **Beam search + character LM** — decode the existing model; no retraining; measure CER/WER on MPHD/MR3z4.
5. **Text-to-stroke prototype** — 10–20 M parameter model on POH WordGroup; evaluate content CER and style fidelity; render 1k words.
6. **Pseudo-label + active learning** — label the 1k worst real lines; retrain; repeat.

Expected: POH collage and beam search are the quickest wins; EMA/layer-wise LR are small; text-to-stroke is the long-term route to arbitrary actual handwriting.

---

## 6. Bottom line

- **Actual handwriting now exists in the pipeline:** POH-Db, 47k real online lines, improved POH CER 26.5 → 20.1 and also helped MPHD/DastKhat.
- **Arbitrary actual handwriting** needs a text-to-stroke model (or font-skeleton→POH stroke transfer). That is the creative hard-limit break.
- **Generalization** comes from writer-disjoint evaluation, real-data mixture, pseudo-labeling, stronger augmentation, and beam-search/LM decoding — not from more of the same font synthetic data.
