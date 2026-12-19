# Persian Handwriting Generator + HTR Data Engine

**Decisions locked in**

- You can use **MPHD** and **MR3z4** for this work (research/internal use; see license notes).
- GPU: **RTX 3080, 8 GB VRAM** (assumed laptop). This is the main compute constraint.
- Focus: **laptop first**. Mobile/browser ports are deferred.
- You cannot collect new labeled handwriting. **That is not a blocker for style learning**: labels are only needed for content supervision; unlabeled handwriting photos can be used as style references.
- Ship a **separate handwriting reader** from the print reader, or keep the print model untouched and add a handwriting adapter/model. For v1, separate is safer.
- Goal: learn Persian handwriting style, generate images of **arbitrary Persian text** in many styles, and use them to train a much better HTR model.

**Companion document:** `PLAN.md` covers the broader data/performance roadmap. This document is the focused “how” for the generative handwriting system.

---

## 0. The core idea

Do **not** train a model that memorizes words and draws them. Train a model that **disentangles content from style**:

```
text W ──► HarfBuzz/Raqm render ──► content image C (canonical font)
                                              │
reference image R ──► style encoder ──► style vector s
                                              │
                                    ┌─────────▼─────────┐
                                    │  Generator G(C,s) │
                                    └─────────┬─────────┘
                                              │
                                   handwriting image of W
```

- **Content** is rendered with a neutral font (Naskh). This handles Persian shaping, joins, ZWNJ, diacritics, bidi, and digits correctly. The generator does not have to learn Persian orthography from scratch.
- **Style** is learned from real handwriting: a writer embedding, a reference image, or a blend.
- Because content is rendered from text, **any word works** — including words never seen in training, rare characters, and long words. This is the key to “almost all possible words.”
- Because style is a vector, you can sample, interpolate, and mix styles. This is the key to “almost all possible handwritings” (more precisely: a broad, controllable style manifold).

This is a **style-transfer / handwriting-imitation** problem, not a word-classification problem.

---

## 1. Why this fits your constraints

| Constraint | Consequence |
|---|---|
| No new labeled handwriting | Use MPHD/MR3z4 for paired content; use **unlabeled photos only as style references**. Style learning does not need transcriptions. |
| 8 GB VRAM | Start with a compact conditional GAN at 64×256. Diffusion is a later quality upgrade, not the first model. |
| Laptop focus | Train/generate locally; HTR inference on CUDA/TensorRT later. Defer mobile/browser. |
| Print accuracy must survive | Train a separate handwriting HTR from v9; keep the print v9 untouched. Ship both. |
| “Almost all handwritings” | 500 MPHD writers + ~1,115 MR3z4 pages + unlabeled style references + font styles + style interpolation/mixup. Not literally all, but broad coverage. |

### What unlabeled photos are good for

Even without text, a handwriting photo gives you:

- stroke thickness, slant, spacing, baseline behavior, letter proportions, pen/ink style;
- a style reference for one-shot generation;
- extra diversity for the style encoder;
- negative/positive samples for a real-vs-generated discriminator.

You cannot use them for content supervision, but you do not need to. The content comes from the text renderer.

---

## 2. System architecture

```
┌────────────────────────────────────────────────────────────────────┐
│ 1. Content renderer                                                │
│    text → HarfBuzz/Raqm → canonical word image (64×256)            │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────────┐
│ 2. Style encoder                                                   │
│    reference word/line image → 256-d style vector                  │
│    (writer/page labels + unlabeled style references)               │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────────┐
│ 3. Generator                                                       │
│    U-Net / AdaIN: content image + style vector → handwriting image │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        ▼                      ▼                      ▼
  content OCR loss       style classifier       real/fake loss
  (frozen HTR)           (writer/page)          (PatchGAN)
                               │
┌──────────────────────────────▼─────────────────────────────────────┐
│ 4. Quality filter                                                  │
│    content CER, style confidence, realism, duplicate check         │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────────┐
│ 5. Line composer                                                   │
│    words in one style → baseline/spacing/jitter → 48 px line       │
│    + paper/ink/scan degradation                                    │
└──────────────────────────────┬─────────────────────────────────────┘
                               │
┌──────────────────────────────▼─────────────────────────────────────┐
│ 6. HTR training                                                    │
│    real lines + generated lines → fine-tune v9 → handwriting model │
└────────────────────────────────────────────────────────────────────┘
```

---

## 3. Data plan

### 3.1 Paired word data (content + real image + style label)

| Source | Unit | Size | Labels | Style label | Use |
|---|---|---:|---|---|---|
| **MR3z4** | word crop | 216,202 boxes / 1,115 pages | normalized word text (noisy, mixed Persian/English/math) | `page_id` (pseudo-writer) | Primary real paired word data |
| **MPHD** | line | 5,021 lines / 500 writers | clean line text | writer ID | Real line HTR + style references |
| **MPHD** | isolated chars | 45,000 | char labels | writer ID | Style/character pretraining; rare chars |
| **Font-rendered words** | word | unlimited | exact | font ID | Font-to-font pretraining (no license issue) |
| **Unlabeled handwriting photos** | word/line crop | unlimited | none | style encoder embedding | Style diversity only |

**MR3z4 filtering is essential.** It is mixed Persian/English/math and the GT is noisy.

Filter rules:

- Keep Persian-only text (or mostly Persian) for the first model; drop English/math/LaTeX.
- Length 1–25 characters; drop single punctuation and empty/whitespace.
- Box area and aspect ratio within plausible word ranges; clamp boxes to page bounds.
- Drop boxes that overlap heavily or contain table lines.
- Normalize: NFC, Arabic→Persian variants (`ي`→`ی`, `ك`→`ک`), keep ZWNJ, keep Persian digits.
- **Diacritics:** MR3z4 normalized labels with diacritics removed; MPHD may retain them. Match the label to the image. For the first model, either strip diacritics from both image/label or train a separate diacritics-on subset; do not mix a marked image with an unmarked label.
- Split by **page**, never by random word. Use the official train/val/test page split.
- Visually inspect 200 random crops before training; the dataset card explicitly warns about noisy GT.

**Line data from MR3z4:** group word boxes by page and y-coordinate (not necessarily `block/line`, which can be inconsistent). Sort words by x descending (RTL), join with spaces, and crop the union box with padding. This gives roughly 20k–30k line images for HTR. Skip form/table pages that do not form clean lines.

**MPHD words:** MPHD gives line images + line text, not word boxes. You do not need to segment every word for the first version:

- Use MR3z4 word crops for paired word training.
- Use MPHD **line images** as style references and for line-level HTR.
- Optionally segment MPHD lines by projection/gaps and match to whitespace-separated words; skip lines where the count does not match. Do this later, not first.

### 3.2 Font-to-font pretraining (the cheap, legal pretraining trick)

Before touching real handwriting, pretrain the generator to **restyle text**:

- Content: render each word with one neutral font (e.g., Vazirmatn or Noto Naskh Arabic).
- Target: render the same word with a random font from 30–50 OFL fonts, including Naskh, Nastaliq, Ruqaa, and handwriting-like faces.
- Style label: font ID.
- Generate 100k–300k word pairs.

This teaches the generator:

- to preserve Persian content and joins;
- to change stroke shape, slant, thickness, and spacing;
- to use a style vector;
- to produce sharp images under a GAN/diffusion loss.

Then fine-tune on real MR3z4 words. This is much cheaper than learning handwriting from 216k noisy words alone, and it avoids any Taha/Kaggle license question.

**Fonts to use (OFL or clearly licensed):**

- Neutral content: Vazirmatn, Noto Naskh Arabic, Sahel, Estedad.
- Handwriting-like / calligraphic targets: Gulzar, Noto Nastaliq Urdu, IranNastaliq (verify license), Aref Ruqaa, Mikhak, Tanha (verify license), plus other OFL faces from Awesome-Persian-Fonts.
- Keep content fonts **disjoint** from target fonts. If the content font is also a target style, the generator can cheat by copying it.
- Check each font's cmap for full Persian coverage before use. Reject tofu/fallback.
- Start with **Naskh/Tahriri everyday handwriting** (MPHD/MR3z4). Nastaliq/calligraphy has very different vertical stacking and slant; treat it as a separate domain or a small fraction, not the core model.

### 3.3 Style bank

Build a style bank from:

1. **MPHD writers** — 500 real styles, with demographics (age, gender, handedness, education).
2. **MR3z4 pages** — 1,115 page-level styles; pages are likely one writer each, but treat as pseudo-writers.
3. **Unlabeled handwriting photos** — crop lines/words automatically; no text needed; encode with the style encoder. Because these are out-of-distribution, first check that their style embeddings land near the labeled style manifold; otherwise use self-supervised contrastive fine-tuning or reject them. Do not assume every photo is a useful style. Later, once the HTR is decent, you can also **pseudo-label** confident crops and add them to HTR training with human review.
4. **Font styles** — Nastaliq/Ruqaa/Naskh extremes; useful for calligraphic robustness, but do not let them dominate everyday handwriting.
5. **Style interpolation/mixup** — convex combinations of writer embeddings; small Gaussian perturbations; style noise.

**Consistency rule:** one style per line. Generate all words in a line with the same style vector, then compose. Mixing styles inside a line is unrealistic and teaches the wrong invariance.

### 3.4 Splits and leakage

- Split by **writer** for MPHD (official 70/15/15).
- Split by **page** for MR3z4.
- For generator training, use train writers/pages only. Hold out 50 MPHD writers and 10% of MR3z4 pages for style-generalization tests.
- Never let a test writer’s reference image appear in generator training.
- Keep a **real-only** validation set fixed forever; every experiment is judged on it.

---

## 4. Model design

### 4.1 Baseline first: font renderer + style augmentation

Before training a generator, build the non-learned baseline:

- Render words/lines with 20–50 fonts.
- Apply style-bank parameters (slant, x-height, stroke width, spacing, baseline).
- Apply degradation (paper, ink, blur, noise, JPEG).
- Compose lines; fine-tune v9 on real + font synthetic.

This gives you:

- a working HTR baseline;
- a content-rendering pipeline you will reuse;
- a fallback if the learned generator is not ready;
- a way to validate labels/bidi/preprocessing (overfit 100 lines to near-zero CER).

The learned generator replaces/augments the font renderer later.

### 4.2 Generator v1: conditional GAN / style transfer (recommended first)

**Why GAN first on 8 GB:** fast training, fast inference, small memory, and good enough for OCR augmentation. Diffusion is a quality upgrade, not a prerequisite.

**Inputs**

- Content image `C`: 1×64×256 (grayscale, ink=1).
- Style vector `s`: 256-d from the style encoder, or a learned writer embedding.
- Noise `z`: 32–64-d (for variation while keeping style).

**Generator**

- U-Net encoder–decoder with skip connections.
- Content encoder: 4 down blocks (64→128→256→512), stride 2.
- Style injection: AdaIN/FiLM at each decoder block (scale/shift from `s`).
- Noise injection: concatenate `z` to the bottleneck or use a small MLP.
- Decoder: 4 up blocks with skip connections; output 1×64×256, sigmoid.
- Base channels 64; ~20–40M params. Fits 8 GB with batch 16–32 at 64×256.

**Discriminator**

- PatchGAN 70×70, conditional on the content image (concatenate `C` and generated/target).
- Projection discriminator for style: `D(x, C, s)`.
- Spectral normalization; hinge loss.

**Style encoder**

- ResNet18 or a small CNN; global pooling; 256-d embedding.
- Train with ArcFace/contrastive loss on writer/page IDs. With only ~10 MPHD lines per writer, a 500-way softmax alone can overfit; contrastive/triplet loss or font-ID pretraining is safer. Keep a held-out writer split.
- Input: a reference word/line image (same style); augment with affine/contrast/blur.
- For MPHD, line-level reference; for MR3z4, word-level reference.
- For unlabeled photos, use the encoder as a style reference; optionally fine-tune with self-supervised contrastive learning.

**Leakage and disentanglement rules (important)**

- The **style reference must not be the target image**. If the reference is the same word image, the generator can copy it and learn nothing.
- For font pretraining: render the **style reference word** in the target font, the **content word** in a neutral font, and the **target word** in the target font. Use a different word for the style reference than for the content/target.
- For real fine-tuning: use a **different word crop or a line crop from the same writer/page** as the style reference. Never use the exact target crop.
- Train the style encoder so it cannot identify the word/content: add a content-adversarial head or use instance normalization; otherwise the style vector leaks content and the generator copies instead of restyling.
- Sanity check: train a word classifier on the style vectors. If it predicts the word far above chance, the style vector is leaking content; fix the encoder before scaling.

**Losses**

| Loss | Purpose | Weight (start) |
|---|---|---:|
| Adversarial (hinge) | realism/sharpness | 1.0 |
| L1 / perceptual | content and layout preservation | 10.0 / 1.0 |
| Style classification / contrastive | match target writer/style | 1.0 |
| OCR CTC (frozen HTR) | ensure the generated image reads as the target text | 0.3–1.0 (warm up) |
| Diversity / mode-seeking | avoid collapsing to one style | 0.1 |
| R1 / gradient penalty | GAN stability | 1–10 (lazy) |

**Why OCR loss matters:** L1 alone can produce a blurry average of styles; the frozen HTR forces the strokes to remain legible and correctly ordered. Train the baseline HTR first, freeze it, and add this loss after a few epochs.

**Implementation cautions**

- The content render and the real word are not pixel-aligned: the writer’s spacing/width differs from the neutral font. A high L1 weight can blur the output. Prefer perceptual + OCR loss, and keep L1 moderate. Normalize both images to the same baseline and bounding box first.
- U-Net skip connections can make the generator copy the content font. If that happens, remove or gate the skips, or add a **font-classifier adversarial loss** so the output cannot be identified as the content font.
- If style starts changing the text, add a content/style adversarial split or reduce the style loss early. Warm up content first, then style, then OCR.
- If the generator produces one style regardless of `s`, check that the style vector is actually injected (AdaIN/FiLM) and that the style loss is not being dominated by the adversarial loss. Add a diversity loss and inspect style embeddings.

**Training schedule**

1. Pretrain on font-to-font pairs (100k–300k words) for 15–30 epochs.
2. Fine-tune on MR3z4 real words (~120k–180k after filtering) for 20–40 epochs.
3. Add OCR loss after epoch 5; increase weight gradually.
4. Validate visually every epoch; save the best by content CER + style confidence + realism.

**Hyperparameters (starting point)**

- Resolution: 64×256; long words 64×512.
- Batch: 16–32 (64×256), 8–16 (128×512).
- Optimizer: AdamW, G lr 2e-4, D lr 2e-4, betas (0.5, 0.999).
- AMP: FP16; `channels_last`; gradient checkpointing if OOM.
- EMA of generator weights; use EMA for generation.
- Augment target/reference with affine, contrast, blur, paper; keep content clean or lightly augmented.
- Content font randomization: 3–5 neutral fonts; prevents font leakage.

### 4.3 Generator v2: latent diffusion (quality upgrade)

Use this only if the GAN’s output is too blurry/unrealistic or the HTR utility plateaus.

**Options**

- **One-DM** (one-shot diffusion mimicker): content encoder + style encoder + latent diffusion U-Net; pretrained English checkpoint available; code MIT.
- **Arabic-One-DM**: direct adaptation to Arabic script, contextual forms, diacritics; code available; closest starting point.
- **DiffusionPen**: 5-shot style; strong style control.
- **DiffBrush**: full-line generation; later, if word composition is insufficient.
- **HiGAN+ / FW-GAN**: lighter GAN-based few-shot handwriting generation; a middle option if pix2pix is too weak but diffusion is too slow.

If you can obtain the One-DM or Arabic-One-DM U-Net weights, initialize from them and fine-tune on Persian. That is usually faster than training diffusion from scratch, even if the content/style encoders need replacement.

**8 GB reality**

- Freeze the SD1.5 VAE; train only the U-Net.
- Use 64×256 or 128×256 word images, not 512×512.
- Batch 4–8 with AMP and gradient checkpointing; accumulate gradients.
- Use a smaller U-Net (fewer channels/blocks) if needed.
- Expect days, not hours, for training; generation is slow (20–50 steps/word).
- Use diffusion for a **curated style bank** and **distillation data**, not for millions of words. Distill into the GAN/few-step model for bulk generation.

**Recommendation:** build the GAN first; keep the diffusion code as a stretch goal. If the GAN fails, adapting Arabic-One-DM is the next best route.

### 4.4 Content renderer

- Use **Pillow + Raqm** for speed, or **uharfbuzz + freetype-py** for glyph-level control.
- Render logical Persian text RTL with `direction="rtl", language="fa"`.
- Do not double-shape with `arabic_reshaper` when using Raqm.
- Handle mixed Persian/English/numbers with bidi; render each run in the correct direction.
- Check font cmap coverage; reject tofu/fallback.
- Render at 3–4× then downsample to 64×256 (or 128×512); this gives clean antialiasing.
- Fix the baseline in the canvas so words can be composed later.

**Canvas size and baseline**

- 64×256: baseline at y≈48; text height ≈40 px; ascenders/dots above, descenders below.
- 64×512 for long words.
- Target real word images are normalized to the same canvas/baseline: crop ink, resize height, place on the fixed baseline, pad width.
- This makes line composition trivial: place word canvases side by side at the same baseline, then trim/pad.

### 4.5 OCR guide (frozen HTR)

Train a baseline HTR before the generator is fully trained:

- Initialize from `pytorch/v9.safetensors`.
- Fine-tune on MPHD lines + MR3z4 word crops + composed MR3z4 lines.
- Use GPU CTC, AMP, width buckets, writer/page-disjoint validation.
- Freeze it and use it as the OCR loss for the generator.
- The same model is the evaluation baseline: generated data must improve its real CER.

If the baseline HTR is weak, the OCR loss is noisy. Warm up with content/adversarial losses first; add OCR loss when the baseline reaches a reasonable CER.

### 4.6 What the generator should output

- A grayscale/alpha word image at 64×256 (or 64×512).
- Optionally an ink-alpha channel so you can composite onto paper with realistic ink color.
- Metadata: target text, style ID/reference, content font, generator version, seed.
- Do **not** output SVG from the neural model. It is a raster generator. If you need SVG for display, embed the raster or vectorize the outline (potrace); true stroke-order SVG would require an online-stroke model, which you don’t have data for yet.

---

## 5. Training pipeline (step by step)

### Stage 0 — Data + baseline HTR (week 1)

1. Build MR3z4 word dataset: crop words from the page images using the `x,y,x2,y2` boxes, filter, normalize, split by page; save `words/{train,val,test}.tsv` with `image_path\ttext\tpage_id`.
2. Build MR3z4 line dataset by grouping word boxes by page/y; save line crops + labels.
3. Build MPHD line dataset from the official split; keep writer IDs.
4. Fine-tune v9 on real data:
   - MPHD train lines (3,515).
   - MR3z4 train words (~120k+ after filtering).
   - MR3z4 composed lines (~20k).
   - Optional DastKhat if allowed.
5. Evaluate on MPHD test (739 lines) and MR3z4 test pages. Record CER/WER.
6. Overfit 100 lines to near-zero CER to validate the pipeline.

**Gate:** a real handwriting HTR that is clearly better than v9 zero-shot. If this fails, fix data/labels/preprocessing before building the generator.

### Stage 1 — Content renderer + font-to-font pretraining (week 1–2)

1. Implement `render_word(text, font, canvas)` with Raqm/HarfBuzz.
2. Build 30–50 OFL fonts; check coverage.
3. Generate 100k–300k font-to-font pairs (neutral content → random target font).
4. Train the conditional GAN on these pairs.
5. Visually inspect 100 samples; check content preservation and style variety.

**Gate:** generated font images are sharp and readable; the style changes with the target font.

### Stage 2 — Style encoder + real fine-tune (week 2–3)

1. Train the style encoder on MPHD writer IDs + MR3z4 page IDs; ArcFace/contrastive.
2. Fine-tune the GAN on MR3z4 real words + MPHD style references.
3. Add the style loss; keep the content loss.
4. Generate 1,000 words from 20 styles; human review.
5. Measure content CER with the baseline HTR; reject bad samples.

**Gate:** generated words are readable, style-consistent, and visibly different across writers.

### Stage 3 — OCR-guided fine-tune (week 3–4)

1. Freeze the baseline HTR.
2. Add CTC loss on generated images (resize to 48 px height).
3. Fine-tune the GAN for 5–10 epochs; weight ramp 0.1→1.0.
4. Generate 10k words; measure content CER and style confidence.
5. Best-of-N: generate 4 candidates, pick the best by content CER + style confidence + realism.

**Gate:** content CER < 5% on generated words; human legibility > 95%.

### Stage 4 — Word bank + line composition (week 4–5)

1. Generate a word bank across the style space:
   - 500 MPHD writers + 1,115 MR3z4 pages + unlabeled style clusters.
   - 500–2,000 words per style; frequency-balanced lexicon; cover all characters.
2. Filter by content/style/realism; keep 70–90%. Do **not** keep only the easiest samples: retain a hard tail (blur, unusual style, long words) so the HTR learns robustness, not just clean generator output.
3. Compose lines:
   - one style per line;
   - 3–10 words;
   - **RTL layout: first logical word at the right edge, then proceed left**;
   - fixed baseline, 0.2–0.4 em word spacing, jitter;
   - line-level augmentation (paper, ink, blur, noise, JPEG, perspective).
4. Write labels in **visual order** for CTC (`visual_label(logical, base=1)`); store logical text too.
5. Generate 300k–1M lines.

**Gate:** line images look like plausible handwritten lines; labels match; no clipping.

### Stage 5 — HTR training with generated data (week 5–6)

1. Mix real lines (30–50%) + generated lines (50–70%) + print replay (5–10%).
2. Fine-tune the handwriting HTR; validate on real writer-disjoint data every epoch.
3. Ablate: real-only vs real+font vs real+GAN; measure CER/WER.
4. If print regression matters, keep the print model separate; do not overwrite v9.
5. Scale generated data only if the real CER improves.

**Gate:** ≥15–30% relative CER improvement over the real-only baseline (and a much larger gain over v9 zero-shot); no real-data regression; human review passes.

### Stage 6 — Quality upgrade / scale (week 6+)

- If the GAN plateaus, try diffusion v2 or distill a few-step diffusion model.
- Add unlabeled style references and style interpolation.
- Add hard cases: rare chars, ZWNJ, diacritics, digits, long words, messy notes.
- Build the canvas UI for interactive style sampling.
- Export the handwriting HTR to ONNX; keep print v9 separate.

---

## 6. Generating “almost all possible handwritings”

### Style sampling strategies

1. **Writer embedding**: sample one of 500 MPHD writers.
2. **Page embedding**: sample one of 1,115 MR3z4 pages.
3. **Reference image**: encode an unlabeled handwriting crop.
4. **Interpolation**: `s = λ s_i + (1−λ) s_j`; λ ∈ [0,1].
5. **Mixup**: 3–4 writers with random weights.
6. **Perturbation**: `s + ε`, small Gaussian noise; covers style variation.
7. **Font style**: sample Nastaliq/Ruqaa/Naskh for calligraphic extremes.
8. **Noise vector**: sample `z` per word; gives intra-writer variation.

### Guardrails

- Keep one style per line.
- Reject styles that are implausible: real/fake classifier, style confidence, human review.
- Do not let calligraphic/Nastaliq styles dominate everyday handwriting; weight them lower.
- Cover demographics: MPHD has age/gender/handedness/education; sample balanced.
- Measure diversity: pairwise style embedding distances; number of clusters; entropy.
- Hold out writers: test whether the generator can imitate an unseen writer from one reference. If not, at least cover interpolation of seen styles.

### What this approach can and cannot imitate

**Can imitate well:** slant, stroke thickness/pressure, spacing, baseline behavior, dot/diacritic placement, neatness, ink/pen/paper, style blending, and overall writer “feel.”

**Cannot fully imitate:** writer-specific allographs and connections that are not present in the content font, extreme calligraphy, and true stroke order. The content render constrains the topology; the generator restyles it.

**Mitigations:** multiple content fonts, word-level geometric warping, style-specific spacing/baseline, diffusion v2, and (later) online-stroke models. For OCR training, topology is less important than style invariance, so the content-render + style-transfer tradeoff is usually the right one.

### What “almost all” realistically means

You can cover a broad continuum of **plausible** styles, not every possible human hand. For OCR robustness, that is enough: the model needs invariance to slant, size, spacing, pressure, neatness, pen, paper, and writer identity. You do not need to enumerate every person.

---

## 7. Evaluation

### 7.1 The north-star metric: HTR utility

Train the handwriting HTR with and without generated data; evaluate on **real writer-disjoint** MPHD/MR3z4 test sets.

| Experiment | Purpose |
|---|---|
| Real only | baseline |
| Real + font synthetic | cheap baseline |
| Real + GAN words | main hypothesis |
| Real + GAN + font | best mix |
| Generated only | diagnose whether the generator is sufficient alone (it won’t be) |

Report CER (with/without spaces), WER, per-writer distribution, and print regression (if mixed).

### 7.2 Generator metrics

| Metric | How | Target |
|---|---|---|
| Content fidelity | frozen HTR reads generated image; CER vs target text (use a held-out HTR or human check when possible; the OCR-loss model can be optimistic) | < 5% |
| Style fidelity | style classifier/embedding similarity to target writer | > 60–70% top-1 on seen writers |
| Realism | real-vs-fake classifier AUC; FID/KID | close to real; human review |
| Diversity | pairwise style embedding distance; cluster coverage | broad, no mode collapse |
| Legibility | human review of 100–200 samples | ≥ 95% |
| OOV content | generate words not in training; HTR CER | similar to in-vocab |

### 7.3 Ablations that answer the important questions

- Does font-to-font pretraining help real fine-tuning?
- Does OCR loss improve content fidelity?
- Does style mixup improve HTR robustness?
- How many styles are needed? 50 vs 200 vs 500.
- How much generated data helps? 10k vs 100k vs 500k lines.
- Does generated data help **unseen writers** or only seen writers? This is the key generalization test.
- Does adding unlabeled style references improve unseen-style performance?

### 7.4 Acceptance gates

- Baseline HTR: clearly better than v9 zero-shot on MPHD test.
- Generator: content CER < 5%, style top-1 > 60% on seen writers, human legibility ≥ 95%.
- HTR with generated: ≥ 15–30% relative CER improvement over real-only (larger over v9 zero-shot); no regression on real test.
- Print: separate model, or print regression ≤ +0.2% CER if mixed.
- OOV: generated OOV words are readable; HTR OOV CER within ~1.5× of in-vocab.

---

## 8. 8 GB training plan and time estimates

### 8.1 Memory budget

| Model | Resolution | Batch | Approx. VRAM | Notes |
|---|---|---:|---:|---|
| GAN generator+disc | 64×256 | 16–32 | 4–7 GB | Recommended first |
| GAN generator+disc | 128×512 | 8–16 | 6–8 GB | Use checkpointing if needed |
| Style encoder | 64×256 | 32–64 | 2–4 GB | ResNet18 |
| HTR fine-tune | 48×512 | 16–32 | 4–7 GB | 5.6M model, AMP |
| Diffusion U-Net | 64×256 | 4–8 | 6–8 GB | Freeze VAE/OCR; checkpointing |
| Diffusion U-Net | 128×512 | 2–4 | 6–8 GB | Slow; quality upgrade |

### 8.2 Time estimates (rough, 3080 laptop 8 GB)

| Task | Data | Time |
|---|---|---:|
| Data prep/filter | MR3z4 216k + MPHD 5k | 2–4 days |
| Baseline HTR | ~150k words + 5k lines | 4–8 h |
| Style encoder | ~150k crops | 2–4 h |
| Font-to-font GAN pretrain | 100k–300k pairs | 5–10 h |
| Real GAN fine-tune | ~150k words | 12–24 h |
| OCR-guided fine-tune | 10k–50k generated | 4–8 h |
| Generate 300k–1M lines (GAN) | — | 2–6 h |
| HTR with generated | 300k–1M lines | 12–24 h |
| Diffusion v2 (optional) | 100k words | 2–5 days |

These are order-of-magnitude estimates; thermal throttling on a laptop can make them 20–50% slower. Plan for 6–8 weeks calendar time with experiments.

### 8.3 First 7 days (concrete)

| Day | Do | Success check |
|---|---|---|
| 1 | Build MR3z4 word dataset; filter/normalize; page split; visual QC | 100 clean samples; no page leakage |
| 2 | Build MPHD line dataset + MR3z4 composed lines; train baseline HTR | Real CER recorded; overfit 100 lines → ~0 |
| 3 | Implement content renderer (Raqm); 30–50 fonts; coverage check | Rendering grid passes; ZWNJ/diacritics correct |
| 4 | Generate font-to-font pairs; train GAN v1 | Generated font words readable; style changes |
| 5 | Train style encoder on MPHD writers + MR3z4 pages | Writer/page top-1 reasonable |
| 6 | Fine-tune GAN on MR3z4 words; generate 1k samples | Content CER < 10%; visual QC |
| 7 | Add OCR loss; generate 10k words; compose 1k lines; fine-tune HTR | Real CER improves vs baseline |

### 8.4 Risks and mitigations

| Risk | Symptom | Mitigation |
|---|---|---|
| GAN blur/mode collapse | average-looking words, one style | spectral norm, hinge loss, EMA, diversity loss, R1, diffusion fallback |
| Content corruption | wrong letters/joins | OCR loss, skip connections, content perceptual loss, rejection sampling |
| Font leakage | generated words look like the content font | font randomization, font classifier adversarial loss, style loss |
| Style leakage | style changes content | disentangled encoders, AdaIN, content/style adversarial losses |
| MR3z4 label noise | wrong content supervision | aggressive filtering, MPHD truth set, human QC |
| Generated data doesn’t help HTR | real CER flat | measure content/style/realism; adjust mixture; generate harder/easier; scale |
| 8 GB OOM | CUDA OOM | smaller resolution/batch, checkpointing, freeze VAE/OCR, accumulate |
| Overfitting 500 writers | poor unseen-writer CER | style interpolation, unlabeled refs, held-out writer test |
| Print regression | print CER worse | separate model; print replay; adapters; don’t overwrite v9 |
| Legal | NC/ND/SA terms | internal use; don’t redistribute generated data; legal review if shipping |

---

## 9. Repository layout and APIs

```
ketab-ocr/
  gen/
    render_content.py   # text -> content image (Raqm/HarfBuzz)
    style_encoder.py    # reference image -> style vector
    generator.py        # U-Net/AdaIN conditional GAN
    discriminator.py    # PatchGAN + style projection
    losses.py           # adv, content, style, OCR, diversity
    train_gan.py        # font pretrain + real fine-tune
    generate_words.py   # batch generation + best-of-N + filters
    compose_lines.py    # words -> 48 px lines + degradation
    style_bank.py       # MPHD/MR3z4/unlabeled style sampling
    qc.py               # content/style/realism checks
  data/
    mr3z4_words.py      # filter, crop, normalize, split
    mr3z4_lines.py      # group boxes into lines
    mphd_lines.py       # official split loader
    font_pairs.py       # font-to-font pretraining pairs
  train/
    finetune_htr.py     # GPU CTC, AMP, width buckets, val CER
  ui/
    canvas_app.py       # FastAPI + canvas preview/export (phase 2)
```

### Minimal APIs

```python
# Content
content = render_word("می‌خواهم", font="Vazirmatn", canvas=(64, 256))

# Style
s = style_encoder(reference_image)          # 256-d

# Generate
img = generator(content, s, noise=z)        # 64x256 handwriting image

# Quality
score = content_cer(img, text) * style_conf(img, s) * realness(img)

# Compose
line = compose_line([img1, img2, img3], style=s)  # 48xW
```

### Canvas / UI (phase 2)

- Backend: FastAPI + PyTorch/ONNX; content renderer + generator + style bank.
- Frontend: HTML5 canvas; text input; style grid/reference upload; sliders for slant/width/spacing; seed; export PNG.
- “Generate dataset” button: choose styles/words/count; backend writes shards.
- SVG export: optional; embed the raster or vectorize the outline. True stroke-order SVG requires an online-stroke model, which is out of scope for now.

---

## 10. What I would build first

1. **MR3z4 word dataset + baseline HTR.** Without a baseline, you cannot measure whether generation helps.
2. **Content renderer + font-to-font pretraining.** Cheap, legal, and teaches the generator to restyle Persian text.
3. **Conditional GAN at 64×256.** Fits 8 GB, fast, and sufficient for the first utility experiment.
4. **Style encoder + real fine-tune.** 500 MPHD writers + 1,115 MR3z4 pages.
5. **OCR-guided fine-tune.** Freeze the baseline HTR; add CTC loss; reject bad samples.
6. **Line composer + HTR training.** Generate 10k lines first, measure, then scale to 300k–1M.
7. **Diffusion only if needed.** Do not start with One-DM on 8 GB; it will eat weeks before you know whether the data helps.

### Go/no-go experiment

> Train baseline HTR on real data. Generate 10k words with the GAN. Compose 2k lines. Fine-tune the HTR on real + generated. Evaluate on real writer-disjoint MPHD/MR3z4 test.

- If CER improves by ≥10% relative: scale.
- If not: diagnose content/style/realism; try font-to-font pretraining longer, OCR loss, more styles, or diffusion.
- If still not: fall back to font renderer + style augmentation, which is cheaper and still useful.

---

## 11. Decisions still open

1. **Internal vs shipped model.** If you ship a model trained on MPHD/MR3z4, get legal advice on NC/ND/SA terms. Internal research is straightforward.
2. **Line-level vs word-level first.** I recommend word-level + composer. Line-level diffusion (DiffBrush) is a later upgrade.
3. **Resolution.** 64×256 is the 8 GB sweet spot. 128×512 improves quality but slows training/generation.
4. **Unlabeled photos.** If you can take handwriting photos (even without text), use them as style references; they will improve diversity.
5. **Print model.** Keep v9 separate; ship a handwriting model alongside it. If you need one model, plan adapters/domain BN and a print-regression gate.

---

## 12. Sources

- MPHD: https://github.com/jampour/MPHD · https://zenodo.org/records/23557640
- MR3z4: https://huggingface.co/datasets/MR3z4/persian-handwriting-ocr
- Ketab OCR: https://github.com/iw4p/ketab-ocr · https://huggingface.co/iw4p/ketab-ocr
- One-DM: https://arxiv.org/abs/2409.04004 · https://github.com/dailenson/One-DM
- Arabic-One-DM: https://github.com/7abushahla/Arabic-One-DM
- DiffusionPen: https://arxiv.org/abs/2409.06065 · https://github.com/koninik/DiffusionPen
- DiffBrush (line-level): ICCV 2025
- HiGAN / HiGAN+: https://github.com/ganji15/HiGAN · https://github.com/ganji15/HiGANplus
- Awesome Persian Fonts: https://github.com/alr-rashidi/Awesome-Persian-Fonts
- Google Fonts: Aref Ruqaa, Gulzar, Noto Nastaliq Urdu (OFL)
- Pillow Raqm / HarfBuzz: https://pillow.readthedocs.io/ · https://harfbuzz.github.io/
