# What would “100× better” mean — and how to get there

Current measured state (2026-12-20):

- Model: 5.6 M parameter CTC reader (v2), trained on MPHD, MR3z4, DastKhat, 31k POH-Db real online lines and ~310k synthetic lines.
- Decoder: greedy or word-trigram beam+LM.
- Test CER / WER / exact-line:

| Test | CER | WER | Exact | Notes |
|---|---:|---:|---:|---|
| MPHD (writer-disjoint) | 4.98% | 16.37% | 38.2% | clean real offline |
| MR3z4 lines | 11.13% | 30.52% | 29.2% | noisy notes, noisy labels |
| MR3z4 words | 13.68% | 28.56% | 72.7% | isolated words |
| DastKhat cropped | 17.66% | 37.21% | 33.3% | form template |
| POH-Db rendered | 15.24% | 36.07% | 67.8% | real online strokes |
| All 39,982 lines | 11.78% | 28.96% | 66.9% | |

- Speed: greedy ~4,500 lines/s; ONNX CUDA ~1,480 lines/s; beam+LM ~974 lines/s with 8 CPU workers.

---

## 1. Define the 100×

“100× better” is not one number. There are four different axes:

| Axis | Current | 10× target | 100× target | Realistic? |
|---|---:|---:|---:|---|
| Error (CER) | 11.78% overall; 4.98% MPHD | ~1.2% overall; ~0.5% MPHD | ~0.12% overall | **No for unconstrained handwriting**; yes for constrained forms/vocabularies |
| Throughput | ~1k lines/s beam; ~4.5k greedy | 10k lines/s | 100k lines/s | **Yes** with GPU decode, TensorRT, distillation, batching |
| Data / writers | ~180k real lines; ~1.4k writers | 2M real lines; 10k writers | 20M+; 100k writers | **Yes** via canvas collection + text-to-stroke + active learning |
| Cost per labeled line | human transcription / scans | 10× cheaper | 100× cheaper | **Yes** via online stroke collection, pseudo-labeling, human-in-loop |

A useful combined target is **5× lower error × 10× throughput × 2× coverage ≈ 100× better product**. Chasing “100× lower CER” on wild handwriting is not physically meaningful: human agreement itself is around 1–2% CER on messy text. On a **closed-vocabulary form** (bank checks, IDs, fixed fields), 100× lower error is plausible.

---

## 2. The bottleneck

The model is already small and the architecture is not the main limit. The limits are:

1. **Real style coverage.** POH-Db has 869 writers, MPHD 500, MR3z4 is course notes. Real handwriting has millions of styles and domains.
2. **Content coverage for real styles.** POH gives real strokes only for the text people actually wrote. We can render POH lines, but cannot write arbitrary new text in those styles yet.
3. **Label noise.** MR3z4 and parts of POH segmentation are noisy; DastKhat is a template; exact labels matter more than more data.
4. **Decoding.** The word-trigram LM alone cut overall CER 14.7 → 11.8 and WER 41.7 → 29.0. It is still a tiny 24 MB trigram over 400k words. This lever is far from exhausted.
5. **Document context.** The reader sees one line at a time; it has no memory of the page, book, writer, names, numbers, or topic.
6. **Evaluation.** MPHD/MR3z4/POH are not a wild benchmark; we need a hard, writer-disjoint, multi-domain test to know what “better” means.

---

## 3. The five moonshots

### Moonshot A — Text-to-stroke foundation model

**Goal:** write arbitrary Persian text in any writer’s style, with real pen dynamics.

- Train a style-conditioned sequence model on POH-Db InkML (`x, y, pressure, time`) and any new canvas data:
  - text encoder (character/Transformer),
  - writer/style encoder (ID or few reference strokes),
  - autoregressive stroke decoder (Mixture Density / diffusion),
  - 20–300 M parameters; 8 GB is enough for a small prototype.
- Render generated strokes with variable width + paper/scan; use the HTR model as a reward/verifier to reject unreadable samples.
- **Self-improving data flywheel:** generate → filter with HTR + style classifier → train HTR → find weaknesses → generate more hard samples. This is how data scales 100× without new human labels.
- Add **adversarial style generation**: target characters/words the HTR confuses (dots, س/ش, ص/ض, ZWNJ, spacing).

**Why 100×:** it turns 47k real POH lines into an effectively unlimited stream of realistic, style-diverse, arbitrary-content handwriting.

### Moonshot B — Canvas data collection at scale

**Goal:** 10k+ real writers, 1M+ real lines, cheaply.

- Web/canvas app (Pointer Events: pressure, tilt, strokes). Users copy short sentences or write freely.
- Store online strokes + render offline at any resolution/pen; exact labels by construction.
- Active learning: choose the sentences/styles that maximize model uncertainty/coverage; each writer contributes 50–200 lines.
- Microtask/gamified collection; consent + anonymization; open subset for research.
- 10k writers × 100 lines = 1M real lines for a fraction of scan/annotation cost.

**Why 100×:** removes the scan+transcription bottleneck and gives both online and offline views of the same writer.

### Moonshot C — Scale model + document context

**Goal:** from line CTC to document-level understanding.

- Scale the reader: 50–300 M parameters (ConvNeXt/ViT line encoder + Transformer decoder); hybrid CTC + attention decoder.
- **Page-level context:** encode surrounding lines, writer style, layout, and book metadata; condition the decoder on them.
- **Style adaptation:** style token + adapters; test-time adaptation from 1–5 lines of a new writer.
- **Mixture-of-experts** for Naskh / Nastaliq / Shekasteh / historical scripts.
- Distil the big model into the 5.6 M edge model; keep big model as teacher/offline.

**Why 100×:** the model stops reading isolated lines and starts reading a document — names, repeated words, numbers, and topic become constraints.

### Moonshot D — LLM + retrieval + constrained decoding

**Goal:** make the decoder as smart as the task allows.

- Replace the 24 MB trigram with:
  - a 5–6-gram binary KenLM trained on much more text;
  - a small Persian neural LM for n-best rescoring;
  - a retrieval/context cache from the document/book;
  - **constrained decoding** for dates, IDs, phone numbers, currencies, known names, and closed-vocabulary forms.
- **VLM/LLM teacher:** use a Persian-capable vision-language model to pseudo-label unlabeled pages and to correct hard lines offline; distil into the small model. Use consensus + confidence; never trust a single teacher blindly.
- **Selective prediction:** confidence calibration; route low-confidence lines to human or VLM review. 90% coverage at very low CER can be more valuable than 100% coverage at high CER.

**Why 100×:** the LM already gave a 20% overall CER and 30% WER reduction with no retraining. A real neural/document LM plus constrained decoding can remove most remaining *word* errors; character errors need the model/data.

### Moonshot E — GPU-native decoding + serving

**Goal:** 100k lines/s and cheap inference.

- Reader: TensorRT FP16/INT8 + CUDA graphs + fixed width buckets; batch 256–512; fused preprocessing; GPU CTC argmax/beam.
- Move beam search from Python/CPU to a **GPU CTC beam+LM kernel**; use n-best + LM rescoring in batch.
- Distil a 1–2 M student for edge/mobile; INT8; reduced op build.
- Pipeline: GPU page detection/cropping, batch reader, batched LM, C++/Rust scheduler; overlap stages.
- For 100× cost: only run the heavy LM/VLM on uncertain lines; cache repeated document words.

**Why 100×:** greedy ONNX CUDA is ~1.5k lines/s today; a TensorRT/GPU-decode stack plus a distilled model can plausibly reach 20–100k lines/s per GPU. Beam+LM at ~1k lines/s is the current bottleneck.

---

## 4. Data flywheel (the 100× engine)

```
unlabeled pages / canvas writers
        │
        ▼
current HTR + VLM/LLM teachers ──► consensus + confidence
        │                                 │
        ├── high confidence ──► pseudo-labels ──► train
        │                                 │
        └── low confidence ──► human review (active learning)
                                          │
text-to-stroke generator ──► synthetic hard cases ──► train
                                          │
                                          ▼
                              harder evaluation → next iteration
```

Key rules:

- Always evaluate on **writer-disjoint, style-disjoint, domain-disjoint** test sets.
- Keep a **hard wild benchmark** of 5–10k real lines across notes, forms, books, historical text, numbers, mixed English.
- Track **CER, WER, exact-line, per-writer p50/p90, calibration, and cost per 1k lines**.
- Generate synthetic data **targeted at measured weaknesses**, not random volume. The previous random 310k synthetic lines gave 12.6% relative; targeted generation can give more.

---

## 5. Roadmap

### Phase 1 — 1–2 months: squeeze the current stack (target: 2–3× error reduction, 10× speed)
- Larger 5–6-gram LM + binary KenLM; domain-aware alpha; constrained decoding for numbers/IDs.
- POH word collage (real strokes, known words) + POH Text pages.
- Beam search on GPU / batched LM; TensorRT FP16/INT8; CUDA graphs.
- Hard-case mining: label the worst 1–2k real lines; retrain.
- EMA + layer-wise LR + adapters; measure writer-disjoint.

### Phase 2 — 3–6 months: real data + text-to-stroke (target: 5–10× error reduction, 1M real lines, 10k writers)
- Canvas collection app; 1M real lines from 10k writers.
- Text-to-stroke prototype trained on POH + canvas strokes; generate arbitrary text in 1k+ styles.
- Self-training with VLM/LLM teachers + human-in-loop.
- 100–300 M document-context model; distill to edge.
- Wild multi-domain benchmark.

### Phase 3 — 6–18 months: document intelligence (target: human-level on clean domains; 100× throughput/cost)
- Page-level model with layout, tables, forms, reading order, writer adaptation.
- LLM + retrieval correction with verification against the image.
- 100k lines/s GPU serving; mobile/offline distilled model.
- Specialized models for Nastaliq/calligraphy/historical Persian.
- Closed-vocabulary form product where 100× lower error is achievable.

---

## 6. Realistic 100× scorecard

| Metric | Now | 10× | 100× | How |
|---|---:|---:|---:|---|
| Overall CER (wild) | 11.78% | ~1.2% | ~0.12% (not realistic unconstrained) | 10M+ real lines, text-to-stroke, document LM, 300M model |
| MPHD CER | 4.98% | ~0.5% | ~0.05% (not realistic) | style coverage + LM + page context |
| Closed-vocab form CER | — | <0.5% | <0.05% | constrained decoding + retrieval |
| Throughput | ~1k lines/s (beam) | 10k | 100k | TensorRT/INT8, GPU beam, distillation, batching |
| Real labeled lines | ~180k | 2M | 20M | canvas + active learning + pseudo-labels |
| Writers | ~1.4k | 10k | 100k | canvas collection; online strokes |
| Cost / labeled line | baseline | 10× cheaper | 100× cheaper | online strokes + teachers + selective human review |

The honest answer: **100× lower error on wild, unconstrained Persian handwriting is not a realistic target; 5–10× lower error is.** But **100× more data, 100× cheaper labels, and 100× throughput are achievable**, and together they get you a product that is ~100× more useful.

---

## 7. What I would do next, in order

1. **Upgrade the LM + constrained decoding** (weeks). This is the cheapest large gain; current 24 MB trigram is tiny.
2. **GPU beam search + TensorRT** (weeks). Remove the 974 lines/s CPU bottleneck.
3. **Hard-case mining + human review** (weeks). Label 1–2k worst real lines; retrain; repeat.
4. **Canvas collection + POH word collage** (1–2 months). More real writers and real line context.
5. **Text-to-stroke prototype** (2–3 months). The real 100× data engine.
6. **Document-context model + LLM/VLM teacher** (3–6 months). The accuracy leap beyond isolated lines.
