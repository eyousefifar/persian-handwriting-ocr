# Large loop (v8): neural LM + document context + expanded POH Text + fast decoding + text-to-stroke

**Date:** 2026-12-20  
**Final model:** `models/handwriting/ketab-htr-v7.{safetensors,onnx}` + `word3u.arpa` + `charlm2.pt`  
**Final decode:** pyctcdecode beam 50 (`alpha=0.5`, `beta=4.0`), 10-best reranked by `charlm2` with `gamma=0.45`

---

## 1. Larger / neural language model

### Neural character LM (`charlm2.pt`)

- Corpus: `data/charlm/corpus3.txt` — 499,110 lines / 41.7 M characters: local labels (POH Text train+val,
  MPHD, MR3z4 lines, DastKhat, synthetic) + 40 M characters of cleaned visual-order Persian Wikipedia.
- Model: causal Transformer, **14.41 M parameters**, `d=384`, 8 layers, 8 heads, `ff=1536`, `max_len=192`,
  bf16, 5 epochs (~40 min on the RTX 3080 Laptop, shared with other jobs).
- Validation loss: charlm v1 (6M params, 11.6M chars) 1.974 → **charlm2 1.509 (ppl 4.52)**.

Rerank: the word-LM beam search returns the top 10 hypotheses per line; `scripts/rerank_charlm.py` rescores
them by `word_combined + gamma * char_lm_logp`. Tuned on validation: gamma 0.45.

### Final 6-set test results (41,243 lines)

| Test | v7 greedy | v7 + word3u | **v7 + word3u + charlm2** | WER | Exact |
|---|---:|---:|---:|---:|---:|
| MPHD | 8.65 | 4.68 | **4.60** | 15.53 | 39.8% |
| MR3z4 lines | 12.91 | 10.76 | **10.49** | 27.89 | 32.9% |
| MR3z4 words | 14.50 | 13.21 | **12.96** | 26.50 | 74.3% |
| DastKhat cropped | 22.67 | 16.85 | **16.59** | 34.07 | 36.2% |
| POH WordGroup | 16.88 | 12.46 | **11.85** | 26.48 | 75.8% |
| POH Text (old test) | 25.06 | 20.78 | **20.35** | 40.43 | 31.7% |
| **All 6 sets** | **14.77** | **11.85** | **11.55** | **26.83** | **69.0%** |
| 5 sets excl. POH Text | — | 10.97 | **10.68** | 25.65 | 70.2% |

The neural rerank cuts another **0.30 CER / 1.65 WER** and lifts exact lines **67.6% → 69.0%** over the word
LM alone. It costs one extra GPU scoring pass over 10 beams (seconds for 41k lines) after the beam pass.

### Larger wiki-augmented word LM (`word3_large.arpa`)

`scripts/build_word_lm_large.py` builds a 100k-word trigram from all local words + 15M chars of Wikipedia
(43 MB, 468k bigrams / 498k trigrams). On full validation (5,874 lines) the word-LM-only CER improves
10.87% → 10.77%, but after charlm rerank the result is 10.56% vs 10.53% for the smaller, domain-focused
`word3u.arpa`. Kept as an artifact/ablation; final deployable LM stays `word3u.arpa`.

## 2. Document context

Two approaches were tested across lines of the same document (POH Text writepad / MR3z4 page, using `_lNN`):

- **Adaptive hotwords** (`scripts/doc_context_eval.py`, pyctcdecode hotword boost from the other lines of the
  same document): on POH Text test, weight 0.5/1.0/1.5 gives 20.77/**20.76**/20.77% CER vs 20.78% baseline;
  weight 2.0/5.0/10.0 degrades to 20.81/21.72/23.96%. Only a negligible effect at low weight.
- **Char-LM prefix context** (`scripts/rerank_charlm.py --context prev`): conditioning each line's char LM on
  the previous line's decoded visual text is neutral on validation (CER 9.82% vs 9.83% at gamma 0.3) and does
  not help WER/exact consistently; visual-order lines do not concatenate across RTL line breaks.
- Document-context features are therefore not enabled in the final decoder.

## 3. More POH Text writers / raw data

Rebuilt POH Text with `scripts/build_poh_text.py --max-lines 20` and aligned with v7 candidates:

- 2,939 Text writepads → **2,883 aligned** (was 2,716), **11,481 kept lines** (was 9,685):
  train 8,827 / val 1,321 / test 1,333; `align_cost <= 0.65` training set 8,741 (8,645 after width filter).
- New larger test set (`data/poh_text_all/test.tsv`, 1,333 lines, 35,168 chars):
  v7 greedy **23.83%**, word LM **19.30% / 41.12 WER / 31.9% exact** (measured), charlm rerank
  **18.92% / 39.07 WER / 34.7% exact**.
- Trained **v8** from v7 for 2 epochs on the expanded set (+ synth/local mixture, LR 2e-5). Greedy was nearly
  flat; with the final LM+charlm rerank v8's final weights scored 11.72% on the old 6 sets vs 11.56% for v7
  (new POH Text 19.49% vs 18.92%). The extra lines help the LM corpora but do not improve the reader; v7 stays.

## 4. Fast decoding (`fastdecode/`)

OMP agent built a C++17 CTC prefix beam search with a native ARPA LM reader and in-process thread pool
(`fastdecode/ctc_beam.cpp`, `native.py`, `eval_fast.py`), matching pyctcdecode's search/scoring semantics.

| Path | Decode-only (2,515 lines) | CER | End-to-end (bf16) |
|---|---:|---:|---:|
| pyctcdecode beam 50, 8 workers | 219 lines/s | 10.32% | 184 lines/s |
| **native beam 50, 16 threads** | **7,604 lines/s (35×)** | 10.32% | 1,025 lines/s |
| native beam 50, prune −6 (`best_config.json`) | **9,896 lines/s** | 10.38% (+0.06) | **1,241 lines/s** |
| native beam 20, prune −6 | 16,153 lines/s | 10.77% | 1,128 lines/s |
| native beam 5 | 24,431 lines/s | 11.94% | 882 lines/s |

Decode-only 10k+ lines/s is reached at +0.06 CER (9.9k) or +0.45 CER (16k). End-to-end stays ~1.0–1.2k
lines/s because the reader forward + image loading costs ~0.8–1 ms/line (even greedy reaches only 1.2k on this
benchmark subset); closing that gap needs reader-side optimization (overlap GPU/CPU, fewer stem FLOPs, faster
image loading), not more search work. Native texts match pyctcdecode on 98.3% of lines at beam 50; per-setting
CER matches to 0.01%. Details: `reports/omp_fastdecode.log`, `fastdecode/README.md`.

## 5. Text-to-stroke (`stroke/`)

OMP agent built the InkML→offsets cache, clock-guided stroke MDM, training and rendering/eval scripts; we fixed
sampling temperature scaling, restricted sampling to trained writers, trained on 28.6k lines for 15k steps and
evaluated 160 generated words. Full details and limitations: `reports/STROKE_PROTOTYPE.md`,
`stroke/samples/final/contact_sheet.png`. Reader-referenced generated CER is 94.7% vs 11.7% for real held-out
lines — a working pipeline but free-running stroke generation needs beam/scheduled-sampling work to be useful.

## Artifacts

- `models/handwriting/ketab-htr-v7.{safetensors,onnx}`, `word3u.arpa`, `charlm2.pt`, `decoder.json`
- `models/handwriting/word3_large.arpa` (ablation)
- `runs/final_v7/test_rerank_charlm2_metrics.json`, `test_rerank_charlm2_preds.tsv`
- `data/poh_text_all/` (expanded render + labels + train_clean/trainval_clean TSVs)
- `data/charlm/corpus3.txt`, `scripts/train_charlm.py`, `scripts/rerank_charlm.py`,
  `scripts/build_charlm_corpus.py`, `scripts/build_word_lm_large.py`, `scripts/doc_context_eval.py`
- `fastdecode/*`, `reports/omp_fastdecode.log`
- `stroke/*`, `stroke/samples/final/*`, `reports/STROKE_PROTOTYPE.md`
