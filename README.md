# OCR Research Notes

## Current status

A Persian handwriting reader has been trained from Ketab OCR v9 and exported for ONNX Runtime:

- **Model:** `models/handwriting/ketab-htr-v7.safetensors` / `.onnx` + `word3u.arpa` + `charlm2.pt` neural reranker
- **Decoder config:** `models/handwriting/decoder.json` (quality pipeline: beam+word LM then char-LM rerank, gamma=0.45; fast path: `fastdecode/best_config.json`)
- **Report:** `reports/FINAL_REPORT.md`
- **Training logs:** `reports/train_*.log`

Final test CER (lower is better). The word-LM column uses `models/handwriting/word3u.arpa` (`alpha=0.5`, `beta=4.0`, beam 50); the last column reranks the 10-best beams with the neural character LM `models/handwriting/charlm2.pt` (`gamma=0.45`):

| Test set | v9 zero-shot | Greedy HTR | + word LM | **+ neural char LM** |
|---|---:|---:|---:|---:|
| MPHD, writer-disjoint | 37.11% | 8.65% | 4.68% | **4.60%** |
| MR3z4 lines | 42.54% | 12.91% | 10.76% | **10.49%** |
| MR3z4 words | 55.53% | 14.50% | 13.21% | **12.96%** |
| DastKhat (cropped) | 45.93% | 22.67% | 16.85% | **16.59%** |
| POH WordGroup rendered | 48.54% | 16.88% | 12.46% | **11.85%** |
| POH Text rendered | 49.24% | 25.06% | 20.78% | **20.35%** |
| **All 6 sets (41,243 lines)** | — | 14.77% | 11.85% | **11.55% (WER 26.83%, exact 69.0%)** |
| 5 sets excl. POH Text | — | — | 10.97% | **10.68%** |
| New larger POH Text test (1,333 lines) | — | 23.83% | 19.30% | **18.92%** |

Additional highlights of the 2026-12-20 large loop (`reports/LOOP_V8.md`): 14.4M-parameter neural character LM trained on 41.7M chars; expanded POH Text (2,883 writepads, 11,481 lines); C++ `fastdecode/` native beam search 35× faster than pyctcdecode decode-only (7,604 lines/s at beam 50, 9,896 lines/s at prune −6 with +0.06 CER, 1,241 lines/s end-to-end bf16); and a text-to-stroke prototype (`stroke/`, see `reports/STROKE_PROTOTYPE.md`).

Synthetic handwriting data adds **12.6% relative** CER reduction over the real-only fine-tune on MPHD + MR3z4; POH-Db real online strokes, the word LM and the neural char-LM rerank each add further gains. The applied experiments are in `reports/APPLIED_EXPERIMENTS.md`.

## What is in the repo

- `reports/FINAL_REPORT.md` — data, synthetic engine, training, results, bugs, reproduction, limits.
- `PLAN.md` — earlier broad plan for Persian HTR data and device performance.
- `HANDWRITING_GENERATION.md` — focused design for a learned handwriting generator (content/style disentanglement, GAN/diffusion).
- `ZERO_DATA_HANDWRITING.md` — fallback plan if no real handwriting images are available.
- `reports/POH_AND_GENERALIZATION.md` — how to generate actual handwriting for arbitrary text and how to generalize.
- `reports/APPLIED_EXPERIMENTS.md` — POH-Db + word-level LM beam search results and reproduction.
- `reports/VLM_REVIEW_LOOP.md` — OMP/GLM-5.4 VLM review loop, cleaning stats and round-by-round metrics.
- `reports/100X_PLAN.md` — moonshot roadmap (text-to-stroke, canvas data, document context, GPU decode).
- `reports/POH_TEXT_LOOP.md` — POH Text sentence lines, joint GT alignment, text-aware LM and v4 metrics.
- `reports/LOOP_V5.md` — VLM round 3, cleaned POH Text/Dast/MR3, v5/v6 comparison and final v5 metrics.
- `reports/LOOP_V7.md` — VLM round 4, cleaned all four sets, v7 final metrics.
- `reports/LOOP_V8.md` — larger neural LM, document context, expanded POH Text, fast decoding, text-to-stroke.
- `reports/STROKE_PROTOTYPE.md` — text-to-stroke model, results and limitations.
- `fastdecode/README.md`, `reports/omp_fastdecode.log` — native C++ CTC beam+LM decoder benchmarks.
- `scripts/prepare_data.py` — MPHD, MR3z4, DastKhat preparation.
- `scripts/crop_dastkhat.py` — removes the printed form prompt from DastKhat.
- `scripts/render_poh.py` — renders POH-Db real online strokes into 47k labelled lines.
- `scripts/build_poh_text.py`, `scripts/align_poh_text.py` — POH Text sentence-line rendering and exact-label alignment.
- `scripts/build_word_lm.py` — builds the visual-order word trigram ARPA.
- `scripts/vlm_batch_review.py` — OMP GLM-5.4 VLM batch verifier (reviewer, not transcriber).
- `scripts/train_charlm.py`, `scripts/rerank_charlm.py`, `scripts/build_charlm_corpus.py` — neural character LM + n-best reranker.
- `scripts/build_word_lm_large.py`, `scripts/doc_context_eval.py` — larger wiki word LM and document-context ablations.
- `fastdecode/` — C++ native CTC beam search with ARPA LM; `stroke/` — text-to-stroke prototype.
- `trainer/eval_lm.py` — CTC beam search + KenLM evaluation.
- `trainer/` — GPU CTC trainer, evaluation, ONNX export.
- `synth/` — procedural Persian handwriting generator from fonts + deviations.
- `data/prepared/`, `data/poh_rendered/`, `data/synth_v1..v3/` — prepared real, online-stroke and synthetic data.
- `runs/` — baseline, mixed, and final training runs.

## Quick start

```bash
cd /home/sixpath/Codes/OCR
source .venv/bin/activate

# quality pipeline: beam + word LM + neural char-LM rerank
python scripts/rerank_charlm.py --weights models/handwriting/ketab-htr-v7.safetensors \
  --lm models/handwriting/word3u.arpa --charlm models/handwriting/charlm2.pt \
  --data data/prepared/mphd/test.tsv --data data/prepared/mr3z4_lines/test.tsv \
  --data data/prepared/mr3z4_words/test.tsv --data data/prepared/dastkhat_crop/test.tsv \
  --data data/poh_rendered/test.tsv --data data/poh_text/test.tsv \
  --top-beams 10 --decode-workers 8 --gammas 0.45

# fast path: native C++ beam search (9,896 lines/s decode-only; 1,241 lines/s end-to-end bf16)
python -m fastdecode.eval_fast --weights models/handwriting/ketab-htr-v7.safetensors \
  --lm models/handwriting/word3u.arpa --config fastdecode/best_config.json \
  --decoder native --half bfloat16 --data data/prepared/mphd/test.tsv
```

The print v9 model remains separate; this model is for handwriting. See `reports/FINAL_REPORT.md` for limitations and next steps.
