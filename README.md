# OCR Research Notes

## Current status

A Persian handwriting reader has been trained from Ketab OCR v9 and exported for ONNX Runtime:

- **Model:** `models/handwriting/ketab-htr-v2.safetensors` / `.onnx`
- **Report:** `reports/FINAL_REPORT.md`
- **Training logs:** `reports/train_*.log`

Final test CER (lower is better):

| Test set | v9 zero-shot | Final HTR |
|---|---:|---:|
| MPHD, writer-disjoint | 37.11% | **9.22%** |
| MR3z4 lines | 42.54% | **13.41%** |
| MR3z4 words | 55.53% | **14.87%** |
| DastKhat (cropped) | 45.93% | **23.70%** |
| POH-Db rendered (real online) | 48.54% | **20.08%** |

Synthetic handwriting data adds **12.7% relative** CER reduction over the real-only fine-tune on MPHD + MR3z4.

## What is in the repo

- `reports/FINAL_REPORT.md` — data, synthetic engine, training, results, bugs, reproduction, limits.
- `PLAN.md` — earlier broad plan for Persian HTR data and device performance.
- `HANDWRITING_GENERATION.md` — focused design for a learned handwriting generator (content/style disentanglement, GAN/diffusion).
- `ZERO_DATA_HANDWRITING.md` — fallback plan if no real handwriting images are available.
- `reports/POH_AND_GENERALIZATION.md` — how to generate actual handwriting for arbitrary text and how to generalize.
- `scripts/prepare_data.py` — MPHD, MR3z4, DastKhat preparation.
- `scripts/crop_dastkhat.py` — removes the printed form prompt from DastKhat.
- `scripts/render_poh.py` — renders POH-Db real online strokes into 47k labelled lines.
- `trainer/` — GPU CTC trainer, evaluation, ONNX export.
- `synth/` — procedural Persian handwriting generator from fonts + deviations.
- `data/prepared/`, `data/poh_rendered/`, `data/synth_v1..v3/` — prepared real, online-stroke and synthetic data.
- `runs/` — baseline, mixed, and final training runs.

## Quick start

```bash
cd /home/sixpath/Codes/OCR
source .venv/bin/activate

python -m trainer.eval --weights models/handwriting/ketab-htr-v2.safetensors \
  --data data/prepared/mphd/test.tsv \
  --data data/prepared/mr3z4_lines/test.tsv \
  --data data/prepared/mr3z4_words/test.tsv \
  --data data/prepared/dastkhat_crop/test.tsv \
  --no-crop --batch-pixels 65536 --workers 8
```

The print v9 model remains separate; this model is for handwriting. See `reports/FINAL_REPORT.md` for limitations and next steps.
