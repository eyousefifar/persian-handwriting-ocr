# Zero-real-data Persian handwriting synthesis

This is the fallback path if **no real handwriting images** can be used at all. It is honest about the ceiling: without human samples we cannot learn the human handwriting distribution. We can only generate handwriting-*style* images from fonts plus procedural deviation.

## Pipeline

1. **Font bank** — 30–100 Persian fonts (Naskh, Tahriri, Nastaliq, Ruqaa, handwriting-like). Check cmap coverage; reject tofu.
2. **Shaping** — HarfBuzz/Raqm for RTL, joins, ZWNJ, diacritics, digits, bidi.
3. **Pseudo-writer style** — font, size, slant, weight, spacing, baseline, ink, paper, neatness, pressure. One style per line.
4. **Procedural deviation** — high-res render → downsample; elastic warp, shear, baseline drift, stroke-width modulation, contour roughness, dot/diacritic jitter, ink bleed, paper/scan artifacts.
5. **Optional stroke-level synthesis** — skeletonize the shaped word, build stroke graphs, resample, add smooth noise and variable-width pen strokes. Better than filled font outlines, but slower and harder for Nastaliq.
6. **Line composition** — RTL words, fixed baseline, spacing, degradation; exact labels.
7. **HTR training** — fine-tune v9 on the synthetic corpus; validate on held-out fonts/styles. Without real labels, only synthetic/font-holdout CER can be measured.

## What it can and cannot do

- **Can imitate:** slant, thickness, pressure, spacing, baseline, neatness, ink/paper, style variety.
- **Cannot imitate:** writer-specific allographs/connections, true stroke order, calligraphic styles absent from the fonts.
- **Transfer risk:** a synthetic-only model may not generalize to real human handwriting. Use real data for validation/fine-tuning as soon as it is available.

## Minimal commands

```bash
.venv/bin/python -m synth.generate --out data/synth_zero --num-words 50000 --num-lines 100000 \
  --workers 10 --seed 1 --alphabet models/coreml/v9_alphabet.json
.venv/bin/python -m trainer.train --data data/synth_zero/labels.tsv \
  --val data/synth_zero/labels.tsv --out runs/zero --epochs 10 --lr 1e-4 --augment --no-crop
```

The generator in `synth/` already implements steps 1–6; the optional skeleton/stroke renderer is future work.
