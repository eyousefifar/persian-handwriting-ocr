# Text-to-stroke prototype (POH-Db InkML)

**Date:** 2026-12-20  
**Code:** `stroke/` (`data.py`, `model.py`, `train.py`, `generate.py`, `recognize.py`)  
**Final checkpoint:** `stroke/checkpoint_long.pt` (5.19 M parameters, 15,000 steps)  
**Cache:** `stroke/cache/poh_strokes.pt` — 42,479 lines, 57,167 words, 318 writers

## Pipeline

1. `stroke/data.py` parses POH-Db `WordGroup`, `WordGroup2`, `WordGroup3` InkML files, splits lines with the
   x-reset rule (falling back to the same DP partition as `scripts/render_poh.py`), normalises to 30-unit line
   height, resamples by arc length, and stores relative pen offsets `(dx, dy, pen, pressure, end)`.
2. `stroke/model.py` is a conditional autoregressive mixture-density model: BiGRU character encoder, writer
   embedding, GRU point decoder with a learned clock (`points_per_char`) and clock-guided attention over the
   text; outputs a 20-component bivariate Gaussian mixture, pen/end Bernoulli probabilities and pressure.
3. `stroke/train.py` trains with writer-disjoint validation; `stroke/generate.py` samples arbitrary words for a
   trained writer, renders 48-px pressure-sensitive line images, reads them with `ketab-htr-v7.onnx` and scores
   CER/exact against the target text; `stroke/recognize.py` is the standalone greedy ONNX reader.

## Commands

```bash
.venv/bin/python -m stroke.data --out stroke/cache/poh_strokes.pt --workers 8
.venv/bin/python -m stroke.train --data stroke/cache/poh_strokes.pt --out stroke/checkpoint_long.pt \
    --lines 30000 --val-lines 400 --steps 15000 --batch 64 --lr 5e-4 --warmup 300 \
    --val-every 1000 --log-every 500
.venv/bin/python -m stroke.generate --checkpoint stroke/checkpoint_long.pt --out stroke/samples/final \
    --words-file stroke/eval_words.txt --count 40 --samples 4 --temperature 0.8 --reference 100
```

## Results (`stroke/samples/final/metrics.json`)

- 40 words × 4 samples = 160 samples; temperature 0.8; 8 undrawn (degenerate bbox).
- Generated words read by the v7 reader: **94.7% CER**, 0 exact (152 readable images).
- Held-out-writer real-line ceiling with the same renderer/reader (100 lines): **11.7% CER**, 62% exact.

## Limitations

The prototype learns stroke geometry and writer style quickly (validation NLL falls from 2.62 at step 500 to
about -4 at 15k steps) and produces recognisable letter fragments, but free-running autoregressive sampling drifts:
many generated words are short/fragmented and reader CER is ~95%. This is an exposure-bias / data-scale limit,
not a reader issue (the same reader scores real held-out rendered lines at 11.7% CER). Better decoding (beam/MAP
or scheduled sampling), a longer schedule and more writer-diverse lines are the next steps. The OMP agent session
that built the package hit its 1-hour wall-clock limit after building the cache/package; the final training,
temperature-scaling fix and evaluation were completed here.
