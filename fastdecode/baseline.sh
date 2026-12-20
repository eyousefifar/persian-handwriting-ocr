#!/bin/bash
# The pyctcdecode reference: trainer/eval_lm.py at the project's default settings (beam 50, 8 decode workers) on the
# benchmark subsets.  Writes its texts to _cache/ref_*.tsv, which fastdecode.validate and fastdecode.sweep compare with.
cd "$(dirname "$0")/.." || exit 1
W=models/handwriting/ketab-htr-v7.safetensors
LM=models/handwriting/word3u.arpa
export OMP_NUM_THREADS=1
.venv/bin/python -m trainer.eval_lm --weights $W --lm $LM --alpha 0.5 --beta 4.0 --decode-workers 8 --no-crop \
   --data data/prepared/mphd/test.tsv --data data/poh_text/test.tsv \
   --dump fastdecode/_cache/ref_mphd_poh.tsv --json fastdecode/_cache/ref_mphd_poh.json 2>&1 | tail -8
.venv/bin/python -m trainer.eval_lm --weights $W --lm $LM --alpha 0.5 --beta 4.0 --decode-workers 8 --no-crop --limit 500 \
   --data data/prepared/mr3z4_lines/test.tsv \
   --dump fastdecode/_cache/ref_mr3.tsv --json fastdecode/_cache/ref_mr3.json 2>&1 | tail -6
