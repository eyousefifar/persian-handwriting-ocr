#!/bin/bash
# Reproduces the fastdecode benchmark (reports/omp_fastdecode.log): the decode-only sweep, then end-to-end runs of
# every decoder on the benchmark subsets.  fastdecode/baseline.sh writes the pyctcdecode reference texts first;
# SKIP_SWEEP=1 runs only the end-to-end part.
cd "$(dirname "$0")/.." || exit 1
P=.venv/bin/python
D="--data data/prepared/mphd/test.tsv --data data/poh_text/test.tsv --data data/prepared/mr3z4_lines/test.tsv --limit mr3z4_lines=500"
FILTER='Loading the LM|Reading|^-+|^\*+|^$'
echo "load: $(uptime)"
[ -n "$SKIP_SWEEP" ] || $P -m fastdecode.sweep --repeats 2 --pyctcdecode-workers 8 16 2>&1 | grep -v -E "$FILTER"
for cfg in "native --beam-width 50" "native --beam-width 20" "native --beam-width 10" "native --beam-width 5" \
           "greedy" "greedy --half bfloat16" "native --beam-width 50 --half bfloat16" "native --beam-width 20 --half bfloat16" \
           "hybrid --beam-width 50 --confidence 0.9" "hybrid --beam-width 50 --confidence 0.95" \
           "pyctcdecode --beam-width 50 --decode-workers 8" "pyctcdecode --beam-width 50 --decode-workers 16"; do
  set -- $cfg; dec=$1; shift
  echo "=== end-to-end: $cfg ==="
  $P -m fastdecode.eval_fast $D --decoder $dec "$@" --repeat 3 --json "fastdecode/_cache/e2e_$(echo "$cfg" | tr ' -' '__').json" 2>&1 | grep -v -E "$FILTER"
done
echo "load: $(uptime)"
echo ALL_DONE
