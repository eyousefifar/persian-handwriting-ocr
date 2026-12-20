# fastdecode

CTC beam search with the word-level KenLM (ARPA) for `ketab-htr-v7`, made fast: the search that
`trainer/eval_lm.py` runs through `pyctcdecode` in a forked process pool, rewritten in C++ (`ctc_beam.cpp`,
compiled on first use into `_build/ctc_beam.so`) on an in-process thread pool.  Same scoring (alpha/beta shallow
fusion, unknown-word offsets, partial-word prefix penalty, beam and history pruning, `</s>` bonus); the LM is read
straight from the ARPA file, so KenLM itself is not needed at run time.

- `eval_fast.py` — read labelled lines end to end (images -> reader -> decoder -> CER, lines/s).
  `--decoder native` (default) | `pyctcdecode` | `greedy` | `hybrid` (greedy for sure lines, beam for the rest);
  `--half bfloat16|float16` runs the reader in autocast.
- `sweep.py` — decode-only benchmark grid on the cached posteriors of MPHD test (754), POH Text test (1261) and the
  first 500 MR3z4 lines; writes `_cache/sweep.md` and `best_config.json`.
- `validate.py` — the native LM against KenLM and the native search against pyctcdecode.
- `bench.py`, `native.py` — shared pieces (benchmark subsets, posteriors cache, ctypes binding).
- `baseline.sh`, `run_all.sh` — the pyctcdecode reference texts, and the whole benchmark in one go.

```bash
.venv/bin/python -m fastdecode.validate --lines 120
.venv/bin/python -m fastdecode.sweep --repeats 2 --pyctcdecode-workers 8 16
.venv/bin/python -m fastdecode.eval_fast --data data/prepared/mphd/test.tsv --data data/poh_text/test.tsv \
    --data data/prepared/mr3z4_lines/test.tsv --limit mr3z4_lines=500 --config fastdecode/best_config.json
```

Findings and numbers: `reports/omp_fastdecode.log`.
