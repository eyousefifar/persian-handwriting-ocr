#!/usr/bin/env bash
# Round-2 OCR bench:
#  - CPU + cloud APIs in parallel
#  - GPU models sequential (one process at a time)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$ROOT/.cache/hf}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export TORCH_HOME="${TORCH_HOME:-$ROOT/.cache/torch}"
export EASYOCR_MODULE_PATH="${EASYOCR_MODULE_PATH:-$ROOT/.cache/easyocr}"
mkdir -p "$ROOT/benchmarks" "$ROOT/.cache" logs

LIGHT="$ROOT/.venvs/light/bin/python"
CHANDRA="$ROOT/.venvs/chandra/bin/python"
SURYA="$ROOT/.venvs/surya/bin/python"
# Prefer chandra env for new HF VLMs (torch+transformers already there)
GPU_PY="${CHANDRA}"
if [[ ! -x "$GPU_PY" ]]; then GPU_PY="$SURYA"; fi
if [[ ! -x "$LIGHT" ]]; then LIGHT=python3; fi

ts() { date +%H:%M:%S; }
log() { echo "[$(ts)] $*"; }

# ---------- Phase 1: parallel CPU + API (no GPU contention) ----------
log "Phase 1: parallel CPU + cloud APIs"
pids=()

if command -v tesseract >/dev/null; then
  log "start tesseract"
  "$LIGHT" scripts/run_tesseract.py > logs/tesseract.log 2>&1 &
  pids+=($!)
fi

if [[ -x "$ROOT/.venvs/light/bin/python" ]]; then
  log "start easyocr CPU"
  "$LIGHT" scripts/run_easyocr.py > logs/easyocr.log 2>&1 &
  pids+=($!)
fi

log "start ocr.space engines 2+3"
"$LIGHT" scripts/run_ocrspace.py --engine 0 --language auto --parallel 1 > logs/ocrspace.log 2>&1 &
pids+=($!)

# also try language=fas on engine 3 only (Persian-capable)
log "start ocr.space e3 fas"
"$LIGHT" scripts/run_ocrspace.py --engine 3 --language fas --parallel 1 > logs/ocrspace_fas.log 2>&1 &
pids+=($!)

fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    log "phase1 worker $pid failed"
    fail=1
  fi
done
log "Phase 1 done (fail=$fail)"

# ---------- Phase 2: sequential GPU models ----------
log "Phase 2: sequential GPU models"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader || true

run_gpu() {
  local name="$1"
  shift
  log "GPU start: $name"
  # free any leftover
  if command -v nvidia-smi >/dev/null; then
    :
  fi
  if "$@" > "logs/${name}.log" 2>&1; then
    log "GPU ok: $name"
  else
    log "GPU fail: $name (see logs/${name}.log)"
  fi
  # brief pause for VRAM release
  sleep 2
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader || true
}

# dots.ocr via chandra/surya torch stack
if [[ -x "$GPU_PY" ]]; then
  run_gpu dots "$GPU_PY" scripts/run_dots.py
  run_gpu deepseek "$GPU_PY" scripts/run_deepseek_ocr.py
fi

# EasyOCR on GPU only if still free enough and light venv has torch cuda — skip by default
# (CPU EasyOCR already ran)

log "Phase 3: regenerate report"
"$LIGHT" scripts/make_report.py > logs/report.log 2>&1 || python3 scripts/make_report.py
log "Done. See benchmarks/report.md and logs/"
