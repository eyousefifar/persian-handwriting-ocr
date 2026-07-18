#!/usr/bin/env bash
# Create pinned uv envs for dots.ocr + DeepSeek-OCR (8GB-friendly HF path).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.cache/uv}"
mkdir -p "$ROOT/.cache/uv" "$ROOT/.venvs"

echo "== DeepSeek-OCR (transformers 4.46.3) =="
uv venv "$ROOT/.venvs/deepseek" --python 3.12
uv pip install --python "$ROOT/.venvs/deepseek/bin/python" \
  torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python "$ROOT/.venvs/deepseek/bin/python" \
  transformers==4.46.3 tokenizers==0.20.3 einops addict easydict pillow \
  accelerate sentencepiece protobuf matplotlib requests

echo "== dots.ocr (transformers 4.51.3) =="
uv venv "$ROOT/.venvs/dots" --python 3.12
uv pip install --python "$ROOT/.venvs/dots/bin/python" \
  torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python "$ROOT/.venvs/dots/bin/python" \
  transformers==4.51.3 "tokenizers>=0.20,<0.22" accelerate pillow \
  qwen-vl-utils safetensors sentencepiece protobuf

echo "Done."
echo "  HF_HOME=$ROOT/.cache/hf $ROOT/.venvs/deepseek/bin/python $ROOT/scripts/run_deepseek_ocr.py"
echo "  HF_HOME=$ROOT/.cache/hf $ROOT/.venvs/dots/bin/python $ROOT/scripts/run_dots.py"
