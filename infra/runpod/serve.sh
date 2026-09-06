#!/usr/bin/env bash
# Start vLLM directly on the pod (no Docker: RunPod pods are already containers).
# Flags mirror infra/docker/Dockerfile.vllm; keep them in sync.
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-outputs/merged}"   # or a HF Hub repo id, e.g. <user>/invoice-extract-qwen2.5-3b
PORT="${PORT:-8001}"

# A local path must hold a merged HF checkpoint; anything else is treated as a Hub repo id.
if [ -d "$MODEL_DIR" ] && [ ! -e "$MODEL_DIR/config.json" ]; then
  echo "No model at $MODEL_DIR. Run 'make train' first or set MODEL_DIR=<hf-repo-id>." >&2
  exit 1
fi

exec uv run --extra serve python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_DIR" \
  --served-model-name invoice-extract-qwen2.5-3b \
  --max-model-len 4096 \
  --guided-decoding-backend xgrammar \
  --gpu-memory-utilization 0.85 \
  --host 0.0.0.0 \
  --port "$PORT"
