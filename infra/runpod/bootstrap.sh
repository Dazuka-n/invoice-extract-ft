#!/usr/bin/env bash
# One-shot RunPod bootstrap. Safe to re-run: every step is a no-op if already done.
# Usage (inside the pod's web terminal or ssh):
#   curl -fsSL https://raw.githubusercontent.com/<user>/invoice-extract-ft/main/infra/runpod/bootstrap.sh | bash
# or, after a manual clone: bash infra/runpod/bootstrap.sh
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/<user>/invoice-extract-ft.git}"
WORKDIR="${WORKDIR:-/workspace/invoice-extract-ft}"   # /workspace is the persistent volume on RunPod

echo "==> GPU sanity"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
  || { echo "nvidia-smi failed: pick a GPU pod (A10 / RTX 4090 / L4, >= 24 GB)"; exit 1; }

echo "==> apt deps"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends git curl build-essential > /dev/null

echo "==> uv"
if ! command -v uv > /dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
uv --version

echo "==> repo"
if [ -d "$WORKDIR/.git" ]; then
  git -C "$WORKDIR" pull --ff-only
else
  git clone "$REPO_URL" "$WORKDIR"
fi
cd "$WORKDIR"

echo "==> python deps (train extra: unsloth, trl, torch...)"
uv sync --extra train

echo "==> hf / wandb caches on the persistent volume"
mkdir -p /workspace/.cache/huggingface
grep -q HF_HOME ~/.bashrc 2>/dev/null || echo 'export HF_HOME=/workspace/.cache/huggingface' >> ~/.bashrc
export HF_HOME=/workspace/.cache/huggingface

cat <<NEXT

Bootstrap complete. Next:
  cd $WORKDIR
  cp .env.example .env && nano .env        # ANTHROPIC_API_KEY, WANDB_API_KEY
  make train                               # ~35-50 min on a 24 GB GPU (estimate)
  bash infra/runpod/serve.sh               # vLLM on :8001, expose the port in the pod settings
See infra/runpod/README.md for the full walkthrough and cost notes.
NEXT
