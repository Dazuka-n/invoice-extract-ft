# Training and serving on RunPod

One rented 24 GB GPU is enough for the whole project: QLoRA fine-tune, then vLLM serving
for the eval. Budget **~$10-20 total**. All durations and prices below are estimates from
late 2025 community-cloud rates; check the RunPod pricing page before you start.

## 1. Rent a pod

| GPU | VRAM | ~$/h (community) | Notes |
|---|---|---|---|
| A10 | 24 GB | 0.44 | Cheapest that fits; what `gpu_usd_per_hour` in `core/config.py` assumes |
| RTX 4090 | 24 GB | 0.69 | ~1.5-2x faster training, so similar total cost |

- Template: **`runpod/pytorch`** (any recent CUDA 12.x tag).
- Volume: 50 GB at `/workspace` (base model ~2 GB, merged 16-bit output ~6 GB, HF cache).
- Expose **TCP port 8001** under *Edit Pod -> Expose TCP Ports* if you will serve from the pod
  (step 4). You can add it later; it needs a pod restart.

## 2. Bootstrap

Open the web terminal (or ssh) and run:

```bash
curl -fsSL https://raw.githubusercontent.com/<user>/invoice-extract-ft/main/infra/runpod/bootstrap.sh | bash
cd /workspace/invoice-extract-ft
cp .env.example .env
nano .env   # set ANTHROPIC_API_KEY (eval only) and WANDB_API_KEY
```

`bootstrap.sh` is idempotent: apt deps, `uv`, clone-or-pull, `uv sync --extra train`,
`nvidia-smi` sanity check. Re-run it after a pod restart.

You need the training split on the pod. Either run `make generate && make filter` there
(costs Anthropic tokens, ~10 min), or `scp`/`rsync` your local `data/splits/` into the
same path. `data/splits/*.jsonl` is gitignored on purpose.

## 3. Train

```bash
make train
# == uv run --extra train python -m invoice_extract.training.train --config src/invoice_extract/training/config.yaml
```

- Expected wall time: **~35-50 min** for 2 epochs on ~2.4k examples at seq 4096 with
  Unsloth on an A10; faster on a 4090. Estimate, not a promise: first run also downloads
  `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` (~2 GB).
- Watch loss in W&B (project `invoice-extract-ft`, from `WANDB_PROJECT`).
- Output: merged 16-bit model in `outputs/merged/` (what vLLM serves). Adapter weights land
  next to it.
- Cost: ~$0.40-0.60 on an A10.

## 4. Serve on the same pod

```bash
bash infra/runpod/serve.sh
# vLLM OpenAI-compatible API on 0.0.0.0:8001, guided JSON via xgrammar
curl -s localhost:8001/health && curl -s localhost:8001/v1/models | head
```

`make serve` uses Docker Compose, which does not work inside a RunPod pod (no nested
Docker); `serve.sh` runs the same vLLM flags directly. Model load takes ~2-3 min.

## 5. Run the eval from your laptop

RunPod proxies exposed TCP ports as `https://<pod-id>-8001.proxy.runpod.net`
(shown under *Connect*). On your laptop:

```bash
export VLLM_BASE_URL=https://<pod-id>-8001.proxy.runpod.net/v1
make eval                 # finetuned only
make money-table          # finetuned vs Haiku vs Sonnet -> eval-results/money-table.md
```

Budget ~1 h of serving ($0.44-0.69) for the full money-table run plus retries.
**Stop the pod when done**; a forgotten pod is the only way this project costs real money.

## 6. Publish the merged model (optional)

```bash
uv run --extra train huggingface-cli login
uv run --extra train huggingface-cli upload <user>/invoice-extract-qwen2.5-3b outputs/merged . \
  --repo-type model --commit-message "QLoRA merged 16-bit, 2 epochs"
```

Then anyone can serve it without the pod: set `MODEL_DIR=<user>/invoice-extract-qwen2.5-3b`
for `serve.sh`, or follow the Hub comment in `infra/docker/compose.yml`.

## Cost summary

| Step | Time | A10 cost |
|---|---|---|
| Bootstrap + data sync | ~10 min | $0.10 |
| Train (2 epochs) | ~40 min | $0.30 |
| Serve for eval + money-table | ~1 h | $0.50 |
| Debugging / reruns buffer | 2-4 h | $1-2 |
| Anthropic tokens (generation, judge, baselines) | | $5-15 |
| **Total** | | **~$10-20** |
