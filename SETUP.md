# Setup & Run Guide: invoice-extract-ft

Fine-tune Qwen2.5-3B for invoice → structured JSON extraction. Synthetic data pipeline (frontier model generates gold JSON, rendered locally via 8 templates + OCR noise), filtered by schema/arithmetic/text checks + LLM judge with rejection rate reported. QLoRA via Unsloth on a rented GPU (RunPod). vLLM OpenAI-compatible serving with guided JSON decoding. "Money table" eval comparing fine-tuned 3B vs prompted Haiku vs Sonnet on field exact-match, cost per 1k docs, and p95 latency.

## Prerequisites

| Tool | Version | Why | Install hint |
|------|---------|-----|--------------|
| Python | ≥3.11 (project uses 3.12) | `requires-python` | `uv python install 3.12` |
| uv | ≥0.5 | Package manager, runs CLI | `pipx install uv` |
| Docker Desktop + compose | ≥2.20 | Local vLLM serving (`make serve`) | Docker Desktop installer |
| make | any | Makefile targets | Git for Windows includes it |
| git | ≥2.40 | Version control | Git for Windows |
| NVIDIA GPU + drivers | 24 GB VRAM (A10 / RTX 4090) | Training (QLoRA) + vLLM serving | **On laptop: not needed** (RunPod used); on GPU box: NVIDIA Container Toolkit |
| RunPod account | — | Rent GPU for training/serving | https://runpod.io |

**No GPU on laptop needed** — the heavy steps run on RunPod. Laptop does data generation, filtering, and eval (pointing at the pod).

## Accounts & credentials

| Env var | Where to get it | Plan / scopes | What breaks without it | Approx. cost |
|---------|-----------------|---------------|------------------------|--------------|
| `ANTHROPIC_API_KEY` | https://console.anthropic.com | Messages API access | Data generation, judge filtering, prompted baselines in eval | ~$5–15 for full pipeline (3k examples × ~3 calls each) |
| `WANDB_API_KEY` (optional) | https://wandb.ai | API key | Training loss curves not logged | Free |
| `HF_TOKEN` (optional) | https://huggingface.co/settings/tokens | Write access | Push merged model to Hub | Free |
| `VLLM_BASE_URL` | Your RunPod pod proxy URL | — | Eval against fine-tuned model | Included in pod cost |
| RunPod account | https://runpod.io | Credit card on file | GPU rental for train + serve | ~$0.44/h (A10) |
| GitHub secrets (CI) | Repo → Settings → Secrets | `ANTHROPIC_API_KEY` | CI eval gate | Free |

`ANTHROPIC_API_KEY` is **required**. `WANDB_API_KEY` and `HF_TOKEN` optional.

## Environment variables

From `.env.example` and `src/invoice_extract/core/config.py`:

| Variable | Default | Required? | Meaning |
|----------|---------|-----------|---------|
| `ANTHROPIC_API_KEY` | — | **yes** | Frontier model access (generator, judge, baselines) |
| `GENERATOR_MODEL` | `claude-sonnet-5-5` | no | Model for gold JSON generation |
| `JUDGE_MODEL` | `claude-sonnet-5-5` | no | Model for LLM judge filtering |
| `BASELINE_SMALL_MODEL` | `claude-haiku-5-5` | no | Prompted baseline for money table |
| `BASELINE_LARGE_MODEL` | `claude-sonnet-5-5` | no | Prompted baseline for money table |
| `VLLM_BASE_URL` | `http://localhost:8001/v1` | no | vLLM OpenAI-compatible endpoint |
| `VLLM_MODEL` | `invoice-extract-qwen2.5-3b` | no | Served model name |
| `N_SYNTHETIC` | `3000` | no | Target examples to generate |
| `JUDGE_MIN_SCORE` | `4` | no | Judge threshold (1–5); higher = stricter |
| `SEED` | `42` | no | Reproducibility seed |
| `WANDB_API_KEY` | (empty) | no | Weights & Biases logging |
| `WANDB_PROJECT` | `invoice-extract-ft` | no | W&B project name |
| `LOG_LEVEL` | `INFO` | no | Structlog level |
| `PRICE_IN_SMALL` | `1.0` | no | $/M input tokens (Haiku) for cost model |
| `PRICE_OUT_SMALL` | `5.0` | no | $/M output tokens (Haiku) |
| `PRICE_IN_LARGE` | `3.0` | no | $/M input tokens (Sonnet) |
| `PRICE_OUT_LARGE` | `15.0` | no | $/M output tokens (Sonnet) |
| `GPU_USD_PER_HOUR` | `0.44` | no | GPU hourly rate for money table (A10 community) |
| `DATA_DIR` | `data` | no | Data root directory |

> `.env.example` is committed; `.env` is **never** committed. Copy and fill in `ANTHROPIC_API_KEY`.

## Local development (step by step)

### Laptop: data pipeline (no GPU)

```bash
# 1. Clone & enter
git clone <your-fork> invoice-extract-ft && cd invoice-extract-ft

# 2. Environment
cp .env.example .env
# Edit .env → add ANTHROPIC_API_KEY

# 3. Install dev deps
make dev
# or: uv sync --extra dev

# 4. Generate synthetic invoices (~3k = ~$3, 10 min)
make generate N=3000
# Output: data/synthetic/raw.jsonl

# 5. Filter: schema + arithmetic + text + dedupe + LLM judge
make filter
# Output: data/splits/{train,val,test}.jsonl + filter-report.md + rejections.jsonl
# Prints the rejection report (see docs/evals.md for column meanings)
```

### RunPod: training + serving (GPU)

```bash
# 1. Rent a pod (A10 24 GB ≈ $0.44/h, 4090 ≈ $0.69/h)
# Template: runpod/pytorch (CUDA 12.x), 50 GB volume at /workspace, expose TCP 8001

# 2. Bootstrap inside the pod (web terminal or ssh)
curl -fsSL https://raw.githubusercontent.com/<user>/invoice-extract-ft/main/infra/runpod/bootstrap.sh | bash
cd /workspace/invoice-extract-ft
cp .env.example .env && nano .env   # ANTHROPIC_API_KEY, WANDB_API_KEY

# 3. Train (QLoRA via Unsloth, ~35-50 min, ~$0.30-0.50)
make train
# == uv run --extra train python -m invoice_extract.training.train --config src/invoice_extract/training/config.yaml
# Output: outputs/merged/ (16-bit merged model for vLLM)
# Logs to W&B project "invoice-extract-ft"

# 4. Serve on the same pod (no Docker inside pod)
bash infra/runpod/serve.sh
# vLLM on 0.0.0.0:8001 with guided JSON (xgrammar)
# RunPod proxy URL shown under Connect: https://<pod-id>-8001.proxy.runpod.net
```

### Laptop: evaluation (pointing at pod)

```bash
# 5. Set the pod's proxy URL
export VLLM_BASE_URL=https://<pod-id>-8001.proxy.runpod.net/v1

# 6. Evaluate fine-tuned model on test split
make eval SYSTEM=finetuned
# Output: eval-results/<ts>-finetuned.json

# 7. Money table (all three systems)
make money-table
# Output: eval-results/money-table.md (table ready for README)
```

## CLI reference (`invoice-extract`)

```bash
invoice-extract generate [--n 3000]        # synthetic invoices → data/synthetic/raw.jsonl
invoice-extract filter                     # validate + judge → splits + report
invoice-extract split                      # 80/10/10 split (train/val/test)
invoice-extract eval [--system finetuned] [--limit N]   # exact-match + cost + p95
invoice-extract money-table [--limit N]    # all 3 systems → eval-results/money-table.md
```

## Running tests and evals

| Command | What it runs | Needs |
|---------|--------------|-------|
| `make test` | `pytest tests/unit` (72 tests, 1 skipped) | `make dev` |
| `make eval` | `invoice-extract eval` on test split | Running vLLM + `ANTHROPIC_API_KEY` |
| `make money-table` | `invoice-extract money-table` | Same + 3 systems running |

### Eval details

- `tests/evals/baseline.json` — committed `doc_exact_match` baseline for fine-tuned system.
- `tests/evals/run.py` — `run_eval(system, examples, extractor)` computes field exact-match, doc exact-match, line-item F1, parse fail %, p95 latency, cost per 1k docs.
- `tests/evals/cost.py` — cost model using `PRICE_*` and `GPU_USD_PER_HOUR`.
- `tests/evals/gate.py` — CLI `gate.py --baseline --results --system --max-drop` (used in CI).
- CI workflow (`.github/workflows/ci.yml`) runs `make generate --n 60` + `make filter` + `make eval` + gate (needs `ANTHROPIC_API_KEY` secret).

**Cost estimate**: Full money table = 3 systems × test split (≈300 examples) × ~3 calls each. ~$0.50–1.50 API + ~1h GPU serving ($0.44).

### Refreshing the baseline

```bash
make eval SYSTEM=finetuned
# Inspect eval-results/<ts>-finetuned.json → copy doc_exact_match to tests/evals/baseline.json
git add tests/evals/baseline.json
git commit -m "chore(eval): update finetuned baseline to X.XX"
```

## Running in Docker (full stack)

```bash
# Local vLLM serving (needs NVIDIA Container Toolkit + GPU)
docker compose -f infra/docker/compose.yml up vllm

# Service: vllm on port 8001
# Volumes: ../../outputs/merged:/models/merged (read-only), hf-cache
# Requires: outputs/merged/ exists (from make train)
# GPU: 1 GPU reserved, ipc: host for /dev/shm
```

## Deployment

### RunPod (the documented path)

See `infra/runpod/README.md` for the full walkthrough:

1. **Rent pod**: A10 24 GB community cloud, 50 GB volume, expose TCP 8001
2. **Bootstrap**: `bash infra/runpod/bootstrap.sh` (idempotent)
3. **Train**: `make train` (~40 min, outputs `outputs/merged/`)
4. **Serve**: `bash infra/runpod/serve.sh` (vLLM on :8001, proxy URL auto-provided)
5. **Eval from laptop**: `export VLLM_BASE_URL=... && make money-table`
6. **Stop pod** when done (forgotten pod = only real cost risk)

**Cost summary** (late 2025 community rates):
| Step | Time | A10 cost |
|------|------|----------|
| Bootstrap + data sync | ~10 min | $0.10 |
| Train (2 epochs) | ~40 min | $0.30 |
| Serve for eval + money-table | ~1 h | $0.50 |
| Buffer (debug/reruns) | 2–4 h | $1–2 |
| Anthropic tokens | — | $5–15 |
| **Total** | — | **~$10–20** |

### Optional: Push merged model to Hugging Face Hub

```bash
uv run --extra train huggingface-cli login
uv run --extra train huggingface-cli upload <user>/invoice-extract-qwen2.5-3b outputs/merged . \
  --repo-type model --commit-message "QLoRA merged 16-bit, 2 epochs"
```
Then anyone can serve without a pod: set `MODEL_DIR=<user>/invoice-extract-qwen2.5-3b` for `serve.sh`, or use the Hub comment in `infra/docker/compose.yml`.

## CI/CD

Workflows in `.github/workflows/`:
- `ci.yml` — on push/PR: lint → typecheck → unit tests → **generate (n=60) → filter → eval → gate** (needs `ANTHROPIC_API_KEY` secret)

**Required GitHub repository secrets**:
| Secret | Used by |
|--------|---------|
| `ANTHROPIC_API_KEY` | CI eval gate |

## Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| `generate` hangs / slow | Anthropic API rate limits | Add backoff (tenacity is configured); reduce `N_SYNTHETIC` for testing |
| `filter` judge rejects everything | `JUDGE_MIN_SCORE` too high or judge prompt issue | Lower to 3; check `data/splits/rejections.jsonl` for judge reasons |
| `make train` OOM (CUDA out of memory) | Batch size / seq len too high for 24 GB | In `training/config.yaml`: reduce `per_device_train_batch_size` (1), `max_seq_length` (4096), ensure `gradient_checkpointing=true` |
| `make train` "No module named unsloth" | `uv sync --extra train` not run | `uv sync --extra train` installs unsloth, trl, torch |
| vLLM fails to start: "No model at outputs/merged" | Training not done or wrong path | `ls outputs/merged/config.json` must exist; `make train` produces it |
| vLLM guided decoding errors (xgrammar) | Schema too complex / xgrammar version | Simplify schema or upgrade vLLM; check `VLLM_MODEL` matches served model name |
| `eval` 401/403 on `VLLM_BASE_URL` | Pod proxy URL wrong or pod stopped | RunPod Connect tab → copy proxy URL exactly; ensure pod is Running |
| `money-table` costs look wrong | `PRICE_*` / `GPU_USD_PER_HOUR` stale | Update `.env` with current pricing (Anthropic pricing page, RunPod pricing page) |
| `make filter` "text does not contain gold value" | OCR noise removed required text | Check `data/templates/` renderers; the 8 templates should embed all gold fields |
| W&B not logging | `WANDB_API_KEY` missing | Set in `.env` or `wandb login` on the pod |
| Windows path issues (long paths) | Python 260-char limit | `git config --system core.longpaths true` or use WSL |

## Make targets reference

| Target | Description |
|--------|-------------|
| `dev` | `uv sync --extra dev` |
| `test` | `uv run pytest tests/unit` |
| `lint` | `ruff check . && ruff format --check . && mypy` |
| `fmt` | `ruff format . && ruff check --fix .` |
| `generate` | `uv run invoice-extract generate --n $(N)` (default N=3000) |
| `filter` | `uv run invoice-extract filter` (validates, judges, writes splits + report) |
| `train` | `uv run --extra train python -m invoice_extract.training.train --config src/invoice_extract/training/config.yaml` |
| `serve` | `docker compose -f infra/docker/compose.yml up vllm` |
| `eval` | `uv run invoice-extract eval --system $(SYSTEM)` (default finetuned) |
| `money-table` | `uv run invoice-extract money-table` |

---

Full setup, credentials and troubleshooting: [SETUP.md](SETUP.md)