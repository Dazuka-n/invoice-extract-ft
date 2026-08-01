.PHONY: dev test eval lint fmt generate filter train serve money-table

N ?= 3000
SYSTEM ?= finetuned

dev:            ## install everything needed for data + eval work
	uv sync --extra dev

test:
	uv run pytest tests/unit

lint:
	uv run ruff check . && uv run ruff format --check . && uv run mypy

fmt:
	uv run ruff format . && uv run ruff check --fix .

generate:       ## synthetic invoices -> data/synthetic/raw.jsonl
	uv run invoice-extract generate --n $(N)

filter:         ## schema validation + LLM judge -> data/splits/{train,val,test}.jsonl + rejection report
	uv run invoice-extract filter

train:          ## QLoRA on one GPU (run on RunPod, see infra/runpod)
	uv run --extra train python -m invoice_extract.training.train --config src/invoice_extract/training/config.yaml

serve:          ## vLLM OpenAI-compatible endpoint on :8001
	docker compose -f infra/docker/compose.yml up vllm

eval:           ## field exact-match + latency + cost for one system
	uv run invoice-extract eval --system $(SYSTEM)

money-table:    ## all three systems -> eval-results/money-table.md
	uv run invoice-extract money-table
