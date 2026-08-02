# ADR-004: Serve with vLLM and xgrammar guided JSON

Status: Accepted · Date: 2026-12-01

## Context
The eval compares three systems through one `InvoiceExtractor`. The fine-tuned model
needs a server that is fast enough to make the latency column meaningful, speaks the
same wire protocol as the hosted baselines, and does not let a 3B model emit broken JSON.

## Options considered
1. **vLLM, OpenAI-compatible server.** Continuous batching + PagedAttention; built-in
   guided decoding (xgrammar backend) via `response_format` / `guided_json`.
2. **HF `transformers` `generate()` behind FastAPI.** Simple, no batching, 5-10x
   lower throughput; JSON validity left to the model.
3. **llama.cpp / Ollama with GBNF grammars.** Good on CPU, slower on a datacentre GPU,
   and a second client code path.

## Decision
vLLM (`infra/docker/Dockerfile.vllm`, `infra/runpod/serve.sh`) serving the merged
16-bit model as `invoice-extract-qwen2.5-3b` on :8001 with
`--guided-decoding-backend xgrammar`. The client passes `json_schema()` from
`domain/schema.py` as the guided schema.

## Consequences
+ One `openai` client hits vLLM and (via the Anthropic adapter) the baselines; the
  comparison measures models, not plumbing.
+ Parse failures for the 3B model drop to ~0; the eval measures field accuracy instead
  of JSON hygiene.
+ Batching makes the throughput / cost-per-1k-invoices figure credible.
- Guided decoding adds per-token mask overhead (a few ms/token with xgrammar); latency
  is reported with it on, since that is how it would ship.
- Guided decoding can hide a model that has not actually learned the format; ADR-006's
  exact-match metric still catches wrong values.
