# Architecture

How `invoice-extract-ft` turns a frontier-model API key and one rented GPU into a
fine-tuned 3B extractor plus a cost/accuracy/latency comparison. Everything below
names the real modules, constants and env vars; the ADRs in `docs/adr/` hold the why.

## 1. System context

```mermaid
flowchart LR
    Dev([Developer laptop]) -->|make generate / filter / eval| CLI[invoice-extract CLI]
    CLI -->|gold JSON, judge, baselines| ANT[Anthropic API<br/>claude-haiku-5-5 / claude-sonnet-5-5]
    CLI -->|OpenAI-compatible chat<br/>guided_json| VLLM[vLLM endpoint<br/>VLLM_BASE_URL]
    Pod([RunPod 24 GB GPU]) -->|make train| WB[Weights & Biases<br/>WANDB_PROJECT]
    Pod -->|serve.sh| VLLM
    CLI -->|data/, eval-results/| FS[(Local files)]
```

Two trust boundaries matter: the Anthropic key (`ANTHROPIC_API_KEY`, a `SecretStr`)
and the vLLM URL (`VLLM_BASE_URL`, default `http://localhost:8001/v1`). Nothing else
leaves the machine.

## 2. Container view

```mermaid
flowchart TB
    subgraph Laptop
        CLI[cli.py<br/>typer app invoice-extract]
        DATA[data/<br/>generate, templates, noise, filter, split]
        EVAL[evals/<br/>runner, metrics, cost, gate]
        SERV[serving/<br/>InvoiceExtractor, build_extractor]
        CORE[core/<br/>Settings, LLMClient adapters, jsonio, logging]
        DISK[(data/synthetic, data/splits,<br/>eval-results/)]
    end
    subgraph GPU pod
        TRAIN[training/train.py<br/>Unsloth QLoRA -> outputs/merged-16bit]
        VLLM[vLLM api_server<br/>:8001, served name invoice-extract-qwen2.5-3b]
    end
    ANT[Anthropic API]
    WB[W&B]

    CLI --> DATA & EVAL & SERV
    DATA & EVAL & SERV --> CORE
    CORE -->|AnthropicClient| ANT
    CORE -->|OpenAICompatibleClient| VLLM
    DATA --> DISK
    EVAL --> DISK
    DISK -.->|scp data/splits| TRAIN
    TRAIN --> WB
    TRAIN -->|merged 16-bit checkpoint| VLLM
```

- The laptop never imports torch. `training/train.py` keeps its heavy imports inside
  `main()` and is installed only with `uv sync --extra train` (pod side).
- vLLM is started by `infra/runpod/serve.sh` on the pod or `make serve`
  (`infra/docker/compose.yml`) on a Docker host. Flags are identical:
  `--max-model-len 4096 --guided-decoding-backend xgrammar --gpu-memory-utilization 0.85`.
- W&B is write-only from the trainer (`report_to="wandb"`); the laptop only reads an
  exported CSV or `trainer_state.json` via `training/plot_loss.py`.

## 3. Sequence diagrams

### 3.1 Data pipeline: `generate` -> `filter` -> `split`

```mermaid
sequenceDiagram
    participant U as make generate N=3000
    participant G as SyntheticGenerator
    participant A as AnthropicClient
    participant T as templates.render
    participant F as DataFilter
    participant S as split / to_chat_format
    participant D as data/

    U->>G: generate(n, concurrency=8)
    G->>D: read raw.jsonl ids (resume)
    loop each missing id syn-{SEED}-{i:05d}
        G->>A: complete(GENERATOR_SYSTEM + spec, max_tokens=2048)
        A-->>G: gold JSON text
        G->>G: parse_invoice_json (fail -> generator_failures.jsonl)
        G->>T: render(template, gold, rng)
        G->>D: append Example to synthetic/raw.jsonl
    end
    U->>F: make filter
    F->>F: check_schema (count n_schema_invalid)
    F->>F: check_arithmetic, check_text_mentions_gold, dedupe_key
    F->>A: judge survivors (JUDGE_SYSTEM, max_tokens=512)
    A-->>F: {"score", "reasons"}
    F->>D: splits/rejections.jsonl, splits/filtered.jsonl, filter-report.md
    F->>S: split(filtered, SEED)
    S->>D: train.jsonl, val.jsonl (chat format), test.jsonl (raw Example)
```

Notes: `filter` calls `split()` itself at the end, so `make filter` produces the
splits. Rows kept are those with `score >= JUDGE_MIN_SCORE` (default 4). Text is
rendered from the gold, never written by the LLM (ADR-003).

### 3.2 Training: `python -m invoice_extract.training.train --config config.yaml`

```mermaid
sequenceDiagram
    participant M as make train
    participant T as train.main
    participant U as unsloth.FastLanguageModel
    participant HF as datasets / tokenizer
    participant TR as trl.SFTTrainer
    participant W as W&B
    participant O as outputs/

    M->>T: --config src/invoice_extract/training/config.yaml
    T->>U: from_pretrained(base_model, max_seq_length=4096, load_in_4bit=True)
    T->>U: get_peft_model(r=16, alpha=32, dropout=0.05, 7 target_modules)
    T->>HF: load_dataset(json, train.jsonl, val.jsonl)
    T->>HF: apply_chat_template(messages) -> "text"
    T->>TR: SFTTrainer(SFTConfig: lr 2e-4, 2 epochs, bs 4 x ga 4, cosine, adamw_8bit)
    T->>TR: train_on_responses_only(instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")
    TR->>W: loss every logging_steps=10, eval every eval_steps=50
    TR-->>T: trained adapters
    T->>O: save_pretrained_merged(merged_dir=outputs/merged-16bit, save_method="merged_16bit")
    T->>O: optional save_pretrained_gguf(q8_0) if save_gguf_q8
```

`train_on_responses_only` masks every token before the assistant marker so loss
is computed only on the gold JSON (ADR-005). The merge produces a plain HF
checkpoint vLLM can load without PEFT.

### 3.3 Evaluation: `money-table`

```mermaid
sequenceDiagram
    participant C as cli.money_table
    participant F as build_extractor
    participant R as run_eval
    participant X as InvoiceExtractor
    participant L as LLMClient
    participant M as metrics
    participant K as cost.system_cost
    participant O as eval-results/

    C->>C: _load_examples(data/splits/test.jsonl)[:limit]
    loop for s in SYSTEMS (finetuned, haiku, sonnet)
        C->>F: build_extractor(s, settings)
        F-->>C: InvoiceExtractor(client, model, use_guided_json)
        C->>R: run_eval(s, examples, extractor, out_dir=EVAL_DIR)
        loop each example, Semaphore(8)
            R->>X: extract(text)
            X->>L: complete(build_extraction_messages, max_tokens=2048, json_schema?)
            L-->>X: Completion(text, tokens, latency_ms)
            X->>X: parse_invoice_json; on ExtractionError one repair turn
            X-->>R: ExtractionResult(invoice|None, error, usage)
            R->>M: score_document -> DocScore
        end
        R->>M: aggregate(per_doc) -> Summary
        R->>K: system_cost(s, summary, settings)
        R->>O: {s}-{timestamp}.json, {s}-predictions.jsonl
    end
    C->>O: build_money_table(results) -> money-table.md
```

The same `InvoiceExtractor` and prompt serve all three systems; only the
`LLMClient` and the `use_guided_json` flag differ (ADR-004).

## 4. Data model

```mermaid
classDiagram
    class Invoice {
        invoice_number: str
        invoice_date: date
        due_date: date|None
        currency: Currency
        vendor: Party
        customer: Party
        line_items: tuple~LineItem~
        subtotal: Decimal
        tax_amount: Decimal
        total: Decimal
    }
    class Party { name; address|None; tax_id|None }
    class LineItem { description; quantity; unit_price; amount }
    class Example {
        id: str  syn-SEED-00042
        text: str
        gold: Invoice
        source: "synthetic"
        template: str
    }
    class JudgeVerdict { score: 1..5; reasons: tuple~str~ }
    class FilterReport { total; kept; rejected_by: dict~RejectionReason,int~ }
    class DocScore { fields: dict~str,bool~; line_items_f1; doc_exact; parse_failed; latency_ms; tokens }
    class Summary { field_accuracy; macro_field_accuracy; doc_exact_match_rate; line_items_f1_mean; parse_failure_rate; p50_ms; p95_ms; mean tokens }
    class EvalResult { system; model; n; summary: Summary; cost_per_1k_docs; started_at; git_sha }
    Invoice *-- Party
    Invoice *-- LineItem
    Example *-- Invoice
    EvalResult *-- Summary
```

All domain models are frozen Pydantic with `extra="forbid"` (`_Strict` / `_Frozen`).
`Invoice` also strips whitespace and rejects `due_date < invoice_date`.
`SCALAR_FIELDS` (10 dotted paths) in `domain/schema.py` defines what the eval compares.

Chat-format row (train/val only), produced by `data/split.to_chat_format`:

```json
{"messages": [
  {"role": "system",    "content": "<EXTRACTION_SYSTEM incl. compact JSON Schema>"},
  {"role": "user",      "content": "Invoice text:\n\n<rendered text>"},
  {"role": "assistant", "content": "<gold Invoice.model_dump_json()>"}
]}
```

Files (all `*.jsonl` under `data/` are gitignored; `DATA_DIR` defaults to `data`):

| Path | Writer | Content |
|---|---|---|
| `data/synthetic/raw.jsonl` | `generate` | `Example` rows, appended, resumable by id |
| `data/synthetic/generator_failures.jsonl` | `generate` | gold JSON the generator produced that failed `Invoice` validation |
| `data/splits/rejections.jsonl` | `filter` | `{id, reason, score?, reasons}` per rejected example |
| `data/splits/filtered.jsonl` | `filter` | kept `Example` rows |
| `data/splits/filter-report.md` | `filter` | `FilterReport.to_markdown()` |
| `data/splits/train.jsonl`, `val.jsonl` | `split` | chat-format rows |
| `data/splits/test.jsonl` | `split` | raw `Example` rows for the eval |
| `eval-results/<system>-<UTC stamp>.json` | `run_eval` | `EvalResult` |
| `eval-results/<system>-predictions.jsonl` | `run_eval` | per-doc gold, pred, error, fields, F1 |
| `eval-results/money-table.md` | `money-table` | final table |

## 5. Cross-cutting concerns

**Configuration.** One `Settings` (`core/config.py`, pydantic-settings, reads `.env`,
`extra="ignore"`), cached by `get_settings()` with `lru_cache`. Env vars:
`ANTHROPIC_API_KEY` (required), `GENERATOR_MODEL`, `JUDGE_MODEL`,
`BASELINE_SMALL_MODEL`, `BASELINE_LARGE_MODEL`, `VLLM_BASE_URL`, `VLLM_MODEL`,
`BASE_MODEL`, `DATA_DIR`, `N_SYNTHETIC` (>= 10), `JUDGE_MIN_SCORE` (1..5), `SEED`,
`PRICE_IN_SMALL`, `PRICE_OUT_SMALL`, `PRICE_IN_LARGE`, `PRICE_OUT_LARGE`,
`GPU_USD_PER_HOUR`, `WANDB_PROJECT`, `LOG_LEVEL`. Training hyperparameters live in
`training/config.yaml`, not in `Settings`.

**Logging.** `core/logging.configure_logging` sets up structlog JSON lines to stdout
with ISO UTC timestamps; called once from the typer callback with `LOG_LEVEL`.
`request_context()` can bind a `request_id` contextvar (currently unused by callers).

**Errors.** `core/exceptions.py`: `AppError` base, `UpstreamLLMError(provider, status,
detail)`, `ExtractionError`, `DataError`. Adapters raise; `cli._run` catches `AppError`
exactly once and exits 1. Generator and filter catch `UpstreamLLMError` per example
and keep going (failure logged, example dropped or scored 1).

**Retries.** `AnthropicClient` disables SDK retries (`max_retries=0`) and wraps
`messages.create` in tenacity: retry on 429 and 5xx or connection errors,
`wait_random_exponential(multiplier=1, max=30)`, `stop_after_attempt(6)`.
`OpenAICompatibleClient` has no retry layer. `InvoiceExtractor` does one semantic
repair retry on invalid JSON; `Completion.__add__` folds both attempts' tokens and
latency into one usage record.

**Concurrency.** asyncio throughout. `SyntheticGenerator.generate` uses
`asyncio.Semaphore(8)` and `as_completed`; `DataFilter` judges with `Semaphore(8)`
via `gather`; `run_eval` uses `Semaphore(DEFAULT_CONCURRENCY=8)`. The GPU cost model
assumes the same `DEFAULT_CONCURRENCY=8` in-flight slots (`evals/cost.py`). File
writes in the runner go through `asyncio.to_thread`.

## 6. Decision log

| ADR | Decision | Where it shows up in code |
|---|---|---|
| [001](adr/001-qwen2.5-3b-base-model.md) | Qwen2.5-3B-Instruct (bnb-4bit) as base | `config.yaml: base_model` |
| [002](adr/002-unsloth-over-axolotl.md) | Unsloth wrapping TRL `SFTTrainer` | `training/train.py`, `pyproject` `train` extra |
| [003](adr/003-synthetic-data-with-judge-filter.md) | Gold JSON from LLM, text rendered locally, cheap checks then judge | `data/generate.py`, `data/templates.py`, `data/filter.py`, `RejectionReason` |
| [004](adr/004-vllm-with-guided-json.md) | vLLM with xgrammar guided JSON, OpenAI-compatible | `OpenAICompatibleClient.extra_body["guided_json"]`, `serve.sh`, `Dockerfile.vllm` |
| [005](adr/005-loss-on-assistant-tokens-only.md) | Loss on assistant tokens only | `train_on_responses_only(..., response_part="<\|im_start\|>assistant\n")` |
| [006](adr/006-exact-match-over-fuzzy-metrics.md) | Exact match after normalisation as headline | `evals/metrics.py: normalize_value, document_exact_match`, `SCALAR_FIELDS` |
