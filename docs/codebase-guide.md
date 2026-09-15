# Codebase guide

About 2.2k lines of Python under `src/invoice_extract/`. This page tells you where to
start, what may import what, and the non-obvious behaviour in each module.

## Reading order

1. `domain/schema.py` (the `Invoice` target and `SCALAR_FIELDS`), then `domain/prompts.py`.
2. `core/llm.py` (`LLMClient` port and the two adapters) and `core/jsonio.py`.
3. `serving/extractor.py` and `serving/factory.py`: the one call path every system shares.
4. `evals/metrics.py`, `evals/cost.py`, `evals/runner.py`: how a prediction becomes a table row.
5. `data/generate.py`, `data/templates.py`, `data/noise.py`, `data/filter.py`, `data/split.py`.
6. `cli.py` to see the wiring, then `training/train.py` and `config.yaml`.

## Dependency rule

```mermaid
flowchart TD
    CLI[cli.py] --> DATA[data/] & EVALS[evals/] & SERVING[serving/]
    EVALS --> SERVING
    DATA & EVALS & SERVING --> CORE[core/]
    CORE --> DOMAIN[domain/]
    DATA & EVALS & SERVING --> DOMAIN
    TRAIN[training/] -.->|reads data/splits/*.jsonl only| DATA
```

- `domain/` imports nothing from the project except itself. No I/O.
- `core/` holds config, the `LLMClient` protocol, vendor SDK adapters, JSONL I/O, logging,
  exceptions. It may import `domain/` (for `Invoice` parsing) but nothing above it.
- `data/`, `serving/`, `evals/` depend on `core/` and `domain/` only; `evals/runner.py`
  additionally uses `serving.InvoiceExtractor`.
- `cli.py` is the only module that constructs vendor clients from `Settings`
  (via `AnthropicClient(...)` directly and `serving.factory.build_extractor`).
- `training/` has no import edge to the package at all; it shares the chat template
  markers by convention with `data/split.to_chat_format`.

## Module map

| File | Role | Key names |
|---|---|---|
| `cli.py` | typer app `invoice-extract`: `generate`, `filter`, `split`, `eval`, `money-table` | `_paths`, `_run`, `EVAL_DIR`, `_load_examples` |
| `core/config.py` | typed settings from env and `.env` | `Settings`, `get_settings` |
| `core/exceptions.py` | error hierarchy caught once at the CLI | `AppError`, `UpstreamLLMError`, `ExtractionError`, `DataError` |
| `core/jsonio.py` | JSONL read/write/append; lenient JSON to `Invoice` | `read_jsonl`, `write_jsonl`, `append_jsonl`, `extract_json_object`, `parse_invoice_json` |
| `core/llm.py` | `LLMClient` port, Anthropic and OpenAI-compatible adapters | `Completion`, `LLMClient`, `AnthropicClient`, `OpenAICompatibleClient` |
| `core/logging.py` | structlog JSON configuration | `configure_logging`, `get_logger`, `request_context` |
| `domain/schema.py` | strict extraction target and eval field list | `Invoice`, `Party`, `LineItem`, `Currency`, `SCALAR_FIELDS`, `json_schema` |
| `domain/models.py` | pipeline objects | `Example`, `JudgeVerdict`, `RejectionReason`, `FilterReport` |
| `domain/prompts.py` | every prompt string | `EXTRACTION_SYSTEM`, `GENERATOR_SYSTEM`, `JUDGE_SYSTEM`, `build_extraction_messages` |
| `data/generate.py` | gold JSON from the frontier model, text rendered locally | `SyntheticGenerator`, `_spec`, `GENERATOR_MAX_TOKENS`, `MAX_LINE_ITEMS` |
| `data/templates.py` | eight plain-text invoice layouts | `TEMPLATES`, `render`, `SAMPLE_INVOICE` |
| `data/noise.py` | OCR-style character corruption | `add_ocr_noise` |
| `data/filter.py` | cheap checks then LLM judge | `check_schema`, `check_arithmetic`, `check_text_mentions_gold`, `dedupe_key`, `DataFilter` |
| `data/split.py` | stratified 80/10/10 split and TRL chat rows | `split`, `to_chat_format`, `SPLIT_NAMES` |
| `serving/extractor.py` | the single extraction path with one repair retry | `InvoiceExtractor`, `ExtractionResult`, `EXTRACTION_MAX_TOKENS` |
| `serving/factory.py` | system name to client plus extractor | `SYSTEMS`, `build_extractor` |
| `evals/metrics.py` | pure scoring | `normalize_value`, `field_exact_match`, `line_items_f1`, `document_exact_match`, `aggregate`, `percentile` |
| `evals/cost.py` | USD per 1k docs, two regimes | `CostModel`, `system_cost`, `DEFAULT_CONCURRENCY` |
| `evals/runner.py` | run one system, persist, build the table | `run_eval`, `EvalResult`, `build_money_table`, `MONEY_TABLE_HEADER` |
| `evals/gate.py` | CI regression check against `tests/evals/baseline.json` | `check_regression`, `GateResult`, `DEFAULT_MAX_DROP`, `main` |
| `training/train.py` | Unsloth QLoRA, responses-only loss, 16-bit merge | `main`, `_INSTRUCTION_PART`, `_RESPONSE_PART` |
| `training/config.yaml` | all hyperparameters | `base_model`, `lora`, `train`, `merged_dir` |
| `training/plot_loss.py` | stdlib SVG loss curve from `trainer_state.json` or a W&B CSV | `read_series`, `render_svg` |

Tests: `tests/unit/` uses `conftest.FakeLLM` (scripted `LLMClient`) and `make_invoice`;
no mocking of project code. `tests/evals/baseline.json` is data for the gate, not a test.

## Deep dives

### `core/config.py`
**Purpose** One `Settings` class for every runtime knob; `get_settings()` is an `lru_cache` singleton.
**Why it exists separately** CONTRIBUTING mandates pydantic-settings validated at startup; nothing else reads `os.environ`.
**Inputs-outputs** Env vars and `.env` in; a frozen-ish `Settings` instance out. `ANTHROPIC_API_KEY` is the only required field.
**Collaborators** `cli.py` (all commands), `serving/factory.py`, `evals/cost.py` (price fields), `evals/runner.py`.
**Extension points** Add a field with a default; it becomes an env var automatically. Price fields drive the cost column.
**Gotchas** Training reads `config.yaml` and `WANDB_PROJECT` directly, not `Settings`. Tests must `get_settings.cache_clear()` (see `settings_env` fixture).

### `core/llm.py`
**Purpose** `LLMClient` protocol plus `AnthropicClient` and `OpenAICompatibleClient`; both return a `Completion` with tokens and wall time.
**Why it exists separately** Services depend on the protocol so the eval swaps vendors without touching the extractor.
**Inputs-outputs** `messages`, `model`, `max_tokens`, `temperature`, optional `json_schema` in; `Completion(text, input_tokens, output_tokens, latency_ms)` out. Raises `UpstreamLLMError`.
**Collaborators** tenacity (Anthropic only), `anthropic.AsyncAnthropic(max_retries=0)`, `openai.AsyncOpenAI(api_key="EMPTY")`.
**Extension points** A third adapter only needs `complete()` with this signature; `conftest.FakeLLM` shows the minimum.
**Gotchas** `AnthropicClient` accepts `temperature` but never sends it, so generator (1.0), judge (0.0) and baselines (0.0) all run at API defaults; judge verdicts are not deterministic. System messages are concatenated into the `system` kwarg. `json_schema` on Anthropic maps to `output_config`, but no caller passes it (baselines use `use_guided_json=False`). On vLLM it becomes `extra_body={"guided_json": ...}`; the schema contains `anyOf` for every `Decimal` (`number | string`) and for `due_date`; if xgrammar rejects a construct, switch the server to `--guided-decoding-backend outlines`. `Completion.__add__` sums tokens and latency and keeps the second text.

### `core/jsonio.py`
**Purpose** orjson JSONL helpers and `parse_invoice_json`, the lenient model-output parser.
**Why it exists separately** Generator, filter, extractor and runner all need the same fence-stripping and error summarising.
**Inputs-outputs** `extract_json_object` returns the outermost `{...}` after removing ``` fences; `parse_invoice_json` returns an `Invoice` or raises `ExtractionError` with up to 8 `loc: msg` pairs.
**Collaborators** `Invoice.model_validate_json`; `_dump` serialises with `default=str` so `Decimal` and `date` round-trip as strings.
**Extension points** Add a new file format here, not in callers.
**Gotchas** `write_jsonl` truncates; `append_jsonl` is what makes `generate` resumable. `read_jsonl` skips blank lines only.

### `domain/schema.py` and `domain/models.py`
**Purpose** `Invoice` is the strict target; `Example`, `JudgeVerdict`, `RejectionReason`, `FilterReport` carry pipeline state.
**Why it exists separately** Pure, frozen, no I/O, imported by every layer.
**Inputs-outputs** `json_schema()` returns `Invoice.model_json_schema()` (about 2.1 kB compact) for the prompt and guided decoding. `SCALAR_FIELDS` lists the 10 dotted paths the eval compares.
**Collaborators** pydantic v2 (`frozen=True`, `extra="forbid"`, `str_strip_whitespace=True`).
**Extension points** Add a field to `Invoice`, then to `SCALAR_FIELDS` if it should be scored; the prompt updates itself from `_SCHEMA_TEXT`.
**Gotchas** `due_date` must not precede `invoice_date`. `line_items` is a tuple with `min_length=1`. `FilterReport.to_markdown` iterates `RejectionReason` and uses `rejected_by.get(r, 0)`, so a stage with zero rejections still prints a row; `rejected_by` itself only holds keys that occurred (plus `SCHEMA_INVALID`, always set by `DataFilter.run`).

### `domain/prompts.py`
**Purpose** The three system prompts, built once at import from the compact sorted JSON Schema.
**Why it exists separately** Training target, vLLM prompt and Claude prompt must be byte-identical or the eval compares prompts.
**Inputs-outputs** `build_extraction_messages(text)` returns `[system, user]` with the user turn `"Invoice text:\n\n{text}"`.
**Collaborators** `data/split.to_chat_format` appends the assistant turn; `serving/extractor.py` appends repair turns.
**Extension points** Rule changes to `EXTRACTION_SYSTEM` require retraining; the prompt is baked into `train.jsonl`.
**Gotchas** `_SCHEMA_TEXT` uses `sort_keys=True` and no spaces; any pydantic upgrade that changes schema output silently changes the trained prefix.

### `data/templates.py` and `data/noise.py`
**Purpose** Eight renderers `(Invoice, Random) -> str`: `indian_gst`, `us_services`, `eu_vat`, `uk`, `proforma`, `ocr_noisy`, `table_heavy`, `minimal_receipt`.
**Why it exists separately** Text derived from gold makes text/gold consistency structural (ADR-003); CI's `template-smoke` job runs `python -m invoice_extract.data.templates`.
**Inputs-outputs** `render(name, invoice, rng)`; the rng picks labels, date styles (`iso`, `dmy`, `mdy`, `dots`, `long`, `mon`) and money styles (`prefix`, `eu`, `code`, `bare`).
**Collaborators** `data/generate.py` picks the template per spec; `data/filter.check_text_mentions_gold` must still find number, total and vendor name.
**Extension points** Add a renderer and register it in `TEMPLATES`; `_LOCAL_TEMPLATE` or `_GENERIC_TEMPLATES` in `generate.py` decide when it is used.
**Gotchas** `_ocr_noisy` wraps `us_services`, `uk` or `indian_gst`, collapses whitespace, splits long lines, then calls `add_ocr_noise(rate=0.015, protect=(invoice_number, f"{total:,.2f}", vendor.name))`. `protect` is line based: any line containing an anchor is left untouched, so noise never corrupts the fields the filter checks verbatim. The default `rate=0.02` in `noise.py` is not what the template uses. `_rows` truncates descriptions to the column width, which can make long descriptions differ from gold.

### `data/generate.py`
**Purpose** `SyntheticGenerator.generate(n)` yields `Example` rows until `n` ids exist on disk.
**Why it exists separately** The only module that spends tokens on data creation; resumability is its main feature.
**Inputs-outputs** `GENERATOR_SYSTEM` plus a spec (industry, country, currency, 1..`MAX_LINE_ITEMS=8` items, `has_due_date`, `style_seed`) in; `Example(id="syn-{seed}-{i:05d}", text, gold, template)` appended to `raw.jsonl`.
**Collaborators** `parse_invoice_json`, `templates.render`, `append_jsonl`.
**Extension points** `_INDUSTRIES`, `_COUNTRY_CURRENCY`, `_LOCAL_TEMPLATE` tables; 50/50 local vs generic template.
**Gotchas** Per-example `random.Random(f"{seed}-{i}")`, so resuming reproduces the same spec and text. Gold that fails validation goes to `generator_failures.jsonl` and is not counted in `FilterReport`. `UpstreamLLMError` after 6 attempts drops the example with a warning, so `n` on disk may stay short; rerun to fill. `--n` is "examples to have", not "examples to add".

### `data/filter.py`
**Purpose** `check_*` pure functions, then `DataFilter.run` which judges survivors and writes `rejections.jsonl`.
**Why it exists separately** Rejection counts are a deliverable (ADR-003); cheap checks must run before any token is spent.
**Inputs-outputs** `list[Example]` plus `n_schema_invalid` in; `(kept, FilterReport)` out. Order: arithmetic, text mentions gold, duplicate, judge.
**Collaborators** `JUDGE_SYSTEM`, `JUDGE_MAX_TOKENS=512`, `ARITHMETIC_TOLERANCE=Decimal("0.02")`, `extract_json_object`.
**Extension points** Add a check to `_cheap_reject` and a member to `RejectionReason` (order matters for the report).
**Gotchas** An example is kept only when `verdict.score >= min_score` (`JUDGE_MIN_SCORE`, default 4, README explains why not 3). An unparseable judge reply or a failed judge call becomes `score=1` and is rejected, never silently kept. `_norm` strips every non-alphanumeric character, so `1,234.50` and `1.234,50` compare equal and text checks are layout-agnostic. Dedupe is `vendor|number|total` after `_norm`. `check_schema` runs in `cli.filter_cmd`, not inside `DataFilter`.

### `data/split.py`
**Purpose** Stratified shuffle by `template` into 80/10/10 and the TRL `{"messages": [...]}` format.
**Why it exists separately** Pure; unit tested without data files.
**Inputs-outputs** `split(examples, seed)` returns `{"train", "val", "test"}`; `to_chat_format(example)` appends `gold.model_dump_json()` as the assistant turn.
**Collaborators** `build_extraction_messages`; `cli.split` writes chat format for train/val and raw `Example` for test.
**Extension points** `ratios` parameter.
**Gotchas** `round()` per template group, so very small groups can send zero rows to val or test. Test rows keep `template`, which the runner writes into predictions for per-layout analysis.

### `serving/extractor.py` and `serving/factory.py`
**Purpose** `InvoiceExtractor.extract(text)`: one call, one repair turn on `ExtractionError`, total usage returned. `build_extractor(system, settings)` wires the three systems.
**Why it exists separately** The comparison must isolate the model; prompt, parser and retry policy are shared.
**Inputs-outputs** Text in; `ExtractionResult(invoice | None, error, usage: Completion)` out. `EXTRACTION_MAX_TOKENS=2048`, `temperature=0.0`.
**Collaborators** `json_schema()` when `use_guided_json=True` (finetuned only); `OpenAICompatibleClient(vllm_base_url, vllm_model)`; `AnthropicClient` with `baseline_small_model` or `baseline_large_model`.
**Extension points** A new system is one branch in `build_extractor` plus `SYSTEMS`; also update `evals/cost.system_cost` and its `KNOWN_SYSTEMS`.
**Gotchas** The repair turn re-sends the whole conversation, so a parse failure roughly doubles tokens and latency for that document, and this is intentionally counted. The `model` property is what lands in `EvalResult.model` and the money table.

### `evals/metrics.py`
**Purpose** Pure scoring: `normalize_value`, `field_exact_match`, `line_items_f1`, `document_exact_match`, `aggregate`.
**Why it exists separately** ADR-006: deterministic, no network, unit tested, reusable in CI.
**Inputs-outputs** `(pred: Invoice | None, gold: Invoice)` in; `DocScore` per doc, `Summary` per system.
**Collaborators** `SCALAR_FIELDS`; `CENTS=Decimal("0.01")`.
**Extension points** Add a scalar to `SCALAR_FIELDS`; change `_item_key` to score more line-item columns.
**Gotchas** `pred is None` counts as all fields wrong and F1 0.0, not skipped. `_item_key` is `(description, quantity, amount)`; `unit_price` is not scored despite ADR-006 listing it. `percentile` is nearest-rank. Full rules are quoted in `docs/evals.md`.

### `evals/cost.py` and `evals/runner.py`
**Purpose** `system_cost` picks GPU or API pricing; `run_eval` extracts, scores, writes `<system>-<stamp>.json` and `<system>-predictions.jsonl`; `build_money_table` renders markdown.
**Why it exists separately** Cost is arithmetic over a `Summary` and should be testable without a run.
**Inputs-outputs** `run_eval(system, examples, extractor, out_dir, concurrency=8) -> EvalResult`; the table is sorted by `cost_per_1k_docs` ascending.
**Collaborators** `get_settings()` for prices, `git rev-parse --short HEAD` for `git_sha` (None outside a repo).
**Extension points** `MONEY_TABLE_HEADER` and the row f-string must change together (8 columns).
**Gotchas** `per_1k_docs_gpu` raises on `p50_ms <= 0`, so an empty test set crashes the finetuned eval. Timestamp format `%Y%m%dT%H%M%SZ` is what the gate sorts on. The `NOTE` about a missing `model` accessor is stale; `InvoiceExtractor.model` exists.

### `evals/gate.py`
**Purpose** `check_regression(current, baseline, max_drop)` and a CLI used by CI.
**Why it exists separately** Pure comparison plus argparse; no pytest so it runs in a plain step.
**Inputs-outputs** `--baseline tests/evals/baseline.json`, `--results eval-results`, `--system finetuned`, `--max-drop 0.03`. Exit 1 on any gated metric dropping more than `max_drop` absolute.
**Collaborators** `EvalResult.summary` JSON written by the runner.
**Extension points** Add keys to the system block of `baseline.json`; keys starting with `_` are notes; only higher-is-better metrics belong there.
**Gotchas** It reads the lexically last `eval-results/<system>-*.json`, so an old result is used if the eval step failed to write one. A missing system block yields `{}` and the gate passes trivially. The committed baseline is `doc_exact_match_rate: 0.0`, a placeholder that can never fail.

### `cli.py`
**Purpose** typer entry point; parses args, wires adapters from `Settings`, calls one service each.
**Why it exists separately** CONTRIBUTING: thin edge, `AppError` caught once in `_run`.
**Inputs-outputs** Commands `generate --n`, `filter`, `split`, `eval --system --limit`, `money-table --limit`. `_paths(settings)` is the single source of file locations.
**Collaborators** Lazy imports per command so `--help` and `generate` never import eval or training code.
**Extension points** New command: add a function, keep the body to wiring.
**Gotchas** `filter` ends by calling `split()` directly. `eval` and `money-table` read `data/splits/test.jsonl` and fail with "missing; run the previous pipeline stage first" if it is absent (CI needs it supplied). Results go to `EVAL_DIR = Path("eval-results")` relative to cwd.

### `training/train.py` and `config.yaml`
**Purpose** QLoRA on `unsloth/Qwen2.5-3B-Instruct-bnb-4bit`, loss on assistant tokens, merge to 16-bit for vLLM.
**Why it exists separately** Heavy GPU dependencies behind the `train` extra; imports inside `main()` so the package loads on a laptop.
**Inputs-outputs** `--config` YAML (`max_seq_length 4096`, LoRA `r 16, alpha 32, dropout 0.05`, lr `2e-4`, 2 epochs, bs 4 x ga 4, cosine, `adamw_8bit`, `weight_decay 0.01`); writes `outputs/` checkpoints and `merged_dir: outputs/merged-16bit`.
**Collaborators** `train_on_responses_only(instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")`, `report_to="wandb"`.
**Extension points** `save_gguf_q8: true` adds a q8_0 GGUF for llama.cpp demos.
**Gotchas** `yaml` (PyYAML) is imported but not declared; it arrives via transformers. The ChatML markers are hardcoded here, not in `config.yaml` as ADR-005 implies. `merged_dir` is `outputs/merged-16bit` but `serve.sh` and `compose.yml` look for `outputs/merged`; set `MODEL_DIR` or rename.
