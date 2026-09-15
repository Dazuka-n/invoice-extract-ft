# Evaluation

What the money table measures, how each number is computed, how to reproduce it, and
where it is honest about its limits. Code: `src/invoice_extract/evals/` (pure
`metrics.py` and `cost.py`, I/O in `runner.py`, CI check in `gate.py`).

## Metrics

All scoring is deterministic and offline (ADR-006). A prediction is an `Invoice` or
`None` (parse failed after the one repair retry); `None` scores as all wrong, never skipped.

### Normalisation (verbatim from `metrics.py`)

```python
CENTS = Decimal("0.01")
_WS = re.compile(r"\s+")
_TAX_ID_JUNK = re.compile(r"[\s-]")


def normalize_value(field: str, value: Any) -> str:
    """Canonical string for comparing a field across systems.

    Dates -> ISO, Decimals -> 2dp, strings -> casefolded with whitespace collapsed,
    tax ids additionally lose spaces and dashes (``GST IN-123`` == ``GSTIN123``). ``None`` -> "".
    """
    if value is None:
        return ""
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value.quantize(CENTS))
    text = _WS.sub(" ", str(value)).strip().casefold()
    if field.endswith("tax_id"):
        text = _TAX_ID_JUNK.sub("", text)
    return text
```

`Currency` is a `StrEnum`, so it falls through to the string branch.

### Per-document (`DocScore`)

| Metric | Definition |
|---|---|
| `fields[f]` | `normalize_value(f, pred.f) == normalize_value(f, gold.f)` for each of the 10 `SCALAR_FIELDS`: `invoice_number`, `invoice_date`, `due_date`, `currency`, `vendor.name`, `vendor.tax_id`, `customer.name`, `subtotal`, `tax_amount`, `total` |
| `line_items_f1` | Multiset F1 over `(description, quantity, amount)` triples, each normalised as above. `tp = sum((pred & gold).values())`; 0.0 if `tp == 0` or `pred is None`. Order is ignored. `unit_price` is not part of the key. |
| `doc_exact` | all `fields` true and `line_items_f1 == 1.0` |
| `parse_failed` | `pred is None` |
| `latency_ms`, `input_tokens`, `output_tokens` | summed across the first call and the repair retry (`Completion.__add__`) |

### Per-system (`Summary`, via `aggregate`)

| Field | Definition |
|---|---|
| `field_accuracy[f]` | mean of `fields[f]` over documents |
| `macro_field_accuracy` | unweighted mean of the 10 `field_accuracy` values |
| `doc_exact_match_rate` | mean of `doc_exact` (the headline metric) |
| `line_items_f1_mean` | mean of `line_items_f1` |
| `parse_failure_rate` | mean of `parse_failed` |
| `p50_ms`, `p95_ms` | nearest-rank percentiles: `ordered[max(0, ceil(q * n) - 1)]` |
| `mean_input_tokens`, `mean_output_tokens` | means over documents |

Empty input yields all zeros.

## The money table

`build_money_table` writes `eval-results/money-table.md`, rows sorted by `$ / 1k docs`
ascending (cheapest first). Header is `MONEY_TABLE_HEADER` in `runner.py`:

| Column | Source |
|---|---|
| System | `finetuned`, `haiku` or `sonnet` |
| Model | `InvoiceExtractor.model`: `VLLM_MODEL`, `BASELINE_SMALL_MODEL` or `BASELINE_LARGE_MODEL` |
| Doc exact-match | `doc_exact_match_rate`, `.1%` |
| Macro field acc | `macro_field_accuracy`, `.1%` |
| Line-item F1 | `line_items_f1_mean`, `.3f` |
| Parse fail % | `parse_failure_rate`, `.1%` |
| p95 ms | `p95_ms`, rounded |
| $ / 1k docs | `cost_per_1k_docs`, `.2f` |

Each run also writes `eval-results/<system>-<UTC stamp>.json` (`EvalResult`: summary,
cost, `n`, `started_at`, `git_sha`) and `eval-results/<system>-predictions.jsonl` with
gold, pred, error, per-field booleans and F1 per document, keyed by `id` and `template`.

## Cost model (`cost.py`)

Two regimes, selected by `system_cost(system, summary, settings)`.

**Metered API (haiku, sonnet).**

```
per_doc    = (mean_input_tokens * price_in + mean_output_tokens * price_out) / 1_000_000
per_1k     = per_doc * 1000
```

Prices are USD per million tokens from `Settings` (override via env):

| System | Input | Output | Env vars |
|---|---|---|---|
| haiku | `price_in_small = 1.0` | `price_out_small = 5.0` | `PRICE_IN_SMALL`, `PRICE_OUT_SMALL` |
| sonnet | `price_in_large = 3.0` | `price_out_large = 15.0` | `PRICE_IN_LARGE`, `PRICE_OUT_LARGE` |

Assumptions: no prompt caching, no batch API discount, retry tokens included (they are
real spend). Check the vendor price list before quoting; these defaults are not updated
automatically.

**Rented GPU (finetuned).**

```
docs_per_hour = DEFAULT_CONCURRENCY * MS_PER_HOUR / p50_ms      # 8 * 3_600_000 / p50
per_1k        = gpu_usd_per_hour / docs_per_hour * 1000
```

`gpu_usd_per_hour = 0.44` (`GPU_USD_PER_HOUR`, RunPod A10 24 GB community rate).
Assumptions, from the docstring: throughput is latency-bound with 8 always-busy slots
and the median latency is representative. This ignores vLLM batching gains (real cost
lower) and idle time (real cost higher). It is an estimate for a saturated endpoint,
not a bill, and it does not include training cost or the idle pod. `p50_ms <= 0` raises.

## The three systems

Built by `serving/factory.build_extractor(system, settings)`; all share
`InvoiceExtractor` (same `EXTRACTION_SYSTEM` prompt, same `parse_invoice_json`, one
repair retry, `max_tokens=2048`, `temperature=0.0`).

| System | Client | Model | Guided JSON |
|---|---|---|---|
| `finetuned` | `OpenAICompatibleClient(VLLM_BASE_URL, VLLM_MODEL)` | `invoice-extract-qwen2.5-3b` served by vLLM | yes: `extra_body={"guided_json": json_schema()}` |
| `haiku` | `AnthropicClient(ANTHROPIC_API_KEY)` | `BASELINE_SMALL_MODEL` (`claude-haiku-5-5`) | no, schema in prompt only |
| `sonnet` | `AnthropicClient(ANTHROPIC_API_KEY)` | `BASELINE_LARGE_MODEL` (`claude-sonnet-5-5`) | no, schema in prompt only |

Baselines deliberately do not get constrained decoding; that is how a prompted frontier
model is normally deployed (ADR-004). `AnthropicClient` does not forward `temperature`,
so baseline runs use the API default and can vary between runs.

## How to run

```bash
# prerequisites: data/splits/test.jsonl (make generate && make filter), .env with ANTHROPIC_API_KEY,
# and for finetuned a reachable vLLM: export VLLM_BASE_URL=https://<pod-id>-8001.proxy.runpod.net/v1

make eval SYSTEM=finetuned          # uv run invoice-extract eval --system finetuned
make eval SYSTEM=haiku
make eval SYSTEM=sonnet
make money-table                    # all three, then eval-results/money-table.md

uv run invoice-extract eval --system finetuned --limit 50   # smoke run on the first 50 test rows
```

Each eval runs with `Semaphore(8)` concurrency. The finetuned eval needs the pod up
for the whole run; stop it afterwards.

## Regression gate

```bash
uv run python -m invoice_extract.evals.gate --baseline tests/evals/baseline.json \
    [--results eval-results] [--system finetuned] [--max-drop 0.03]
```

Semantics (`check_regression`):

- Reads the lexically latest `eval-results/<system>-*.json` and its `summary`.
- For every key in the system's block of `baseline.json` that is not prefixed `_` and
  exists in the summary, computes `delta = current - baseline`.
- Fails (exit 1, `GATE FAILED` on stderr) if any `delta < -max_drop`. Default
  `DEFAULT_MAX_DROP = 0.03` absolute. Higher is better for every gated key, so only
  accuracy-style metrics belong in the baseline.
- A missing system block means nothing is checked and the gate passes.

CI (`.github/workflows/ci.yml`, job `eval-gate`) runs `eval --system finetuned --limit 50`
then the gate, only when `secrets.ANTHROPIC_API_KEY` and repo variable `VLLM_BASE_URL`
are both set (`preflight` job). It also needs `data/splits/test.jsonl` present in the
runner, which the repo does not ship.

**Baseline policy.** `tests/evals/baseline.json` currently holds a placeholder
(`finetuned.doc_exact_match_rate: 0.0`) and so cannot fail. After the first real run,
copy `summary.doc_exact_match_rate` (and optionally `macro_field_accuracy`,
`line_items_f1_mean`) from `eval-results/finetuned-*.json` into the block, commit it
with the model change that produced it, and raise it only when a new model is accepted.
Gate on a fixed `--limit` so the baseline and the check see the same subset.

## Filter report

`make filter` writes `data/splits/filter-report.md` (`FilterReport.to_markdown`) and
prints it. Rows, in check order (`RejectionReason`):

| Stage | Meaning |
|---|---|
| Generated | rows in `raw.jsonl`, including schema-invalid ones |
| Rejected: schema_invalid | `gold` failed `Invoice.model_validate` (`check_schema` in the CLI) |
| Rejected: arithmetic_mismatch | `quantity * unit_price != amount`, `sum(amount) != subtotal` or `subtotal + tax_amount != total` beyond `ARITHMETIC_TOLERANCE = 0.02` |
| Rejected: text_gold_mismatch | `invoice_number`, `total` (2dp) or `vendor.name` not found in the text after stripping non-alphanumerics |
| Rejected: duplicate | same `vendor|invoice_number|total` key seen earlier |
| Rejected: judge_low_score | judge `score < JUDGE_MIN_SCORE` (default 4); unparseable or failed judge calls count here with score 1 |
| Kept | survivors; then split 80/10/10 |

Plus `Rejection rate`. Per-example reasons are in `data/splits/rejections.jsonl`.
Generator outputs that never validated as `Invoice` are in
`data/synthetic/generator_failures.jsonl` and are not part of this report.

## Honest limits

- **Synthetic test set.** `test.jsonl` comes from the same eight templates and the same
  generator as training. Numbers measure in-distribution extraction, not real scanned
  invoices. A few hundred hand-labelled real invoices would be the next step (ADR-003).
- **Judge and generator are Claude models.** The baselines are compared on data that a
  sibling model produced and approved; this can favour the Claude rows on realism cues.
- **Line-item F1 ignores `unit_price`** and ordering.
- **GPU cost is a model, not a bill.** See assumptions above; it also assumes a saturated
  endpoint and excludes training and idle time.
- **Latency is measured from the laptop** and includes network to the pod and to the
  Anthropic API; p95 reflects the slowest of 8 concurrent calls, including repair retries.
- **Baseline temperature is not controlled**, so re-running the baselines can move the
  table by a few tenths of a point.
- **Guided decoding can mask format failures** on the finetuned row; exact match still
  catches wrong values, but `Parse fail %` for that row is not comparable to the baselines.
