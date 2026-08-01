# Contributing / Code standards

These rules apply to every file in this repo. They are the same across all projects in this portfolio.

## Architecture rules

- **Layout:** `cli → evals / serving → data / core / domain`. `domain/` holds the schema and models and imports nothing from the package. The `LLMClient` port lives in `core/llm.py`; concrete clients are chosen once in `serving/factory.py`.
- **Dependency injection everywhere.** `InvoiceExtractor`, `DataFilter` and `SyntheticGenerator` receive an `LLMClient` in `__init__`; nothing constructs its own client. Wiring lives in `serving/factory.py`.
- **Program to interfaces.** `LLMClient` is a `typing.Protocol`; tests use a `FakeLLM`. No `I` prefix, no inheritance ceremony.
- **Domain objects are dumb and immutable.** Pydantic models with `frozen=True`. No I/O in `domain/`.
- **Pure core, I/O at the edges.** Template rendering, OCR noise, filter checks, metrics and cost formulas are pure functions. LLM clients and file I/O sit at the edges.
- **Custom exceptions** (`core/exceptions.py`) are caught once in `cli.py`. Never `except Exception: pass`.
- **One class, one reason to change.** If a name needs "And", "Manager" or "Util", split it.

## Modern Python

- Type hints on every public function. `mypy --strict` in CI. Use `list[str]`, `X | None`.
- Ruff for lint + format (`make lint`, `make fmt`).
- `pydantic-settings` for config: one `Settings` class, validated at startup.
- `async` for I/O paths. CPU-bound work (embedding, reranking) goes through `asyncio.to_thread` or the worker. Never block the event loop.
- `structlog` JSON logging with `request_id` bound via contextvars. No `print`.
- No magic values: module-level constants (`RRF_K = 60`) or enums (`ChunkStrategy`).

## Naming

| Thing | Convention | Example |
|---|---|---|
| modules | snake_case short nouns | `retrieval.py`, not `retrieval_service_impl.py` |
| classes | PascalCase noun | `RetrievalService`, `QdrantVectorStore` |
| protocols | capability noun | `VectorStore`, `Reranker` |
| functions | verb phrase | `rerank_chunks()`, `build_citation_map()` |
| booleans | `is_` / `has_` / `should_` | `is_cached`, `should_rewrite` |
| constants | UPPER_SNAKE | `MAX_RERANK_BATCH = 32` |
| async funcs | same as sync, no `_async` suffix | |
| tests | sentence-like | `test_rrf_prefers_doc_ranked_high_in_both()` |

Name by role, not implementation: `vector_store`, not `qdrant_client`, in service code.

## Docstrings and comments

- Google-style docstrings on public classes/functions. Skip on trivial private helpers.
- Comments explain *why*, never *what*. Reference ADRs: `# RRF, not weighted sum: see ADR-001`.
- `# NOTE:` for non-obvious spots, `# TODO(krishna):` for follow-ups.

## Testing

- `tests/unit`: pure logic plus a `FakeLLM`; no network.
- `tests/evals/baseline.json`: the gate. CI runs `python -m invoice_extract.evals.gate` and fails if `doc_exact_match_rate` drops more than 0.03 absolute.
- Target ~80% on `services/` and `core/`.

## Git

- Conventional Commits: `feat(retrieval): add RRF fusion`, `fix(api): handle empty query`, `docs(adr): add ADR-003`.
- Feature branches + PRs, even solo. PR checklist in `.github/pull_request_template.md`.
- Pre-commit: ruff, mypy, trailing whitespace, no large files.

## Make targets

`make dev` · `make test` · `make lint` · `make fmt` · `make generate` · `make filter` · `make train` · `make serve` · `make eval` · `make money-table`
