"""`invoice-extract` CLI. Thin: parses args, wires adapters, calls one service."""

import asyncio
from collections.abc import Coroutine
from pathlib import Path
from typing import Annotated, Any, TypeVar

import typer

from invoice_extract.core.config import Settings, get_settings
from invoice_extract.core.exceptions import AppError
from invoice_extract.core.jsonio import read_jsonl, write_jsonl
from invoice_extract.core.llm import AnthropicClient
from invoice_extract.core.logging import configure_logging, get_logger
from invoice_extract.domain.models import Example

app = typer.Typer(help=__doc__, no_args_is_help=True)
log = get_logger(__name__)
T = TypeVar("T")

EVAL_DIR = Path("eval-results")


@app.callback()
def _setup() -> None:
    configure_logging(get_settings().log_level)


def _paths(settings: Settings) -> dict[str, Path]:
    d = settings.data_dir
    return {
        "raw": d / "synthetic" / "raw.jsonl",
        "filtered": d / "splits" / "filtered.jsonl",
        "rejections": d / "splits" / "rejections.jsonl",
        "report": d / "splits" / "filter-report.md",
        **{name: d / "splits" / f"{name}.jsonl" for name in ("train", "val", "test")},
    }


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code=1)


def _load_examples(path: Path) -> list[Example]:
    if not path.exists():
        raise _fail(f"{path} missing; run the previous pipeline stage first")
    return [Example.model_validate(row) for row in read_jsonl(path)]


def _run(coro: Coroutine[Any, Any, T]) -> T:
    # AppError is caught exactly once, here, and turned into a non-zero exit (CONTRIBUTING).
    try:
        return asyncio.run(coro)
    except AppError as e:
        raise _fail(str(e)) from e


@app.command()
def generate(
    n: Annotated[
        int | None, typer.Option(help="Examples to have on disk (default N_SYNTHETIC)")
    ] = None,
) -> None:
    """Generate synthetic invoices into data/synthetic/raw.jsonl (resumable)."""
    from invoice_extract.data.generate import SyntheticGenerator

    settings = get_settings()
    gen = SyntheticGenerator(
        AnthropicClient(settings.anthropic_api_key.get_secret_value()),
        settings.generator_model,
        settings.seed,
        out_path=_paths(settings)["raw"],
    )

    async def go() -> int:
        count = 0
        async for _ in gen.generate(n or settings.n_synthetic):
            count += 1
        return count

    typer.echo(f"generated {_run(go())} new examples")


@app.command("filter")
def filter_cmd() -> None:
    """Schema + arithmetic + text checks, then the LLM judge. Writes splits and a report."""
    from invoice_extract.data.filter import DataFilter, check_schema
    from invoice_extract.domain.models import RejectionReason

    settings = get_settings()
    paths = _paths(settings)
    if not paths["raw"].exists():
        raise _fail(f"{paths['raw']} missing; run `generate` first")

    examples: list[Example] = []
    n_invalid = 0
    for row in read_jsonl(paths["raw"]):
        if isinstance(check_schema(row), RejectionReason):
            n_invalid += 1
        else:
            examples.append(Example.model_validate(row))

    data_filter = DataFilter(
        AnthropicClient(settings.anthropic_api_key.get_secret_value()),
        settings.judge_model,
        settings.judge_min_score,
        rejections_path=paths["rejections"],
    )
    kept, report = _run(data_filter.run(examples, n_schema_invalid=n_invalid))
    write_jsonl(paths["filtered"], (ex.model_dump(mode="json") for ex in kept))
    paths["report"].write_text(report.to_markdown(), encoding="utf-8")
    typer.echo(report.to_markdown())
    split()


@app.command()
def split() -> None:
    """Stratified 80/10/10 split of filtered.jsonl into train/val/test (TRL chat format)."""
    from invoice_extract.data.split import split as do_split
    from invoice_extract.data.split import to_chat_format

    settings = get_settings()
    paths = _paths(settings)
    parts = do_split(_load_examples(paths["filtered"]), settings.seed)
    for name, rows in parts.items():
        # train/val carry the chat format for TRL; test keeps the raw Example for the eval.
        payload = (
            to_chat_format(ex) if name != "test" else ex.model_dump(mode="json") for ex in rows
        )
        write_jsonl(paths[name], payload)
        typer.echo(f"{name}: {len(rows)}")


SystemOpt = Annotated[str, typer.Option(help="finetuned | haiku | sonnet")]
LimitOpt = Annotated[int | None, typer.Option(help="Only the first N test examples")]


@app.command("eval")
def eval_cmd(system: SystemOpt = "finetuned", limit: LimitOpt = None) -> None:
    """Field exact-match, cost and p95 latency for one system on the test split."""
    from invoice_extract.evals.runner import run_eval
    from invoice_extract.serving.factory import build_extractor

    settings = get_settings()
    examples = _load_examples(_paths(settings)["test"])[:limit]
    result = _run(run_eval(system, examples, build_extractor(system, settings), out_dir=EVAL_DIR))
    typer.echo(result)


@app.command("money-table")
def money_table(limit: LimitOpt = None) -> None:
    """Run all three systems and write eval-results/money-table.md."""
    from invoice_extract.evals.runner import build_money_table, run_eval
    from invoice_extract.serving.factory import SYSTEMS, build_extractor

    settings = get_settings()
    examples = _load_examples(_paths(settings)["test"])[:limit]

    async def go() -> list[Any]:
        return [
            await run_eval(s, examples, build_extractor(s, settings), out_dir=EVAL_DIR)
            for s in SYSTEMS
        ]

    results = _run(go())
    typer.echo(build_money_table(results, EVAL_DIR / "money-table.md"))


if __name__ == "__main__":
    app()
