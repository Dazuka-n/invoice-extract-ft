"""Run one system over the test set, persist per-doc predictions, roll up the money table."""

import asyncio
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from invoice_extract.core.config import get_settings
from invoice_extract.core.jsonio import read_jsonl, write_jsonl
from invoice_extract.domain.models import Example
from invoice_extract.evals.cost import system_cost
from invoice_extract.evals.metrics import DocScore, Summary, aggregate, score_document
from invoice_extract.serving.extractor import InvoiceExtractor

DEFAULT_CONCURRENCY = 8
MONEY_TABLE_HEADER = (
    "| System | Model | Doc exact-match | Macro field acc | Line-item F1 "
    "| Parse fail % | p95 ms | $ / 1k docs |"
)


class EvalResult(BaseModel):
    """One system's full result; serialised to ``<system>-<timestamp>.json``."""

    model_config = ConfigDict(frozen=True)

    system: str
    model: str
    n: int
    summary: Summary
    cost_per_1k_docs: float
    started_at: datetime
    git_sha: str | None


def load_test_set(path: Path) -> list[Example]:
    """Read ``test.jsonl`` into ``Example`` rows."""
    return [Example.model_validate(row) for row in read_jsonl(path)]


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


async def run_eval(
    system: str,
    examples: list[Example],
    extractor: InvoiceExtractor,
    *,
    out_dir: Path,
    concurrency: int = DEFAULT_CONCURRENCY,
) -> EvalResult:
    """Extract every example with bounded concurrency, score, and write results to ``out_dir``."""
    started_at = datetime.now(UTC)
    sem = asyncio.Semaphore(concurrency)

    async def one(ex: Example) -> tuple[DocScore, dict[str, Any]]:
        async with sem:
            res = await extractor.extract(ex.text)
        usage = res.usage
        score = score_document(
            ex.id,
            res.invoice,
            ex.gold,
            latency_ms=usage.latency_ms,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )
        row = {
            "id": ex.id,
            "template": ex.template,
            "gold": ex.gold.model_dump(mode="json"),
            "pred": res.invoice.model_dump(mode="json") if res.invoice else None,
            "error": res.error,
            "latency_ms": usage.latency_ms,
            "fields": score.fields,
            "line_items_f1": score.line_items_f1,
        }
        return score, row

    scored = await asyncio.gather(*(one(ex) for ex in examples))
    per_doc = [s for s, _ in scored]
    summary = aggregate(per_doc)
    result = EvalResult(
        system=system,
        model=extractor.model,
        n=len(examples),
        summary=summary,
        cost_per_1k_docs=system_cost(system, summary, get_settings()),
        started_at=started_at,
        git_sha=_git_sha(),
    )

    await asyncio.to_thread(_write_outputs, out_dir, result, [row for _, row in scored])
    return result


def _write_outputs(out_dir: Path, result: EvalResult, rows: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = result.started_at.strftime("%Y%m%dT%H%M%SZ")
    (out_dir / f"{result.system}-{stamp}.json").write_text(result.model_dump_json(indent=2))
    write_jsonl(out_dir / f"{result.system}-predictions.jsonl", rows)


def build_money_table(results: list[EvalResult], out_path: Path) -> str:
    """Render the headline comparison as markdown, cheapest system first, and write it."""
    lines = [MONEY_TABLE_HEADER, "|" + "---|" * 8]
    for r in sorted(results, key=lambda r: r.cost_per_1k_docs):
        s = r.summary
        lines.append(
            f"| {r.system} | {r.model} | {s.doc_exact_match_rate:.1%} | "
            f"{s.macro_field_accuracy:.1%} | {s.line_items_f1_mean:.3f} | "
            f"{s.parse_failure_rate:.1%} | {s.p95_ms:.0f} | ${r.cost_per_1k_docs:.2f} |"
        )
    table = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(table)
    return table
