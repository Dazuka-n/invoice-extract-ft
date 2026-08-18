"""Data filter: cheap deterministic checks first, the LLM judge only on survivors (ADR-003).

The pure ``check_*`` functions are the unit-testable core; ``DataFilter`` is the I/O shell.
"""

import asyncio
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import orjson
from pydantic import ValidationError

from invoice_extract.core.exceptions import ExtractionError, UpstreamLLMError
from invoice_extract.core.jsonio import extract_json_object, write_jsonl
from invoice_extract.core.llm import LLMClient
from invoice_extract.core.logging import get_logger
from invoice_extract.domain.models import Example, FilterReport, JudgeVerdict, RejectionReason
from invoice_extract.domain.prompts import JUDGE_SYSTEM
from invoice_extract.domain.schema import Invoice

log = get_logger(__name__)

ARITHMETIC_TOLERANCE = Decimal("0.02")  # one rounding cent per operand
JUDGE_MAX_TOKENS = 512
_ALNUM = re.compile(r"[^a-z0-9]")


def check_schema(row: dict[str, Any]) -> Invoice | RejectionReason:
    """Validate ``row["gold"]`` against the strict schema."""
    try:
        return Invoice.model_validate(row.get("gold"))
    except ValidationError:
        return RejectionReason.SCHEMA_INVALID


def check_arithmetic(inv: Invoice, tol: Decimal = ARITHMETIC_TOLERANCE) -> bool:
    """True when line amounts, subtotal and total agree within ``tol``."""
    lines_ok = all(abs(li.quantity * li.unit_price - li.amount) <= tol for li in inv.line_items)
    subtotal_ok = abs(sum(li.amount for li in inv.line_items) - inv.subtotal) <= tol
    total_ok = abs(inv.subtotal + inv.tax_amount - inv.total) <= tol
    return lines_ok and subtotal_ok and total_ok


def _norm(s: str) -> str:
    # Strips separators so "1,234.50", "1.234,50" and "1234.50" all compare equal.
    return _ALNUM.sub("", s.lower())


def check_text_mentions_gold(text: str, inv: Invoice) -> bool:
    """True when the identifiers the model must copy verbatim actually appear in the text."""
    haystack = _norm(text)
    return all(
        _norm(needle) in haystack
        for needle in (inv.invoice_number, f"{inv.total:.2f}", inv.vendor.name)
    )


def dedupe_key(inv: Invoice) -> str:
    """Vendor + number + total; two invoices sharing all three are the same document."""
    return f"{_norm(inv.vendor.name)}|{_norm(inv.invoice_number)}|{inv.total:.2f}"


def _parse_verdict(text: str) -> JudgeVerdict:
    try:
        data = orjson.loads(extract_json_object(text))
        return JudgeVerdict.model_validate(data)
    except (ExtractionError, orjson.JSONDecodeError, ValidationError) as e:
        # An unparseable judge is itself a quality signal; recorded, never silently kept.
        return JudgeVerdict(score=1, reasons=(f"judge output unparseable: {e}",))


class DataFilter:
    """Runs the checks, calls the judge, writes the rejection log, returns the report."""

    def __init__(
        self,
        llm: LLMClient,
        judge_model: str,
        min_score: int,
        *,
        rejections_path: Path,
        concurrency: int = 8,
    ) -> None:
        self._llm = llm
        self._judge_model = judge_model
        self._min_score = min_score
        self._rejections_path = rejections_path
        self._sem = asyncio.Semaphore(concurrency)

    async def run(
        self, examples: list[Example], *, n_schema_invalid: int = 0
    ) -> tuple[list[Example], FilterReport]:
        """Filter ``examples``.

        Args:
            examples: Rows that already passed schema validation.
            n_schema_invalid: Rows dropped before this point (``check_schema``), so the report
                counts them even though they never became an ``Example``.
        """
        rejected: Counter[RejectionReason] = Counter()
        rejected[RejectionReason.SCHEMA_INVALID] = n_schema_invalid
        rejection_rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        survivors: list[Example] = []

        for ex in examples:
            reason = self._cheap_reject(ex, seen)
            if reason is None:
                survivors.append(ex)
            else:
                rejected[reason] += 1
                rejection_rows.append({"id": ex.id, "reason": reason.value, "reasons": []})

        verdicts = await asyncio.gather(*(self._judge(ex) for ex in survivors))
        kept: list[Example] = []
        for ex, verdict in zip(survivors, verdicts, strict=True):
            if verdict.score >= self._min_score:
                kept.append(ex)
            else:
                rejected[RejectionReason.JUDGE_LOW_SCORE] += 1
                rejection_rows.append(
                    {
                        "id": ex.id,
                        "reason": RejectionReason.JUDGE_LOW_SCORE.value,
                        "score": verdict.score,
                        "reasons": list(verdict.reasons),
                    }
                )

        write_jsonl(self._rejections_path, rejection_rows)
        report = FilterReport(
            total=len(examples) + n_schema_invalid, kept=len(kept), rejected_by=dict(rejected)
        )
        log.info("filter_done", kept=report.kept, total=report.total, rate=report.rejection_rate)
        return kept, report

    @staticmethod
    def _cheap_reject(ex: Example, seen: set[str]) -> RejectionReason | None:
        if not check_arithmetic(ex.gold):
            return RejectionReason.ARITHMETIC_MISMATCH
        if not check_text_mentions_gold(ex.text, ex.gold):
            return RejectionReason.TEXT_GOLD_MISMATCH
        key = dedupe_key(ex.gold)
        if key in seen:
            return RejectionReason.DUPLICATE
        seen.add(key)
        return None

    async def _judge(self, ex: Example) -> JudgeVerdict:
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {
                "role": "user",
                "content": f"INVOICE TEXT:\n{ex.text}\n\nGOLD JSON:\n{ex.gold.model_dump_json()}",
            },
        ]
        async with self._sem:
            try:
                completion = await self._llm.complete(
                    messages, model=self._judge_model, max_tokens=JUDGE_MAX_TOKENS, temperature=0.0
                )
            except UpstreamLLMError as e:
                log.warning("judge_failed", id=ex.id, error=str(e))
                return JudgeVerdict(score=1, reasons=(f"judge call failed: {e}",))
        return _parse_verdict(completion.text)
