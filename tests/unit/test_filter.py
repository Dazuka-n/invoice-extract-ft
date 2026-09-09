from decimal import Decimal
from pathlib import Path

import pytest

from invoice_extract.data.filter import (
    DataFilter,
    check_arithmetic,
    check_schema,
    check_text_mentions_gold,
    dedupe_key,
)
from invoice_extract.domain.models import Example, RejectionReason
from invoice_extract.domain.schema import Invoice
from tests.unit.conftest import FakeLLM, make_invoice

JUDGE_OK = '{"score": 5, "reasons": ["faithful"]}'
JUDGE_LOW = '{"score": 2, "reasons": ["total not in text"]}'


def _text(inv: Invoice) -> str:
    """Every gold value printed verbatim so the text/gold check passes."""
    items = "\n".join(
        f"{li.description} x{li.quantity} @ {li.unit_price} = {li.amount}" for li in inv.line_items
    )
    return (
        f"INVOICE {inv.invoice_number}\nDate: {inv.invoice_date}\nDue: {inv.due_date}\n"
        f"From: {inv.vendor.name} GSTIN {inv.vendor.tax_id}\nTo: {inv.customer.name}\n"
        f"{items}\nSubtotal: {inv.subtotal}\nTax: {inv.tax_amount}\n"
        f"TOTAL {inv.currency} {inv.total}\n"
    )


def _example(inv: Invoice, id_: str = "e1") -> Example:
    return Example(id=id_, text=_text(inv), gold=inv, source="synthetic", template="plain")


def test_check_schema_accepts_valid_and_rejects_invalid(gold: Invoice) -> None:
    assert check_schema({"gold": gold.model_dump(mode="json")}) == gold
    assert check_schema({"gold": {"invoice_number": "x"}}) == RejectionReason.SCHEMA_INVALID


def test_arithmetic_consistent_passes(gold: Invoice) -> None:
    assert check_arithmetic(gold, Decimal("0.01"))


def test_arithmetic_rounding_within_tolerance_passes() -> None:
    inv = make_invoice(total=Decimal("295.01"))
    assert check_arithmetic(inv, Decimal("0.02"))


def test_arithmetic_mismatch_outside_tolerance_fails() -> None:
    inv = make_invoice(total=Decimal("300.00"))
    assert not check_arithmetic(inv, Decimal("0.01"))


def test_text_mentions_gold(gold: Invoice) -> None:
    assert check_text_mentions_gold(_text(gold), gold)
    assert not check_text_mentions_gold("completely unrelated text", gold)


def test_dedupe_key_stable_and_discriminating(gold: Invoice) -> None:
    assert dedupe_key(gold) == dedupe_key(make_invoice())
    assert dedupe_key(gold) != dedupe_key(make_invoice(invoice_number="INV-OTHER"))


async def test_data_filter_rejects_low_judge_score_and_duplicates(
    gold: Invoice, tmp_path: Path
) -> None:
    other = make_invoice(invoice_number="INV-2024-0043")
    examples = [_example(gold, "a"), _example(other, "b"), _example(gold, "c")]
    llm = FakeLLM([JUDGE_OK, JUDGE_LOW, JUDGE_OK])

    kept, report = await DataFilter(
        llm, "judge-model", 4, rejections_path=tmp_path / "rej.jsonl"
    ).run(examples)

    assert [e.id for e in kept] == ["a"]
    assert report.total == 3
    assert report.kept == 1
    assert report.rejected_by[RejectionReason.JUDGE_LOW_SCORE] == 1
    assert report.rejected_by[RejectionReason.DUPLICATE] == 1
    assert report.rejection_rate == pytest.approx(2 / 3)
    md = report.to_markdown()
    assert "judge_low_score" in md.lower() or "JUDGE_LOW_SCORE" in md
    assert "3" in md


async def test_data_filter_rejects_arithmetic_without_calling_judge(
    gold: Invoice, tmp_path: Path
) -> None:
    bad = make_invoice(total=Decimal("999.00"))
    llm = FakeLLM([JUDGE_OK])
    kept, report = await DataFilter(
        llm, "judge-model", 4, rejections_path=tmp_path / "rej.jsonl"
    ).run([_example(bad)])
    assert kept == []
    assert llm.calls == []
    assert report.rejected_by[RejectionReason.ARITHMETIC_MISMATCH] == 1
    assert report.rejection_rate == 1.0
