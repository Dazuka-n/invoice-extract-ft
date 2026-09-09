from datetime import date
from decimal import Decimal

import pytest

from invoice_extract.domain.schema import SCALAR_FIELDS, Invoice, LineItem, Party
from invoice_extract.evals.metrics import (
    DocScore,
    aggregate,
    document_exact_match,
    field_exact_match,
    line_items_f1,
    normalize_value,
    percentile,
)
from tests.unit.conftest import make_invoice


def test_normalize_date_to_iso() -> None:
    assert normalize_value("invoice_date", date(2024, 3, 1)) == "2024-03-01"


@pytest.mark.parametrize("raw", ["295", "295.0", "295.000", "295.00"])
def test_normalize_decimal_quantizes_to_2dp(raw: str) -> None:
    assert normalize_value("total", Decimal(raw)) == "295.00"


def test_normalize_string_casefolds_and_collapses_whitespace() -> None:
    assert normalize_value("vendor.name", "  Acme   Widgets\nPvt ") == "acme widgets pvt"


def test_normalize_tax_id_strips_spaces_and_dashes() -> None:
    assert normalize_value("vendor.tax_id", "27 AAACR-5055K 1Z5") == "27aaacr5055k1z5"


def test_normalize_none_is_empty_string() -> None:
    assert normalize_value("due_date", None) == ""


def test_field_exact_match_missing_pred_is_all_false(gold: Invoice) -> None:
    result = field_exact_match(None, gold)
    assert set(result) == set(SCALAR_FIELDS)
    assert not any(result.values())


def test_field_exact_match_tolerates_formatting_differences(gold: Invoice) -> None:
    pred = make_invoice(
        vendor=Party(name="ACME WIDGETS PVT LTD", tax_id="27-AAACR-5055K1Z5"),
        total=Decimal("295"),
    )
    assert all(field_exact_match(pred, gold).values())


def test_field_exact_match_flags_only_wrong_field(gold: Invoice) -> None:
    pred = make_invoice(invoice_number="INV-9999")
    result = field_exact_match(pred, gold)
    assert result["invoice_number"] is False
    assert all(v for k, v in result.items() if k != "invoice_number")


def test_line_items_f1_perfect(gold: Invoice) -> None:
    assert line_items_f1(gold, gold) == 1.0


def test_line_items_f1_partial(gold: Invoice) -> None:
    pred = make_invoice(
        line_items=(
            gold.line_items[0],
            LineItem(
                description="Wrong",
                quantity=Decimal("1"),
                unit_price=Decimal("50"),
                amount=Decimal("50"),
            ),
        )
    )
    # 1 of 2 matched on both sides -> P = R = F1 = 0.5
    assert line_items_f1(pred, gold) == pytest.approx(0.5)


def test_line_items_f1_missing_pred_is_zero(gold: Invoice) -> None:
    assert line_items_f1(None, gold) == 0.0


def test_document_exact_match_requires_line_items(gold: Invoice) -> None:
    assert document_exact_match(gold, gold)
    pred = make_invoice(line_items=(gold.line_items[0], gold.line_items[0]))
    assert not document_exact_match(pred, gold)


def _score(fields_ok: bool = True, latency: float = 100.0, parse_failed: bool = False) -> DocScore:
    return DocScore(
        example_id="x",
        fields=dict.fromkeys(SCALAR_FIELDS, fields_ok),
        line_items_f1=1.0 if fields_ok else 0.0,
        doc_exact=fields_ok,
        parse_failed=parse_failed,
        latency_ms=latency,
        input_tokens=100,
        output_tokens=20,
    )


def test_percentile_nearest_rank() -> None:
    values = [float(i) for i in range(1, 21)]
    assert percentile(values, 0.5) == 10.0
    assert percentile(values, 0.95) == 19.0
    assert percentile([], 0.95) == 0.0


def test_aggregate_p95_and_means() -> None:
    per_doc = [_score(latency=float(i * 10)) for i in range(1, 21)]
    s = aggregate(per_doc)
    assert s.p50_ms == 100.0
    assert s.p95_ms == 190.0
    assert s.mean_input_tokens == 100.0
    assert s.mean_output_tokens == 20.0


def test_aggregate_parse_failure_rate_and_accuracy() -> None:
    per_doc = [
        _score(),
        _score(),
        _score(fields_ok=False, parse_failed=True),
        _score(fields_ok=False),
    ]
    s = aggregate(per_doc)
    assert s.parse_failure_rate == 0.25
    assert s.doc_exact_match_rate == 0.5
    assert s.macro_field_accuracy == 0.5
    assert s.line_items_f1_mean == 0.5
    assert s.field_accuracy["total"] == 0.5


def test_aggregate_empty_is_all_zero() -> None:
    s = aggregate([])
    assert s.doc_exact_match_rate == 0.0
    assert s.p95_ms == 0.0
