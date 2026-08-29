"""Pure scoring functions for the eval. No I/O, no LLM: feed predictions in, get numbers out."""

import math
import re
from collections import Counter
from datetime import date
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict

from invoice_extract.domain.schema import SCALAR_FIELDS, Invoice, LineItem

CENTS = Decimal("0.01")
_WS = re.compile(r"\s+")
_TAX_ID_JUNK = re.compile(r"[\s-]")


class DocScore(BaseModel):
    """Score for one document. ``parse_failed`` docs count as all-wrong, not skipped."""

    model_config = ConfigDict(frozen=True)

    example_id: str
    fields: dict[str, bool]
    line_items_f1: float
    doc_exact: bool
    parse_failed: bool
    latency_ms: float
    input_tokens: int
    output_tokens: int


class Summary(BaseModel):
    """Aggregate over a test set. This is one row of the money table."""

    model_config = ConfigDict(frozen=True)

    field_accuracy: dict[str, float]
    macro_field_accuracy: float
    doc_exact_match_rate: float
    line_items_f1_mean: float
    parse_failure_rate: float
    p50_ms: float
    p95_ms: float
    mean_input_tokens: float
    mean_output_tokens: float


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


def get_field(inv: Invoice, path: str) -> Any:
    """Resolve a dotted ``SCALAR_FIELDS`` path like ``vendor.tax_id``."""
    value: Any = inv
    for part in path.split("."):
        value = getattr(value, part)
    return value


def field_exact_match(pred: Invoice | None, gold: Invoice) -> dict[str, bool]:
    """Per-field normalised equality over ``SCALAR_FIELDS``. A missing prediction is all False."""
    if pred is None:
        return dict.fromkeys(SCALAR_FIELDS, False)
    return {
        f: normalize_value(f, get_field(pred, f)) == normalize_value(f, get_field(gold, f))
        for f in SCALAR_FIELDS
    }


def _item_key(item: LineItem) -> tuple[str, str, str]:
    return (
        normalize_value("description", item.description),
        normalize_value("quantity", item.quantity),
        normalize_value("amount", item.amount),
    )


def line_items_f1(pred: Invoice | None, gold: Invoice) -> float:
    """Multiset F1 over (description, quantity, amount) triples. Missing prediction -> 0.0."""
    if pred is None:
        return 0.0
    p = Counter(_item_key(i) for i in pred.line_items)
    g = Counter(_item_key(i) for i in gold.line_items)
    tp = sum((p & g).values())
    if tp == 0:
        return 0.0
    precision = tp / p.total()
    recall = tp / g.total()
    return 2 * precision * recall / (precision + recall)


def document_exact_match(pred: Invoice | None, gold: Invoice) -> bool:
    """Every scalar field matches and the line items are identical."""
    return all(field_exact_match(pred, gold).values()) and line_items_f1(pred, gold) == 1.0


def score_document(
    example_id: str,
    pred: Invoice | None,
    gold: Invoice,
    *,
    latency_ms: float,
    input_tokens: int,
    output_tokens: int,
) -> DocScore:
    """Bundle the per-document metrics into one ``DocScore``."""
    return DocScore(
        example_id=example_id,
        fields=field_exact_match(pred, gold),
        line_items_f1=line_items_f1(pred, gold),
        doc_exact=document_exact_match(pred, gold),
        parse_failed=pred is None,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (``q`` in 0..1). Empty input -> 0.0."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, math.ceil(q * len(ordered)) - 1)
    return ordered[rank]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate(per_doc: list[DocScore]) -> Summary:
    """Roll per-document scores up into a ``Summary``. Empty input yields all zeros."""
    field_accuracy = {
        f: _mean([float(d.fields.get(f, False)) for d in per_doc]) for f in SCALAR_FIELDS
    }
    latencies = [d.latency_ms for d in per_doc]
    return Summary(
        field_accuracy=field_accuracy,
        macro_field_accuracy=_mean(list(field_accuracy.values())),
        doc_exact_match_rate=_mean([float(d.doc_exact) for d in per_doc]),
        line_items_f1_mean=_mean([d.line_items_f1 for d in per_doc]),
        parse_failure_rate=_mean([float(d.parse_failed) for d in per_doc]),
        p50_ms=percentile(latencies, 0.5),
        p95_ms=percentile(latencies, 0.95),
        mean_input_tokens=_mean([float(d.input_tokens) for d in per_doc]),
        mean_output_tokens=_mean([float(d.output_tokens) for d in per_doc]),
    )
