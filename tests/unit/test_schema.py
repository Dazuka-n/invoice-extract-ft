from datetime import date

import pytest
from pydantic import ValidationError

from invoice_extract.domain.schema import Invoice, json_schema
from tests.unit.conftest import make_invoice


def test_valid_invoice_round_trips_through_json(gold: Invoice) -> None:
    assert Invoice.model_validate_json(gold.model_dump_json()) == gold


def test_extra_field_is_rejected(gold: Invoice) -> None:
    data = gold.model_dump(mode="json")
    data["notes"] = "x"
    with pytest.raises(ValidationError):
        Invoice.model_validate(data)


def test_due_date_before_invoice_date_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make_invoice(due_date=date(2024, 2, 1))


def test_empty_line_items_rejected() -> None:
    with pytest.raises(ValidationError):
        make_invoice(line_items=())


def test_json_schema_has_required_keys() -> None:
    schema = json_schema()
    assert set(schema["required"]) >= {
        "invoice_number",
        "invoice_date",
        "currency",
        "vendor",
        "customer",
        "line_items",
        "subtotal",
        "tax_amount",
        "total",
    }
    assert schema.get("additionalProperties") is False
