"""The target JSON schema: what the model must emit for every invoice.

Strict on purpose. ``extra="forbid"`` and typed fields are what turn "the model wrote
something JSON-ish" into a pass/fail signal for the data filter and the eval.
"""

from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Currency(StrEnum):
    """ISO-4217 codes the synthetic generator is allowed to use."""

    INR = "INR"
    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


class Party(_Strict):
    """Vendor or customer block."""

    name: str = Field(min_length=1)
    address: str | None = None
    tax_id: str | None = Field(default=None, description="GSTIN / VAT / EIN as printed")


class LineItem(_Strict):
    """One billed row."""

    description: str = Field(min_length=1)
    quantity: Decimal = Field(gt=0)
    unit_price: Decimal = Field(ge=0)
    amount: Decimal = Field(ge=0)


class Invoice(_Strict):
    """Canonical extraction target. Field order matches the prompt's schema listing."""

    invoice_number: str = Field(min_length=1)
    invoice_date: date
    due_date: date | None = None
    currency: Currency
    vendor: Party
    customer: Party
    line_items: tuple[LineItem, ...] = Field(min_length=1)
    subtotal: Decimal = Field(ge=0)
    tax_amount: Decimal = Field(ge=0)
    total: Decimal = Field(ge=0)

    @field_validator("due_date")
    @classmethod
    def _due_after_issue(cls, v: date | None, info: Any) -> date | None:
        issued = info.data.get("invoice_date")
        if v is not None and issued is not None and v < issued:
            raise ValueError("due_date precedes invoice_date")
        return v


# Fields compared by exact match in the eval. Nested paths use dots; line_items compared as a set.
SCALAR_FIELDS: tuple[str, ...] = (
    "invoice_number",
    "invoice_date",
    "due_date",
    "currency",
    "vendor.name",
    "vendor.tax_id",
    "customer.name",
    "subtotal",
    "tax_amount",
    "total",
)


def json_schema() -> dict[str, Any]:
    """JSON Schema handed to vLLM guided decoding and embedded in the prompt."""
    return Invoice.model_json_schema()
