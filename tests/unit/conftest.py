"""Shared factories. No mocks of our own code: a fake LLM is the only I/O boundary."""

from datetime import date
from decimal import Decimal
from typing import Any

import pytest

from invoice_extract.core.llm import Completion
from invoice_extract.domain.schema import Currency, Invoice, LineItem, Party


def make_invoice(**overrides: Any) -> Invoice:
    """Gold invoice with consistent arithmetic: 2 line items, 18% tax."""
    base: dict[str, Any] = {
        "invoice_number": "INV-2024-0042",
        "invoice_date": date(2024, 3, 1),
        "due_date": date(2024, 3, 31),
        "currency": Currency.INR,
        "vendor": Party(
            name="Acme Widgets Pvt Ltd", address="12 MG Road", tax_id="27AAACR5055K1Z5"
        ),
        "customer": Party(name="Globex Corp", address="1 Main St", tax_id=None),
        "line_items": (
            LineItem(
                description="Widget A",
                quantity=Decimal("2"),
                unit_price=Decimal("100.00"),
                amount=Decimal("200.00"),
            ),
            LineItem(
                description="Service fee",
                quantity=Decimal("1"),
                unit_price=Decimal("50.00"),
                amount=Decimal("50.00"),
            ),
        ),
        "subtotal": Decimal("250.00"),
        "tax_amount": Decimal("45.00"),
        "total": Decimal("295.00"),
    }
    base.update(overrides)
    return Invoice(**base)


def invoice_json(inv: Invoice) -> str:
    return inv.model_dump_json()


class FakeLLM:
    """Scripted ``LLMClient``: returns responses in order and records every call."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        max_tokens: int,
        temperature: float,
        json_schema: dict[str, Any] | None = None,
    ) -> Completion:
        self.calls.append(
            {
                "messages": messages,
                "model": model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "json_schema": json_schema,
            }
        )
        if not self.responses:
            raise AssertionError("FakeLLM ran out of scripted responses")
        text = self.responses.pop(0)
        return Completion(text=text, input_tokens=100, output_tokens=50, latency_ms=10.0)


@pytest.fixture
def gold() -> Invoice:
    return make_invoice()


@pytest.fixture
def settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from invoice_extract.core.config import get_settings

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    get_settings.cache_clear()
    yield  # type: ignore[misc]
    get_settings.cache_clear()
