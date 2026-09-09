import inspect
import random
from collections.abc import Callable

import pytest

from invoice_extract.data import templates
from invoice_extract.data.noise import add_ocr_noise
from invoice_extract.domain.schema import Invoice


def _renderers() -> dict[str, Callable[..., str]]:
    registry = getattr(templates, "TEMPLATES", None)
    if isinstance(registry, dict):
        return dict(registry)
    if registry is not None:
        return {getattr(r, "__name__", str(i)): r for i, r in enumerate(registry)}
    return {
        name: fn
        for name, fn in inspect.getmembers(templates, inspect.isfunction)
        if name.startswith("render") and fn.__module__ == templates.__name__
    }


def test_at_least_one_template_registered() -> None:
    assert _renderers()


@pytest.mark.parametrize("name", sorted(_renderers()))
def test_every_template_renders_number_and_total(name: str, gold: Invoice) -> None:
    if "noisy" in name:
        pytest.skip("OCR template corrupts glyphs by design; covered by the noise tests")
    text = _renderers()[name](gold, random.Random(0))
    assert gold.invoice_number in text
    assert "295" in text  # total, whatever the thousands/decimal formatting


def test_ocr_noise_rate_zero_is_identity(gold: Invoice) -> None:
    text = next(iter(_renderers().values()))(gold, random.Random(0))
    assert add_ocr_noise(text, random.Random(1), 0.0) == text


def test_ocr_noise_changes_text_but_keeps_length(gold: Invoice) -> None:
    text = next(iter(_renderers().values()))(gold, random.Random(0))
    noisy = add_ocr_noise(text, random.Random(1), 0.1)
    assert noisy != text
    assert abs(len(noisy) - len(text)) <= 0.1 * len(text)
