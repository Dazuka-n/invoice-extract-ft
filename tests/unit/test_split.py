from collections import Counter
from typing import Any

from invoice_extract.core.jsonio import parse_invoice_json
from invoice_extract.data.split import split, to_chat_format
from invoice_extract.domain.models import Example
from tests.unit.conftest import make_invoice

RATIOS = (0.8, 0.1, 0.1)


def _examples(n_per_template: int = 50) -> list[Example]:
    out = []
    for template in ("plain", "table"):
        for i in range(n_per_template):
            inv = make_invoice(invoice_number=f"{template}-{i}")
            out.append(
                Example(
                    id=f"{template}-{i}", text="x", gold=inv, source="synthetic", template=template
                )
            )
    return out


def _parts(result: Any) -> tuple[list[Example], list[Example], list[Example]]:
    if isinstance(result, dict):
        return result["train"], result["val"], result["test"]
    train, val, test = result
    return train, val, test


def test_ratios_respected_and_no_leakage() -> None:
    examples = _examples()
    train, val, test = _parts(split(examples, 42, RATIOS))
    assert len(train) + len(val) + len(test) == len(examples)
    assert len(train) == 80 and len(val) == 10 and len(test) == 10
    ids = [e.id for e in train + val + test]
    assert len(set(ids)) == len(ids)


def test_stratified_by_template() -> None:
    _, val, test = _parts(split(_examples(), 42, RATIOS))
    for part in (val, test):
        counts = Counter(e.template for e in part)
        assert set(counts) == {"plain", "table"}
        assert abs(counts["plain"] - counts["table"]) <= 1


def test_deterministic_with_seed() -> None:
    a = _parts(split(_examples(), 7, RATIOS))
    b = _parts(split(_examples(), 7, RATIOS))
    c = _parts(split(_examples(), 8, RATIOS))
    assert [[e.id for e in p] for p in a] == [[e.id for e in p] for p in b]
    assert [e.id for e in a[2]] != [e.id for e in c[2]]


def test_chat_format_round_trips_gold() -> None:
    ex = _examples(1)[0]
    fmt = to_chat_format(ex)
    messages = fmt["messages"] if isinstance(fmt, dict) else fmt
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert ex.text in messages[1]["content"]
    assert parse_invoice_json(messages[2]["content"]) == ex.gold
