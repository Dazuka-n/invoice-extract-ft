from pathlib import Path

import pytest

from invoice_extract.core.exceptions import ExtractionError
from invoice_extract.core.jsonio import parse_invoice_json, read_jsonl, write_jsonl
from invoice_extract.domain.schema import Invoice


def test_parse_plain_json(gold: Invoice) -> None:
    assert parse_invoice_json(gold.model_dump_json()) == gold


def test_parse_strips_markdown_fences(gold: Invoice) -> None:
    text = f"```json\n{gold.model_dump_json()}\n```"
    assert parse_invoice_json(text) == gold


def test_parse_strips_surrounding_prose(gold: Invoice) -> None:
    text = (
        f"Here is the extracted invoice:\n{gold.model_dump_json()}\nLet me know if you need more."
    )
    assert parse_invoice_json(text) == gold


@pytest.mark.parametrize("bad", ["", "not json at all", '{"invoice_number": "x"}', "{}"])
def test_parse_invalid_raises_extraction_error(bad: str) -> None:
    with pytest.raises(ExtractionError):
        parse_invoice_json(bad)


def test_jsonl_round_trip(tmp_path: Path) -> None:
    rows = [{"a": 1}, {"b": "two"}]
    path = tmp_path / "x.jsonl"
    write_jsonl(path, rows)
    assert list(read_jsonl(path)) == rows
