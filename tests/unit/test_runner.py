from datetime import UTC, datetime
from pathlib import Path

import pytest

from invoice_extract.core.jsonio import read_jsonl
from invoice_extract.domain.models import Example
from invoice_extract.domain.schema import Invoice
from invoice_extract.evals.metrics import aggregate
from invoice_extract.evals.runner import EvalResult, build_money_table, load_test_set, run_eval
from invoice_extract.serving.extractor import InvoiceExtractor
from tests.unit.conftest import FakeLLM, make_invoice


def _examples(gold: Invoice) -> list[Example]:
    return [
        Example(id=f"ex-{i}", text=f"invoice {i}", gold=gold, source="synthetic", template="plain")
        for i in range(3)
    ]


@pytest.mark.usefixtures("settings_env")
async def test_run_eval_writes_files_and_summary(gold: Invoice, tmp_path: Path) -> None:
    wrong = make_invoice(invoice_number="WRONG")
    # doc 1 perfect, doc 2 wrong invoice_number, doc 3 fails to parse (two garbage replies)
    llm = FakeLLM([gold.model_dump_json(), wrong.model_dump_json(), "garbage", "garbage"])
    extractor = InvoiceExtractor(llm, "fake-model", use_guided_json=False)

    result = await run_eval("haiku", _examples(gold), extractor, out_dir=tmp_path, concurrency=2)

    assert result.system == "haiku"
    assert result.model == "fake-model"
    assert result.n == 3
    assert result.summary.parse_failure_rate == pytest.approx(1 / 3)
    assert result.summary.doc_exact_match_rate == pytest.approx(1 / 3)
    assert result.summary.field_accuracy["total"] == pytest.approx(2 / 3)
    assert result.summary.field_accuracy["invoice_number"] == pytest.approx(1 / 3)
    assert result.cost_per_1k_docs > 0
    _assert_outputs(tmp_path, result)


def _assert_outputs(out_dir: Path, result: EvalResult) -> None:
    jsons = list(out_dir.glob("haiku-*.json"))
    assert len(jsons) == 1
    assert EvalResult.model_validate_json(jsons[0].read_text()) == result

    preds = list(read_jsonl(out_dir / "haiku-predictions.jsonl"))
    assert [p["id"] for p in preds] == ["ex-0", "ex-1", "ex-2"]
    assert preds[2]["pred"] is None and preds[2]["error"]


def test_load_test_set_round_trips(gold: Invoice, tmp_path: Path) -> None:
    from invoice_extract.core.jsonio import write_jsonl

    path = tmp_path / "test.jsonl"
    write_jsonl(path, [e.model_dump(mode="json") for e in _examples(gold)])
    assert load_test_set(path) == _examples(gold)


def test_build_money_table_one_row_per_result_sorted_by_cost(tmp_path: Path) -> None:
    def res(system: str, cost: float) -> EvalResult:
        return EvalResult(
            system=system,
            model=f"{system}-model",
            n=1,
            summary=aggregate([]),
            cost_per_1k_docs=cost,
            started_at=datetime.now(UTC),
            git_sha=None,
        )

    out = tmp_path / "money-table.md"
    table = build_money_table([res("sonnet", 9.0), res("finetuned", 0.5), res("haiku", 2.0)], out)
    lines = table.strip().splitlines()
    assert lines[0].startswith("| System | Model | Doc exact-match")
    assert len(lines) == 2 + 3
    assert [ln.split("|")[1].strip() for ln in lines[2:]] == ["finetuned", "haiku", "sonnet"]
    assert out.read_text() == table
