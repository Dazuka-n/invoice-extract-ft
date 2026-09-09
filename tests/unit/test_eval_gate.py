import json
from pathlib import Path

from invoice_extract.evals.gate import check_regression

BASELINE = Path(__file__).resolve().parents[1] / "evals" / "baseline.json"


def test_baseline_file_shape() -> None:
    data = json.loads(BASELINE.read_text())
    assert "_note" in data
    assert "doc_exact_match_rate" in data["finetuned"]


def test_placeholder_baseline_always_passes() -> None:
    baseline = json.loads(BASELINE.read_text())["finetuned"]
    result = check_regression({"doc_exact_match_rate": 0.0}, baseline)
    assert result.passed
    assert result.deltas == {"doc_exact_match_rate": 0.0}


def test_drop_beyond_max_fails_with_message() -> None:
    result = check_regression({"doc_exact_match_rate": 0.80}, {"doc_exact_match_rate": 0.90})
    assert not result.passed
    assert result.failures and "doc_exact_match_rate" in result.failures[0]


def test_drop_within_tolerance_passes() -> None:
    result = check_regression(
        {"doc_exact_match_rate": 0.88}, {"doc_exact_match_rate": 0.90}, max_drop=0.03
    )
    assert result.passed


def test_improvement_passes_and_notes_ignored() -> None:
    result = check_regression(
        {"doc_exact_match_rate": 0.95, "macro_field_accuracy": 0.97},
        {"_note": "x", "doc_exact_match_rate": 0.90, "missing_metric": 1.0},
    )
    assert result.passed
    assert set(result.deltas) == {"doc_exact_match_rate"}
