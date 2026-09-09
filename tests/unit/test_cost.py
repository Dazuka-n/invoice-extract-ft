import pytest

from invoice_extract.core.config import Settings
from invoice_extract.domain.schema import SCALAR_FIELDS
from invoice_extract.evals.cost import CostModel, system_cost
from invoice_extract.evals.metrics import Summary


def _summary(p50_ms: float = 1000.0, mean_in: float = 1000.0, mean_out: float = 200.0) -> Summary:
    return Summary(
        field_accuracy=dict.fromkeys(SCALAR_FIELDS, 1.0),
        macro_field_accuracy=1.0,
        doc_exact_match_rate=1.0,
        line_items_f1_mean=1.0,
        parse_failure_rate=0.0,
        p50_ms=p50_ms,
        p95_ms=p50_ms * 2,
        mean_input_tokens=mean_in,
        mean_output_tokens=mean_out,
    )


def test_api_cost_formula() -> None:
    # (1000 * $1 + 200 * $5) / 1M = $0.002 per doc -> $2 per 1k
    assert CostModel.per_1k_docs_api(1000, 200, 1.0, 5.0) == pytest.approx(2.0)


def test_gpu_cost_formula() -> None:
    # 8 slots * 3600 docs/hour each at 1 s = 28_800 docs/hour
    expected = 0.44 / 28_800 * 1000
    assert CostModel.per_1k_docs_gpu(1000.0, 0.44, concurrency=8) == pytest.approx(expected)


def test_gpu_cost_monotonic_in_latency() -> None:
    costs = [CostModel.per_1k_docs_gpu(ms, 0.44) for ms in (100.0, 500.0, 1000.0, 5000.0)]
    assert costs == sorted(costs)
    assert costs[0] < costs[-1]


def test_gpu_cost_rejects_zero_latency() -> None:
    with pytest.raises(ValueError, match="p50_ms"):
        CostModel.per_1k_docs_gpu(0.0, 0.44)


def test_system_cost_dispatch() -> None:
    settings = Settings(anthropic_api_key="x")  # type: ignore[arg-type]
    s = _summary()
    assert system_cost("finetuned", s, settings) == pytest.approx(
        CostModel.per_1k_docs_gpu(1000.0, settings.gpu_usd_per_hour)
    )
    assert system_cost("haiku", s, settings) == pytest.approx(
        CostModel.per_1k_docs_api(1000, 200, settings.price_in_small, settings.price_out_small)
    )
    assert system_cost("sonnet", s, settings) == pytest.approx(
        CostModel.per_1k_docs_api(1000, 200, settings.price_in_large, settings.price_out_large)
    )
    assert system_cost("sonnet", s, settings) > system_cost("haiku", s, settings)


def test_system_cost_unknown_system() -> None:
    with pytest.raises(ValueError, match="unknown system"):
        system_cost("gpt", _summary(), Settings(anthropic_api_key="x"))  # type: ignore[arg-type]
