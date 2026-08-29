"""Cost per 1k documents for each system. Pure arithmetic over a ``Summary``."""

from invoice_extract.core.config import Settings
from invoice_extract.evals.metrics import Summary
from invoice_extract.serving.factory import SYSTEMS as KNOWN_SYSTEMS

MS_PER_HOUR = 3_600_000
DEFAULT_CONCURRENCY = 8


class CostModel:
    """Two pricing regimes: metered API tokens vs. a rented GPU you keep busy."""

    @staticmethod
    def per_1k_docs_api(
        mean_in: float, mean_out: float, price_in_per_m: float, price_out_per_m: float
    ) -> float:
        """USD per 1k docs at per-million-token prices."""
        per_doc = (mean_in * price_in_per_m + mean_out * price_out_per_m) / 1_000_000
        return per_doc * 1000

    @staticmethod
    def per_1k_docs_gpu(
        p50_ms: float, gpu_usd_per_hour: float, concurrency: int = DEFAULT_CONCURRENCY
    ) -> float:
        """USD per 1k docs on a rented GPU.

        Assumption: throughput is latency-bound, so the box completes
        ``concurrency * 3_600_000 / p50_ms`` docs per hour, i.e. each of the ``concurrency``
        in-flight slots is always busy and the median latency is representative. This
        ignores batching gains inside vLLM (which make the real number lower) and idle
        time between batches (which makes it higher); it is an estimate for a saturated
        endpoint, not a bill.
        """
        if p50_ms <= 0:
            raise ValueError("p50_ms must be positive")
        docs_per_hour = concurrency * MS_PER_HOUR / p50_ms
        return gpu_usd_per_hour / docs_per_hour * 1000


def system_cost(system: str, summary: Summary, settings: Settings) -> float:
    """Pick the right regime for ``finetuned`` (GPU) or ``haiku`` / ``sonnet`` (API)."""
    if system == "finetuned":
        return CostModel.per_1k_docs_gpu(summary.p50_ms, settings.gpu_usd_per_hour)
    if system == "haiku":
        return CostModel.per_1k_docs_api(
            summary.mean_input_tokens,
            summary.mean_output_tokens,
            settings.price_in_small,
            settings.price_out_small,
        )
    if system == "sonnet":
        return CostModel.per_1k_docs_api(
            summary.mean_input_tokens,
            summary.mean_output_tokens,
            settings.price_in_large,
            settings.price_out_large,
        )
    raise ValueError(f"unknown system {system!r}; expected one of {KNOWN_SYSTEMS}")
