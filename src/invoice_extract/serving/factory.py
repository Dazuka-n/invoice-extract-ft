"""Wiring: system name -> concrete client + extractor. The only place vendor SDKs are chosen."""

from invoice_extract.core.config import Settings
from invoice_extract.core.llm import AnthropicClient, LLMClient, OpenAICompatibleClient
from invoice_extract.serving.extractor import InvoiceExtractor

SYSTEMS = ("finetuned", "haiku", "sonnet")


def build_extractor(system: str, settings: Settings) -> InvoiceExtractor:
    """Build the extractor for one of ``SYSTEMS``.

    Raises:
        ValueError: for an unknown system name.
    """
    llm: LLMClient
    if system == "finetuned":
        llm = OpenAICompatibleClient(settings.vllm_base_url, settings.vllm_model)
        return InvoiceExtractor(llm, settings.vllm_model, use_guided_json=True)
    if system in ("haiku", "sonnet"):
        llm = AnthropicClient(settings.anthropic_api_key.get_secret_value())
        model = (
            settings.baseline_small_model if system == "haiku" else settings.baseline_large_model
        )
        return InvoiceExtractor(llm, model, use_guided_json=False)
    raise ValueError(f"unknown system {system!r}; expected one of {SYSTEMS}")
