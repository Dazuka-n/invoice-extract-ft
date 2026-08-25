"""The one extraction path every evaluated system goes through.

Same prompt, same parser, same single repair retry for the fine-tuned 3B and both Claude
baselines, so the money table measures models, not plumbing.
"""

from dataclasses import dataclass
from typing import Any

from invoice_extract.core.exceptions import ExtractionError
from invoice_extract.core.jsonio import parse_invoice_json
from invoice_extract.core.llm import Completion, LLMClient
from invoice_extract.domain.prompts import build_extraction_messages
from invoice_extract.domain.schema import Invoice, json_schema

EXTRACTION_MAX_TOKENS = 2048


@dataclass(frozen=True)
class ExtractionResult:
    """Parsed invoice (or why not) plus total token/latency usage across attempts."""

    invoice: Invoice | None
    error: str | None
    usage: Completion


class InvoiceExtractor:
    """Text in, ``Invoice`` out, through any ``LLMClient``."""

    def __init__(self, llm: LLMClient, model: str, *, use_guided_json: bool) -> None:
        self._llm = llm
        self._model = model
        # Guided decoding is only meaningful on vLLM (ADR-004); the Claude baselines get the
        # schema in the prompt alone, like a typical "just prompt it" deployment.
        self._schema: dict[str, Any] | None = json_schema() if use_guided_json else None

    @property
    def model(self) -> str:
        """Model name sent to the backing client; recorded in eval results."""
        return self._model

    async def extract(self, text: str) -> ExtractionResult:
        """Extract once; on invalid JSON, ask the model to fix it exactly once."""
        messages = build_extraction_messages(text)
        usage = await self._complete(messages)
        try:
            return ExtractionResult(parse_invoice_json(usage.text), None, usage)
        except ExtractionError as first:
            messages += [
                {"role": "assistant", "content": usage.text},
                {
                    "role": "user",
                    "content": f"That JSON was invalid: {first}. Return only the corrected JSON.",
                },
            ]
            retry = await self._complete(messages)
            usage = usage + retry
            try:
                return ExtractionResult(parse_invoice_json(retry.text), None, usage)
            except ExtractionError as second:
                return ExtractionResult(None, str(second), usage)

    async def _complete(self, messages: list[dict[str, str]]) -> Completion:
        return await self._llm.complete(
            messages,
            model=self._model,
            max_tokens=EXTRACTION_MAX_TOKENS,
            temperature=0.0,
            json_schema=self._schema,
        )
