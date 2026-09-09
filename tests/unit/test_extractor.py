from invoice_extract.domain.schema import Invoice
from invoice_extract.serving.extractor import InvoiceExtractor
from tests.unit.conftest import FakeLLM

TEXT = "INVOICE INV-2024-0042 ... total 295.00"


async def test_fenced_json_is_parsed(gold: Invoice) -> None:
    llm = FakeLLM([f"```json\n{gold.model_dump_json()}\n```"])
    result = await InvoiceExtractor(llm, "m", use_guided_json=False).extract(TEXT)
    assert result.invoice == gold
    assert result.error is None
    assert len(llm.calls) == 1


async def test_garbage_then_valid_retries_once(gold: Invoice) -> None:
    llm = FakeLLM(["sorry, I cannot", gold.model_dump_json()])
    result = await InvoiceExtractor(llm, "m", use_guided_json=False).extract(TEXT)
    assert result.invoice == gold
    assert len(llm.calls) == 2


async def test_garbage_twice_sets_error() -> None:
    llm = FakeLLM(["nope", "still nope"])
    result = await InvoiceExtractor(llm, "m", use_guided_json=False).extract(TEXT)
    assert result.invoice is None
    assert result.error
    assert len(llm.calls) == 2
    assert result.usage.latency_ms > 0


async def test_guided_json_passes_schema_to_llm(gold: Invoice) -> None:
    llm = FakeLLM([gold.model_dump_json()])
    await InvoiceExtractor(llm, "m", use_guided_json=True).extract(TEXT)
    assert llm.calls[0]["json_schema"] is not None
