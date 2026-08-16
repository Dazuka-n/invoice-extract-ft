"""Synthetic data generation: one short LLM call for the gold JSON, text rendered locally.

Why not ask the model for text *and* JSON? Then the pair can disagree and the judge has to
catch it. Rendering the text from the validated gold record makes consistency structural and
leaves the judge to catch only realism problems: ADR-003.
"""

import asyncio
import random
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from invoice_extract.core.exceptions import ExtractionError, UpstreamLLMError
from invoice_extract.core.jsonio import append_jsonl, parse_invoice_json, read_jsonl
from invoice_extract.core.llm import LLMClient
from invoice_extract.core.logging import get_logger
from invoice_extract.data.templates import render
from invoice_extract.domain.models import Example
from invoice_extract.domain.prompts import GENERATOR_SYSTEM

log = get_logger(__name__)

GENERATOR_MAX_TOKENS = 2048
MAX_LINE_ITEMS = 8

_INDUSTRIES = (
    "software consulting", "freight logistics", "industrial supplies", "legal services",
    "restaurant catering", "medical devices", "construction materials", "digital marketing",
    "textile wholesale", "electrical contracting", "cloud hosting", "furniture retail",
    "pharmaceutical distribution", "event management", "auto parts", "printing and packaging",
)  # fmt: skip
_COUNTRY_CURRENCY = {"India": "INR", "United States": "USD", "Germany": "EUR", "France": "EUR",
                     "Netherlands": "EUR", "United Kingdom": "GBP"}  # fmt: skip
_LOCAL_TEMPLATE = {"India": "indian_gst", "United States": "us_services", "Germany": "eu_vat",
                   "France": "eu_vat", "Netherlands": "eu_vat", "United Kingdom": "uk"}  # fmt: skip
_GENERIC_TEMPLATES = ("proforma", "ocr_noisy", "table_heavy", "minimal_receipt")


def _spec(rng: random.Random) -> tuple[str, str]:
    """Return (user prompt, template name) for one example."""
    country = rng.choice(list(_COUNTRY_CURRENCY))
    n_items = rng.randint(1, MAX_LINE_ITEMS)
    template = _LOCAL_TEMPLATE[country] if rng.random() < 0.5 else rng.choice(_GENERIC_TEMPLATES)
    prompt = (
        f"industry: {rng.choice(_INDUSTRIES)}\ncountry: {country}\n"
        f"currency: {_COUNTRY_CURRENCY[country]}\nline_items: {n_items}\n"
        f"has_due_date: {rng.random() < 0.7}\nstyle_seed: {rng.randint(1000, 9999)}"
    )
    return prompt, template


class SyntheticGenerator:
    """Produces ``Example`` rows and appends them to ``out_path``; resumable by id."""

    def __init__(self, llm: LLMClient, model: str, seed: int, *, out_path: Path) -> None:
        self._llm = llm
        self._model = model
        self._seed = seed
        self._out_path = out_path
        self._failures_path = out_path.with_name("generator_failures.jsonl")

    async def generate(self, n: int, concurrency: int = 8) -> AsyncIterator[Example]:
        """Yield examples until ``n`` ids exist on disk. Already-present ids are skipped."""
        existing = (
            {row["id"] for row in read_jsonl(self._out_path)} if self._out_path.exists() else set()
        )
        todo = [i for i in range(n) if f"syn-{self._seed}-{i:05d}" not in existing]
        log.info("generate_start", n=n, existing=len(existing), todo=len(todo))

        sem = asyncio.Semaphore(concurrency)
        tasks = [asyncio.create_task(self._one(i, sem)) for i in todo]
        for fut in asyncio.as_completed(tasks):
            example = await fut
            if example is not None:
                append_jsonl(self._out_path, [example.model_dump(mode="json")])
                yield example

    async def _one(self, i: int, sem: asyncio.Semaphore) -> Example | None:
        # Per-example rng seeded from (seed, i) so resuming reproduces the same spec/text.
        rng = random.Random(f"{self._seed}-{i}")
        prompt, template = _spec(rng)
        example_id = f"syn-{self._seed}-{i:05d}"
        messages = [
            {"role": "system", "content": GENERATOR_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        async with sem:
            try:
                completion = await self._llm.complete(
                    messages, model=self._model, max_tokens=GENERATOR_MAX_TOKENS, temperature=1.0
                )
            except UpstreamLLMError as e:
                log.warning("generate_upstream_error", id=example_id, error=str(e))
                return None
        try:
            gold = parse_invoice_json(completion.text)
        except ExtractionError as e:
            # Counted separately from the filter: these never had a text to pair with.
            failure: dict[str, Any] = {"id": example_id, "error": str(e), "raw": completion.text}
            append_jsonl(self._failures_path, [failure])
            log.warning("generate_schema_invalid", id=example_id, error=str(e))
            return None
        return Example(
            id=example_id, text=render(template, gold, rng), gold=gold, template=template
        )
