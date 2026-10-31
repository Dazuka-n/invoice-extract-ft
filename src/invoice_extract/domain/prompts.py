"""Every prompt the project sends. One module so training and inference cannot drift.

The extraction system prompt is byte-identical in three places on purpose: it is the
fine-tune training target, the prompt for the Claude baselines, and the prompt vLLM
serves. Any difference would make the eval compare prompts instead of models.
"""

import json

from invoice_extract.domain.schema import json_schema

# Compact, sorted JSON so the prompt (and therefore the trained prefix) is deterministic.
_SCHEMA_TEXT = json.dumps(json_schema(), separators=(",", ":"), sort_keys=True)

EXTRACTION_SYSTEM = (
    "You extract structured data from invoice text.\n"
    "Return a single JSON object that validates against this JSON Schema:\n"
    f"{_SCHEMA_TEXT}\n"
    "Rules: dates as YYYY-MM-DD; monetary values as plain decimal strings without currency "
    "symbols or thousands separators; copy identifiers exactly as printed; omit nothing that "
    "is present and invent nothing that is absent (use null for optional fields you cannot "
    "find). Emit only JSON: no prose, no markdown fences."
)


def build_extraction_messages(text: str) -> list[dict[str, str]]:
    """Chat messages for one extraction call (system + user)."""
    return [
        {"role": "system", "content": EXTRACTION_SYSTEM},
        {"role": "user", "content": f"Invoice text:\n\n{text}"},
    ]


GENERATOR_SYSTEM = (
    "You invent realistic invoice data for a synthetic dataset.\n"
    "Given a short spec, return ONE JSON object validating against this schema:\n"
    f"{_SCHEMA_TEXT}\n"
    "Make it plausible for the industry and country: real-looking company names, addresses, "
    "tax identifiers in the local format (GSTIN, VAT number, EIN, ...), varied invoice-number "
    "patterns, item descriptions a human would write, realistic unit prices and quantities "
    "(fractional quantities where it makes sense). Arithmetic must be exact: "
    "amount = quantity * unit_price for every line, subtotal = sum of amounts, "
    "total = subtotal + tax_amount. Two decimal places for money. "
    "Emit only JSON: no prose, no markdown fences."
)

JUDGE_SYSTEM = (
    "You audit (invoice text, gold JSON) training pairs for an extraction model.\n"
    "Score 1-5: 5 = every gold value is unambiguously supported by the text and the text "
    "reads like a real invoice; 3 = minor issues (a field inferable but not literal, slightly "
    "odd layout); 1 = gold contradicts the text, hallucinated fields, or the text is not a "
    "usable invoice. Be strict about numbers and identifiers.\n"
    'Return only JSON: {"score": <1-5>, "reasons": ["short reason", ...]}.'
)
