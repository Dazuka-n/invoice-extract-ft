"""JSONL I/O and lenient JSON-to-Invoice parsing."""

import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import orjson
from pydantic import ValidationError

from invoice_extract.core.exceptions import ExtractionError
from invoice_extract.domain.schema import Invoice

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield one dict per non-blank line."""
    with path.open("rb") as fh:
        for line in fh:
            if line.strip():
                row: dict[str, Any] = orjson.loads(line)
                yield row


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Overwrite ``path`` with ``rows``; returns the row count."""
    return _dump(path, rows, "wb")


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Append ``rows`` to ``path`` (created if missing); returns the row count."""
    return _dump(path, rows, "ab")


def _dump(path: Path, rows: Iterable[dict[str, Any]], mode: str) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open(mode) as fh:
        for row in rows:
            fh.write(orjson.dumps(row, default=str) + b"\n")
            n += 1
    return n


def extract_json_object(text: str) -> str:
    """Return the outermost ``{...}`` in ``text``, dropping code fences and surrounding prose.

    Raises:
        ExtractionError: if no object braces are present.
    """
    cleaned = _FENCE.sub("", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ExtractionError("no JSON object found in model output")
    return cleaned[start : end + 1]


def parse_invoice_json(text: str) -> Invoice:
    """Parse model output into an ``Invoice``.

    Raises:
        ExtractionError: with a one-line summary of the JSON or schema problem, so the
            extractor can feed it back to the model for one repair attempt.
    """
    blob = extract_json_object(text)
    try:
        return Invoice.model_validate_json(blob)
    except ValidationError as e:
        summary = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in e.errors()[:8]
        )
        raise ExtractionError(summary) from e
