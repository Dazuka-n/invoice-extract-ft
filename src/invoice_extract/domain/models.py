"""Pipeline-level domain objects: examples, judge verdicts, and the filter report."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from invoice_extract.domain.schema import Invoice


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Example(_Frozen):
    """One (invoice text, gold JSON) pair. The unit of data in every stage of the pipeline."""

    id: str
    text: str
    gold: Invoice
    source: Literal["synthetic"] = "synthetic"
    template: str


class JudgeVerdict(_Frozen):
    """What the LLM judge returns for one example."""

    score: int = Field(ge=1, le=5)
    reasons: tuple[str, ...] = ()


class RejectionReason(StrEnum):
    """Why the filter dropped an example. Listed in the order the checks run."""

    SCHEMA_INVALID = "schema_invalid"
    ARITHMETIC_MISMATCH = "arithmetic_mismatch"
    TEXT_GOLD_MISMATCH = "text_gold_mismatch"
    DUPLICATE = "duplicate"
    JUDGE_LOW_SCORE = "judge_low_score"


class FilterReport(_Frozen):
    """Counts the README quotes as the data-quality story (ADR-003)."""

    total: int
    kept: int
    rejected_by: dict[RejectionReason, int]

    @property
    def rejection_rate(self) -> float:
        """Fraction of generated examples the filter dropped; 0.0 for an empty run."""
        return 0.0 if self.total == 0 else 1 - self.kept / self.total

    def to_markdown(self) -> str:
        """Render a small table for docs and the filter CLI."""
        lines = [
            "| Stage | Count |",
            "|---|---|",
            f"| Generated | {self.total} |",
            *(f"| Rejected: {r.value} | {self.rejected_by.get(r, 0)} |" for r in RejectionReason),
            f"| **Kept** | **{self.kept}** |",
            "",
            f"Rejection rate: **{self.rejection_rate:.1%}**",
        ]
        return "\n".join(lines)
