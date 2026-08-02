# ADR-006: Exact match after normalisation as the headline metric

Status: Accepted · Date: 2026-12-01

## Context
The money table needs one accuracy number per system that a reader can trust and
that cannot be gamed by prettier output. Invoice fields are either right or wrong:
a total of 1,180.00 vs 1,108.00 is a failed extraction, not a 95% match.

## Options considered
1. **Field exact match after normalisation** (dates to ISO, `Decimal` compare,
   whitespace/case fold on names) plus **document exact match** (every scalar field
   right). Line items scored as set F1 on `(description, quantity, amount)`.
2. **BLEU/ROUGE on the serialised JSON.** Rewards key names and punctuation that every
   system gets right; insensitive to a single wrong digit.
3. **LLM-as-judge accuracy.** Expensive, non-deterministic, and circular when the
   judge is also one of the baselines being compared.
4. **Fuzzy string similarity per field.** Useful for diagnosis, misleading as a
   headline: a "0.92 similar" total is still wrong.

## Decision
Option 1. Headline: document exact match. Secondary: per-field exact match on
`SCALAR_FIELDS` and line-item F1. Normalisation is a pure function in `evals/`
with unit tests and no network.

## Consequences
+ Deterministic, free to compute, re-runnable in CI (`eval-gate`).
+ Document-level EM is a hard number that exposes the 3B model's real ceiling.
+ Normalisation stops penalising `2024-03-01` vs `01/03/2024` while still
  failing a wrong date.
- Harsh on near-misses (`Acme Ltd` vs `Acme Ltd.`); the per-field breakdown
  shows where they cluster so the reader can judge.
- Line-item F1 ignores ordering; acceptable since the schema treats items as a set.
