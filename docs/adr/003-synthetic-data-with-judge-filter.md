# ADR-003: Synthetic invoices with a cheap-checks-then-LLM-judge filter

Status: Accepted · Date: 2026-12-01

## Context
No licensed corpus of real invoices with gold JSON exists for this project, and real
invoices carry PII. We need ~2.4k training examples where the invoice text and the
gold JSON agree exactly, plus an honest account of how much generated data we threw away.

## Options considered
1. **Frontier model writes both text and JSON.** Cheap to build, but the two drift:
   totals that do not add up, a tax ID in the JSON that never appears in the text.
2. **Frontier model writes the gold JSON only; text rendered locally from templates.**
   Consistency holds by construction: the template is a function of the gold record.
3. **Public OCR datasets (SROIE, CORD).** Receipts, not invoices; different schema;
   licences unclear for redistributing a fine-tuned model.

## Decision
Option 2. The generator asks the frontier model for a varied gold `Invoice` (validated
against `domain/schema.py`); eight layout templates render it to text with optional OCR
noise. The filter then runs cheap checks (schema, line-item arithmetic, every gold
scalar appears in the text, near-duplicate hashing) before spending tokens on an LLM
judge scoring realism 1-5 (`JUDGE_MIN_SCORE`). The rejection rate per stage is written
next to the splits and reported in `docs/evals.md`.

## Consequences
+ Zero text/gold inconsistency, so eval failures are model errors, not label noise.
+ Cheap checks reject most bad rows before the judge; judge cost stays in single dollars.
+ The rejection report is part of the deliverable, not hidden.
- Template distribution is not real-world distribution. OCR noise and eight layouts
  widen it, but a model trained here will degrade on layouts it has never seen; the
  README says so. A held-out set of hand-written invoices is the obvious follow-up.
