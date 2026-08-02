# ADR-005: Compute loss on assistant tokens only

Status: Accepted · Date: 2026-12-01

## Context
Each training example is a chat: a long system prompt containing the JSON schema, the
invoice text as the user turn, and the gold JSON as the assistant turn. The prompt is
2-3x longer than the answer and nearly identical across all 2.4k examples.

## Options considered
1. **Standard causal LM loss on the whole sequence.** Default in most SFT recipes.
   The model spends most of its gradient budget learning to reproduce the system
   prompt and schema it will always be given at inference time.
2. **Mask prompt tokens, loss on assistant tokens only** (Unsloth
   `train_on_responses_only`, TRL `completion_only_loss`).
3. **Drop the schema from the prompt during training.** Shorter sequences, but then
   train/serve prompts differ and guided decoding (ADR-004) is the only thing enforcing shape.

## Decision
Option 2, keyed on the Qwen chat template's `<|im_start|>assistant` marker.

## Consequences
+ All capacity goes to the invoice -> JSON mapping; 3B models otherwise visibly
  overfit the system prompt (loss drops fast, extraction accuracy does not).
+ Training loss is comparable across runs because it is computed on the same
  token type.
- Loss numbers look higher than whole-sequence baselines; the README notes this so
  nobody "fixes" it.
- Masking depends on the chat template markers; a template change needs a matching
  change to the `_INSTRUCTION_PART` / `_RESPONSE_PART` markers in `training/train.py`.
