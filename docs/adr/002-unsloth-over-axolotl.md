# ADR-002: Unsloth for QLoRA training

Status: Accepted · Date: 2026-12-01

## Context
Training runs on one rented 24 GB GPU for under an hour. The trainer must make QLoRA
on a 3B model at seq 4096 fit and finish quickly, with a config small enough to read in
a portfolio review. No multi-node training is planned.

## Options considered
1. **Unsloth.** Hand-written Triton kernels: ~2x faster and ~60% less VRAM than
   vanilla PEFT on single-GPU LoRA. Loads pre-quantised bnb-4bit checkpoints directly,
   ships `train_on_responses_only` (ADR-005) and a one-call 16-bit merge.
2. **Axolotl.** Mature, huge YAML surface, multi-GPU/DeepSpeed/FSDP support. Overkill
   for one GPU; the config needed to express our run is longer than our training module.
3. **Plain HF TRL `SFTTrainer` + PEFT.** Fewest moving parts but the slowest and most
   VRAM-hungry; seq 4096 on 24 GB needs aggressive gradient checkpointing.

## Decision
Unsloth wrapping TRL's `SFTTrainer`, driven by a ~40-line `training/config.yaml`.

## Consequences
+ Training fits comfortably in 24 GB at seq 4096 and completes in ~35-50 min.
+ One config file, one entrypoint (`python -m invoice_extract.training.train`).
- Single-GPU only in practice; scaling to multi-GPU means switching to Axolotl/TRL.
- Younger project with fast-moving releases; `unsloth` is unpinned in `pyproject.toml`
  on purpose (it tracks CUDA/torch builds), so `uv.lock` is the reproducibility anchor.
