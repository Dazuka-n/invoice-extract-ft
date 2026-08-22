"""QLoRA fine-tune with Unsloth + TRL. Runs on one 24 GB GPU (RunPod, see infra/runpod).

Heavy imports live inside ``main`` so this module imports on a CPU-only laptop; the CLI and
the unit tests never pay for torch.
"""

import argparse
import os
from pathlib import Path
from typing import Any

# Qwen2.5 ChatML markers. train_on_responses_only masks everything before response_part.
_INSTRUCTION_PART = "<|im_start|>user\n"
_RESPONSE_PART = "<|im_start|>assistant\n"


def main(config_path: Path) -> None:
    """Train, then save a merged 16-bit checkpoint for vLLM (and optionally GGUF q8)."""
    import yaml  # ships with transformers; not a declared dependency of the lean install
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import train_on_responses_only

    cfg: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    os.environ.setdefault("WANDB_PROJECT", "invoice-extract-ft")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["base_model"],
        max_seq_length=cfg["max_seq_length"],
        load_in_4bit=True,  # QLoRA: 4-bit base, bf16 adapters
        dtype=None,
    )
    lora = cfg["lora"]
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=cfg["seed"],
    )

    ds = load_dataset("json", data_files={"train": cfg["data"]["train"], "val": cfg["data"]["val"]})

    def to_text(batch: dict[str, Any]) -> dict[str, Any]:
        return {
            "text": [
                tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
                for m in batch["messages"]
            ]
        }

    ds = ds.map(to_text, batched=True, remove_columns=["messages"])

    t = cfg["train"]
    bf16 = bool(t["bf16"]) and is_bfloat16_supported()
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["val"],
        args=SFTConfig(
            output_dir=cfg["output_dir"],
            dataset_text_field="text",
            max_seq_length=cfg["max_seq_length"],
            learning_rate=float(t["learning_rate"]),
            num_train_epochs=t["num_train_epochs"],
            per_device_train_batch_size=t["per_device_train_batch_size"],
            gradient_accumulation_steps=t["gradient_accumulation_steps"],
            warmup_ratio=t["warmup_ratio"],
            lr_scheduler_type=t["lr_scheduler_type"],
            bf16=bf16,
            fp16=not bf16,
            eval_strategy="steps",
            eval_steps=t["eval_steps"],
            logging_steps=t["logging_steps"],
            save_steps=t["save_steps"],
            optim="adamw_8bit",
            weight_decay=0.01,
            seed=cfg["seed"],
            report_to="wandb",
        ),
    )
    # Loss on the assistant JSON only (ADR-005). The system prompt is 1.5k identical tokens in
    # every example; letting the model learn to predict them wastes capacity and, worse,
    # teaches it to emit prompt text. Masking them keeps every gradient on the extraction.
    trainer = train_on_responses_only(
        trainer, instruction_part=_INSTRUCTION_PART, response_part=_RESPONSE_PART
    )
    trainer.train()

    merged = cfg["merged_dir"]
    model.save_pretrained_merged(merged, tokenizer, save_method="merged_16bit")
    if cfg.get("save_gguf_q8"):
        model.save_pretrained_gguf(
            f"{cfg['output_dir']}/gguf", tokenizer, quantization_method="q8_0"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    main(parser.parse_args().config)
