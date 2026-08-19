"""Train/val/test split and the TRL chat format."""

import random
from collections import defaultdict
from typing import Any

from invoice_extract.domain.models import Example
from invoice_extract.domain.prompts import build_extraction_messages

SPLIT_NAMES = ("train", "val", "test")


def split(
    examples: list[Example], seed: int, ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
) -> dict[str, list[Example]]:
    """Shuffle and split, stratified by template so the test set sees every layout."""
    rng = random.Random(seed)
    by_template: dict[str, list[Example]] = defaultdict(list)
    for ex in examples:
        by_template[ex.template].append(ex)

    out: dict[str, list[Example]] = {name: [] for name in SPLIT_NAMES}
    for group in by_template.values():
        rng.shuffle(group)
        n_train = round(len(group) * ratios[0])
        n_val = round(len(group) * ratios[1])
        out["train"] += group[:n_train]
        out["val"] += group[n_train : n_train + n_val]
        out["test"] += group[n_train + n_val :]
    for rows in out.values():
        rng.shuffle(rows)
    return out


def to_chat_format(example: Example) -> dict[str, Any]:
    """``{"messages": [system, user, assistant]}`` as TRL's SFTTrainer expects.

    The assistant turn is the compact gold JSON: that is exactly what the model must emit at
    inference, so no post-processing sits between training target and eval.
    """
    messages = build_extraction_messages(example.text)
    messages.append({"role": "assistant", "content": example.gold.model_dump_json()})
    return {"messages": messages}
