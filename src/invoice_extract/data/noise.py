"""OCR-style corruption for the noisy template. Pure: output depends only on (text, rng)."""

import random

# Pairs an OCR engine confuses. Both directions are applied.
_CONFUSABLES = {"0": "O", "O": "0", "1": "l", "l": "1", "5": "S", "S": "5", "8": "B", "B": "8"}


def add_ocr_noise(
    text: str, rng: random.Random, rate: float = 0.02, protect: tuple[str, ...] = ()
) -> str:
    """Corrupt roughly ``rate`` of characters: confusable swaps, dropped spaces, transpositions.

    Newlines are never touched so the layout survives; only the glyphs degrade. Lines containing
    any ``protect`` string are left intact: an invoice whose number or total is unreadable is
    not a training example, it is waste, so the gold anchors stay literal and noise lands on
    descriptions, addresses and labels.
    """
    protected = {i for i, line in enumerate(text.split("\n")) if any(p in line for p in protect)}
    out = list(text)
    line_no = 0
    for i, ch in enumerate(out):
        if ch == "\n":
            line_no += 1
            continue
        if line_no in protected or rng.random() >= rate:
            continue
        if ch in _CONFUSABLES:
            out[i] = _CONFUSABLES[ch]
        elif ch == " ":
            out[i] = ""
        elif i + 1 < len(out) and out[i + 1] not in ("\n", " "):
            out[i], out[i + 1] = out[i + 1], out[i]
    return "".join(out)
