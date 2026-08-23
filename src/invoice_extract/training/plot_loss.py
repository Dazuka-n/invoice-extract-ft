"""Loss curve as a hand-rolled SVG. Stdlib only, so docs can be regenerated anywhere.

Input is either HF's ``trainer_state.json`` (``log_history`` entries) or a W&B run export CSV
(columns like ``Step``, ``train/loss``, ``eval/loss``).
"""

import argparse
import csv
import json
from pathlib import Path

Series = list[tuple[float, float]]

WIDTH, HEIGHT, PAD = 720, 360, 48
COLOURS = {"train": "#1f77b4", "eval": "#d62728"}


def read_series(path: Path) -> dict[str, Series]:
    """Return ``{"train": [(step, loss)], "eval": [...]}`` from JSON or CSV."""
    series: dict[str, Series] = {"train": [], "eval": []}
    if path.suffix == ".json":
        for entry in json.loads(path.read_text(encoding="utf-8"))["log_history"]:
            if "loss" in entry:
                series["train"].append((float(entry["step"]), float(entry["loss"])))
            if "eval_loss" in entry:
                series["eval"].append((float(entry["step"]), float(entry["eval_loss"])))
        return series
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            step = row.get("Step") or row.get("step") or row.get("train/global_step")
            if not step:
                continue
            for key, col in (("train", "train/loss"), ("eval", "eval/loss")):
                if row.get(col):
                    series[key].append((float(step), float(row[col])))
    return series


def render_svg(series: dict[str, Series]) -> str:
    """Scale both series onto one axis pair and emit SVG with polylines + a legend."""
    points = [p for s in series.values() for p in s]
    if not points:
        raise ValueError("no loss values found")
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    x0, x1, y0, y1 = min(xs), max(xs), 0.0, max(ys) * 1.05
    sx = (WIDTH - 2 * PAD) / max(x1 - x0, 1)
    sy = (HEIGHT - 2 * PAD) / max(y1 - y0, 1e-9)

    def pt(x: float, y: float) -> str:
        return f"{PAD + (x - x0) * sx:.1f},{HEIGHT - PAD - (y - y0) * sy:.1f}"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        'font-family="sans-serif" font-size="12">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>',
        f'<line x1="{PAD}" y1="{HEIGHT - PAD}" x2="{WIDTH - PAD}" y2="{HEIGHT - PAD}" '
        'stroke="#333"/>',
        f'<line x1="{PAD}" y1="{PAD}" x2="{PAD}" y2="{HEIGHT - PAD}" stroke="#333"/>',
        f'<text x="{WIDTH / 2:.0f}" y="{HEIGHT - 12}" text-anchor="middle">step</text>',
        f'<text x="14" y="{HEIGHT / 2:.0f}" text-anchor="middle" '
        f'transform="rotate(-90 14 {HEIGHT / 2:.0f})">loss</text>',
        f'<text x="{PAD - 6}" y="{PAD + 4}" text-anchor="end">{y1:.2f}</text>',
        f'<text x="{PAD - 6}" y="{HEIGHT - PAD + 4}" text-anchor="end">0</text>',
        f'<text x="{WIDTH - PAD}" y="{HEIGHT - PAD + 16}" text-anchor="end">{x1:.0f}</text>',
    ]
    for i, (name, pts) in enumerate(series.items()):
        if not pts:
            continue
        poly = " ".join(pt(x, y) for x, y in sorted(pts))
        parts.append(
            f'<polyline points="{poly}" fill="none" stroke="{COLOURS[name]}" stroke-width="2"/>'
        )
        ly = PAD + 16 * i
        parts.append(
            f'<rect x="{WIDTH - PAD - 110}" y="{ly - 9}" width="12" height="12" '
            f'fill="{COLOURS[name]}"/>'
        )
        parts.append(f'<text x="{WIDTH - PAD - 92}" y="{ly + 1}">{name} loss</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    """CLI: ``python -m invoice_extract.training.plot_loss --input outputs/trainer_state.json``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="trainer_state.json or W&B CSV")
    parser.add_argument("--out", type=Path, default=Path("docs/img/loss-curve.svg"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_svg(read_series(args.input)), encoding="utf-8")


if __name__ == "__main__":
    main()
