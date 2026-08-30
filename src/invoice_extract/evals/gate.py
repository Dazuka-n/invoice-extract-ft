"""CI regression gate: compare a fresh ``Summary`` against ``tests/evals/baseline.json``."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

DEFAULT_MAX_DROP = 0.03


class GateResult(BaseModel):
    """Outcome of one gate check. ``deltas`` is current minus baseline per metric."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    deltas: dict[str, float]
    failures: list[str]


def check_regression(
    current: dict[str, Any], baseline: dict[str, Any], max_drop: float = DEFAULT_MAX_DROP
) -> GateResult:
    """Fail when any baseline metric dropped by more than ``max_drop`` (absolute).

    ``baseline`` is one system's block of ``baseline.json``. Only keys present there are
    checked; keys starting with ``_`` are notes. Higher is better for every gated metric,
    so only put accuracy-style keys in the baseline.
    """
    deltas: dict[str, float] = {}
    failures: list[str] = []
    for key, base in baseline.items():
        if key.startswith("_") or key not in current:
            continue
        delta = float(current[key]) - float(base)
        deltas[key] = delta
        if delta < -max_drop:
            failures.append(f"{key}: {float(base):.4f} -> {float(current[key]):.4f} ({delta:+.4f})")
    return GateResult(passed=not failures, deltas=deltas, failures=failures)


def _latest_result(results_dir: Path, system: str) -> Path:
    candidates = sorted(results_dir.glob(f"{system}-*.json"))
    if not candidates:
        raise FileNotFoundError(f"no {system}-*.json under {results_dir}")
    return candidates[-1]


def main(argv: list[str] | None = None) -> int:
    """CLI used by CI: ``python -m invoice_extract.evals.gate --baseline <baseline.json>``."""
    ap = argparse.ArgumentParser(description="Fail if the latest eval regressed vs baseline.")
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=Path("eval-results"))
    ap.add_argument("--system", default="finetuned")
    ap.add_argument("--max-drop", type=float, default=DEFAULT_MAX_DROP)
    args = ap.parse_args(argv)

    baseline = json.loads(args.baseline.read_text(encoding="utf-8")).get(args.system, {})
    latest = _latest_result(args.results, args.system)
    current = json.loads(latest.read_text(encoding="utf-8"))["summary"]
    result = check_regression(current, baseline, args.max_drop)
    for key, delta in sorted(result.deltas.items()):
        print(f"{key:28s} {delta:+.4f}")
    if not result.passed:
        print("GATE FAILED:", *result.failures, sep="\n  ", file=sys.stderr)
        return 1
    print(f"gate passed ({latest.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
