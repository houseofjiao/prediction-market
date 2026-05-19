"""Fast parameter sweep for penny_mm.

Uses common random numbers (same seeds across variants) and in-process
execution to cut variant test time from ~17s to ~0.2-1s. Each variant is
compared on the SAME 100 sim seeds, so the noise from sim randomization
cancels out — we measure only the strategy delta.

Usage:
    python tools/quick_sweep.py PARAM val1 val2 val3 [...]
    python tools/quick_sweep.py base_quote_size 12 15 18 20 25
    python tools/quick_sweep.py --sims 200 cooldown_decay 0.7 0.8 0.85 0.9 0.95
    python tools/quick_sweep.py --workers 8 min_margin_ticks 0.5 1.0 1.5
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from orderbook_pm_challenge.config import ChallengeConfig, ParameterVariance
from orderbook_pm_challenge.runner import run_batch


def _load_strategy_class():
    spec = importlib.util.spec_from_file_location(
        "penny_mm", REPO / "strategies" / "penny_mm.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Strategy


def _coerce(value: str, current):
    """Cast str arg to the same type as the current class attribute."""
    if isinstance(current, bool):
        return value.lower() in ("1", "true", "yes")
    if isinstance(current, int) and not isinstance(current, bool):
        return int(float(value))
    if isinstance(current, float):
        return float(value)
    return value


def main():
    p = argparse.ArgumentParser()
    p.add_argument("param", help="Class attribute on Strategy to vary.")
    p.add_argument("values", nargs="+", help="Values to test.")
    p.add_argument("--sims", type=int, default=2000,
                   help="Sims per variant (default 2000, CRN seeds).")
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--workers", type=int, default=1,
                   help="0 or 1 = in-process serial (fastest for small N).")
    args = p.parse_args()

    strategy_cls = _load_strategy_class()
    if not hasattr(strategy_cls, args.param):
        print(f"ERROR: Strategy has no class attribute '{args.param}'",
              file=sys.stderr)
        return 2

    baseline_value = getattr(strategy_cls, args.param)
    coerced = [_coerce(v, baseline_value) for v in args.values]

    print(f"Param: {args.param} (current = {baseline_value})")
    print(f"Sims: {args.sims} (CRN, seed_start={args.seed_start}), "
          f"workers={args.workers}")
    print()
    print(f"{'value':>12}  {'edge':>10}  {'retail':>10}  {'arb':>10}  "
          f"{'dt':>6}  {'Δ vs baseline':>14}")
    print("-" * 80)

    base = ChallengeConfig()
    var = ParameterVariance()
    baseline_edge = None
    results = []

    for v in coerced:
        # Override the class attribute for this variant.
        setattr(strategy_cls, args.param, v)

        def factory():
            return strategy_cls()

        t0 = time.time()
        if args.workers <= 1:
            batch = run_batch(
                strategy_factory=factory,
                base_config=base, variance=var,
                n_simulations=args.sims, seed_start=args.seed_start,
                workers=1,
            )
        else:
            batch = run_batch(
                strategy_path=str(REPO / "strategies" / "penny_mm.py"),
                base_config=base, variance=var,
                n_simulations=args.sims, seed_start=args.seed_start,
                workers=args.workers,
            )
        dt = time.time() - t0

        edge = batch.mean_edge
        retail = batch.mean_retail_edge
        arb = batch.mean_arb_edge
        if baseline_edge is None:
            baseline_edge = edge
            delta_str = "  (baseline)"
        else:
            delta = edge - baseline_edge
            delta_str = f"{delta:+10.4f}"

        marker = " *" if v == baseline_value else "  "
        print(f"{str(v):>12}{marker} {edge:+10.4f}  {retail:+10.4f}  "
              f"{arb:+10.4f}  {dt:5.1f}s  {delta_str}")
        results.append((v, edge))

    # Restore baseline.
    setattr(strategy_cls, args.param, baseline_value)

    print()
    best = max(results, key=lambda r: r[1])
    print(f"Best: {args.param}={best[0]} → edge {best[1]:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
