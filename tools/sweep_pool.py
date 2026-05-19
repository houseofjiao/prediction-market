"""Fast parameter sweep with a persistent worker pool.

Spawns N workers ONCE and reuses them across many variants. Each variant
writes a tiny JSON file with overrides, dispatches sims to the pool, and
collects results. Workers re-read the JSON per Strategy() instantiation,
so no module re-import is needed between variants.

Common Random Numbers: every variant runs on the same seed range, so the
sim noise cancels and we measure only the strategy delta.

Usage:
    python tools/sweep_pool.py PARAM val1 val2 val3 [...]
    python tools/sweep_pool.py --sims 200 --workers 18 base_quote_size 12 15 18 20 25
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from orderbook_pm_challenge.config import ChallengeConfig, ParameterVariance
from orderbook_pm_challenge.runner import _run_single_simulation, _result_from_dict

STRATEGY = "strategies/penny_mm.py"
PARAMS_FILE = REPO / "strategies" / "penny_mm_params.json"


def _coerce(value: str, current):
    if isinstance(current, bool):
        return value.lower() in ("1", "true", "yes")
    if isinstance(current, int) and not isinstance(current, bool):
        return int(float(value))
    if isinstance(current, float):
        return float(value)
    return value


def _read_baseline(param: str):
    """Read the current default value of `param` from the strategy module
    without executing the rest of the strategy logic."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "penny_mm_baseline", REPO / "strategies" / "penny_mm.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module.Strategy, param)


def _write_params(overrides: dict):
    PARAMS_FILE.write_text(json.dumps(overrides))


def _clear_params():
    try:
        PARAMS_FILE.unlink()
    except FileNotFoundError:
        pass


def _run_variant(pool, base_dict, var_dict, seeds):
    futures = [
        pool.submit(_run_single_simulation, STRATEGY, base_dict, var_dict, s)
        for s in seeds
    ]
    results = [_result_from_dict(f.result()) for f in futures]
    successes = [r for r in results if not r.failed]
    if not successes:
        return None, None, None, len(results)
    n = len(successes)
    return (
        sum(r.total_edge for r in successes) / n,
        sum(r.retail_edge for r in successes) / n,
        sum(r.arb_edge for r in successes) / n,
        len(results) - n,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("param")
    p.add_argument("values", nargs="+")
    p.add_argument("--sims", type=int, default=2000)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--workers", type=int, default=18)
    args = p.parse_args()

    baseline_value = _read_baseline(args.param)
    coerced = [_coerce(v, baseline_value) for v in args.values]

    print(f"Param: {args.param} (current = {baseline_value})")
    print(f"Sims:  {args.sims} (CRN, seeds {args.seed_start}-"
          f"{args.seed_start + args.sims - 1}), pool={args.workers}")
    print()
    print(f"{'value':>12}  {'edge':>10}  {'retail':>10}  {'arb':>10}  "
          f"{'fail':>4}  {'dt':>6}  Δ vs baseline")
    print("-" * 80)

    base = ChallengeConfig()
    var = ParameterVariance()
    base_dict = asdict(base)
    var_dict = asdict(var)
    seeds = list(range(args.seed_start, args.seed_start + args.sims))

    baseline_edge = None
    results = []

    # Persistent pool — spawned once, reused across all variants.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # Warmup: pre-spawn workers with a no-op task so the first variant
        # doesn't pay startup cost.
        pool_warmup = [pool.submit(int, 0) for _ in range(args.workers)]
        for f in pool_warmup:
            f.result()

        for v in coerced:
            _write_params({args.param: v})
            t0 = time.time()
            edge, retail, arb, fails = _run_variant(pool, base_dict, var_dict, seeds)
            dt = time.time() - t0

            if edge is None:
                print(f"{str(v):>12}   ALL FAILED ({fails})")
                continue

            if baseline_edge is None:
                baseline_edge = edge
                delta_str = "(baseline)"
            else:
                delta_str = f"{edge - baseline_edge:+.4f}"

            marker = " *" if v == baseline_value else "  "
            print(f"{str(v):>12}{marker} {edge:+10.4f}  {retail:+10.4f}  "
                  f"{arb:+10.4f}  {fails:>4}  {dt:5.1f}s  {delta_str}")
            results.append((v, edge))

    _clear_params()

    if results:
        best = max(results, key=lambda r: r[1])
        print()
        print(f"Best: {args.param}={best[0]} → edge {best[1]:+.4f}")


if __name__ == "__main__":
    main()
