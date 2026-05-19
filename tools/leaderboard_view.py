"""Reproduce the server leaderboard's performance summary locally.

Mirrors the screenshot layout:
  X / 200 SIMULATIONS FAILED
  Avg Edge per Sim: +X.XX
  Simulations: success_count / total
  EDGE DISTRIBUTION  (12-bin histogram between min and max)

Usage:
    python tools/leaderboard_view.py [--strategy STRATEGY] [--sims 200]
                                     [--seed-start 0] [--workers 18]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from orderbook_pm_challenge.runner import run_batch


def render(rs, n_total: int):
    failed = sum(1 for r in rs if r.failed)
    successes = [r.total_edge for r in rs if not r.failed]
    n_succ = len(successes)
    mean_edge = sum(successes) / n_succ if n_succ else 0.0
    edge_min = min(successes) if successes else 0.0
    edge_max = max(successes) if successes else 0.0

    print(f"\n  {failed} / {n_total} SIMULATIONS FAILED" if failed else
          f"\n  0 / {n_total} simulations failed")
    print(f"\nPerformance Summary")
    print(f"\n  Avg Edge per Sim: {mean_edge:+.2f}")
    print(f"  Simulations:      {n_succ} / {n_total}")
    print(f"\nEdge Distribution  (range: {edge_min:+.0f} to {edge_max:+.0f})")

    # 14-bin histogram from edge_min to edge_max.
    if not successes or edge_max == edge_min:
        print("  (no successful sims to histogram)")
        return

    n_bins = 14
    bin_w = (edge_max - edge_min) / n_bins
    counts = [0] * n_bins
    for e in successes:
        idx = min(n_bins - 1, int((e - edge_min) / bin_w))
        counts[idx] += 1
    max_count = max(counts) if counts else 1
    bar_w = 60

    print()
    for i, c in enumerate(counts):
        lo = edge_min + i * bin_w
        hi = lo + bin_w
        # Color-code: red if entire bin negative, green if positive.
        is_red = hi <= 0
        bar = ("█" if is_red else "█") * int(c / max_count * bar_w)
        sign = "[R]" if is_red else "[G]"
        print(f"  {sign} {lo:+7.1f}..{hi:+7.1f}: {c:>4} {bar}")
    print(f"  (label R = red/negative, G = green/positive)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", default="strategies/penny_mm.py")
    p.add_argument("--sims", type=int, default=200)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--workers", type=int, default=18)
    args = p.parse_args()

    print(f"Running {args.sims} sims on {args.strategy} (seeds "
          f"{args.seed_start}-{args.seed_start + args.sims - 1})")

    if args.workers <= 1:
        from orderbook_pm_challenge.loader import load_strategy_factory
        factory = load_strategy_factory(args.strategy)
        b = run_batch(strategy_factory=factory, n_simulations=args.sims,
                      seed_start=args.seed_start, workers=1)
    else:
        b = run_batch(strategy_path=args.strategy, n_simulations=args.sims,
                      seed_start=args.seed_start, workers=args.workers)

    render(b.simulation_results, args.sims)


if __name__ == "__main__":
    main()
