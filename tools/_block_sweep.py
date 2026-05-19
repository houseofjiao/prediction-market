"""Score 10 consecutive 2k blocks starting at seed 20000."""
from __future__ import annotations
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orderbook_pm_challenge.config import ChallengeConfig, ParameterVariance
from orderbook_pm_challenge.runner import run_batch

N_PER_BLOCK = 2000
N_BLOCKS = 10
WORKERS = 18
STRATEGY = str(Path(__file__).resolve().parent.parent / "strategies" / "penny_mm.py")


def main():
    bc = ChallengeConfig()
    var = ParameterVariance()
    results = []
    for i in range(N_BLOCKS):
        s = 20000 + i * N_PER_BLOCK
        t0 = time.time()
        b = run_batch(strategy_path=STRATEGY, base_config=bc, variance=var,
                      n_simulations=N_PER_BLOCK, seed_start=s, workers=WORKERS)
        dt = time.time() - t0
        results.append((s, b.mean_edge, b.mean_retail_edge, b.mean_arb_edge, b.failure_count))
        print(f"  {s}-{s+N_PER_BLOCK-1}: edge={b.mean_edge:+9.4f}  retail={b.mean_retail_edge:+9.4f}  "
              f"arb={b.mean_arb_edge:+9.4f}  fail={b.failure_count:>4d}  ({dt:.0f}s)", flush=True)

    print()
    sr = sorted(results, key=lambda r: r[1])
    print(f"{'block':<28s}{'edge':>10s}{'rank':>6s}")
    for rank, (s, e, _, _, _) in enumerate(sr, 1):
        m = "  <-- WORST" if rank == 1 else ("  <-- BEST" if rank == len(sr) else "")
        print(f"  seeds {s}-{s+N_PER_BLOCK-1}  {e:+10.4f}  {rank:>4d}{m}")

    print(f"\n>>> NEW BASELINE: seeds {sr[0][0]}-{sr[0][0]+N_PER_BLOCK-1} (edge {sr[0][1]:+.4f})")


if __name__ == "__main__":
    main()
