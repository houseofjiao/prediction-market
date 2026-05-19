"""Run the strategy with custom param bands (ceiling test)."""
import sys
sys.path.insert(0, "/Users/jor/prediction-v1")

import argparse
from dataclasses import replace
from orderbook_pm_challenge.config import ChallengeConfig, ParameterVariance
from orderbook_pm_challenge.runner import run_batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", default="strategies/penny_mm.py")
    p.add_argument("--simulations", type=int, default=2000)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--retail-rate", type=float, default=None,
                   help="If set, fix retail arrival rate (no variance).")
    p.add_argument("--retail-notional", type=float, default=None,
                   help="If set, fix retail mean notional (no variance).")
    p.add_argument("--rate-band", nargs=2, type=float, default=None,
                   metavar=("LO", "HI"))
    p.add_argument("--notional-band", nargs=2, type=float, default=None,
                   metavar=("LO", "HI"))
    p.add_argument("--no-variance", action="store_true",
                   help="Collapse ALL bands to ChallengeConfig defaults.")
    args = p.parse_args()

    v = ParameterVariance()
    if args.no_variance:
        # Collapse all bands to ChallengeConfig defaults.
        v = ParameterVariance(
            initial_score_min=0.0, initial_score_max=0.0,
            jump_intensity_min=0.001, jump_intensity_max=0.001,
            jump_sigma_min=0.75, jump_sigma_max=0.75,
            jump_mean_min=0.0, jump_mean_max=0.0,
            retail_arrival_rate_min=0.8, retail_arrival_rate_max=0.8,
            retail_mean_notional_min=12.0, retail_mean_notional_max=12.0,
            competitor_quote_notional_min=60.0, competitor_quote_notional_max=60.0,
            competitor_spread_ticks_min=2, competitor_spread_ticks_max=2,
        )
    if args.retail_rate is not None:
        v = replace(v, retail_arrival_rate_min=args.retail_rate,
                    retail_arrival_rate_max=args.retail_rate)
    if args.retail_notional is not None:
        v = replace(v, retail_mean_notional_min=args.retail_notional,
                    retail_mean_notional_max=args.retail_notional)
    if args.rate_band is not None:
        v = replace(v, retail_arrival_rate_min=args.rate_band[0],
                    retail_arrival_rate_max=args.rate_band[1])
    if args.notional_band is not None:
        v = replace(v, retail_mean_notional_min=args.notional_band[0],
                    retail_mean_notional_max=args.notional_band[1])

    print(f"Variance: rate=[{v.retail_arrival_rate_min}, {v.retail_arrival_rate_max}] "
          f"notional=[{v.retail_mean_notional_min}, {v.retail_mean_notional_max}]")

    batch = run_batch(
        strategy_path=args.strategy,
        variance=v,
        n_simulations=args.simulations,
        workers=args.workers,
    )

    print(f"Sims:        {len(batch.simulation_results)}")
    if batch.failure_count > 0:
        print(f"Failures:    {batch.failure_count}")
    print(f"Mean Edge:   {batch.mean_edge:+.4f}")
    print(f"Retail Edge: {batch.mean_retail_edge:+.4f}")
    print(f"Arb Edge:    {batch.mean_arb_edge:+.4f}")


if __name__ == "__main__":
    main()
