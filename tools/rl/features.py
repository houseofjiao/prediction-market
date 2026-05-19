"""Feature extractor: maps (state, strategy internal state) -> 32-d float vector.

Features chosen for informativeness + signal we already track. Normalized to
roughly [-3, 3] range for stable MLP training.

Indices documented for future ablation:
  0:  step / 2000 (time progress, [0, 1])
  1:  log1p_steps_remaining / 7.6 (~[0, 1])
  2:  ni / 250 (signed inventory level)
  3:  ni_rate / 20 (inventory velocity, signed)
  4:  yes_inventory / 250
  5:  no_inventory / 250
  6:  free_cash / 1000
  7:  vol_mult (0.5-2.5)
  8:  vol_ema
  9:  jump_freq_ema * 50
  10: retail_fill_ema
  11: steps_since_jump / 100 (clamped)
  12: comp_spread_est / 4
  13: actual_gap / 10
  14: p_est (mid_est / 100)
  15: p_est * (1 - p_est) * 4 (extremity, [0, 1])
  16: tv (tick vol)
  17: tv * vol_mult (effective vol)
  18: cs == 4 (binary)
  19: in_floor (binary)
  20: is_extreme_low (binary)
  21: is_extreme_high (binary)
  22: buy_arb_recent (binary)
  23: sell_arb_recent (binary)
  24: buy_filled / 50
  25: sell_filled / 50
  26: last_bid_qty / 100
  27: last_ask_qty / 100
  28: bid_arb_prob (if computed)
  29: ask_arb_prob (if computed)
  30: ev
  31: inv_limit / 500
"""
from __future__ import annotations
import math


N_FEATURES = 32


def extract(state, strat, bid_arb_prob=0.0, ask_arb_prob=0.0, ev=0.4,
            actual_gap=4, tv=0.5, cs=4, in_floor=False,
            is_extreme_low=False, is_extreme_high=False,
            buy_arb=False, sell_arb=False) -> list:
    """Build 32-d feature list from current step state + strategy internals.

    Designed to be called from inside penny_mm.step_actions, after all
    derived state is computed but before sizing/pricing decisions.
    """
    ni = state.yes_inventory - state.no_inventory
    p_est = max(0.02, min(0.98, strat.mid_est / 100.0))
    extremity = min(p_est, 1.0 - p_est) * 4.0

    # ni rate via instance attribute (initialized to 0 if not present)
    ni_prev = getattr(strat, "rl_ni_prev", 0.0)
    ni_rate = (ni - ni_prev) / max(1.0, 1.0)
    strat.rl_ni_prev = ni

    feats = [
        state.step / 2000.0,
        math.log1p(max(0, state.steps_remaining)) / 7.6,
        ni / 250.0,
        ni_rate / 20.0,
        state.yes_inventory / 250.0,
        state.no_inventory / 250.0,
        state.free_cash / 1000.0,
        strat.vol_mult,
        strat.vol_ema,
        strat.jump_freq_ema * 50.0,
        strat.retail_fill_ema,
        min(1.0, strat.steps_since_jump / 100.0),
        strat.comp_spread_est / 4.0,
        actual_gap / 10.0,
        p_est,
        extremity,
        tv,
        tv * strat.vol_mult,
        1.0 if cs == 4 else 0.0,
        1.0 if in_floor else 0.0,
        1.0 if is_extreme_low else 0.0,
        1.0 if is_extreme_high else 0.0,
        1.0 if buy_arb else 0.0,
        1.0 if sell_arb else 0.0,
        state.buy_filled_quantity / 50.0,
        state.sell_filled_quantity / 50.0,
        strat.last_bid_qty / 100.0,
        strat.last_ask_qty / 100.0,
        bid_arb_prob,
        ask_arb_prob,
        ev,
        strat.inv_limit / 500.0,
    ]
    assert len(feats) == N_FEATURES, f"got {len(feats)} features, expected {N_FEATURES}"
    return feats


if __name__ == "__main__":
    print(f"feature count: {N_FEATURES}")
