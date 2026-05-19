"""Test adding quotes for spread<=1 regime (currently CancelAll'd)."""
from __future__ import annotations
import sys, time, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from orderbook_pm_challenge.config import ChallengeConfig, ParameterVariance
from orderbook_pm_challenge.runner import run_batch


N_SIMS = 2000
WORKERS = 18
BASE = Path("strategies/penny_mm.py")
OUT_DIR = Path("/private/tmp/penny_g1")
SRC = BASE.read_text()

OPT_SEED_START = 26000
VAL_SEED_START = 0


def write_variant(label: str, src: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"penny_mm_{label}.py"
    out_path.write_text(src)
    return out_path


# Anchor: the existing gap<=1 early-return block
ANCHOR = """        if both and actual_gap <= 1:
            self.prev_cb, self.prev_ca = cb, ca
            self.last_bid_qty = self.last_ask_qty = 0.0
            return [CancelAll()]"""


VARIANTS = []


def make_variant(replacement: str) -> str:
    return SRC.replace(ANCHOR, replacement, 1)


# V1: Quote at mid_est when mid_est diverges from comp_mid
VARIANTS.append(("g1_quote_at_mid", make_variant("""        if both and actual_gap <= 1:
            self.prev_cb, self.prev_ca = cb, ca
            self.last_bid_qty = self.last_ask_qty = 0.0
            _g1_actions = [CancelAll()]
            _g1_cm = (cb + ca) / 2.0
            if abs(self.mid_est - _g1_cm) > 5.0:
                _g1_m = int(round(self.mid_est))
                _ni = state.yes_inventory - state.no_inventory
                if 2 < _g1_m - 1 and _ni < 200:
                    _g1_actions.append(PlaceOrder(Side.BUY, _g1_m - 1, 50.0, "g1-bid"))
                if _g1_m + 1 < 99 and _ni > -200:
                    _g1_actions.append(PlaceOrder(Side.SELL, _g1_m + 1, 50.0, "g1-ask"))
            return _g1_actions""")))

# V2: bigger size, lower threshold
VARIANTS.append(("g1_aggressive", make_variant("""        if both and actual_gap <= 1:
            self.prev_cb, self.prev_ca = cb, ca
            self.last_bid_qty = self.last_ask_qty = 0.0
            _g1_actions = [CancelAll()]
            _g1_cm = (cb + ca) / 2.0
            if abs(self.mid_est - _g1_cm) > 2.0:
                _g1_m = int(round(self.mid_est))
                _ni = state.yes_inventory - state.no_inventory
                if 2 < _g1_m - 1 and _ni < 300:
                    _g1_actions.append(PlaceOrder(Side.BUY, _g1_m - 1, 100.0, "g1-bid"))
                if _g1_m + 1 < 99 and _ni > -300:
                    _g1_actions.append(PlaceOrder(Side.SELL, _g1_m + 1, 100.0, "g1-ask"))
            return _g1_actions""")))

# V3: always quote (no divergence threshold) at mid_est
VARIANTS.append(("g1_always", make_variant("""        if both and actual_gap <= 1:
            self.prev_cb, self.prev_ca = cb, ca
            self.last_bid_qty = self.last_ask_qty = 0.0
            _g1_actions = [CancelAll()]
            _g1_m = int(round(self.mid_est))
            _ni = state.yes_inventory - state.no_inventory
            if 2 < _g1_m - 1 and _ni < 200:
                _g1_actions.append(PlaceOrder(Side.BUY, _g1_m - 1, 30.0, "g1-bid"))
            if _g1_m + 1 < 99 and _ni > -200:
                _g1_actions.append(PlaceOrder(Side.SELL, _g1_m + 1, 30.0, "g1-ask"))
            return _g1_actions""")))

# V4: tighter quote (at mid exact, not mid ± 1)
VARIANTS.append(("g1_at_mid_exact", make_variant("""        if both and actual_gap <= 1:
            self.prev_cb, self.prev_ca = cb, ca
            self.last_bid_qty = self.last_ask_qty = 0.0
            _g1_actions = [CancelAll()]
            _g1_cm = (cb + ca) / 2.0
            if abs(self.mid_est - _g1_cm) > 3.0:
                _g1_m = int(round(self.mid_est))
                _ni = state.yes_inventory - state.no_inventory
                # Quote AT mid (zero spread) — small per-fill edge but most fills
                if 1 < _g1_m and _ni < 200:
                    _g1_actions.append(PlaceOrder(Side.BUY, _g1_m, 50.0, "g1-bid"))
                if _g1_m < 99 and _ni > -200:
                    _g1_actions.append(PlaceOrder(Side.SELL, _g1_m, 50.0, "g1-ask"))
            return _g1_actions""")))


def main():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bc = ChallengeConfig()
    var = ParameterVariance()

    print(f"OPT {OPT_SEED_START}; VAL {VAL_SEED_START}")
    print("Baseline (HEAD: gap<=1 returns CancelAll only):")
    t0 = time.time()
    base_opt = run_batch(strategy_path=str(BASE), base_config=bc, variance=var,
                         n_simulations=N_SIMS, seed_start=OPT_SEED_START, workers=WORKERS)
    base_val = run_batch(strategy_path=str(BASE), base_config=bc, variance=var,
                         n_simulations=N_SIMS, seed_start=VAL_SEED_START, workers=WORKERS)
    print(f"  OPT={base_opt.mean_edge:+9.4f}  VAL={base_val.mean_edge:+9.4f}  ({time.time()-t0:.0f}s)\n")

    for label, src in VARIANTS:
        path = write_variant(label, src)
        t0 = time.time()
        opt = run_batch(strategy_path=str(path), base_config=bc, variance=var,
                        n_simulations=N_SIMS, seed_start=OPT_SEED_START, workers=WORKERS)
        val = run_batch(strategy_path=str(path), base_config=bc, variance=var,
                        n_simulations=N_SIMS, seed_start=VAL_SEED_START, workers=WORKERS)
        d_opt = opt.mean_edge - base_opt.mean_edge
        d_val = val.mean_edge - base_val.mean_edge
        marker = "  ✓ BOTH+" if d_opt > 0 and d_val > 0 else ("  (mixed)" if d_opt > 0 or d_val > 0 else "")
        print(f"{label:<22s}  OPT={opt.mean_edge:+9.4f} Δ={d_opt:+7.3f}  "
              f"VAL={val.mean_edge:+9.4f} Δ={d_val:+7.3f}{marker}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
