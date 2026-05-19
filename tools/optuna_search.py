"""Optuna search over penny_mm.

Each trial writes a tiny JSON file with overrides; the Strategy module
loads it at import time. Subprocess-isolated so each trial gets fresh
imports and applies its own overrides.

Usage:
    /tmp/optuna_venv/bin/python3.12 tools/optuna_search.py --trials 80
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import optuna

REPO = Path(__file__).resolve().parent.parent
PYTHON = "/opt/homebrew/bin/python3.12"
STRATEGY = "strategies/penny_mm.py"
PARAMS_FILE = REPO / "strategies" / "penny_mm_params.json"
SIMS = 2000
WORKERS = 18
TIMEOUT_SEC = 300


SEARCH_SPACE = {
    "base_quote_size":        ("float", 5.0, 40.0),
    "hard_inv":               ("float", 15.0, 120.0),
    "soft_inv":               ("float", 5.0, 60.0),
    "skew_threshold":         ("float", 0.0, 20.0),
    "skew_opp_max":           ("float", 1.0, 6.0),
    "skew_opp_slope":         ("float", 0.5, 6.0),
    "min_margin_ticks":       ("float", 0.5, 1.7),
    "outer_size_decay":       ("float", 0.0, 0.9),
    "max_levels":             ("int",   1, 5),
    "jump_threshold_ticks":   ("float", 0.5, 2.5),
    "cooldown_decay":         ("float", 0.5, 0.95),
    "cooldown_trigger_ticks": ("float", 0.0, 2.0),
    "fill_nudge_ticks":       ("float", 0.0, 0.6),
    "vol_ema_decay":          ("float", 0.85, 0.999),
    "vol_size_penalty":       ("float", 0.0, 6.0),
    "endgame_steps":          ("int",   0, 200),
}

BASELINE = {
    "base_quote_size": 18.0,
    "hard_inv": 40.0,
    "soft_inv": 25.0,
    "skew_threshold": 0.0,
    "skew_opp_max": 4.0,
    "skew_opp_slope": 4.0,
    "min_margin_ticks": 1.0,
    "outer_size_decay": 0.0,
    "max_levels": 5,
    "jump_threshold_ticks": 0.75,
    "cooldown_decay": 0.85,
    "cooldown_trigger_ticks": 1.0,
    "fill_nudge_ticks": 0.0,
    "vol_ema_decay": 0.95,
    "vol_size_penalty": 3.0,
    "endgame_steps": 0,
}

_RE_EDGE = re.compile(r"Mean Edge: ([-\d\.]+)")


def _suggest(trial: optuna.Trial) -> dict:
    params = {}
    for name, spec in SEARCH_SPACE.items():
        kind, lo, hi = spec
        if kind == "float":
            params[name] = trial.suggest_float(name, lo, hi)
        else:
            params[name] = trial.suggest_int(name, lo, hi)
    return params


def run_trial(trial: optuna.Trial) -> float:
    params = _suggest(trial)
    PARAMS_FILE.write_text(json.dumps(params))

    t0 = time.time()
    try:
        result = subprocess.run(
            [PYTHON, "-m", "orderbook_pm_challenge", "run", STRATEGY,
             "--simulations", str(SIMS), "--workers", str(WORKERS)],
            cwd=REPO, capture_output=True, text=True, timeout=TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        print(f"  trial {trial.number}: TIMEOUT", flush=True)
        return -100.0

    dt = time.time() - t0
    output = result.stdout + result.stderr
    m = _RE_EDGE.search(output)
    if not m:
        print(f"  trial {trial.number}: no Mean Edge in output", flush=True)
        print(output[-500:], flush=True)
        return -100.0

    edge = float(m.group(1))
    print(f"  trial {trial.number}: edge={edge:+.4f} dt={dt:.1f}s "
          f"params={json.dumps({k: round(float(v), 4) for k, v in params.items()})}",
          flush=True)
    return edge


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=80)
    p.add_argument("--storage", type=str, default=None,
                   help="optuna storage URI (e.g. sqlite:///optuna.db)")
    p.add_argument("--study-name", type=str, default="penny_mm")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    sampler = optuna.samplers.TPESampler(n_startup_trials=12, seed=args.seed)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=True,
    )
    study.enqueue_trial(BASELINE)

    print(f"Starting search: {args.trials} trials, {SIMS} sims each, "
          f"{WORKERS} workers", flush=True)
    try:
        study.optimize(run_trial, n_trials=args.trials, gc_after_trial=True)
    finally:
        # Always remove params file so subsequent runs are clean.
        try:
            PARAMS_FILE.unlink()
        except FileNotFoundError:
            pass

    print()
    print(f"Best value: {study.best_value:+.4f}")
    print(f"Best params: {json.dumps(study.best_params, indent=2)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
