"""Sweep harness with regression-gate verdict.

Sweeps variants at 2k sims, predicts server Δ via regression, prints verdict.

Usage: import this module, set up variants list, call main(variants, default_class).
Variants format: [(desc, patches, default_class_override?), ...]
patches: list of (find, replace) string substitutions on the baseline strategy.
"""
import sys, time
sys.path.insert(0, "/Users/jor/prediction-v1")
sys.path.insert(0, "/Users/jor/prediction-v1/tools/rl")
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from orderbook_pm_challenge.config import ChallengeConfig, ParameterVariance
from orderbook_pm_challenge.runner import _run_single_simulation, _result_from_dict
from regression import load, gate_check, CLASSES


SP = "/Users/jor/prediction-v1/strategies/penny_mm.py"
WORKERS = 18
N_SIMS = 2000  # new methodology: single 2k block


def _run_one(args):
    seed, sp, b, v = args
    return _result_from_dict(_run_single_simulation(strategy_path=sp, base_config_dict=b, variance_dict=v, seed=seed))


def score(pool, sp, n, bd, vd):
    args = [(s, sp, bd, vd) for s in range(n)]
    rs = list(pool.map(_run_one, args))
    succ = [r for r in rs if not r.failed]
    return (sum(r.total_edge for r in succ)/n,
            sum(r.retail_edge for r in succ)/n,
            sum(r.arb_edge for r in succ)/n)


def main(variants, default_class="orderbook"):
    bd = asdict(ChallengeConfig())
    vd = asdict(ParameterVariance())
    with open(SP) as f: original = f.read()

    X, y, descs = load()
    print(f"[sweep_with_gate] {len(variants)} variants @ {N_SIMS} sims, regression trained on {len(y)} pairs\n")
    SP_TMP = "/tmp/swg_variant.py"

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        bt, br, ba = score(pool, SP, N_SIMS, bd, vd)
        print(f"BASELINE: total={bt:+.3f}  retail={br:+.3f}  arb={ba:+.3f}\n")
        print(f"{'variant':<40} {'Δt':>6} {'Δr':>6} {'Δa':>6} {'gate':>8} {'pred':>7} {'P10':>6} {'P90':>6}  verdict")
        print("-" * 110)

        for item in variants:
            if len(item) == 2:
                desc, patches = item; cls = default_class
            else:
                desc, patches, cls = item
            src = original
            ok = True
            for find, rep in patches:
                if find not in src:
                    print(f"MISS {desc}"); ok = False; break
                src = src.replace(find, rep)
            if not ok: continue
            with open(SP_TMP, "w") as f: f.write(src)
            t0 = time.time()
            v_total, v_retail, v_arb = score(pool, SP_TMP, N_SIMS, bd, vd)
            dt = v_total - bt; dr = v_retail - br; da = v_arb - ba
            # Local gate (strict)
            strict = dt > 0 and da > 0
            flag = strict and dr > da * 1.5 + 0.1
            local_gate = ("PASS⚠" if flag else "PASS") if strict else "FAIL"
            # Regression gate
            passed, m, p10, p90, verdict = gate_check(X, y, dt, da, cls)
            print(f"{desc[:40]:<40} {dt:+6.2f} {dr:+6.2f} {da:+6.2f} {local_gate:>8} {m:+7.2f} {p10:+6.2f} {p90:+6.2f}  {verdict}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    print("Use as: from sweep_with_gate import main; main([(desc, patches, class), ...])")
