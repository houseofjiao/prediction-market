"""ES random-restart x5: 5 short runs (10 iters each), different random inits.

v4 won with random init + MLP. Hypothesis: lucky directions exist in parameter
space, finding one requires multiple random seeds. Run 5 short ES from
different inits, evaluate each best on canonical 2k, promote winner.
"""
import sys, time, re
sys.path.insert(0, "/Users/jor/prediction-v1")
sys.path.insert(0, "/Users/jor/prediction-v1/tools/rl")
import numpy as np
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from orderbook_pm_challenge.config import ChallengeConfig, ParameterVariance
from orderbook_pm_challenge.runner import _run_single_simulation, _result_from_dict


SP_BASE = "/Users/jor/prediction-v1/strategies/penny_mm.py"  # current v4 winning
SP_TPL = "/tmp/penny_mm_rl.py"  # MLP template (700 params)
SP_CAND = "/tmp/penny_mm_v10_cand.py"
WORKERS = 18

# Mimic v4-winning hyperparams
N_RESTARTS = 5
POP_SIZE = 32
SIGMA = 0.05
ALPHA = 0.05
N_ITERS = 10  # SHORT per restart
N_SIMS_TRAIN = 200
N_PARAMS = 700
INIT_STD = 0.05  # random init std around zero


def _r(args):
    s, sp, b, v = args
    return _result_from_dict(_run_single_simulation(strategy_path=sp, base_config_dict=b, variance_dict=v, seed=s))


def score(pool, sp, n, bd, vd, seed_start=0):
    rs = list(pool.map(_r, [(s, sp, bd, vd) for s in range(seed_start, seed_start + n)]))
    succ = [r for r in rs if not r.failed]
    if len(succ) < n * 0.5: return None
    return (sum(r.total_edge for r in succ)/n,
            sum(r.retail_edge for r in succ)/n,
            sum(r.arb_edge for r in succ)/n)


def score_seeds(pool, sp, seeds, bd, vd):
    rs = list(pool.map(_r, [(s, sp, bd, vd) for s in seeds]))
    succ = [r for r in rs if not r.failed]
    n = len(seeds)
    if len(succ) < n * 0.5: return None
    return (sum(r.total_edge for r in succ)/n,
            sum(r.retail_edge for r in succ)/n,
            sum(r.arb_edge for r in succ)/n)


def write_theta(theta, dst):
    src = open(SP_TPL).read()
    vals = ", ".join(f"{v:.7g}" for v in theta.tolist())
    new_src = src.replace("RL_THETA: list = [0.0] * 700", f"RL_THETA: list = [{vals}]")
    with open(dst, "w") as f: f.write(new_src)


def rank_normalize(x):
    n = len(x)
    ranks = np.empty(n)
    order = np.argsort(x)
    ranks[order] = np.arange(n)
    return ranks / (n - 1) - 0.5


def run_one_restart(pool, restart_seed, bd, vd):
    """Run a single ES restart. Returns (best_theta, best_2k_score) or (None, None) if no win."""
    rng = np.random.default_rng(restart_seed)
    seed_rng = np.random.default_rng(restart_seed * 7 + 1)
    theta = rng.normal(0, INIT_STD, size=N_PARAMS)
    print(f"\n=== RESTART {restart_seed} (init |θ|={np.linalg.norm(theta):.3f}) ===")

    best_2k_dt = -1e9
    best_theta_so_far = None

    for it in range(N_ITERS):
        train_seeds = list(int(s) for s in seed_rng.integers(0, 1_000_000, N_SIMS_TRAIN))
        b_iter = score_seeds(pool, SP_BASE, train_seeds, bd, vd)
        if b_iter is None: continue

        half = POP_SIZE // 2
        eps_half = rng.standard_normal((half, N_PARAMS))
        eps = np.concatenate([eps_half, -eps_half], axis=0)

        returns = np.zeros(POP_SIZE); retails = np.zeros(POP_SIZE); arbs = np.zeros(POP_SIZE)
        for i in range(POP_SIZE):
            cand = theta + SIGMA * eps[i]
            write_theta(cand, SP_CAND)
            r = score_seeds(pool, SP_CAND, train_seeds, bd, vd)
            if r is None:
                returns[i] = -100.0
            else:
                returns[i], retails[i], arbs[i] = r

        dt_iter = returns - b_iter[0]; dr_iter = retails - b_iter[1]; da_iter = arbs - b_iter[2]
        arb_penalty = np.where(da_iter < 0, 2.0 * da_iter, 0.0)
        ratios = np.abs(dr_iter) / np.maximum(np.abs(da_iter), 1e-3)
        ratio_penalty = np.where(ratios >= 1.0, -0.5 * (ratios - 1.0), 0.0)
        gated_score = dt_iter + arb_penalty + ratio_penalty
        ranks = rank_normalize(gated_score)
        grad = (ranks[:, None] * eps).sum(axis=0) / (POP_SIZE * SIGMA)
        theta = theta + ALPHA * grad - 0.01 * theta  # mild weight decay

        # Eval center on training seeds
        write_theta(theta, SP_CAND)
        rc = score_seeds(pool, SP_CAND, train_seeds, bd, vd)
        cdt = (rc[0] - b_iter[0]) if rc else 0.0
        cdr = (rc[1] - b_iter[1]) if rc else 0.0
        cda = (rc[2] - b_iter[2]) if rc else 0.0
        ratio_ok = abs(cdr) < abs(cda)
        gate_ok = cdt > 0 and cda > 0 and ratio_ok
        print(f"  iter {it}: cdt={cdt:+.3f} cdr={cdr:+.3f} cda={cda:+.3f} gate={'✓' if gate_ok else '✗'} |θ|={np.linalg.norm(theta):.2f}")

        if gate_ok:
            # Quick 2k canonical validation
            bs = score(pool, SP_BASE, 2000, bd, vd, 0)
            vs = score(pool, SP_CAND, 2000, bd, vd, 0)
            if bs and vs:
                vdt = vs[0] - bs[0]; vdr = vs[1] - bs[1]; vda = vs[2] - bs[2]
                v_ratio_ok = abs(vdr) < abs(vda)
                v_pass = vdt > 0 and vda > 0 and v_ratio_ok
                print(f"    2k validate: Δt={vdt:+.3f} Δr={vdr:+.3f} Δa={vda:+.3f} {'✓ PASS' if v_pass else '✗ fail'}")
                if v_pass and vdt > best_2k_dt:
                    best_2k_dt = vdt
                    best_theta_so_far = theta.copy()
                    print(f"    ** RESTART {restart_seed} NEW BEST: 2k Δt={vdt:+.3f}")

    return best_theta_so_far, best_2k_dt


def main():
    bd = asdict(ChallengeConfig())
    vd = asdict(ParameterVariance())
    pool = ProcessPoolExecutor(max_workers=WORKERS)
    t0 = time.time()

    print(f"[ES v10 restarts] {N_RESTARTS} runs × {N_ITERS} iters × {POP_SIZE} candidates")

    all_bests = []
    for r in range(N_RESTARTS):
        bt, bd_val = run_one_restart(pool, restart_seed=r * 100 + 17, bd=bd, vd=vd)
        if bt is not None:
            all_bests.append((bd_val, bt))

    print(f"\n[v10] DONE  {time.time()-t0:.0f}s")
    if all_bests:
        all_bests.sort(reverse=True, key=lambda x: x[0])
        best_dt, best_theta = all_bests[0]
        write_theta(best_theta, "/tmp/penny_mm_v10_best.py")
        print(f"\nBest 2k Δt across restarts: +{best_dt:.3f}")
        print(f"Wrote /tmp/penny_mm_v10_best.py")
    else:
        print("\nNo restart found a 2k-validated winning theta.")
    pool.shutdown()


if __name__ == "__main__":
    main()
