"""Evolution Strategies (ES) training loop for penny_mm RL policy.

Approach: natural-gradient ES (OpenAI ES variant)
  1. Sample N perturbations: epsilons_i ~ N(0, I) i.i.d.
  2. Eval theta + sigma * eps_i on K sims each (single-seed-block CRN)
  3. Gradient estimate: grad = (1/(N*sigma)) * sum_i F_i * eps_i where F_i = return
     (with rank-normalized F to reduce variance)
  4. Update theta -= alpha * grad

Training substrate: 200 sims with seeds 0-199 (block 0).
Validation: 10x200 (seeds 0-1999) every K iters.
Promotion gate: ≥7/10 positive Δtotal AND Δr ≤ Δa (hardened gate v4).
"""
import sys, time, math
sys.path.insert(0, "/Users/jor/prediction-v1")
sys.path.insert(0, "/Users/jor/prediction-v1/tools/rl")
import numpy as np
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from orderbook_pm_challenge.config import ChallengeConfig, ParameterVariance
from orderbook_pm_challenge.runner import _run_single_simulation, _result_from_dict


SP_BASE = "/Users/jor/prediction-v1/strategies/penny_mm.py"
SP_TPL = "/tmp/penny_mm_rl.py"  # template with RL_THETA = [0.0] * 700 line
SP_CAND = "/tmp/penny_mm_rl_v11_cand.py"
SP_BEST = "/tmp/penny_mm_rl_v11_best.py"
WORKERS = 18

POP_SIZE = 16
SIGMA = 0.008            # perturbation scale
ALPHA = 0.005           # learning rate
N_ITERS = 40
N_SIMS_TRAIN = 1000      # per candidate (fast exploration)
N_SIMS_VALIDATE = 2000  # canonical 2k block per new methodology
VALIDATE_EVERY = 5
N_PARAMS = 700
WEIGHT_DECAY = 0.005


def _r(args):
    s, sp, b, v = args
    return _result_from_dict(_run_single_simulation(strategy_path=sp, base_config_dict=b, variance_dict=v, seed=s))


def score(pool, sp, n, bd, vd, seed_start=0):
    rs = list(pool.map(_r, [(s, sp, bd, vd) for s in range(seed_start, seed_start + n)]))
    succ = [r for r in rs if not r.failed]
    if len(succ) < n * 0.5:
        return None
    return (sum(r.total_edge for r in succ)/n,
            sum(r.retail_edge for r in succ)/n,
            sum(r.arb_edge for r in succ)/n)


def write_theta(theta, dst):
    """Render strategy file with given theta embedded as RL_THETA literal."""
    src = open(SP_TPL).read()
    vals = ", ".join(f"{v:.7g}" for v in theta.tolist())
    new_src = src.replace("RL_THETA: list = [0.0] * 700", f"RL_THETA: list = [{vals}]")
    with open(dst, "w") as f:
        f.write(new_src)


def rank_normalize(x):
    """Centered ranks in [-0.5, 0.5]."""
    n = len(x)
    ranks = np.empty(n)
    order = np.argsort(x)
    ranks[order] = np.arange(n)
    return ranks / (n - 1) - 0.5


def validate_2k(pool, sp_baseline, sp_variant, bd, vd):
    """Canonical 2k block validation (seeds 0-1999). New methodology."""
    b = score(pool, sp_baseline, 2000, bd, vd, 0)
    v = score(pool, sp_variant, 2000, bd, vd, 0)
    dt = v[0] - b[0]; dr = v[1] - b[1]; da = v[2] - b[2]
    strict = (dt > 0) and (da > 0)
    return strict, dt, dr, da


def score_random_seeds(pool, sp, seeds, bd, vd):
    """Score on a specific list of seeds (paired CRN for variant vs baseline)."""
    rs = list(pool.map(_r, [(s, sp, bd, vd) for s in seeds]))
    succ = [r for r in rs if not r.failed]
    n = len(seeds)
    if len(succ) < n * 0.5: return None
    return (sum(r.total_edge for r in succ)/n,
            sum(r.retail_edge for r in succ)/n,
            sum(r.arb_edge for r in succ)/n)


def main():
    bd = asdict(ChallengeConfig())
    vd = asdict(ParameterVariance())
    pool = ProcessPoolExecutor(max_workers=WORKERS)

    rng = np.random.default_rng(2027)
    seed_rng = np.random.default_rng(53)  # for random training seed sets
    # Start from CURRENT strategy theta (v4 + recent commits stack)
    import re
    src = open("/Users/jor/prediction-v1/strategies/penny_mm.py").read()
    m = re.search(r"RL_THETA: list = \[(.*?)\]", src, re.DOTALL)
    theta = np.array([float(x.strip()) for x in m.group(1).split(",")])
    print(f"[ES v11 gate-v6] loaded current theta: |theta|={np.linalg.norm(theta):.3f}")
    assert theta.shape == (N_PARAMS,), f"shape mismatch: {theta.shape}"

    # Baseline score for context (block 0)
    b = score(pool, SP_BASE, N_SIMS_TRAIN, bd, vd)
    print(f"[ES] baseline (block 0): total={b[0]:+.3f} retail={b[1]:+.3f} arb={b[2]:+.3f}")
    print(f"[ES] pop={POP_SIZE}, sigma={SIGMA}, alpha={ALPHA}, iters={N_ITERS}, RANDOM SEEDS per iter\n")

    best_val = -1e9
    best_theta = theta.copy()

    for it in range(N_ITERS):
        t0 = time.time()
        # Each iter: sample fresh random seeds (mimics server-randomization).
        # This makes per-iter baseline differ; we score var-base on same seeds (CRN).
        # Random seeds per iter (mimic server randomization)
        train_seeds = list(int(s) for s in seed_rng.integers(0, 1_000_000, N_SIMS_TRAIN))

        # Per-iter baseline (paired CRN with these specific seeds)
        b_iter = score_random_seeds(pool, SP_BASE, train_seeds, bd, vd)
        if b_iter is None:
            print(f"[iter {it}] baseline score failed, skipping")
            continue

        # Antithetic sampling
        half = POP_SIZE // 2
        eps_half = rng.standard_normal((half, N_PARAMS))
        eps = np.concatenate([eps_half, -eps_half], axis=0)

        # Eval each perturbation on the SAME train_seeds
        returns = np.zeros(POP_SIZE)
        retails = np.zeros(POP_SIZE)
        arbs = np.zeros(POP_SIZE)
        for i in range(POP_SIZE):
            cand = theta + SIGMA * eps[i]
            write_theta(cand, SP_CAND)
            r = score_random_seeds(pool, SP_CAND, train_seeds, bd, vd)
            if r is None:
                returns[i] = -100.0; retails[i] = 0; arbs[i] = 0
            else:
                returns[i], retails[i], arbs[i] = r

        # Gradient via rank-normalized returns; new gate (strict Δt>0 & Δa>0, Δr>>Δa is flag not penalty)
        deltas_t = returns - b_iter[0]
        deltas_r = retails - b_iter[1]
        deltas_a = arbs - b_iter[2]
        # Penalize only Δa < 0 (strict gate failure on arb)
        arb_penalty = np.where(deltas_a < 0, 2.0 * deltas_a, 0.0)
        gated_score = deltas_t + arb_penalty
        ranks = rank_normalize(gated_score)
        grad = (ranks[:, None] * eps).sum(axis=0) / (POP_SIZE * SIGMA)

        # Center update (ascent) with L2 weight decay
        theta = theta + ALPHA * grad - WEIGHT_DECAY * theta

        # Stats
        elapsed = time.time() - t0
        mean_dt = float(deltas_t.mean())
        max_dt = float(deltas_t.max())
        gate_pass_count = int(np.sum((deltas_t > 0) & (deltas_a > 0) & (deltas_r <= 0.05) & (np.abs(deltas_r) <= np.abs(deltas_a)) & (deltas_t < 0.5)))

        # Eval current center on same train_seeds (paired CRN)
        write_theta(theta, SP_CAND)
        r_center = score_random_seeds(pool, SP_CAND, train_seeds, bd, vd)
        cdt = (r_center[0] - b_iter[0]) if r_center else 0.0
        cdr = (r_center[1] - b_iter[1]) if r_center else 0.0
        cda = (r_center[2] - b_iter[2]) if r_center else 0.0
        gate_ok = cdr <= cda

        # Also check best individual candidate (not just center)
        idx_best = int(np.argmax(deltas_t * (deltas_r <= deltas_a)))  # best gate-passing
        cand_dt = float(deltas_t[idx_best]) if (deltas_r[idx_best] <= deltas_a[idx_best]) else float("-inf")

        print(f"[iter {it:>3}] cand_best={max_dt:+.3f} cand_gated={cand_dt:+.3f} "
              f"gate_pass={gate_pass_count}/{POP_SIZE} | center_dt={cdt:+.3f} "
              f"dr={cdr:+.3f} da={cda:+.3f} gate={'✓' if gate_ok else '✗'} "
              f"|θ|={np.linalg.norm(theta):.2f} ({elapsed:.0f}s)")

        # Track best as a candidate (write current theta to test file)
        # Use 2k periodic validation as ground truth (new methodology)
        if r_center and cdt > 0 and cda > 0:
            # Tentative best — confirm with 2k validation
            write_theta(theta, SP_CAND)
            if (it + 1) % VALIDATE_EVERY == 0:
                t1 = time.time()
                strict_ok, vdt, vdr, vda = validate_2k(pool, SP_BASE, SP_CAND, bd, vd)
                flag = vdr > vda * 1.5 + 0.1
                verdict = ("PASS⚠ (flagged Δr>>Δa)" if (strict_ok and flag) else
                           ("PASS strict" if strict_ok else "FAIL"))
                print(f"  2k validate: Δt={vdt:+.3f} Δr={vdr:+.3f} Δa={vda:+.3f} {verdict} ({time.time()-t1:.0f}s)")
                if strict_ok and vdt > best_val:
                    best_val = vdt
                    best_theta = theta.copy()
                    write_theta(best_theta, SP_BEST)
                    print(f"  ** NEW BEST (2k-validated): Δt={vdt:+.3f} Δr={vdr:+.3f} Δa={vda:+.3f}")

    print(f"\n[ES] DONE  best_val={best_val:+.3f}  best file: {SP_BEST}")
    pool.shutdown()


if __name__ == "__main__":
    main()
