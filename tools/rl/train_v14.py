"""ES training under new gate: Δr ≤ Δt ≤ Δa.

Builds on v13 but updates:
- Template: uses strategies/penny_mm.py directly (700-param theta already embedded)
- Gate (gradient + promotion): Δr ≤ Δt ≤ Δa
- Validates 2k on promoted candidates
"""
import sys, time, re
sys.path.insert(0, "/Users/jor/prediction-v1")
sys.path.insert(0, "/Users/jor/prediction-v1/tools/rl")
import numpy as np
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from orderbook_pm_challenge.config import ChallengeConfig, ParameterVariance
from orderbook_pm_challenge.runner import _run_single_simulation, _result_from_dict


SP_BASE = "/Users/jor/prediction-v1/strategies/penny_mm.py"
SP_TPL  = "/Users/jor/prediction-v1/strategies/penny_mm.py"
SP_CAND = "/tmp/penny_mm_v14_cand.py"
SP_BEST = "/tmp/penny_mm_v14_best.py"
WORKERS = 18

POP_SIZE = 16
SIGMA = 0.01
ALPHA = 0.005
N_ITERS = 30
N_SIMS_TRAIN = 1000
N_SIMS_VALIDATE = 2000
VALIDATE_EVERY = 5
N_PARAMS = 700
WEIGHT_DECAY = 0.01


def _r(args):
    s, sp, b, v = args
    return _result_from_dict(_run_single_simulation(strategy_path=sp, base_config_dict=b, variance_dict=v, seed=s))


def score_seeds(pool, sp, seeds, bd, vd):
    rs = list(pool.map(_r, [(s, sp, bd, vd) for s in seeds]))
    succ = [r for r in rs if not r.failed]
    n = len(seeds)
    if len(succ) < n * 0.5:
        return None
    return (sum(r.total_edge for r in succ)/n,
            sum(r.retail_edge for r in succ)/n,
            sum(r.arb_edge for r in succ)/n)


def write_theta(theta, dst):
    src = open(SP_TPL).read()
    vals = ", ".join(f"{v:.7g}" for v in theta.tolist())
    new_src = re.sub(r"RL_THETA: list = \[(.*?)\]",
                     f"RL_THETA: list = [{vals}]", src, count=1, flags=re.DOTALL)
    with open(dst, "w") as f:
        f.write(new_src)


def rank_normalize(x):
    n = len(x)
    ranks = np.empty(n)
    order = np.argsort(x)
    ranks[order] = np.arange(n)
    return ranks / (n - 1) - 0.5


def gate_pass(dt, dr, da):
    """New gate: Δr ≤ Δt ≤ Δa."""
    return (dr <= dt) and (dt <= da)


def validate_2k(pool, sp_baseline, sp_variant, bd, vd):
    seeds = list(range(2000))
    b = score_seeds(pool, sp_baseline, seeds, bd, vd)
    v = score_seeds(pool, sp_variant, seeds, bd, vd)
    dt = v[0] - b[0]; dr = v[1] - b[1]; da = v[2] - b[2]
    passed = gate_pass(dt, dr, da)
    return passed, dt, dr, da


def main():
    bd = asdict(ChallengeConfig())
    vd = asdict(ParameterVariance())
    pool = ProcessPoolExecutor(max_workers=WORKERS)

    rng = np.random.default_rng(7)
    src = open(SP_TPL).read()
    m = re.search(r"RL_THETA: list = \[(.*?)\]", src, re.DOTALL)
    theta = np.array([float(x.strip()) for x in m.group(1).split(",")])
    assert len(theta) == N_PARAMS, f"theta len {len(theta)} != {N_PARAMS}"
    print(f"[ES v14] loaded theta from penny_mm.py: |theta|={np.linalg.norm(theta):.3f}")
    print(f"[ES v14] gate = Δr ≤ Δt ≤ Δa")
    print(f"[ES v14] pop={POP_SIZE} sigma={SIGMA} alpha={ALPHA} iters={N_ITERS}\n")

    best_val = -1e9
    best_theta = theta.copy()
    train_seeds = list(range(0, N_SIMS_TRAIN))

    for it in range(N_ITERS):
        t0 = time.time()

        b_iter = score_seeds(pool, SP_BASE, train_seeds, bd, vd)
        if b_iter is None:
            print(f"[iter {it}] baseline failed, skip"); continue

        half = POP_SIZE // 2
        eps_half = rng.standard_normal((half, N_PARAMS))
        eps = np.concatenate([eps_half, -eps_half], axis=0)

        deltas_t = np.zeros(POP_SIZE)
        deltas_r = np.zeros(POP_SIZE)
        deltas_a = np.zeros(POP_SIZE)
        for i in range(POP_SIZE):
            cand = theta + SIGMA * eps[i]
            write_theta(cand, SP_CAND)
            r = score_seeds(pool, SP_CAND, train_seeds, bd, vd)
            if r is None:
                deltas_t[i] = -100; deltas_r[i] = 0; deltas_a[i] = 0
            else:
                deltas_t[i] = r[0] - b_iter[0]
                deltas_r[i] = r[1] - b_iter[1]
                deltas_a[i] = r[2] - b_iter[2]

        # Gradient signal: reward Δt, but penalize when Δr > Δt or Δt > Δa
        gate_violation_r = np.maximum(0, deltas_r - deltas_t)  # how much Δr exceeds Δt
        gate_violation_a = np.maximum(0, deltas_t - deltas_a)  # how much Δt exceeds Δa
        gated_score = deltas_t - 2.0 * gate_violation_r - 2.0 * gate_violation_a

        ranks = rank_normalize(gated_score)
        grad = (ranks[:, None] * eps).sum(axis=0) / (POP_SIZE * SIGMA)

        theta = theta + ALPHA * grad - WEIGHT_DECAY * theta

        # Center metrics
        write_theta(theta, SP_CAND)
        r_center = score_seeds(pool, SP_CAND, train_seeds, bd, vd)
        cdt = (r_center[0] - b_iter[0]) if r_center else 0.0
        cdr = (r_center[1] - b_iter[1]) if r_center else 0.0
        cda = (r_center[2] - b_iter[2]) if r_center else 0.0
        gate_ok = gate_pass(cdt, cdr, cda)
        pass_count = int(sum(gate_pass(deltas_t[i], deltas_r[i], deltas_a[i]) for i in range(POP_SIZE)))

        elapsed = time.time() - t0
        print(f"[iter {it:>3}] center Δt={cdt:+.3f} Δr={cdr:+.3f} Δa={cda:+.3f} gate={'✓' if gate_ok else '✗'} | "
              f"pop_pass={pass_count}/{POP_SIZE} max_dt={deltas_t.max():+.3f} |θ|={np.linalg.norm(theta):.2f} ({elapsed:.0f}s)")

        if gate_ok and cdt > 0 and (it + 1) % VALIDATE_EVERY == 0:
            t1 = time.time()
            ok, vdt, vdr, vda = validate_2k(pool, SP_BASE, SP_CAND, bd, vd)
            verdict = "PASS new-gate" if ok else "FAIL gate"
            print(f"  2k validate: Δt={vdt:+.3f} Δr={vdr:+.3f} Δa={vda:+.3f} {verdict} ({time.time()-t1:.0f}s)")
            if ok and vdt > best_val:
                best_val = vdt
                best_theta = theta.copy()
                write_theta(best_theta, SP_BEST)
                print(f"  ** NEW BEST: Δt={vdt:+.3f} Δr={vdr:+.3f} Δa={vda:+.3f}  ({SP_BEST})")

    print(f"\n[ES v14] DONE best_val={best_val:+.3f} best={SP_BEST}")
    pool.shutdown()


if __name__ == "__main__":
    main()
