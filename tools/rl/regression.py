"""Ridge regression: server_Δtotal ~ local_Δtotal + local_Δarb + class.

Premise: 15+ historical (local, server) submission pairs. Fit a regularized
linear model with mechanism-class one-hot. Use predicted-server gate
replacing the heuristic stack of rules.

Usage:
  python regression.py fit            # train and show coefficients
  python regression.py predict        # interactive predict from features
  python regression.py loo            # leave-one-out cross-validation
"""
from __future__ import annotations
import sys, csv
import numpy as np


CSV_PATH = "/Users/jor/prediction-v1/tools/rl/submissions.csv"
CLASSES = ["mid_amp", "arb_defense", "orderbook", "depth_quoting",
           "defensive", "as_skew", "floor_regime", "cleanup"]
# Class effect prior: empirically known transfer multipliers (from LEARNINGS).
# Used only for documentation here; ridge fits actual coefficients.


def load() -> tuple[np.ndarray, np.ndarray, list]:
    """Load submissions CSV → (X, y, descriptions)."""
    rows = []
    with open(CSV_PATH) as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            try:
                dt = float(r["local_dt"]) if r["local_dt"] else None
                da = float(r["local_da"]) if r["local_da"] else None
                sdt = float(r["server_dt"]) if r["server_dt"] else None
                if dt is None or sdt is None:
                    continue
                if da is None: da = 0.0  # missing -> treat as 0 (we may not have measured)
                dr = float(r["local_dr"]) if r["local_dr"] else None
                if dr is None:
                    # Reconstruct: Δr = Δt - Δa (approximately, edge = retail + arb)
                    dr = dt - da
                cls = r["mech_class"]
                rows.append((dt, dr, da, cls, sdt, r["description"]))
            except (ValueError, KeyError):
                continue

    n = len(rows)
    if n == 0:
        raise ValueError("no usable rows")

    # Features: [local_dt, local_da, sign(dt)*log(1+|dt|), one_hot(class), class*dt interactions]
    # Per-class slopes for dt let mid_amp/as_skew have steeper transfer curves than orderbook.
    n_feat = 3 + len(CLASSES) + len(CLASSES)  # base + one-hot + class*dt
    X = np.zeros((n, n_feat))
    y = np.zeros(n)
    descs = []
    for i, (dt, dr, da, cls, sdt, desc) in enumerate(rows):
        X[i, 0] = dt
        X[i, 1] = da
        # Log-magnitude — captures non-linear transfer at large magnitudes
        import math
        X[i, 2] = math.copysign(math.log1p(abs(dt)), dt)
        if cls in CLASSES:
            idx = CLASSES.index(cls)
            X[i, 3 + idx] = 1.0
            X[i, 3 + len(CLASSES) + idx] = dt  # class*dt interaction
        y[i] = sdt
        descs.append(desc)
    return X, y, descs


def fit_ridge(X, y, alpha=2.0):
    """Closed-form ridge: theta = (X^T X + alpha I)^-1 X^T y."""
    n, d = X.shape
    A = X.T @ X + alpha * np.eye(d)
    b = X.T @ y
    return np.linalg.solve(A, b)


def make_x(dt, da, cls):
    """Build feature row matching load() schema."""
    import math
    x = np.zeros(3 + 2 * len(CLASSES))
    x[0] = dt
    x[1] = da
    x[2] = math.copysign(math.log1p(abs(dt)), dt)
    if cls in CLASSES:
        idx = CLASSES.index(cls)
        x[3 + idx] = 1.0
        x[3 + len(CLASSES) + idx] = dt
    return x


def predict(theta, dt, da, cls):
    return float(make_x(dt, da, cls) @ theta)


def predict_with_ci(X, y, dt, da, cls, alpha=2.0, n_boot=200, seed=0):
    """Bootstrap CI: refit on K resamples, return (mean, low, high) for new x."""
    rng = np.random.default_rng(seed)
    n = len(y)
    preds = []
    x_new = make_x(dt, da, cls)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)  # sample with replacement
        Xb, yb = X[idx], y[idx]
        try:
            theta_b = fit_ridge(Xb, yb, alpha)
            preds.append(float(x_new @ theta_b))
        except np.linalg.LinAlgError:
            continue
    preds = np.array(preds)
    return float(preds.mean()), float(np.quantile(preds, 0.10)), float(np.quantile(preds, 0.90))


def gate_check(X, y, dt, da, cls, alpha=2.0, threshold=0.05):
    """Server-prediction gate: PASS if predicted server > threshold AND P90 lower bound > 0.
    Returns (pass, mean, p10, p90, verdict_string)."""
    mean, p10, p90 = predict_with_ci(X, y, dt, da, cls, alpha)
    # PASS: predicted positive AND lower-CI bound positive (high confidence)
    if mean > threshold and p10 > 0:
        verdict = "PROMOTE"
    elif mean > threshold and p10 > -0.3:
        verdict = "consider"
    elif mean < -threshold:
        verdict = "REJECT (predicted negative)"
    else:
        verdict = "noise"
    return (verdict == "PROMOTE"), mean, p10, p90, verdict


def loo_cv(X, y, descs, alpha=2.0, dt_threshold=None):
    """Leave-one-out CV. If dt_threshold given, evaluate only on |local_dt| <= threshold."""
    n = len(y)
    errors = []
    eval_idx = list(range(n)) if dt_threshold is None else [i for i in range(n) if abs(X[i, 0]) <= dt_threshold]
    print(f"{'description':<40} {'local_dt':>9} {'true_srv':>9} {'pred_srv':>9} {'err':>8}  signOK")
    print("-" * 90)
    sign_correct = 0
    for i in eval_idx:
        Xtr = np.delete(X, i, axis=0)
        ytr = np.delete(y, i)
        theta = fit_ridge(Xtr, ytr, alpha)
        pred = float(X[i] @ theta)
        err = pred - y[i]
        errors.append(abs(err))
        # Sign agreement: does predicted sign match actual sign?
        s_ok = "✓" if (pred * y[i] > 0 or abs(y[i]) < 0.1) else "✗"
        if s_ok == "✓": sign_correct += 1
        print(f"{descs[i][:40]:<40} {X[i,0]:+9.2f} {y[i]:+9.2f} {pred:+9.2f} {err:+8.2f}  {s_ok}")
    rmse = np.sqrt(np.mean(np.array(errors)**2))
    mae = np.mean(errors)
    print("-" * 90)
    print(f"N={len(eval_idx)}{f' (|dt|≤{dt_threshold})' if dt_threshold else ''}")
    print(f"LOO RMSE: {rmse:.2f}   MAE: {mae:.2f}")
    var_y_sub = np.var(np.array([y[i] for i in eval_idx])) if eval_idx else 0
    if var_y_sub > 0:
        print(f"y std: {np.sqrt(var_y_sub):.2f}  (R² ≈ {1 - rmse**2/var_y_sub:.2f})")
    print(f"sign accuracy: {sign_correct}/{len(eval_idx)} = {sign_correct/max(1, len(eval_idx)):.0%}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fit"
    X, y, descs = load()
    print(f"loaded {len(y)} (local_dt, server_dt) pairs")

    if cmd == "fit":
        for alpha in [0.5, 1.0, 2.0, 5.0, 10.0]:
            theta = fit_ridge(X, y, alpha)
            print(f"\nalpha={alpha}")
            print(f"  coef[local_dt]        = {theta[0]:+.3f}  (global slope)")
            print(f"  coef[local_da]        = {theta[1]:+.3f}")
            print(f"  coef[sign*log|dt|]    = {theta[2]:+.3f}  (nonlinear)")
            print(f"  class intercepts + class*dt slopes:")
            for j, c in enumerate(CLASSES):
                print(f"    {c:<14} intercept={theta[3+j]:+6.2f}  dt_slope={theta[3+len(CLASSES)+j]:+6.2f}")
    elif cmd == "loo":
        thr = float(sys.argv[2]) if len(sys.argv) > 2 else None
        loo_cv(X, y, descs, dt_threshold=thr)
    elif cmd == "predict":
        if len(sys.argv) < 5:
            print("Usage: regression.py predict <dt> <da> <class>")
            print("Classes:", CLASSES)
            sys.exit(1)
        dt = float(sys.argv[2]); da = float(sys.argv[3]); cls = sys.argv[4]
        passed, m, p10, p90, verdict = gate_check(X, y, dt, da, cls)
        print(f"dt={dt:+.2f} da={da:+.2f} class={cls}")
        print(f"predicted server Δ: {m:+.3f}  (P10..P90: {p10:+.3f}..{p90:+.3f})")
        print(f"gate: {verdict}")
    else:
        print("Unknown command:", cmd)


if __name__ == "__main__":
    main()
