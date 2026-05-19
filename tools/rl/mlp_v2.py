"""Bigger MLP: 32 features → 32 → 16 → 4 outputs. ~1700 params.

Same output mapping as v1: 4 multipliers (bid/ask qty, arb_amp, base_size) via tanh.
Identity = zero theta → outputs = (1.0, 1.0, 1.0, 1.0).
"""
import numpy as np
import math


N_FEATURES = 32
H1 = 32
H2 = 16
N_OUTPUTS = 4

OUT_OFFSETS = (1.0, 1.0, 1.0, 1.0)
OUT_RANGES = (0.55, 0.50, 0.30, 0.30)  # bid uses 0.55 (matches current commit)


def n_params() -> int:
    return N_FEATURES*H1 + H1 + H1*H2 + H2 + H2*N_OUTPUTS + N_OUTPUTS


def unpack(theta):
    i = 0
    W1 = theta[i:i+N_FEATURES*H1].reshape(N_FEATURES, H1); i += N_FEATURES*H1
    b1 = theta[i:i+H1]; i += H1
    W2 = theta[i:i+H1*H2].reshape(H1, H2); i += H1*H2
    b2 = theta[i:i+H2]; i += H2
    W3 = theta[i:i+H2*N_OUTPUTS].reshape(H2, N_OUTPUTS); i += H2*N_OUTPUTS
    b3 = theta[i:i+N_OUTPUTS]; i += N_OUTPUTS
    return W1, b1, W2, b2, W3, b3


def forward(theta, x):
    if isinstance(theta, tuple):
        W1, b1, W2, b2, W3, b3 = theta
    else:
        W1, b1, W2, b2, W3, b3 = unpack(theta)
    h1 = np.maximum(x @ W1 + b1, 0.0)
    h2 = np.maximum(h1 @ W2 + b2, 0.0)
    raw = h2 @ W3 + b3
    return tuple(OUT_OFFSETS[i] + OUT_RANGES[i] * math.tanh(float(raw[i])) for i in range(N_OUTPUTS))


def forward_raw(theta, x):
    """Return raw output (before tanh) — used for supervised regression."""
    W1, b1, W2, b2, W3, b3 = unpack(theta) if not isinstance(theta, tuple) else theta
    h1 = np.maximum(x @ W1 + b1, 0.0)
    h2 = np.maximum(h1 @ W2 + b2, 0.0)
    return h2 @ W3 + b3


if __name__ == "__main__":
    print(f"v2 params: {n_params()}")  # 1700
    theta = np.zeros(n_params())
    print(f"identity output: {forward(theta, np.zeros(N_FEATURES))}")  # should be (1, 1, 1, 1)
