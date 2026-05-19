"""Small MLP for penny_mm policy: 32 -> 16 -> 8 -> 4.

Outputs 4 multipliers in bounded ranges via tanh:
  out[0]: bid_qty_mult in [0.5, 1.5]
  out[1]: ask_qty_mult in [0.5, 1.5]
  out[2]: arb_amp_mult in [0.7, 1.3]
  out[3]: base_size_mult in [0.7, 1.3]

Init policy: zero weights, zero biases -> identity (multipliers = 1.0).
This means initial behavior = vanilla penny_mm. Training perturbs weights.

Total params: 32*16 + 16 + 16*8 + 8 + 8*4 + 4 = 512+16+128+8+32+4 = 700.

Inference is numpy-based (allowed on server). Weights are embedded as
Python literal lists at class-attribute level so no file IO is needed.
"""
from __future__ import annotations
import numpy as np
import math


N_FEATURES = 32
H1 = 16
H2 = 8
N_OUTPUTS = 4

# Output mapping: multipliers
# (offset, range) for each: out_mult = offset + range * tanh(linear)
OUT_OFFSETS = (1.0, 1.0, 1.0, 1.0)
OUT_RANGES = (0.5, 0.5, 0.3, 0.3)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def n_params() -> int:
    return N_FEATURES*H1 + H1 + H1*H2 + H2 + H2*N_OUTPUTS + N_OUTPUTS


def unpack(theta: np.ndarray):
    """Slice a flat param vector into (W1, b1, W2, b2, W3, b3)."""
    i = 0
    W1 = theta[i:i+N_FEATURES*H1].reshape(N_FEATURES, H1); i += N_FEATURES*H1
    b1 = theta[i:i+H1]; i += H1
    W2 = theta[i:i+H1*H2].reshape(H1, H2); i += H1*H2
    b2 = theta[i:i+H2]; i += H2
    W3 = theta[i:i+H2*N_OUTPUTS].reshape(H2, N_OUTPUTS); i += H2*N_OUTPUTS
    b3 = theta[i:i+N_OUTPUTS]; i += N_OUTPUTS
    assert i == len(theta), f"theta size mismatch: {i} vs {len(theta)}"
    return W1, b1, W2, b2, W3, b3


def forward(theta_or_unpacked, x: np.ndarray) -> tuple:
    """Forward pass. x is (N_FEATURES,) feature vector. Returns 4 multipliers."""
    if isinstance(theta_or_unpacked, tuple):
        W1, b1, W2, b2, W3, b3 = theta_or_unpacked
    else:
        W1, b1, W2, b2, W3, b3 = unpack(theta_or_unpacked)
    h1 = relu(x @ W1 + b1)
    h2 = relu(h1 @ W2 + b2)
    raw = h2 @ W3 + b3
    out = tuple(OUT_OFFSETS[i] + OUT_RANGES[i] * math.tanh(float(raw[i])) for i in range(N_OUTPUTS))
    return out


def identity_theta() -> np.ndarray:
    """Zero-init theta. With zero weights/biases, raw output is 0 -> tanh(0)=0
    -> multipliers = OUT_OFFSETS = (1.0, 1.0, 1.0, 1.0). Identity policy."""
    return np.zeros(n_params(), dtype=np.float64)


def serialize_for_strategy(theta: np.ndarray) -> str:
    """Emit theta as a Python list literal for embedding in strategy file."""
    vals = ", ".join(f"{v:.6g}" for v in theta.tolist())
    return f"[{vals}]"


if __name__ == "__main__":
    theta = identity_theta()
    print(f"params: {n_params()}")
    x = np.zeros(N_FEATURES)
    out = forward(theta, x)
    print(f"identity output (zero input): {out}")
    x = np.ones(N_FEATURES) * 0.5
    out = forward(theta, x)
    print(f"identity output (0.5 input): {out}")
    # Perturbed weights
    rng = np.random.default_rng(42)
    theta = rng.normal(0, 0.1, size=n_params())
    out = forward(theta, x)
    print(f"random theta output (0.5 input): {out}")
