from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .config import JumpDiffusionConfig


# Optional numba JIT for the hot true_probability path. Falls back to pure
# Python if numba isn't installed (e.g., on the server sandbox).
try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        def decorator(fn):
            return fn
        return decorator


def standard_normal_cdf(x: float) -> float:
    """Standard normal CDF via erf."""

    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _poisson_weights(mean: float, tail_mass: float) -> list[float]:
    """Return Poisson pmf weights up to a negligible tail."""

    if mean <= 0.0:
        return [1.0]

    weights: list[float] = []
    weight = math.exp(-mean)
    cumulative = 0.0
    n = 0

    while True:
        weights.append(weight)
        cumulative += weight
        if 1.0 - cumulative <= tail_mass:
            break
        n += 1
        weight *= mean / n

    total = sum(weights)
    return [w / total for w in weights]


@njit(cache=True, fastmath=True)
def _true_probability_jit(
    score: float,
    steps_remaining: int,
    diffusion_sigma: float,
    jump_intensity: float,
    jump_mean: float,
    jump_sigma: float,
    terminal_threshold: float,
    poisson_tail_mass: float,
) -> float:
    """JIT'd hot path. Inlines _poisson_weights + standard_normal_cdf."""
    if steps_remaining <= 0:
        return 1.0 if score > terminal_threshold else 0.0

    horizon = float(steps_remaining)
    poisson_mean = jump_intensity * horizon

    # Inline Poisson PMF with on-the-fly normalization.
    if poisson_mean <= 0.0:
        # Single term: n=0
        future_variance = horizon * diffusion_sigma * diffusion_sigma
        shifted = score - terminal_threshold
        if future_variance <= 0.0:
            return 1.0 if shifted > 0.0 else 0.0
        cdf = 0.5 * (1.0 + math.erf(shifted / math.sqrt(future_variance) / math.sqrt(2.0)))
        if cdf < 0.0: return 0.0
        if cdf > 1.0: return 1.0
        return cdf

    # Compute weights and accumulate probability in one pass.
    # First pass: compute weights and total (need normalization).
    weights = []
    weight = math.exp(-poisson_mean)
    cumulative = 0.0
    n = 0
    while True:
        weights.append(weight)
        cumulative += weight
        if 1.0 - cumulative <= poisson_tail_mass:
            break
        n += 1
        weight = weight * poisson_mean / n

    total = 0.0
    for w in weights:
        total += w
    inv_total = 1.0 / total

    sigma2 = diffusion_sigma * diffusion_sigma
    jump_sigma2 = jump_sigma * jump_sigma
    horizon_var = horizon * sigma2

    probability = 0.0
    sqrt2 = math.sqrt(2.0)
    for k in range(len(weights)):
        n_jumps = float(k)
        future_mean = n_jumps * jump_mean
        future_variance = horizon_var + n_jumps * jump_sigma2
        shifted = score - terminal_threshold + future_mean
        if future_variance <= 0.0:
            conditional = 1.0 if shifted > 0.0 else 0.0
        else:
            arg = shifted / math.sqrt(future_variance) / sqrt2
            conditional = 0.5 * (1.0 + math.erf(arg))
        probability += weights[k] * conditional * inv_total

    if probability < 0.0:
        return 0.0
    if probability > 1.0:
        return 1.0
    return probability


def true_probability(
    score: float,
    steps_remaining: int,
    config: JumpDiffusionConfig,
) -> float:
    """Exact conditional probability that the terminal score finishes above zero.

    The future increment is modeled as:
    - Gaussian diffusion over the remaining steps
    - plus a compound Poisson number of Gaussian jumps
    """
    return _true_probability_jit(
        float(score),
        int(steps_remaining),
        config.diffusion_sigma,
        config.jump_intensity,
        config.jump_mean,
        config.jump_sigma,
        config.terminal_threshold,
        config.poisson_tail_mass,
    )


def _sample_poisson(rng: random.Random, mean: float) -> int:
    """Knuth Poisson sampler for the small per-step means used here."""

    if mean <= 0.0:
        return 0

    threshold = math.exp(-mean)
    product = 1.0
    count = 0
    while product > threshold:
        count += 1
        product *= rng.random()
    return count - 1


@dataclass
class JumpDiffusionScoreProcess:
    """Latent score process used by the simulator and arbitrageur."""

    config: JumpDiffusionConfig
    seed: int | None = None

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._score = self.config.initial_score
        self._step = 0

    @property
    def current_score(self) -> float:
        return self._score

    @property
    def current_step(self) -> int:
        return self._step

    def steps_remaining(self) -> int:
        return max(0, self.config.n_steps - self._step)

    def current_true_probability(self) -> float:
        return true_probability(self._score, self.steps_remaining(), self.config)

    def step(self) -> float:
        """Advance one step and return the new score."""

        diffusion_move = self._rng.gauss(0.0, self.config.diffusion_sigma)
        jump_count = _sample_poisson(self._rng, self.config.jump_intensity)
        jump_move = 0.0
        for _ in range(jump_count):
            jump_move += self._rng.gauss(self.config.jump_mean, self.config.jump_sigma)

        self._score += diffusion_move + jump_move
        self._step += 1
        return self._score
