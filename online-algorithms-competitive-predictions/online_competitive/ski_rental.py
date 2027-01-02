"""Ski rental: rent for 1 per day or buy once for ``b``.

A *buy-day distribution* fully describes any (randomised) strategy: buying on
day ``t`` means renting for ``t - 1`` days and then paying ``b``, provided the
season reaches day ``t``.  Expected costs are therefore computed exactly, with
no sampling.  The learning-augmented rules follow Purohit, Svitkina and Kumar
(2018): a predicted season length is trusted to a degree set by ``lam``.
"""

from __future__ import annotations

import math

import numpy as np

Distribution = dict[int, float]


def _check(b: int) -> None:
    if b < 1:
        raise ValueError("purchase price must be a positive integer")


def offline_cost(days: int, b: int) -> int:
    """Cost of a clairvoyant skier."""
    return min(days, b)


def expected_cost(dist: Distribution, days: int, b: int) -> float:
    """Exact expected cost of the buy-day distribution on a season of ``days``."""
    return sum(p * (days if days < t else t - 1 + b) for t, p in dist.items())


def worst_ratio(dist: Distribution, b: int, horizon: int | None = None) -> float:
    """Competitive ratio over all season lengths ``1..horizon``.

    The cost is constant once the season passes the last buy day, so the default
    horizon already covers the supremum over all lengths.
    """
    horizon = horizon or max(max(dist), b) + 1
    return max(expected_cost(dist, x, b) / offline_cost(x, b) for x in range(1, horizon + 1))


def break_even(b: int) -> Distribution:
    """Deterministic rule: buy on day ``b``; ratio ``2 - 1/b``."""
    _check(b)
    return {b: 1.0}


def _geometric(k: int, b: int) -> Distribution:
    """Distribution on ``1..k`` with weights proportional to ``(1-1/b)^(k-i)``."""
    q = 1.0 - 1.0 / b
    weights = np.array([q ** (k - i) for i in range(1, k + 1)])
    weights /= weights.sum()
    return {i + 1: float(w) for i, w in enumerate(weights)}


def randomized(b: int) -> Distribution:
    """Optimal randomised strategy with ratio ``1 / (1 - (1-1/b)^b)``."""
    _check(b)
    return _geometric(b, b)


def predictive_deterministic(b: int, prediction: float, lam: float) -> Distribution:
    """Buy early if the prediction says the season is long, late otherwise.

    Guarantees cost at most ``(1 + 1/lam) OPT`` for any prediction and at most
    ``(1 + lam) OPT + eta / (1 - lam)`` where ``eta`` is the prediction error.
    """
    _check(b)
    if not 0.0 < lam <= 1.0:
        raise ValueError("lam must lie in (0, 1]")
    day = math.ceil(lam * b) if prediction >= b else math.ceil(b / lam)
    return {max(1, day): 1.0}


def predictive_randomized(b: int, prediction: float, lam: float) -> Distribution:
    """Randomised learning-augmented rule; ``lam`` must lie in ``(1/b, 1]``.

    Robustness ``1 / (1 - exp(-(lam - 1/b)))`` and expected cost at most
    ``lam / (1 - exp(-lam)) * (OPT + eta)``.
    """
    _check(b)
    if not 1.0 / b < lam <= 1.0:
        raise ValueError("lam must lie in (1/b, 1]")
    k = math.floor(lam * b) if prediction >= b else math.ceil(b / lam)
    return _geometric(max(1, k), b)


def evaluate_with_noise(
    b: int, lam: float, sigma: float, trials: int, rng: np.random.Generator,
    randomised: bool = False,
) -> float:
    """Mean cost ratio when predictions are the truth plus Gaussian noise.

    Season lengths are uniform on ``1..4b``.
    """
    rule = predictive_randomized if randomised else predictive_deterministic
    total = 0.0
    for _ in range(trials):
        days = int(rng.integers(1, 4 * b + 1))
        prediction = days + sigma * rng.standard_normal()
        total += expected_cost(rule(b, prediction, lam), days, b) / offline_cost(days, b)
    return total / trials
