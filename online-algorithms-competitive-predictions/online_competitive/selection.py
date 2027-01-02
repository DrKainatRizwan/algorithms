"""Optimal stopping and online search.

Secretary problems (random arrival order), prophet inequalities (known
distributions, fixed order) and one-way trading (adversarial prices in a known
range).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

Discrete = tuple[np.ndarray, np.ndarray]  # (values, probabilities)


# ---------------------------------------------------------------- secretary
def secretary_success(n: int, r: int) -> float:
    """Probability of hiring the best when the first ``r`` are only observed."""
    if not 0 <= r < n:
        raise ValueError("require 0 <= r < n")
    if r == 0:
        return 1.0 / n
    return r / n * sum(1.0 / (i - 1) for i in range(r + 1, n + 1))


def best_cutoff(n: int) -> int:
    """Observation length maximising the success probability (about n/e)."""
    return max(range(n), key=lambda r: secretary_success(n, r))


def secretary_pick(values: Sequence[float], r: int) -> int | None:
    """Index chosen by the cutoff rule, or ``None`` if nobody is hired."""
    bar = max(values[:r], default=-math.inf)
    return next((i for i in range(r, len(values)) if values[i] > bar), None)


def multiple_choice(values: Sequence[float], k: int, rng: np.random.Generator) -> list[int]:
    """Kleinberg's recursive k-choice secretary; ratio ``1 - O(1/sqrt(k))``.

    Values are assumed to arrive in uniformly random order.
    """
    n = len(values)
    if k <= 0 or n == 0:
        return []
    if k == 1:
        pick = secretary_pick(values, int(n / math.e))
        return [] if pick is None else [pick]
    m = int(rng.binomial(n, 0.5))
    half = k // 2
    chosen = multiple_choice(values[:m], half, rng)
    ranked = sorted(values[:m], reverse=True)
    bar = ranked[half - 1] if len(ranked) >= half else -math.inf
    for i in range(m, n):
        if len(chosen) >= k:
            break
        if values[i] > bar:
            chosen.append(i)
    return chosen


# ------------------------------------------------------------------ prophet
def expected_max(dists: Sequence[Discrete]) -> float:
    """Exact ``E[max]`` of independent discrete variables (the prophet)."""
    support = np.unique(np.concatenate([v for v, _ in dists]))
    cdf = np.ones_like(support, dtype=float)
    for values, probs in dists:
        cdf *= np.array([probs[values <= s].sum() for s in support])
    return float(np.sum(support * np.diff(cdf, prepend=0.0)))


def threshold_value(dists: Sequence[Discrete], threshold: float) -> float:
    """Exact expected reward of accepting the first value ``>= threshold``."""
    total = 0.0
    alive = 1.0
    for values, probs in dists:
        accept = values >= threshold
        total += alive * float(np.dot(values[accept], probs[accept]))
        alive *= float(probs[~accept].sum())
    return total


def optimal_stopping_value(dists: Sequence[Discrete]) -> float:
    """Best online expected reward by backward induction (non-negative values)."""
    value = 0.0
    for values, probs in reversed(dists):
        value = float(np.dot(np.maximum(values, value), probs))
    return value


def hard_prophet_instance(eps: float) -> list[Discrete]:
    """Two variables on which no online rule beats ``1 / (2 - eps)``."""
    first = (np.array([1.0]), np.array([1.0]))
    second = (np.array([0.0, 1.0 / eps]), np.array([1.0 - eps, eps]))
    return [first, second]


# ---------------------------------------------------------- online trading
def reservation_search(prices: Sequence[float], low: float, high: float) -> float:
    """Sell everything at the first price ``>= sqrt(low * high)``."""
    bar = math.sqrt(low * high)
    return next((p for p in prices if p >= bar), low)


def trading_ratio(low: float, high: float, tol: float = 1e-12) -> float:
    """Optimal one-way trading ratio: root of ``r = ln((high/low - 1)/(r - 1))``."""
    if not 0 < low < high:
        raise ValueError("require 0 < low < high")
    phi = high / low
    lo, hi = 1.0 + 1e-15, phi
    while hi - lo > tol * hi:
        mid = (lo + hi) / 2
        if mid - math.log((phi - 1) / (mid - 1)) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def one_way_trading(prices: Sequence[float], low: float, high: float) -> float:
    """Threat-based policy of El-Yaniv et al. (2001) for one unit of currency.

    Converts only at new price maxima; the remainder is sold at ``low``.  The
    revenue is at least ``max(prices) / trading_ratio(low, high)``.
    """
    r = trading_ratio(low, high)
    sold = revenue = 0.0
    for price in prices:
        if price > r * low:
            target = min(1.0, math.log((price - low) / (low * (r - 1))) / r)
            if target > sold:
                revenue += (target - sold) * price
                sold = target
    return revenue + (1.0 - sold) * low
