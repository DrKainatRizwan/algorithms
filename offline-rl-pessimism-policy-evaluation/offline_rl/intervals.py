"""Uncertainty for off-policy estimates: bootstrap and concentration bounds."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .data import Dataset
from .evaluation import per_decision_returns


def bootstrap_interval(
    data: Dataset,
    estimator: Callable[[Dataset], float],
    rng: np.random.Generator,
    n_resamples: int = 200,
    level: float = 0.9,
) -> tuple[float, float]:
    """Percentile bootstrap over whole episodes (approximate coverage)."""
    values = [
        estimator(data.subset(rng.integers(0, data.n_episodes, data.n_episodes)))
        for _ in range(n_resamples)
    ]
    tail = (1.0 - level) / 2
    low, high = np.quantile(values, [tail, 1.0 - tail])
    return float(low), float(high)


def empirical_bernstein_lower_bound(samples: np.ndarray, upper: float, delta: float) -> float:
    """Maurer-Pontil lower confidence bound for i.i.d. samples in ``[0, upper]``."""
    n = samples.size
    if n < 2:
        raise ValueError("need at least two samples")
    log_term = np.log(2.0 / delta)
    variance = float(np.var(samples, ddof=1))
    width = np.sqrt(2 * variance * log_term / n) + 7 * upper * log_term / (3 * (n - 1))
    return float(np.mean(samples) - width)


def high_confidence_lower_bound(
    data: Dataset,
    target: np.ndarray,
    gamma: float,
    r_min: float,
    delta: float = 0.05,
    clip: float = 20.0,
) -> float:
    """High-confidence off-policy lower bound (after Thomas et al., 2015).

    Rewards are shifted to be non-negative, per-decision IS terms are truncated
    at ``clip`` (truncating non-negative variables can only lower their mean)
    and an empirical Bernstein bound is applied.  The result is valid with
    probability ``1 - delta`` when ``r_min`` really bounds the rewards and
    ``clip`` is chosen without looking at the data.
    """
    if data.rewards.min() < r_min:
        raise ValueError("observed reward below r_min")
    shifted = Dataset(
        data.states, data.actions, data.rewards - r_min, data.next_states,
        data.behaviour_probs, data.n_states, data.n_actions,
    )
    terms = np.minimum(per_decision_returns(shifted, target, gamma), clip)
    offset = r_min * float(np.sum(gamma ** np.arange(data.horizon)))
    return empirical_bernstein_lower_bound(terms, clip, delta) + offset
