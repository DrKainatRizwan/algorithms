"""Off-policy evaluation from logged bandit feedback: IPS, SNIPS, DM and doubly robust."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .ridge import RidgeEstimator


@dataclass
class LoggedData:
    """Logged interactions with the logging propensity of each chosen action."""
    X: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    propensities: np.ndarray

    def __len__(self) -> int:
        return len(self.actions)


def collect_logged_data(env, policy, n: int, rng: np.random.Generator) -> LoggedData:
    """Run a stochastic ``policy`` (with ``.probs``/``.sample``) for ``n`` rounds."""
    X = env.sample_contexts(n)
    P = policy.probs(X)
    if hasattr(policy, "sample"):
        a = policy.sample(X, rng)
    else:
        a = np.array([policy.select(x, rng) for x in X])
    r = env.sample_rewards(X, a)
    return LoggedData(X, a, r, P[np.arange(n), a])


def true_value(env, policy, X: np.ndarray) -> float:
    """Exact expected reward of ``policy`` averaged over the supplied contexts."""
    return float((policy.probs(X) * env.mean_rewards(X)).sum(axis=1).mean())


def _weights(data: LoggedData, target_probs: np.ndarray, clip: float | None) -> np.ndarray:
    w = target_probs[np.arange(len(data)), data.actions] / data.propensities
    return np.minimum(w, clip) if clip is not None else w


def ips(data: LoggedData, target_probs: np.ndarray, clip: float | None = None) -> float:
    """Inverse propensity scoring; unbiased when the logger has full support (clip adds bias)."""
    return float(np.mean(_weights(data, target_probs, clip) * data.rewards))


def snips(data: LoggedData, target_probs: np.ndarray, clip: float | None = None) -> float:
    """Self-normalised IPS: consistent, bounded by reward range, lower variance."""
    w = _weights(data, target_probs, clip)
    return float((w * data.rewards).sum() / w.sum())


def effective_sample_size(data: LoggedData, target_probs: np.ndarray) -> float:
    """Kish effective sample size ``(sum w)^2 / sum w^2`` of the importance weights."""
    w = _weights(data, target_probs, None)
    return float(w.sum() ** 2 / (w**2).sum())


def fit_reward_model(data: LoggedData, n_arms: int, lam: float = 1.0) -> Callable[[np.ndarray], np.ndarray]:
    """Per-arm ridge regression; returns ``X -> (n, K)`` predicted rewards."""
    dim = data.X.shape[1]
    models = [RidgeEstimator(dim, lam) for _ in range(n_arms)]
    for x, a, r in zip(data.X, data.actions, data.rewards):
        models[a].update(x, r)
    Theta = np.stack([m.theta for m in models])
    return lambda X: np.atleast_2d(X) @ Theta.T


def direct_method(data: LoggedData, target_probs: np.ndarray, model) -> float:
    """Plug in a reward model: ``mean_x sum_a pi(a|x) q(x, a)``."""
    return float((target_probs * model(data.X)).sum(axis=1).mean())


def doubly_robust(data: LoggedData, target_probs: np.ndarray, model, clip: float | None = None) -> float:
    """DR estimator: model baseline plus importance-weighted residual correction.

    Unbiased if either the propensities or the reward model are correct.
    """
    n = len(data)
    Q = model(data.X)
    baseline = (target_probs * Q).sum(axis=1)
    w = _weights(data, target_probs, clip)
    resid = data.rewards - Q[np.arange(n), data.actions]
    return float(np.mean(baseline + w * resid))


def bootstrap_ci(data: LoggedData, estimator: Callable[[LoggedData, np.ndarray], float],
                 target_probs: np.ndarray, rng: np.random.Generator,
                 n_boot: int = 200, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for any estimator."""
    n = len(data)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        d = LoggedData(data.X[i], data.actions[i], data.rewards[i], data.propensities[i])
        vals.append(estimator(d, target_probs[i]))
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)
