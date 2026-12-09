"""Online learners (LinUCB, Thompson, epsilon-greedy) and stochastic target policies."""
from __future__ import annotations

import math
from typing import Protocol

import numpy as np

from .ridge import RidgeEstimator


class OnlinePolicy(Protocol):
    def select(self, x: np.ndarray, rng: np.random.Generator) -> int: ...
    def update(self, x: np.ndarray, arm: int, reward: float) -> None: ...


class _DisjointLinear:
    """One ridge model per arm."""

    def __init__(self, n_arms: int, dim: int, lam: float = 1.0) -> None:
        self.n_arms, self.dim = n_arms, dim
        self.models = [RidgeEstimator(dim, lam) for _ in range(n_arms)]

    def update(self, x: np.ndarray, arm: int, reward: float) -> None:
        self.models[arm].update(x, reward)

    def estimates(self, x: np.ndarray) -> np.ndarray:
        return np.array([m.theta @ x for m in self.models])


class EpsilonGreedyLinear(_DisjointLinear):
    """Greedy on ridge estimates; explores uniformly with probability ``eps``."""

    def __init__(self, n_arms: int, dim: int, eps: float = 0.1, lam: float = 1.0) -> None:
        super().__init__(n_arms, dim, lam)
        self.eps = eps

    def select(self, x: np.ndarray, rng: np.random.Generator) -> int:
        if rng.random() < self.eps:
            return int(rng.integers(self.n_arms))
        return int(np.argmax(self.estimates(x)))


class LinUCB(_DisjointLinear):
    """Disjoint LinUCB (Li et al., 2010): ``argmax_a  theta_a.x + alpha * sqrt(x^T A_a^-1 x)``."""

    def __init__(self, n_arms: int, dim: int, alpha: float = 1.0, lam: float = 1.0) -> None:
        super().__init__(n_arms, dim, lam)
        self.alpha = alpha

    def scores(self, x: np.ndarray) -> np.ndarray:
        return self.estimates(x) + self.alpha * np.array([m.width(x) for m in self.models])

    def select(self, x: np.ndarray, rng: np.random.Generator) -> int:
        return int(np.argmax(self.scores(x)))


class LinearThompson(_DisjointLinear):
    """Linear Thompson sampling (Agrawal & Goyal, 2013) with Gaussian posteriors."""

    def __init__(self, n_arms: int, dim: int, scale: float = 0.2, lam: float = 1.0) -> None:
        super().__init__(n_arms, dim, lam)
        self.scale = scale

    def select(self, x: np.ndarray, rng: np.random.Generator) -> int:
        draws = [m.sample_theta(rng, self.scale) @ x for m in self.models]
        return int(np.argmax(draws))


class RandomPolicy:
    """Uniformly random baseline (also a valid logging policy)."""

    def __init__(self, n_arms: int) -> None:
        self.n_arms = n_arms

    def select(self, x: np.ndarray, rng: np.random.Generator) -> int:
        return int(rng.integers(self.n_arms))

    def update(self, x: np.ndarray, arm: int, reward: float) -> None:
        pass

    def probs(self, X: np.ndarray) -> np.ndarray:
        return np.full((len(np.atleast_2d(X)), self.n_arms), 1.0 / self.n_arms)


class SoftmaxPolicy:
    """Stochastic policy with ``pi(a|x) ∝ exp(<w_a, x> / temperature)``."""

    def __init__(self, W: np.ndarray, temperature: float = 1.0) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.W, self.temperature = np.asarray(W, float), temperature

    def probs(self, X: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(X) @ self.W.T / self.temperature
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def sample(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return _sample_from(self.probs(X), rng)


class GreedyPolicy:
    """Epsilon-smoothed argmax policy over linear scores."""

    def __init__(self, W: np.ndarray, eps: float = 0.0) -> None:
        self.W, self.eps = np.asarray(W, float), eps

    def probs(self, X: np.ndarray) -> np.ndarray:
        S = np.atleast_2d(X) @ self.W.T
        K = S.shape[1]
        P = np.full(S.shape, self.eps / K)
        P[np.arange(len(S)), S.argmax(axis=1)] += 1.0 - self.eps
        return P

    def sample(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return _sample_from(self.probs(X), rng)


def _sample_from(P: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Inverse-CDF sampling for each row of a probability matrix."""
    u = rng.random(len(P))[:, None]
    idx = (np.cumsum(P, axis=1) < u).sum(axis=1)
    return np.minimum(idx, P.shape[1] - 1)


def ucb_radius(alpha: float, t: int, delta: float = 0.05) -> float:
    """Theory-flavoured confidence multiplier ``1 + sqrt(log(2t/delta)/2)`` scaled by alpha."""
    return alpha * (1.0 + math.sqrt(math.log(2.0 * max(t, 1) / delta) / 2.0))
