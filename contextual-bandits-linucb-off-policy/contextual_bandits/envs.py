"""Synthetic contextual bandit environments with known reward functions."""
from __future__ import annotations

import numpy as np


class _BaseEnv:
    n_arms: int
    dim: int

    def __init__(self, n_arms: int, dim: int, seed: int) -> None:
        if n_arms < 2 or dim < 1:
            raise ValueError("need n_arms >= 2 and dim >= 1")
        self.n_arms, self.dim = n_arms, dim
        self.rng = np.random.default_rng(seed)

    def sample_contexts(self, n: int) -> np.ndarray:
        """Draw ``n`` contexts uniformly on the unit sphere (shape ``(n, dim)``)."""
        x = self.rng.standard_normal((n, self.dim))
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def mean_rewards(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def sample_reward(self, x: np.ndarray, arm: int) -> float:  # pragma: no cover
        raise NotImplementedError

    def sample_rewards(self, X: np.ndarray, arms: np.ndarray) -> np.ndarray:
        """Vectorised reward draw for context/arm pairs."""
        raise NotImplementedError

    def optimal_values(self, X: np.ndarray) -> np.ndarray:
        """Expected reward of the best arm for each context."""
        return self.mean_rewards(X).max(axis=1)


class LinearBanditEnv(_BaseEnv):
    """Rewards ``r = <theta_a, x> + N(0, noise^2)`` with unit-norm arm parameters."""

    def __init__(self, n_arms: int = 5, dim: int = 8, noise: float = 0.1, seed: int = 0) -> None:
        super().__init__(n_arms, dim, seed)
        th = self.rng.standard_normal((n_arms, dim))
        self.theta = th / np.linalg.norm(th, axis=1, keepdims=True)
        self.noise = float(noise)

    def mean_rewards(self, X: np.ndarray) -> np.ndarray:
        return np.atleast_2d(X) @ self.theta.T

    def sample_reward(self, x: np.ndarray, arm: int) -> float:
        return float(self.theta[arm] @ x + self.noise * self.rng.standard_normal())

    def sample_rewards(self, X: np.ndarray, arms: np.ndarray) -> np.ndarray:
        mu = np.einsum("ij,ij->i", X, self.theta[arms])
        return mu + self.noise * self.rng.standard_normal(len(arms))


class LogisticBanditEnv(_BaseEnv):
    """Bernoulli rewards with success probability ``sigmoid(scale * <theta_a, x>)``."""

    def __init__(self, n_arms: int = 5, dim: int = 8, scale: float = 3.0, seed: int = 0) -> None:
        super().__init__(n_arms, dim, seed)
        th = self.rng.standard_normal((n_arms, dim))
        self.theta = th / np.linalg.norm(th, axis=1, keepdims=True)
        self.scale = float(scale)

    def mean_rewards(self, X: np.ndarray) -> np.ndarray:
        z = self.scale * (np.atleast_2d(X) @ self.theta.T)
        return 1.0 / (1.0 + np.exp(-z))

    def sample_reward(self, x: np.ndarray, arm: int) -> float:
        p = self.mean_rewards(x)[0, arm]
        return float(self.rng.random() < p)

    def sample_rewards(self, X: np.ndarray, arms: np.ndarray) -> np.ndarray:
        p = self.mean_rewards(X)[np.arange(len(arms)), arms]
        return (self.rng.random(len(arms)) < p).astype(float)
