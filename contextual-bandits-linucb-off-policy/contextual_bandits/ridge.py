"""Incremental ridge regression with Sherman-Morrison inverse updates."""
from __future__ import annotations

import numpy as np


class RidgeEstimator:
    """Maintains ``A = lam I + sum x x^T`` and ``b = sum r x`` with ``A^{-1}`` kept explicitly.

    Each update costs O(d^2) instead of the O(d^3) of a fresh solve.
    """

    def __init__(self, dim: int, lam: float = 1.0) -> None:
        if lam <= 0:
            raise ValueError("lam must be positive")
        self.dim, self.lam = dim, lam
        self.A_inv = np.eye(dim) / lam
        self.b = np.zeros(dim)
        self.n = 0

    def update(self, x: np.ndarray, r: float) -> None:
        Ax = self.A_inv @ x
        self.A_inv -= np.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b += r * x
        self.n += 1

    @property
    def theta(self) -> np.ndarray:
        """Ridge solution ``A^{-1} b``."""
        return self.A_inv @ self.b

    def width(self, x: np.ndarray) -> float:
        """Confidence width ``sqrt(x^T A^{-1} x)``."""
        return float(np.sqrt(max(x @ self.A_inv @ x, 0.0)))

    def sample_theta(self, rng: np.random.Generator, scale: float) -> np.ndarray:
        """Draw from the posterior ``N(theta, scale^2 A^{-1})``."""
        cov = scale**2 * (self.A_inv + self.A_inv.T) / 2
        return rng.multivariate_normal(self.theta, cov, method="cholesky")
