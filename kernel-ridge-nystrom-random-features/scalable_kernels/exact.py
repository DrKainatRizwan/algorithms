"""Exact kernel ridge regression via Cholesky factorisation: O(n^3) time, O(n^2) space."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .kernels import rbf_kernel

KernelFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


class KernelRidge:
    """Solve (K + n*lam*I) alpha = y and predict f(x) = k(x, X) alpha."""

    def __init__(self, lam: float = 1e-3, kernel: KernelFn | None = None, gamma: float = 1.0):
        self.lam = lam
        self.kernel = kernel or (lambda A, B: rbf_kernel(A, B, gamma))
        self.X: np.ndarray | None = None
        self.alpha: np.ndarray | None = None
        self.y_mean = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KernelRidge":
        n = len(X)
        self.X = X
        self.y_mean = float(np.mean(y))
        K = self.kernel(X, X)
        A = K + n * self.lam * np.eye(n)
        L = np.linalg.cholesky(A)
        z = np.linalg.solve(L, y - self.y_mean)
        self.alpha = np.linalg.solve(L.T, z)
        return self

    def predict(self, Xq: np.ndarray) -> np.ndarray:
        assert self.alpha is not None and self.X is not None, "call fit first"
        return self.kernel(Xq, self.X) @ self.alpha + self.y_mean

    def loo_residuals(self, y: np.ndarray) -> np.ndarray:
        """Closed-form leave-one-out residuals via the hat matrix diagonal."""
        assert self.X is not None
        n = len(self.X)
        K = self.kernel(self.X, self.X)
        Ainv = np.linalg.inv(K + n * self.lam * np.eye(n))
        # centred targets; hat = K Ainv
        H = K @ Ainv
        r = (y - self.y_mean) - H @ (y - self.y_mean)
        return r / (1.0 - np.diag(H))
