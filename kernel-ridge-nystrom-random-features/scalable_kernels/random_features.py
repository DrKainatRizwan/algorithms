"""Random Fourier features (Rahimi & Recht) for shift-invariant kernels."""

from __future__ import annotations

import numpy as np


class RandomFourierFeatures:
    """z(x) = sqrt(2/D) cos(Wx + b) with W ~ N(0, 2 gamma I) approximating exp(-gamma||x-y||^2).

    ``orthogonal=True`` uses blocks of orthogonal random matrices with chi-distributed row
    norms (Yu et al. 2016), which lowers the variance of the kernel estimate.
    """

    def __init__(self, n_features: int, gamma: float = 1.0, orthogonal: bool = False,
                 seed: int = 0):
        self.D, self.gamma, self.orthogonal, self.seed = n_features, gamma, orthogonal, seed
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def fit(self, d: int) -> "RandomFourierFeatures":
        rng = np.random.default_rng(self.seed)
        if not self.orthogonal:
            W = rng.standard_normal((d, self.D))
        else:
            blocks = []
            for _ in range(-(-self.D // d)):
                Q, R = np.linalg.qr(rng.standard_normal((d, d)))
                Q = Q * np.sign(np.diag(R))
                norms = np.sqrt(rng.chisquare(d, size=d))
                blocks.append(Q * norms[None, :])
            W = np.hstack(blocks)[:, : self.D]
        self.W = W * np.sqrt(2.0 * self.gamma)
        self.b = rng.uniform(0, 2 * np.pi, self.D)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.W is not None, "call fit first"
        return np.sqrt(2.0 / self.D) * np.cos(X @ self.W + self.b)


class RandomFourierKRR:
    """Ridge regression on random Fourier features, O(n D^2) training."""

    def __init__(self, n_features: int = 300, lam: float = 1e-3, gamma: float = 1.0,
                 orthogonal: bool = False, seed: int = 0):
        self.rff = RandomFourierFeatures(n_features, gamma, orthogonal, seed)
        self.lam = lam
        self.w: np.ndarray | None = None
        self.y_mean = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomFourierKRR":
        self.rff.fit(X.shape[1])
        Z = self.rff.transform(X)
        n, D = Z.shape
        self.y_mean = float(np.mean(y))
        self.w = np.linalg.solve(Z.T @ Z + n * self.lam * np.eye(D), Z.T @ (y - self.y_mean))
        return self

    def predict(self, Xq: np.ndarray) -> np.ndarray:
        assert self.w is not None, "call fit first"
        return self.rff.transform(Xq) @ self.w + self.y_mean
