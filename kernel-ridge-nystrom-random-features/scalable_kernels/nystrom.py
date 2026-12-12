"""Nystrom low-rank kernel approximation and Nystrom kernel ridge regression.

K ~= C W^+ C^T with C = K[:, S], W = K[S, S].  Landmarks S are chosen uniformly,
by approximate ridge leverage scores, or by k-means++-style D^2 (kernel) sampling.
"""

from __future__ import annotations

import numpy as np

from .kernels import rbf_kernel


def ridge_leverage_scores(K: np.ndarray, lam: float) -> np.ndarray:
    """Exact ridge leverage scores diag(K (K + n lam I)^-1)."""
    n = len(K)
    return np.diag(K @ np.linalg.inv(K + n * lam * np.eye(n)))


def select_landmarks(X: np.ndarray, m: int, method: str = "uniform", gamma: float = 1.0,
                     lam: float = 1e-3, seed: int = 0) -> np.ndarray:
    """Return indices of m landmarks.

    ``uniform``: uniform without replacement.
    ``leverage``: recursive-style two-stage approximate ridge leverage sampling.
    ``dsquared``: kernel k-means++ seeding (distance in feature space).
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    m = min(m, n)
    if method == "uniform":
        return np.sort(rng.choice(n, m, replace=False))
    if method == "leverage":
        pilot = np.sort(rng.choice(n, min(n, max(m, 2 * m // 1)), replace=False))
        Kp = rbf_kernel(X[pilot], X[pilot], gamma)
        Kxp = rbf_kernel(X, X[pilot], gamma)
        # approximate scores: (1/(n lam)) (k(x,x) - k_xp (Kp + n lam I)^-1 k_px)
        sol = np.linalg.solve(Kp + n * lam * np.eye(len(pilot)), Kxp.T)
        scores = (1.0 - np.sum(Kxp * sol.T, axis=1)) / (n * lam)
        scores = np.maximum(scores, 1e-12)
        p = scores / scores.sum()
        nz = int(np.count_nonzero(p))
        return np.sort(rng.choice(n, min(m, nz), replace=False, p=p))
    if method == "dsquared":
        chosen = [int(rng.integers(n))]
        d2 = 2 - 2 * rbf_kernel(X, X[chosen], gamma)[:, 0]
        while len(chosen) < m:
            p = np.maximum(d2, 0)
            if p.sum() <= 1e-14:
                break
            nxt = int(rng.choice(n, p=p / p.sum()))
            chosen.append(nxt)
            d2 = np.minimum(d2, 2 - 2 * rbf_kernel(X, X[[nxt]], gamma)[:, 0])
        return np.sort(np.array(chosen))
    raise ValueError(f"unknown method {method!r}")


def nystrom_approximation(C: np.ndarray, W: np.ndarray, rank_tol: float = 1e-10) -> np.ndarray:
    """Return feature matrix Phi (n x r) with Phi Phi^T = C W^+ C^T."""
    evals, evecs = np.linalg.eigh((W + W.T) / 2)
    keep = evals > rank_tol * max(evals.max(), 1e-300)
    return C @ (evecs[:, keep] / np.sqrt(evals[keep]))


class NystromKRR:
    """Kernel ridge regression in the Nystrom feature space (primal solve, O(n m^2))."""

    def __init__(self, m: int = 100, lam: float = 1e-3, gamma: float = 1.0,
                 method: str = "uniform", seed: int = 0):
        self.m, self.lam, self.gamma, self.method, self.seed = m, lam, gamma, method, seed
        self.landmarks: np.ndarray | None = None
        self.proj: np.ndarray | None = None
        self.w: np.ndarray | None = None
        self.y_mean = 0.0

    def _features(self, X: np.ndarray) -> np.ndarray:
        return rbf_kernel(X, self.landmarks, self.gamma) @ self.proj

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NystromKRR":
        idx = select_landmarks(X, self.m, self.method, self.gamma, self.lam, self.seed)
        self.landmarks = X[idx]
        W = rbf_kernel(self.landmarks, self.landmarks, self.gamma)
        evals, evecs = np.linalg.eigh((W + W.T) / 2)
        keep = evals > 1e-10 * evals.max()
        self.proj = evecs[:, keep] / np.sqrt(evals[keep])
        Phi = self._features(X)
        n, r = Phi.shape
        self.y_mean = float(np.mean(y))
        A = Phi.T @ Phi + n * self.lam * np.eye(r)
        self.w = np.linalg.solve(A, Phi.T @ (y - self.y_mean))
        return self

    def predict(self, Xq: np.ndarray) -> np.ndarray:
        assert self.w is not None, "call fit first"
        return self._features(Xq) @ self.w + self.y_mean
