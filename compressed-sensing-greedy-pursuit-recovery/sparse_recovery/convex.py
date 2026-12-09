"""Convex l1 recovery: basis pursuit and basis pursuit denoising via ADMM."""
from __future__ import annotations

import numpy as np

from .greedy import RecoveryResult


def _soft(v: np.ndarray, t: float) -> np.ndarray:
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def basis_pursuit(A: np.ndarray, y: np.ndarray, rho: float = 1.0,
                  max_iter: int = 5000, tol: float = 1e-10) -> RecoveryResult:
    """min ||x||_1 s.t. A x = y, solved by ADMM (Boyd et al. 2011, sec. 6.2).

    The x-update is the projection onto the affine set {x : A x = y}, with
    (A A^T) factorised once.
    """
    m, n = A.shape
    AAt_inv = np.linalg.inv(A @ A.T)
    P_apply = lambda v: v - A.T @ (AAt_inv @ (A @ v - y))
    z = np.zeros(n)
    u = np.zeros(n)
    hist: list[float] = []
    conv = False
    it = 0
    x = z
    for it in range(1, max_iter + 1):
        x = P_apply(z - u)
        z_old = z
        z = _soft(x + u, 1.0 / rho)
        u = u + x - z
        r = np.linalg.norm(x - z)
        s = rho * np.linalg.norm(z - z_old)
        hist.append(float(np.linalg.norm(y - A @ z)))
        if r < tol * max(1.0, np.linalg.norm(x)) and s < tol * max(1.0, np.linalg.norm(u)):
            conv = True
            break
    return RecoveryResult(z, np.flatnonzero(np.abs(z) > 1e-6), it,
                          float(np.linalg.norm(y - A @ z)), conv, hist)


def basis_pursuit_denoise(A: np.ndarray, y: np.ndarray, lam: float,
                          max_iter: int = 5000, tol: float = 1e-9) -> RecoveryResult:
    """LASSO: min 0.5||Ax - y||^2 + lam ||x||_1 via FISTA."""
    n = A.shape[1]
    L = np.linalg.norm(A, 2) ** 2
    x = np.zeros(n)
    w = x.copy()
    t = 1.0
    hist: list[float] = []
    conv = False
    it = 0
    for it in range(1, max_iter + 1):
        x_new = _soft(w - A.T @ (A @ w - y) / L, lam / L)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        w = x_new + (t - 1) / t_new * (x_new - x)
        done = np.linalg.norm(x_new - x) <= tol * max(1.0, np.linalg.norm(x))
        x, t = x_new, t_new
        hist.append(float(0.5 * np.linalg.norm(A @ x - y) ** 2 + lam * np.abs(x).sum()))
        if done:
            conv = True
            break
    return RecoveryResult(x, np.flatnonzero(np.abs(x) > 1e-8), it,
                          float(np.linalg.norm(y - A @ x)), conv, hist)
