"""Matrix completion: SVT, alternating least squares and Soft-Impute."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .proximal import svt_operator, effective_rank


@dataclass
class CompletionResult:
    """Completed matrix with convergence trace."""
    X: np.ndarray
    iterations: int
    residuals: list[float] = field(default_factory=list)
    rank: int = 0


def _obs_residual(X, M, mask):
    nm = np.linalg.norm(M[mask])
    return float(np.linalg.norm((X - M)[mask]) / max(nm, 1e-300))


def svt_complete(M: np.ndarray, mask: np.ndarray, tau: float | None = None,
                 step: float | None = None, max_iter: int = 500,
                 tol: float = 1e-4) -> CompletionResult:
    """Singular Value Thresholding (Cai, Candes, Shen 2010).

    Iterates X_k = shrink(Y_{k-1}, tau); Y_k = Y_{k-1} + delta * P_Omega(M - X_k).
    """
    m, n = M.shape
    p = mask.mean()
    if tau is None:
        tau = 5.0 * np.sqrt(m * n)
    if step is None:
        step = 1.2 / p
    PM = np.where(mask, M, 0.0)
    # kick-start so the first iterate has non-zero rank
    k0 = max(int(np.ceil(tau / (step * np.linalg.norm(PM, 2))))
             , 1)
    Y = k0 * step * PM
    res: list[float] = []
    X = np.zeros_like(M)
    r = 0
    for it in range(1, max_iter + 1):
        X, r = svt_operator(Y, tau)
        r_it = _obs_residual(X, M, mask)
        res.append(r_it)
        if r_it < tol:
            break
        Y = Y + step * np.where(mask, M - X, 0.0)
    return CompletionResult(X, it, res, r)


def als_complete(M: np.ndarray, mask: np.ndarray, rank: int, reg: float = 1e-3,
                 max_iter: int = 100, tol: float = 1e-6,
                 seed: int = 0) -> CompletionResult:
    """Alternating least squares with ridge regularisation on factors U (m x r), V (n x r)."""
    m, n = M.shape
    rng = np.random.default_rng(seed)
    U = 0.1 * rng.standard_normal((m, rank))
    V = 0.1 * rng.standard_normal((n, rank))
    I = reg * np.eye(rank)
    res: list[float] = []
    prev = np.inf
    for it in range(1, max_iter + 1):
        for i in range(m):
            idx = mask[i]
            Vi = V[idx]
            U[i] = np.linalg.solve(Vi.T @ Vi + I, Vi.T @ M[i, idx])
        for j in range(n):
            idx = mask[:, j]
            Uj = U[idx]
            V[j] = np.linalg.solve(Uj.T @ Uj + I, Uj.T @ M[idx, j])
        X = U @ V.T
        r = _obs_residual(X, M, mask)
        res.append(r)
        if abs(prev - r) < tol * max(prev, 1e-12) or r < tol:
            break
        prev = r
    return CompletionResult(U @ V.T, it, res, rank)


def soft_impute(M: np.ndarray, mask: np.ndarray, lam: float, max_iter: int = 300,
                tol: float = 1e-6, warm: np.ndarray | None = None) -> CompletionResult:
    """Soft-Impute (Mazumder, Hastie, Tibshirani 2010) for nuclear-norm regularised completion."""
    Z = np.zeros_like(M) if warm is None else warm.copy()
    res: list[float] = []
    r = 0
    for it in range(1, max_iter + 1):
        filled = np.where(mask, M, Z)
        Znew, r = svt_operator(filled, lam)
        delta = np.linalg.norm(Znew - Z) ** 2 / max(np.linalg.norm(Z) ** 2, 1e-12)
        Z = Znew
        res.append(float(delta))
        if delta < tol:
            break
    return CompletionResult(Z, it, res, effective_rank(Z))
