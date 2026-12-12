"""Iterative solvers: conjugate gradient with a Nystrom preconditioner (Frangella et al.)."""

from __future__ import annotations

from typing import Callable

import numpy as np


def conjugate_gradient(matvec: Callable[[np.ndarray], np.ndarray], b: np.ndarray,
                       precond: Callable[[np.ndarray], np.ndarray] | None = None,
                       tol: float = 1e-8, max_iter: int = 1000):
    """Preconditioned CG. Returns (x, iterations, residual-norm history)."""
    x = np.zeros_like(b)
    r = b.copy()
    z = precond(r) if precond else r
    p = z.copy()
    rz = r @ z
    bn = np.linalg.norm(b) or 1.0
    hist = [np.linalg.norm(r) / bn]
    it = 0
    while it < max_iter and hist[-1] > tol:
        Ap = matvec(p)
        a = rz / (p @ Ap)
        x += a * p
        r -= a * Ap
        z = precond(r) if precond else r
        rz_new = r @ z
        p = z + (rz_new / rz) * p
        rz = rz_new
        it += 1
        hist.append(np.linalg.norm(r) / bn)
    return x, it, hist


def nystrom_preconditioner(K: np.ndarray, mu: float, rank: int, seed: int = 0):
    """Return a function applying P^-1 where P = U diag(s) U^T + mu I built from a
    randomised Nystrom sketch of K, with inverse
    (s_r + mu) U (S + mu)^-1 U^T + (I - U U^T)."""
    n = len(K)
    rng = np.random.default_rng(seed)
    Om, _ = np.linalg.qr(rng.standard_normal((n, rank)))
    Y = K @ Om
    nu = 1e-10 * np.linalg.norm(Y)
    Ynu = Y + nu * Om
    Cm = np.linalg.cholesky(Om.T @ Ynu)
    B = np.linalg.solve(Cm, Ynu.T).T
    U, s, _ = np.linalg.svd(B, full_matrices=False)
    lam_hat = np.maximum(s**2 - nu, 0.0)
    lmin = lam_hat[-1]

    def apply(v: np.ndarray) -> np.ndarray:
        c = U.T @ v
        return (lmin + mu) * (U @ (c / (lam_hat + mu))) + (v - U @ c)

    return apply


def solve_krr_pcg(K: np.ndarray, y: np.ndarray, lam: float, rank: int = 0,
                  tol: float = 1e-8, max_iter: int = 2000, seed: int = 0):
    """Solve (K + n lam I) alpha = y by CG; rank>0 enables the Nystrom preconditioner."""
    n = len(K)
    mu = n * lam
    pre = nystrom_preconditioner(K, mu, rank, seed) if rank > 0 else None
    return conjugate_gradient(lambda v: K @ v + mu * v, y, pre, tol, max_iter)
