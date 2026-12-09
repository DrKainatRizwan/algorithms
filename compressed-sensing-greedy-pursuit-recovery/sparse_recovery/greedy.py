"""Greedy and thresholding sparse recovery algorithms."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RecoveryResult:
    """Output of a recovery routine."""
    x: np.ndarray
    support: np.ndarray
    iterations: int
    residual_norm: float
    converged: bool
    history: list[float] = field(default_factory=list)


def _ls_on_support(A: np.ndarray, y: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Least-squares coefficients restricted to columns S."""
    if len(S) == 0:
        return np.zeros(0)
    coef, *_ = np.linalg.lstsq(A[:, S], y, rcond=None)
    return coef


def _top_k(v: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest-magnitude entries (sorted)."""
    if k <= 0:
        return np.zeros(0, dtype=int)
    if k >= len(v):
        return np.arange(len(v))
    return np.sort(np.argpartition(-np.abs(v), k - 1)[:k])


def omp(A: np.ndarray, y: np.ndarray, k: int | None = None,
        tol: float = 1e-9) -> RecoveryResult:
    """Orthogonal Matching Pursuit (Pati et al. 1993; Tropp 2004).

    Each step adds the column most correlated with the residual and
    re-solves least squares on the whole support.  Stops after ``k`` atoms
    or when the residual norm drops below ``tol * ||y||``.
    """
    m, n = A.shape
    k = min(m, n) if k is None else min(k, m, n)
    norms = np.linalg.norm(A, axis=0)
    norms[norms == 0] = 1.0
    r = y.copy()
    S: list[int] = []
    coef = np.zeros(0)
    ynorm = max(np.linalg.norm(y), 1e-300)
    hist = [float(np.linalg.norm(r))]
    conv = hist[0] <= tol * ynorm
    while len(S) < k and not conv:
        corr = np.abs(A.T @ r) / norms
        corr[S] = -1.0
        j = int(np.argmax(corr))
        S.append(j)
        coef = _ls_on_support(A, y, np.array(S))
        r = y - A[:, S] @ coef
        hist.append(float(np.linalg.norm(r)))
        conv = hist[-1] <= tol * ynorm
    x = np.zeros(n)
    if S:
        x[S] = coef
    return RecoveryResult(x, np.sort(np.array(S, dtype=int)), len(S), hist[-1], conv, hist)


def cosamp(A: np.ndarray, y: np.ndarray, k: int, max_iter: int = 50,
           tol: float = 1e-9) -> RecoveryResult:
    """CoSaMP (Needell & Tropp 2009).

    Merge the 2k largest proxy entries with the current support, solve least
    squares on the union, prune to k terms.
    """
    m, n = A.shape
    x = np.zeros(n)
    r = y.copy()
    ynorm = max(np.linalg.norm(y), 1e-300)
    hist = [float(np.linalg.norm(r))]
    S = np.zeros(0, dtype=int)
    it = 0
    conv = hist[0] <= tol * ynorm
    while it < max_iter and not conv:
        it += 1
        proxy = A.T @ r
        omega = _top_k(proxy, 2 * k)
        T = np.union1d(omega, np.flatnonzero(x))
        if len(T) > m:  # keep least squares well-posed
            T = T[np.argsort(-np.abs(proxy[T]))[:m]]
        b = np.zeros(n)
        b[T] = _ls_on_support(A, y, T)
        S = _top_k(b, k)
        x_new = np.zeros(n)
        x_new[S] = b[S]
        r = y - A @ x_new
        hist.append(float(np.linalg.norm(r)))
        if hist[-1] > hist[-2] * (1 + 1e-12) and it > 1:
            break  # no progress; keep previous estimate
        x = x_new
        conv = hist[-1] <= tol * ynorm
    return RecoveryResult(x, np.flatnonzero(x), it, float(np.linalg.norm(y - A @ x)), conv, hist)


def subspace_pursuit(A: np.ndarray, y: np.ndarray, k: int, max_iter: int = 50,
                     tol: float = 1e-9) -> RecoveryResult:
    """Subspace Pursuit (Dai & Milenkovic 2009): like CoSaMP but adds only k
    candidates and re-prunes after a second least-squares solve."""
    m, n = A.shape
    ynorm = max(np.linalg.norm(y), 1e-300)
    S = _top_k(A.T @ y, k)
    coef = _ls_on_support(A, y, S)
    r = y - A[:, S] @ coef
    hist = [float(np.linalg.norm(r))]
    conv = hist[0] <= tol * ynorm
    it = 0
    while it < max_iter and not conv:
        it += 1
        T = np.union1d(S, _top_k(A.T @ r, k))
        if len(T) > m:
            T = T[:m]
        b = _ls_on_support(A, y, T)
        keep = np.argsort(-np.abs(b))[:k]
        S_new = np.sort(T[keep])
        coef_new = _ls_on_support(A, y, S_new)
        r_new = y - A[:, S_new] @ coef_new
        nr = float(np.linalg.norm(r_new))
        if nr >= hist[-1]:
            break
        S, coef, r = S_new, coef_new, r_new
        hist.append(nr)
        conv = nr <= tol * ynorm
    x = np.zeros(n)
    x[S] = coef
    return RecoveryResult(x, S[np.abs(coef) > 0], it, hist[-1], conv, hist)


def _hard_threshold(v: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros_like(v)
    idx = _top_k(v, k)
    out[idx] = v[idx]
    return out


def iht(A: np.ndarray, y: np.ndarray, k: int, step: float | None = None,
        max_iter: int = 500, tol: float = 1e-9) -> RecoveryResult:
    """Iterative Hard Thresholding (Blumensath & Davies 2009).

    x <- H_k(x + mu A^T (y - A x)); default mu = 1 / ||A||_2^2 guarantees
    monotone decrease of the objective.
    """
    m, n = A.shape
    if step is None:
        step = 1.0 / np.linalg.norm(A, 2) ** 2
    x = np.zeros(n)
    ynorm = max(np.linalg.norm(y), 1e-300)
    hist = [float(np.linalg.norm(y))]
    conv = False
    it = 0
    while it < max_iter:
        it += 1
        x = _hard_threshold(x + step * (A.T @ (y - A @ x)), k)
        hist.append(float(np.linalg.norm(y - A @ x)))
        if hist[-1] <= tol * ynorm:
            conv = True
            break
    return RecoveryResult(x, np.flatnonzero(x), it, hist[-1], conv, hist)


def normalized_iht(A: np.ndarray, y: np.ndarray, k: int, max_iter: int = 500,
                   tol: float = 1e-9, c: float = 0.01, kappa: float = 2.0) -> RecoveryResult:
    """Normalised IHT (Blumensath & Davies 2010) with an adaptive step size.

    The step is the exact line-search value on the current support; if the
    support changes it is shrunk until a sufficient-decrease test passes.
    """
    m, n = A.shape
    x = np.zeros(n)
    ynorm = max(np.linalg.norm(y), 1e-300)
    hist = [float(np.linalg.norm(y))]
    conv = False
    it = 0
    S = _top_k(A.T @ y, k)
    while it < max_iter:
        it += 1
        g = A.T @ (y - A @ x)
        gS = np.zeros(n)
        gS[S] = g[S]
        denom = np.linalg.norm(A @ gS) ** 2
        mu = (np.linalg.norm(gS) ** 2 / denom) if denom > 1e-300 else 1.0
        while True:
            x_new = _hard_threshold(x + mu * g, k)
            S_new = np.flatnonzero(x_new)
            if set(S_new) == set(S):
                break
            diff = x_new - x
            omega = np.linalg.norm(diff) ** 2 / max(np.linalg.norm(A @ diff) ** 2, 1e-300)
            if mu <= (1 - c) * omega:
                break
            mu /= kappa
            if mu < 1e-12:
                break
        x = x_new
        S = S_new if len(S_new) else _top_k(g, k)
        hist.append(float(np.linalg.norm(y - A @ x)))
        if hist[-1] <= tol * ynorm:
            conv = True
            break
    return RecoveryResult(x, np.flatnonzero(x), it, hist[-1], conv, hist)
