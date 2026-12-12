"""Robust PCA via Principal Component Pursuit: min ||L||_* + lam ||S||_1 s.t. L + S = M."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .proximal import soft_threshold, svt_operator


@dataclass
class RPCAResult:
    """Low-rank and sparse components plus diagnostics."""
    L: np.ndarray
    S: np.ndarray
    iterations: int
    rank: int
    residuals: list[float] = field(default_factory=list)


def default_lambda(shape: tuple[int, int]) -> float:
    """Theoretical weight 1/sqrt(max(m, n)) from Candes et al. (2011)."""
    return 1.0 / np.sqrt(max(shape))


def pcp_alm(M: np.ndarray, lam: float | None = None, mu: float | None = None,
            rho: float = 1.5, max_iter: int = 500, tol: float = 1e-7) -> RPCAResult:
    """Inexact augmented Lagrange multiplier method for PCP."""
    lam = default_lambda(M.shape) if lam is None else lam
    norm2 = np.linalg.norm(M, 2)
    normF = np.linalg.norm(M)
    Y = M / max(norm2, np.max(np.abs(M)) / lam)
    mu = 1.25 / norm2 if mu is None else mu
    S = np.zeros_like(M)
    L = np.zeros_like(M)
    res: list[float] = []
    r = 0
    for it in range(1, max_iter + 1):
        L, r = svt_operator(M - S + Y / mu, 1.0 / mu)
        S = soft_threshold(M - L + Y / mu, lam / mu)
        Z = M - L - S
        Y = Y + mu * Z
        mu = min(mu * rho, 1e7 * 1.25 / norm2)
        err = float(np.linalg.norm(Z) / normF)
        res.append(err)
        if err < tol:
            break
    return RPCAResult(L, S, it, r, res)


def pcp_apg(M: np.ndarray, lam: float | None = None, mu_final_ratio: float = 1e-6,
            eta: float = 0.9, max_iter: int = 1000, tol: float = 1e-6) -> RPCAResult:
    """Accelerated proximal gradient on the penalised (continuation) PCP problem."""
    lam = default_lambda(M.shape) if lam is None else lam
    mu = 0.99 * np.linalg.norm(M, 2)
    mu_bar = mu * mu_final_ratio
    L = np.zeros_like(M); S = np.zeros_like(M)
    Lp = L.copy(); Sp = S.copy()
    t, tp = 1.0, 1.0
    res: list[float] = []
    r = 0
    for it in range(1, max_iter + 1):
        beta = (tp - 1.0) / t
        YL = L + beta * (L - Lp)
        YS = S + beta * (S - Sp)
        G = 0.5 * (YL + YS - M)
        Lp, Sp = L, S
        L, r = svt_operator(YL - G, mu / 2)
        S = soft_threshold(YS - G, lam * mu / 2)
        tp, t = t, (1 + np.sqrt(1 + 4 * t * t)) / 2
        mu = max(eta * mu, mu_bar)
        err = float(np.linalg.norm(L - Lp) + np.linalg.norm(S - Sp)) / max(np.linalg.norm(M), 1e-12)
        res.append(err)
        if err < tol and mu <= mu_bar * (1 + 1e-12):
            break
    return RPCAResult(L, S, it, r, res)
