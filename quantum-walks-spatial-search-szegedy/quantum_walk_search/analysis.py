"""Scaling fits, restart costs and decoherent walks."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .coined import hadamard_coin


def fit_power_law(sizes: Sequence[float], costs: Sequence[float]) -> tuple[float, float]:
    """Least-squares fit ``cost = c * size**k``; returns ``(k, c)``."""
    k, log_c = np.polyfit(np.log(sizes), np.log(costs), 1)
    return float(k), float(np.exp(log_c))


def restart_cost(curve: np.ndarray) -> tuple[int, float]:
    """Best stopping time under measure-and-restart.

    A run of ``t`` steps succeeds with probability ``curve[t]``; counting one
    extra unit for the final check, the expected cost is ``(t + 1) / curve[t]``.
    """
    curve = np.asarray(curve, dtype=float)
    cost = (np.arange(curve.size) + 1) / np.maximum(curve, 1e-15)
    t = int(np.argmin(cost))
    return t, float(cost[t])


def decoherent_cycle_walk(n: int, steps: int, p: float,
                          coin: np.ndarray | None = None) -> np.ndarray:
    """Hadamard walk on ``C_n`` with position measurements of rate ``p``.

    The density matrix follows ``rho -> (1-p) U rho U^+ + p sum_x P_x U rho U^+ P_x``
    (Kendon and Tregenna).  ``p = 0`` is coherent; ``p = 1`` is a classical walk.
    Returns the position distribution after ``steps``, starting at vertex 0.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must lie in [0, 1]")
    c = hadamard_coin() if coin is None else coin
    shift = np.zeros((2 * n, 2 * n))
    for x in range(n):
        shift[2 * ((x - 1) % n), 2 * x] = 1.0
        shift[2 * ((x + 1) % n) + 1, 2 * x + 1] = 1.0
    u = shift @ np.kron(np.eye(n), c)
    psi = np.zeros(2 * n, dtype=complex)
    psi[0], psi[1] = 1.0 / np.sqrt(2.0), 1.0j / np.sqrt(2.0)
    rho = np.outer(psi, psi.conj())
    position = np.repeat(np.arange(n), 2)
    same_site = position[:, None] == position[None, :]
    mask = np.where(same_site, 1.0, 1.0 - p)
    for _ in range(steps):
        rho = mask * (u @ rho @ u.conj().T)
    return np.real(np.diag(rho)).reshape(n, 2).sum(axis=1)


def total_variation(a: np.ndarray, b: np.ndarray) -> float:
    """Total variation distance between two distributions."""
    return 0.5 * float(np.abs(np.asarray(a) - np.asarray(b)).sum())
