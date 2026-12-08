"""Reference time evolution: dense diagonalisation and a Taylor series."""
from __future__ import annotations

import numpy as np

from .pauli import PauliSum


def exact_unitary(h: PauliSum, t: float) -> np.ndarray:
    """``exp(-i H t)`` via Hermitian eigendecomposition."""
    w, v = np.linalg.eigh(h.to_matrix())
    return (v * np.exp(-1j * w * t)) @ v.conj().T


def evolve_exact(h: PauliSum, psi: np.ndarray, t: float) -> np.ndarray:
    w, v = np.linalg.eigh(h.to_matrix())
    return v @ (np.exp(-1j * w * t) * (v.conj().T @ psi))


def evolve_taylor(h: PauliSum, psi: np.ndarray, t: float, tol: float = 1e-13,
                  max_order: int = 400) -> np.ndarray:
    """Matrix-free Taylor series ``sum_k (-i t H)^k psi / k!``.

    The interval is split into slices with ``||H|| dt <= 1`` (using the 1-norm
    as an upper bound) so the series converges quickly and stably.
    """
    lam = max(h.one_norm, 1e-300)
    slices = max(1, int(np.ceil(abs(t) * lam)))
    dt = t / slices
    out = psi.astype(complex)
    for _ in range(slices):
        term = out.copy()
        acc = out.copy()
        for k in range(1, max_order):
            term = (-1j * dt / k) * h.apply(term)
            acc += term
            if np.linalg.norm(term) < tol:
                break
        out = acc
    return out
