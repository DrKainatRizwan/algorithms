"""Continuous-time quantum walks and the Childs-Goldstone spatial search."""

from __future__ import annotations

from math import comb
from typing import Callable

import numpy as np

from .graphs import Graph


def lanczos_expm(matvec: Callable[[np.ndarray], np.ndarray], v: np.ndarray, t: float,
                 krylov_dim: int = 30, tol: float = 1e-10) -> np.ndarray:
    """Approximate ``exp(-i t H) v`` for Hermitian ``H`` given only ``matvec``.

    The interval is subdivided adaptively until the a-posteriori estimate
    ``beta_m |e_m^T exp(-i dt T_m) e_1|`` falls below ``tol``.
    """
    state = np.asarray(v, dtype=complex).copy()
    norm = np.linalg.norm(state)
    if norm == 0.0 or t == 0.0:
        return state
    remaining = float(t)
    m = min(krylov_dim, state.size)
    while remaining != 0.0:
        basis = np.zeros((m, state.size), dtype=complex)
        alpha, beta = np.zeros(m), np.zeros(m)
        basis[0] = state / norm
        size = m
        for j in range(m):
            w = matvec(basis[j])
            alpha[j] = np.vdot(basis[j], w).real
            # Full reorthogonalisation (twice) keeps the basis orthonormal.
            for _ in range(2):
                w = w - basis[: j + 1].T @ (basis[: j + 1].conj() @ w)
            beta[j] = np.linalg.norm(w)
            if beta[j] < 1e-12:
                size, beta[j] = j + 1, 0.0
                break
            if j + 1 < m:
                basis[j + 1] = w / beta[j]
        tri = np.diag(alpha[:size])
        off = beta[: size - 1]
        tri += np.diag(off, 1) + np.diag(off, -1)
        values, vectors = np.linalg.eigh(tri)
        dt = remaining
        while True:
            coeffs = vectors @ (np.exp(-1j * dt * values) * vectors[0])
            if beta[size - 1] * abs(coeffs[-1]) < tol or abs(dt) < 1e-6:
                break
            dt /= 2.0
        state = norm * (basis[:size].T @ coeffs)
        remaining -= dt
    return state


class ContinuousWalk:
    """Evolution under a dense Hermitian Hamiltonian by spectral decomposition."""

    def __init__(self, hamiltonian: np.ndarray) -> None:
        h = np.asarray(hamiltonian)
        if not np.allclose(h, h.conj().T):
            raise ValueError("Hamiltonian must be Hermitian")
        self.energies, self.modes = np.linalg.eigh(h)

    def evolve(self, state: np.ndarray, t: float) -> np.ndarray:
        """Return ``exp(-i H t) state``."""
        coeffs = self.modes.conj().T @ state
        return self.modes @ (np.exp(-1j * self.energies * t) * coeffs)

    def limiting_matrix(self, tol: float = 1e-8) -> np.ndarray:
        """``M[x, y]``: long-time average probability of ``x`` when starting at ``y``."""
        n = self.energies.size
        out = np.zeros((n, n))
        start = 0
        for i in range(1, n + 1):
            if i == n or self.energies[i] - self.energies[i - 1] > tol:
                block = self.modes[:, start:i]
                out += np.abs(block @ block.conj().T) ** 2
                start = i
        return out


class SpatialSearch:
    """Search Hamiltonian ``H = -gamma A - |w><w|``.

    For regular graphs this equals the Laplacian form of Childs and Goldstone
    up to a global phase.
    """

    def __init__(self, graph: Graph, marked: int, gamma: float) -> None:
        if not 0 <= marked < graph.n:
            raise ValueError("marked vertex out of range")
        self.graph, self.marked, self.gamma = graph, marked, gamma

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Apply the Hamiltonian in ``O(n + m)``."""
        out = -self.gamma * self.graph.adjacency_matvec(x)
        out[self.marked] -= x[self.marked]
        return out

    def success_curve(self, times: np.ndarray) -> np.ndarray:
        """Success probability at increasing ``times`` from the uniform state."""
        state = np.full(self.graph.n, 1.0 / np.sqrt(self.graph.n), dtype=complex)
        now, curve = 0.0, []
        for t in times:
            state = lanczos_expm(self.matvec, state, float(t) - now)
            now = float(t)
            curve.append(abs(state[self.marked]) ** 2)
        return np.array(curve)


def laplacian_critical_gamma(graph: Graph) -> float:
    """Critical hopping rate ``(1/N) sum_{k != 0} 1 / E_k`` from Laplacian energies.

    Valid for vertex-transitive graphs, where every vertex has the same weight
    in each eigenspace.
    """
    energies = np.linalg.eigvalsh(graph.laplacian())
    return float(np.sum(1.0 / energies[1:]) / graph.n)


def hypercube_critical_gamma(dim: int) -> float:
    """Closed form of :func:`laplacian_critical_gamma` for the hypercube."""
    return sum(comb(dim, r) / (2.0 * r) for r in range(1, dim + 1)) / (1 << dim)
