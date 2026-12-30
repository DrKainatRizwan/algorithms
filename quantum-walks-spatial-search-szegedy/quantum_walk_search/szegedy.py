"""Szegedy quantisation of Markov chains and quantum hitting times."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def absorbing_chain(p: np.ndarray, marked: Sequence[int]) -> np.ndarray:
    """Copy of ``p`` in which every marked vertex only loops to itself."""
    out = np.array(p, dtype=float)
    for m in marked:
        out[m] = 0.0
        out[m, m] = 1.0
    return out


class SzegedyWalk:
    """The bipartite walk ``W = R_B R_A`` of a Markov chain on ``n`` states.

    A state is an ``n x n`` array ``S[x, y]``.  ``R_A`` reflects about the span
    of ``|x> sum_y sqrt(P[x, y]) |y>`` and ``R_B`` is its register-swapped twin.
    One step costs ``O(n^2)`` instead of ``O(n^4)`` for the dense operator.
    """

    def __init__(self, p: np.ndarray) -> None:
        p = np.asarray(p, dtype=float)
        if np.any(p < 0) or not np.allclose(p.sum(axis=1), 1.0):
            raise ValueError("P must be row-stochastic")
        self.n = p.shape[0]
        self.amplitudes = np.sqrt(p)

    def _reflect(self, s: np.ndarray) -> np.ndarray:
        overlap = np.einsum("xy,xy->x", self.amplitudes, s)
        return 2.0 * overlap[:, None] * self.amplitudes - s

    def step(self, s: np.ndarray) -> np.ndarray:
        """Apply ``R_B R_A``."""
        return self._reflect(self._reflect(s).T).T

    def initial_state(self, pi: np.ndarray) -> np.ndarray:
        """``sum_x sqrt(pi_x) |x>|psi_x>``."""
        return np.sqrt(pi)[:, None] * self.amplitudes

    def discriminant(self) -> np.ndarray:
        """``D[x, y] = sqrt(P[x, y] P[y, x])``."""
        return self.amplitudes * self.amplitudes.T

    def predicted_phases(self) -> np.ndarray:
        """Eigenphases ``+-2 arccos(lambda)`` on the invariant subspace of ``W``."""
        lam = np.clip(np.linalg.eigvalsh(self.discriminant()), -1.0, 1.0)
        theta = 2.0 * np.arccos(lam)
        return np.concatenate([theta, -theta])

    def operator(self) -> np.ndarray:
        """Dense ``n^2 x n^2`` matrix of ``W`` for small chains."""
        identity = np.eye(self.n * self.n)
        return np.column_stack(
            [self.step(col.reshape(self.n, self.n)).ravel() for col in identity]
        )

    def detection_curve(self, start: np.ndarray, steps: int) -> np.ndarray:
        """Running average ``F(T) = mean_{t <= T} ||W^t phi - phi||^2``."""
        state, total = start, 0.0
        curve = np.empty(steps + 1)
        for t in range(steps + 1):
            total += float(np.sum(np.abs(state - start) ** 2))
            curve[t] = total / (t + 1)
            state = self.step(state)
        return curve

    def marked_probability(self, start: np.ndarray, marked: Sequence[int],
                           steps: int) -> np.ndarray:
        """Probability that measuring the first register gives a marked state."""
        idx = list(marked)
        state = start
        curve = np.empty(steps + 1)
        for t in range(steps + 1):
            curve[t] = float(np.sum(np.abs(state[idx]) ** 2))
            state = self.step(state)
        return curve


def quantum_hitting_time(p: np.ndarray, marked: Sequence[int], max_steps: int = 10_000) -> int:
    """Szegedy's hitting time for a symmetric chain with uniform start.

    Returns the first ``T`` with ``F(T) >= 1 - |M| / n`` under the walk of the
    absorbing chain.
    """
    p = np.asarray(p, dtype=float)
    if not np.allclose(p, p.T):
        raise ValueError("this definition assumes a symmetric chain")
    n = p.shape[0]
    start = SzegedyWalk(p).initial_state(np.full(n, 1.0 / n))
    walk = SzegedyWalk(absorbing_chain(p, marked))
    threshold = 1.0 - len(set(marked)) / n
    state, total = start, 0.0
    for t in range(max_steps + 1):
        total += float(np.sum((state - start) ** 2))
        if total / (t + 1) >= threshold:
            return t
        state = walk.step(state)
    raise RuntimeError("hitting threshold not reached within max_steps")
