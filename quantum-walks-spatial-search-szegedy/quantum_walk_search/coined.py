"""Coined discrete-time quantum walks on the line and on arbitrary graphs."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .graphs import Graph


def hadamard_coin() -> np.ndarray:
    """The 2x2 Hadamard coin."""
    return np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / np.sqrt(2.0)


def dft_coin(d: int) -> np.ndarray:
    """The ``d``-dimensional Fourier coin."""
    k = np.arange(d)
    return np.exp(2j * np.pi * np.outer(k, k) / d) / np.sqrt(d)


class LineWalk:
    """Two-state coined walk on the integers.

    One step applies the coin and then moves component 0 to the left and
    component 1 to the right.  The lattice is sized so that no amplitude can
    reach the boundary within ``max_steps``.
    """

    def __init__(self, max_steps: int, coin: np.ndarray | None = None,
                 initial_coin: Sequence[complex] = (1.0, 1.0j)) -> None:
        self.max_steps = max_steps
        self.coin = hadamard_coin() if coin is None else np.asarray(coin, dtype=complex)
        self.positions = np.arange(-max_steps, max_steps + 1)
        self.state = np.zeros((self.positions.size, 2), dtype=complex)
        start = np.asarray(initial_coin, dtype=complex)
        self.state[max_steps] = start / np.linalg.norm(start)
        self.time = 0

    def step(self, steps: int = 1) -> "LineWalk":
        """Advance the walk in place and return ``self``."""
        if self.time + steps > self.max_steps:
            raise ValueError("walk would leave the allocated lattice")
        for _ in range(steps):
            mixed = self.state @ self.coin.T
            shifted = np.zeros_like(mixed)
            shifted[:-1, 0] = mixed[1:, 0]
            shifted[1:, 1] = mixed[:-1, 1]
            self.state = shifted
            self.time += 1
        return self

    def probabilities(self) -> np.ndarray:
        """Position distribution (coin traced out)."""
        return (np.abs(self.state) ** 2).sum(axis=1)

    def std(self) -> float:
        """Standard deviation of the position."""
        p = self.probabilities()
        mean = p @ self.positions
        return float(np.sqrt(max(p @ self.positions**2 - mean**2, 0.0)))


class CoinedWalk:
    """Flip-flop coined walk on a graph, applied without building matrices.

    The state lives on arcs.  Unmarked vertices use the Grover diffusion coin
    ``2|s><s| - I`` and marked vertices use ``-I``, the oracle of Shenvi,
    Kempe and Whaley and of Ambainis, Kempe and Rivosh.
    """

    def __init__(self, graph: Graph, marked: Sequence[int] = ()) -> None:
        if np.any(graph.degrees == 0):
            raise ValueError("every vertex needs at least one neighbour")
        self.graph = graph
        self.marked_mask = np.zeros(graph.n, dtype=bool)
        self.marked_mask[list(marked)] = True
        self._marked_arcs = self.marked_mask[graph.tails]

    def uniform_state(self) -> np.ndarray:
        """Equal superposition over all arcs."""
        return np.full(self.graph.num_arcs, 1.0 / np.sqrt(self.graph.num_arcs), dtype=complex)

    def apply_coin(self, state: np.ndarray) -> np.ndarray:
        """Grover coin on unmarked vertices, ``-I`` on marked ones."""
        g = self.graph
        sums = np.add.reduceat(state, g.offsets[:-1])
        out = (2.0 * sums / g.degrees)[g.tails] - state
        out[self._marked_arcs] = -state[self._marked_arcs]
        return out

    def step(self, state: np.ndarray) -> np.ndarray:
        """One application of ``U = S C`` with the flip-flop shift ``S``."""
        return self.apply_coin(state)[self.graph.reverse]

    def vertex_probabilities(self, state: np.ndarray) -> np.ndarray:
        """Probability of measuring each vertex."""
        return np.bincount(self.graph.tails, np.abs(state) ** 2, minlength=self.graph.n)

    def success_curve(self, steps: int) -> np.ndarray:
        """Probability of hitting a marked vertex after ``0..steps`` steps."""
        state = self.uniform_state()
        curve = np.empty(steps + 1)
        for t in range(steps + 1):
            curve[t] = self.vertex_probabilities(state)[self.marked_mask].sum()
            if t < steps:
                state = self.step(state)
        return curve

    def first_peak(self, max_steps: int) -> tuple[int, float]:
        """Time and height of the first prominent maximum of the success curve."""
        curve = self.success_curve(max_steps)
        best = 0
        for t in range(1, curve.size):
            if curve[t] > curve[best]:
                best = t
            elif curve[best] > 2 * curve[0] and curve[t] < 0.5 * curve[best]:
                break
        return best, float(curve[best])

    def unitary(self) -> np.ndarray:
        """Dense evolution operator, intended for small graphs."""
        identity = np.eye(self.graph.num_arcs, dtype=complex)
        return np.column_stack([self.step(column) for column in identity])

    def limiting_distribution(self, state: np.ndarray, tol: float = 1e-8) -> np.ndarray:
        """Cesàro limit of the vertex distribution starting from ``state``.

        Averaging over time removes cross terms between distinct eigenvalues,
        leaving one projected component per eigenspace of ``U``.
        """
        values, vectors = np.linalg.eig(self.unitary())
        order = np.argsort(np.angle(values))
        values, vectors = values[order], vectors[:, order]
        groups: list[list[int]] = [[0]]
        for i in range(1, values.size):
            if abs(values[i] - values[i - 1]) < tol:
                groups[-1].append(i)
            else:
                groups.append([i])
        # Eigenvalues near angle -pi and +pi are the same point on the circle.
        if len(groups) > 1 and abs(values[groups[0][0]] - values[groups[-1][-1]]) < tol:
            groups[0] += groups.pop()
        total = np.zeros(self.graph.n)
        for group in groups:
            basis, _ = np.linalg.qr(vectors[:, group])
            total += self.vertex_probabilities(basis @ (basis.conj().T @ state))
        return total
