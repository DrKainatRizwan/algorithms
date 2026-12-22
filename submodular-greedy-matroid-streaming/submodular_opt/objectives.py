"""Submodular set functions with incremental marginal-gain oracles.

Elements of the ground set are the integers ``0 .. n-1``.  Every objective
offers two views of the same function: :meth:`Objective.value` evaluates a set
from scratch, while :meth:`Objective.state` returns a mutable
:class:`State` that answers marginal-gain queries in time far below a full
evaluation.  All algorithms in the package go through states, so the number of
gain queries (``Objective.queries``) is a hardware-independent cost measure.

Every function here is normalised, ``f(empty) = 0``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

import numpy as np


class State(ABC):
    """A growing set ``S`` together with cached quantities for fast gains."""

    def __init__(self, objective: "Objective") -> None:
        self.objective = objective
        self.selected: list[int] = []
        self.members = np.zeros(objective.n, dtype=bool)
        self.value = 0.0

    def gain(self, e: int) -> float:
        """Return ``f(S + e) - f(S)``; zero if ``e`` is already in ``S``."""
        if self.members[e]:
            return 0.0
        self.objective.queries += 1
        return self._gain(e)

    def add(self, e: int) -> None:
        """Insert element ``e`` into ``S``."""
        if self.members[e]:
            return
        delta = self._gain(e)
        self._update(e)
        self.members[e] = True
        self.selected.append(int(e))
        self.value += delta

    @abstractmethod
    def _gain(self, e: int) -> float:
        """Marginal gain of an element known to be outside ``S``."""

    @abstractmethod
    def _update(self, e: int) -> None:
        """Refresh the caches for the insertion of ``e``."""


class Objective(ABC):
    """A set function on the ground set ``{0, .., n-1}``."""

    monotone: bool = True

    def __init__(self, n: int) -> None:
        self.n = n
        self.queries = 0

    @abstractmethod
    def state(self) -> State:
        """Return a fresh state representing the empty set."""

    def value(self, subset: Iterable[int]) -> float:
        """Evaluate ``f(subset)``."""
        state = self.state()
        for e in subset:
            state.add(e)
        return float(state.value)

    def multilinear(self, x: np.ndarray, samples: int = 200,
                    rng: np.random.Generator | None = None) -> float:
        """Estimate ``F(x) = E f(R)`` where ``e`` joins ``R`` w.p. ``x[e]``.

        This default is a Monte-Carlo estimate; subclasses with a closed form
        override it and ignore ``samples`` and ``rng``.
        """
        rng = rng or np.random.default_rng(0)
        draws = rng.random((samples, self.n)) < x
        return float(np.mean([self.value(np.flatnonzero(row)) for row in draws]))


class _CoverageState(State):
    def __init__(self, objective: "Coverage") -> None:
        super().__init__(objective)
        self.uncovered = objective.weights.copy()

    def _gain(self, e: int) -> float:
        return float(self.uncovered @ self.objective.incidence[e])

    def _update(self, e: int) -> None:
        self.uncovered[self.objective.incidence[e]] = 0.0


class Coverage(Objective):
    """Weighted coverage: total weight of items hit by the chosen sets.

    ``incidence[e, u]`` is true when set ``e`` contains item ``u``.
    """

    def __init__(self, incidence: np.ndarray, weights: np.ndarray | None = None) -> None:
        super().__init__(incidence.shape[0])
        self.incidence = np.asarray(incidence, dtype=bool)
        m = incidence.shape[1]
        self.weights = np.ones(m) if weights is None else np.asarray(weights, float)
        if np.any(self.weights < 0):
            raise ValueError("coverage weights must be non-negative")

    def state(self) -> State:
        return _CoverageState(self)

    def multilinear(self, x: np.ndarray, samples: int = 0,
                    rng: np.random.Generator | None = None) -> float:
        miss = np.prod(np.where(self.incidence, 1.0 - x[:, None], 1.0), axis=0)
        return float(self.weights @ (1.0 - miss))


class _FacilityState(State):
    def __init__(self, objective: "FacilityLocation") -> None:
        super().__init__(objective)
        self.best = np.zeros(objective.similarity.shape[0])

    def _gain(self, e: int) -> float:
        column = self.objective.similarity[:, e]
        return float(np.maximum(column - self.best, 0.0).sum())

    def _update(self, e: int) -> None:
        np.maximum(self.best, self.objective.similarity[:, e], out=self.best)


class FacilityLocation(Objective):
    """``f(S) = sum_i max_{j in S} sim[i, j]`` with non-negative similarities."""

    def __init__(self, similarity: np.ndarray) -> None:
        super().__init__(similarity.shape[1])
        if np.any(similarity < 0):
            raise ValueError("similarities must be non-negative")
        self.similarity = np.asarray(similarity, float)

    def state(self) -> State:
        return _FacilityState(self)

    def multilinear(self, x: np.ndarray, samples: int = 0,
                    rng: np.random.Generator | None = None) -> float:
        # A client is served by its k-th best facility exactly when that
        # facility is open and all better ones are closed.
        order = np.argsort(-self.similarity, axis=1, kind="stable")
        sims = np.take_along_axis(self.similarity, order, axis=1)
        p = x[order]
        closed = np.cumprod(1.0 - p, axis=1)
        before = np.hstack([np.ones((len(p), 1)), closed[:, :-1]])
        return float(np.sum(sims * p * before))


class _CutState(State):
    def __init__(self, objective: "GraphCut") -> None:
        super().__init__(objective)
        self.to_selected = np.zeros(objective.n)

    def _gain(self, e: int) -> float:
        return float(self.objective.degree[e] - 2.0 * self.to_selected[e])

    def _update(self, e: int) -> None:
        self.to_selected += self.objective.weights[e]


class GraphCut(Objective):
    """Undirected cut weight ``f(S) = w(S, V - S)``: submodular, not monotone."""

    monotone = False

    def __init__(self, weights: np.ndarray) -> None:
        super().__init__(weights.shape[0])
        if not np.allclose(weights, weights.T) or np.any(weights < 0):
            raise ValueError("weights must be symmetric and non-negative")
        self.weights = np.array(weights, float)
        np.fill_diagonal(self.weights, 0.0)
        self.degree = self.weights.sum(axis=1)

    def state(self) -> State:
        return _CutState(self)

    def multilinear(self, x: np.ndarray, samples: int = 0,
                    rng: np.random.Generator | None = None) -> float:
        return float(x @ self.weights @ (1.0 - x))


class _LogDetState(State):
    def __init__(self, objective: "LogDeterminant") -> None:
        super().__init__(objective)
        self.residual = np.diag(objective.matrix).copy()
        self.rows = np.zeros((0, objective.n))

    def _gain(self, e: int) -> float:
        return float(np.log(self.residual[e]))

    def _update(self, e: int) -> None:
        # One step of pivoted Cholesky: residual[j] is the Schur complement of j.
        cross = self.objective.matrix[e] - self.rows[:, e] @ self.rows
        row = cross / np.sqrt(self.residual[e])
        self.rows = np.vstack([self.rows, row])
        self.residual = self.residual - row**2


class LogDeterminant(Objective):
    """Gaussian information gain ``f(S) = log det(I + K_SS / noise)``.

    For a positive semi-definite kernel ``K`` this is monotone submodular and
    equals twice the mutual information between the sensors in ``S`` and the
    latent field.
    """

    def __init__(self, kernel: np.ndarray, noise: float = 1.0) -> None:
        super().__init__(kernel.shape[0])
        if noise <= 0:
            raise ValueError("noise must be positive")
        self.matrix = np.eye(self.n) + np.asarray(kernel, float) / noise

    def state(self) -> State:
        return _LogDetState(self)


def random_coverage(n: int, items: int, density: float, seed: int = 0) -> Coverage:
    """Random weighted coverage instance with heterogeneous set sizes."""
    rng = np.random.default_rng(seed)
    scale = rng.pareto(2.0, size=n) + 0.3
    incidence = rng.random((n, items)) < np.clip(density * scale, 0, 0.9)[:, None]
    return Coverage(incidence, rng.integers(1, 10, size=items).astype(float))


def rbf_similarity(points: np.ndarray, bandwidth: float) -> np.ndarray:
    """Gaussian similarity matrix between the rows of ``points``."""
    sq = np.sum((points[:, None, :] - points[None, :, :]) ** 2, axis=2)
    return np.exp(-sq / (2.0 * bandwidth**2))


def random_graph_cut(n: int, p: float, seed: int = 0) -> GraphCut:
    """Erdos-Renyi graph with uniform random edge weights."""
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.random((n, n)) * (rng.random((n, n)) < p), 1)
    return GraphCut(upper + upper.T)
