"""Ant System, MAX-MIN Ant System and Ant Colony System for the TSP."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .local_search import tsp_local_search
from .problems import TSPInstance


@dataclass
class ACOConfig:
    n_ants: int = 20
    alpha: float = 1.0
    beta: float = 3.0
    rho: float = 0.1          # evaporation rate
    q0: float = 0.9           # ACS exploitation probability
    xi: float = 0.1           # ACS local pheromone decay
    p_best: float = 0.05      # MMAS convergence parameter for tau_min
    use_local_search: bool = False
    seed: int = 0


@dataclass
class ACOResult:
    best_tour: np.ndarray
    best_length: float
    history: list[float] = field(default_factory=list)  # best-so-far per iteration


class _BaseACO:
    """Shared tour-construction loop; subclasses define the pheromone policy."""

    name = "base"

    def __init__(self, inst: TSPInstance, config: ACOConfig | None = None) -> None:
        self.inst = inst
        self.cfg = config or ACOConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        n = inst.n
        self.eta = 1.0 / (inst.dist + np.eye(n) + 1e-12)
        nn_len = inst.tour_length(inst.nearest_neighbour_tour())
        self.nn_len = nn_len
        self.tau0 = self._initial_tau(nn_len)
        self.tau = np.full((n, n), self.tau0)

    def _initial_tau(self, nn_len: float) -> float:
        return self.cfg.n_ants / nn_len

    # -- construction ---------------------------------------------------
    def _weights(self, cur: int, cand: np.ndarray) -> np.ndarray:
        return (self.tau[cur, cand] ** self.cfg.alpha) * (self.eta[cur, cand] ** self.cfg.beta)

    def _step(self, cur: int, cand: np.ndarray) -> int:
        w = self._weights(cur, cand)
        return int(cand[self.rng.choice(len(cand), p=w / w.sum())])

    def _construct(self) -> np.ndarray:
        n = self.inst.n
        start = int(self.rng.integers(n))
        tour = [start]
        unvisited = np.ones(n, dtype=bool)
        unvisited[start] = False
        for _ in range(n - 1):
            cand = np.flatnonzero(unvisited)
            nxt = self._step(tour[-1], cand)
            self._after_step(tour[-1], nxt)
            tour.append(nxt)
            unvisited[nxt] = False
        self._after_step(tour[-1], tour[0])
        return np.array(tour)

    def _after_step(self, i: int, j: int) -> None:
        """Hook for ACS local pheromone update."""

    # -- pheromone ------------------------------------------------------
    def _deposit(self, tour: np.ndarray, amount: float) -> None:
        a, b = tour, np.roll(tour, -1)
        self.tau[a, b] += amount
        self.tau[b, a] += amount

    def _update(self, tours: list[np.ndarray], lengths: list[float],
                best_tour: np.ndarray, best_len: float) -> None:
        raise NotImplementedError

    # -- driver ---------------------------------------------------------
    def run(self, iterations: int = 100) -> ACOResult:
        best_tour, best_len = self.inst.nearest_neighbour_tour(), np.inf
        best_len = self.inst.tour_length(best_tour)
        hist: list[float] = []
        for _ in range(iterations):
            tours, lengths = [], []
            for _ant in range(self.cfg.n_ants):
                t = self._construct()
                if self.cfg.use_local_search:
                    t = tsp_local_search(self.inst, t)
                tours.append(t)
                lengths.append(self.inst.tour_length(t))
            k = int(np.argmin(lengths))
            if lengths[k] < best_len - 1e-12:
                best_tour, best_len = tours[k].copy(), lengths[k]
            self._update(tours, lengths, best_tour, best_len)
            hist.append(best_len)
        return ACOResult(best_tour, best_len, hist)


class AntSystem(_BaseACO):
    """Dorigo's original Ant System: every ant deposits Q/L on its tour."""

    name = "AS"

    def _update(self, tours, lengths, best_tour, best_len):
        self.tau *= 1.0 - self.cfg.rho
        for t, L in zip(tours, lengths):
            self._deposit(t, 1.0 / L)


class MaxMinAntSystem(_BaseACO):
    """MMAS: single-ant deposit with pheromone bounds [tau_min, tau_max]."""

    name = "MMAS"

    def _initial_tau(self, nn_len: float) -> float:
        return 1.0 / (self.cfg.rho * nn_len)  # optimistic start at tau_max

    def bounds(self, best_len: float) -> tuple[float, float]:
        n = self.inst.n
        tau_max = 1.0 / (self.cfg.rho * best_len)
        root = self.cfg.p_best ** (1.0 / n)
        avg = n / 2.0
        tau_min = min(tau_max * (1.0 - root) / ((avg - 1.0) * root), tau_max)
        return tau_min, tau_max

    def _update(self, tours, lengths, best_tour, best_len):
        self.tau *= 1.0 - self.cfg.rho
        k = int(np.argmin(lengths))
        self._it = getattr(self, "_it", 0) + 1
        # Alternate iteration-best and global-best deposits for diversification.
        if self._it % 5 == 0:
            self._deposit(best_tour, 1.0 / best_len)
        else:
            self._deposit(tours[k], 1.0 / lengths[k])
        lo, hi = self.bounds(best_len)
        np.clip(self.tau, lo, hi, out=self.tau)


class AntColonySystem(_BaseACO):
    """ACS: pseudo-random proportional rule, local and global-best-only updates."""

    name = "ACS"

    def _initial_tau(self, nn_len: float) -> float:
        return 1.0 / (self.inst.n * nn_len)

    def _step(self, cur: int, cand: np.ndarray) -> int:
        if self.rng.random() < self.cfg.q0:
            return int(cand[np.argmax(self._weights(cur, cand))])
        return super()._step(cur, cand)

    def _after_step(self, i: int, j: int) -> None:
        xi = self.cfg.xi
        v = (1 - xi) * self.tau[i, j] + xi * self.tau0
        self.tau[i, j] = self.tau[j, i] = v

    def _update(self, tours, lengths, best_tour, best_len):
        rho = self.cfg.rho
        a, b = best_tour, np.roll(best_tour, -1)
        new = (1 - rho) * self.tau[a, b] + rho / best_len
        self.tau[a, b] = new
        self.tau[b, a] = new


ALGORITHMS = {"AS": AntSystem, "MMAS": MaxMinAntSystem, "ACS": AntColonySystem}
