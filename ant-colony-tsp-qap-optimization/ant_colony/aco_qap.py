"""MAX-MIN Ant System for the quadratic assignment problem."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .local_search import qap_swap_search
from .problems import QAPInstance


@dataclass
class QAPResult:
    best_perm: np.ndarray
    best_cost: float
    history: list[float] = field(default_factory=list)


class QAPMaxMinAntSystem:
    """Pheromone tau[i, j] encodes the desirability of placing facility i at location j."""

    def __init__(self, inst: QAPInstance, n_ants: int = 10, alpha: float = 1.0,
                 rho: float = 0.2, p_best: float = 0.05, local_search: bool = True,
                 seed: int = 0) -> None:
        self.inst, self.n_ants, self.alpha, self.rho = inst, n_ants, alpha, rho
        self.p_best, self.local_search = p_best, local_search
        self.rng = np.random.default_rng(seed)
        n = inst.n
        # Heuristic: busy facilities prefer central locations.
        flow_w = inst.flow.sum(1) + inst.flow.sum(0) + 1.0
        dist_w = inst.dist.sum(1) + inst.dist.sum(0) + 1.0
        self.eta = 1.0 / np.outer(flow_w, dist_w) * flow_w.mean() * dist_w.mean()
        self.eta = self.eta ** 0.5
        ref = inst.cost(self.rng.permutation(n))
        self.tau = np.full((n, n), 1.0 / (rho * ref))

    def _construct(self) -> np.ndarray:
        n = self.inst.n
        perm = np.empty(n, dtype=int)
        free = np.ones(n, dtype=bool)
        for fac in self.rng.permutation(n):
            cand = np.flatnonzero(free)
            w = (self.tau[fac, cand] ** self.alpha) * self.eta[fac, cand]
            loc = int(cand[self.rng.choice(len(cand), p=w / w.sum())])
            perm[fac] = loc
            free[loc] = False
        return perm

    def run(self, iterations: int = 50) -> QAPResult:
        n = self.inst.n
        best_perm, best_cost = None, np.inf
        hist: list[float] = []
        for it in range(1, iterations + 1):
            sols = []
            for _ in range(self.n_ants):
                p = self._construct()
                if self.local_search:
                    p = qap_swap_search(self.inst, p, self.rng)
                sols.append((self.inst.cost(p), p))
            c, p = min(sols, key=lambda x: x[0])
            if c < best_cost - 1e-12:
                best_cost, best_perm = c, p.copy()
            tau_max = 1.0 / (self.rho * best_cost) if best_cost > 0 else 1.0
            root = self.p_best ** (1.0 / n)
            tau_min = min(tau_max * (1 - root) / ((n / 2 - 1) * root), tau_max)
            self.tau *= 1 - self.rho
            dep_perm, dep_cost = (best_perm, best_cost) if it % 4 == 0 else (p, c)
            self.tau[np.arange(n), dep_perm] += 1.0 / max(dep_cost, 1e-12)
            np.clip(self.tau, tau_min, tau_max, out=self.tau)
            hist.append(best_cost)
        return QAPResult(best_perm, best_cost, hist)


def random_search_qap(inst: QAPInstance, samples: int, seed: int = 0) -> float:
    """Baseline: best cost over uniformly random permutations."""
    rng = np.random.default_rng(seed)
    return min(inst.cost(rng.permutation(inst.n)) for _ in range(samples))
