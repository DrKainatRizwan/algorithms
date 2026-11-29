"""NSGA-II (Deb et al., 2002): elitist non-dominated sorting GA with crowding distance."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .hypervolume import hypervolume
from .operators import polynomial_mutation, sbx_crossover
from .pareto import crowding_distance, fast_non_dominated_sort, non_dominated_mask
from .problems import Problem


@dataclass
class Result:
    """Final population and a per-generation hypervolume history."""

    x: np.ndarray
    f: np.ndarray
    history: list[float] = field(default_factory=list)

    def front(self) -> np.ndarray:
        """Non-dominated objective vectors of the final population."""
        return self.f[non_dominated_mask(self.f)]


def _rank_and_crowd(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rank = np.empty(len(f), dtype=int)
    crowd = np.empty(len(f))
    for r, idx in enumerate(fast_non_dominated_sort(f)):
        rank[idx] = r
        crowd[idx] = crowding_distance(f[idx])
    return rank, crowd


def _tournament(rank: np.ndarray, crowd: np.ndarray, n: int, rng: np.random.Generator
                ) -> np.ndarray:
    a = rng.integers(0, len(rank), n)
    b = rng.integers(0, len(rank), n)
    a_wins = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] >= crowd[b]))
    return np.where(a_wins, a, b)


def nsga2(problem: Problem, pop_size: int = 100, generations: int = 100, seed: int = 0,
          ref_point: np.ndarray | None = None) -> Result:
    """Run NSGA-II. If ``ref_point`` is given, record hypervolume each generation."""
    rng = np.random.default_rng(seed)
    pop_size += pop_size % 2
    lo, hi = problem.lower, problem.upper
    x = lo + rng.random((pop_size, problem.n_var)) * (hi - lo)
    f = problem.evaluate(x)
    hist: list[float] = []
    for _ in range(generations):
        rank, crowd = _rank_and_crowd(f)
        pa = x[_tournament(rank, crowd, pop_size // 2, rng)]
        pb = x[_tournament(rank, crowd, pop_size // 2, rng)]
        c1, c2 = sbx_crossover(pa, pb, lo, hi, rng)
        child = polynomial_mutation(np.vstack([c1, c2]), lo, hi, rng)
        cf = problem.evaluate(child)
        ax, af = np.vstack([x, child]), np.vstack([f, cf])
        keep: list[int] = []
        for idx in fast_non_dominated_sort(af):
            if len(keep) + len(idx) <= pop_size:
                keep.extend(idx.tolist())
            else:
                cd = crowding_distance(af[idx])
                need = pop_size - len(keep)
                keep.extend(idx[np.argsort(-cd, kind="stable")[:need]].tolist())
                break
        x, f = ax[keep], af[keep]
        if ref_point is not None:
            hist.append(hypervolume(f[non_dominated_mask(f)], ref_point))
    return Result(x, f, hist)
