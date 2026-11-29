"""MOEA/D (Zhang & Li, 2007) with Tchebycheff scalarisation and simplex-lattice weights."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .nsga2 import Result
from .hypervolume import hypervolume
from .operators import polynomial_mutation
from .pareto import non_dominated_mask
from .problems import Problem


def simplex_lattice(n_obj: int, divisions: int) -> np.ndarray:
    """All weight vectors with components in multiples of 1/divisions summing to one."""
    out = []
    for c in combinations(range(divisions + n_obj - 1), n_obj - 1):
        prev, parts = -1, []
        for ci in c:
            parts.append(ci - prev - 1)
            prev = ci
        parts.append(divisions + n_obj - 2 - prev)
        out.append(parts)
    return np.array(out, dtype=float) / divisions


def tchebycheff(f: np.ndarray, w: np.ndarray, z: np.ndarray) -> np.ndarray:
    """g(f | w, z) = max_i w_i |f_i - z_i| with zero weights floored for stability."""
    return np.max(np.maximum(w, 1e-6) * np.abs(f - z), axis=-1)


def moead(problem: Problem, divisions: int = 99, generations: int = 100, n_neighbors: int = 20,
          delta: float = 0.9, n_replace: int = 2, seed: int = 0,
          ref_point: np.ndarray | None = None) -> Result:
    """Decompose the problem into scalar subproblems solved cooperatively with neighbours."""
    rng = np.random.default_rng(seed)
    w = simplex_lattice(problem.n_obj, divisions)
    n = len(w)
    t = min(n_neighbors, n)
    dist = np.linalg.norm(w[:, None] - w[None], axis=2)
    nbr = np.argsort(dist, axis=1)[:, :t]
    lo, hi = problem.lower, problem.upper
    x = lo + rng.random((n, problem.n_var)) * (hi - lo)
    f = problem.evaluate(x)
    z = f.min(axis=0)
    hist: list[float] = []
    for _ in range(generations):
        for i in rng.permutation(n):
            pool = nbr[i] if rng.random() < delta else np.arange(n)
            a, b = rng.choice(pool, 2, replace=False)
            # differential-evolution style recombination followed by polynomial mutation
            cr, fs = 1.0, 0.5
            mask = rng.random(problem.n_var) < cr
            y = np.where(mask, x[i] + fs * (x[a] - x[b]), x[i])
            y = polynomial_mutation(np.clip(y, lo, hi)[None], lo, hi, rng)[0]
            fy = problem.evaluate(y[None])[0]
            z = np.minimum(z, fy)
            cand = rng.permutation(pool)
            better = tchebycheff(fy, w[cand], z) <= tchebycheff(f[cand], w[cand], z)
            sel = cand[better][:n_replace]
            x[sel], f[sel] = y, fy
        if ref_point is not None:
            hist.append(hypervolume(f[non_dominated_mask(f)], ref_point))
    return Result(x, f, hist)
