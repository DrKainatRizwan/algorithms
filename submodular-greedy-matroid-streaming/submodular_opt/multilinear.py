"""Continuous greedy on the multilinear extension, and pipage rounding."""

from __future__ import annotations

import numpy as np

from .constraints import Matroid, PartitionMatroid
from .objectives import Objective

FRAC = 1e-9


def gradient(f: Objective, x: np.ndarray, samples: int = 100,
             rng: np.random.Generator | None = None) -> np.ndarray:
    """Partial derivatives ``F(x | x_e=1) - F(x | x_e=0)`` of the extension.

    Exact for objectives with a closed-form extension.  Otherwise both terms
    share random draws (common random numbers) to reduce variance.
    """
    rng = rng or np.random.default_rng(0)
    seed = int(rng.integers(2**32))
    grad = np.empty(f.n)
    for e in range(f.n):
        hi, lo = x.copy(), x.copy()
        hi[e], lo[e] = 1.0, 0.0
        grad[e] = (f.multilinear(hi, samples, np.random.default_rng(seed))
                   - f.multilinear(lo, samples, np.random.default_rng(seed)))
    return grad


def continuous_greedy(f: Objective, matroid: Matroid, steps: int = 20,
                      samples: int = 100, seed: int = 0) -> np.ndarray:
    """Vondrak's continuous greedy over the matroid polytope.

    Starting at zero, repeatedly move by ``1/steps`` towards the basis that
    maximises the current gradient.  The end point is a convex combination of
    bases with ``F(x) >= (1 - 1/e - o(1)) OPT`` for monotone ``f``.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    rng = np.random.default_rng(seed)
    x = np.zeros(f.n)
    for _ in range(steps):
        basis = matroid.max_weight_basis(gradient(f, x, samples, rng))
        x[basis] += 1.0 / steps
    return np.clip(x, 0.0, 1.0)


def pipage_round(f: Objective, matroid: PartitionMatroid, x: np.ndarray,
                 samples: int = 200, seed: int = 0) -> list[int]:
    """Round a fractional point of a partition matroid polytope to a set.

    ``F`` is convex along ``e_i - e_j``, so for two fractional coordinates of
    one block, one of the two extreme moves does not decrease ``F``.  Each move
    makes at least one coordinate integral.  A lone fractional coordinate
    (non-integral block mass) is rounded up, which fits the integer capacity.
    With an exact extension and monotone ``f`` the output value is at least
    ``F(x)``.
    """
    x = x.copy()

    def value(point: np.ndarray) -> float:
        return f.multilinear(point, samples, np.random.default_rng(seed))

    for block in range(len(matroid.capacity)):
        members = np.flatnonzero(matroid.blocks == block)
        while True:
            frac = [e for e in members if FRAC < x[e] < 1 - FRAC]
            if len(frac) < 2:
                break
            i, j = frac[0], frac[1]
            moves = []
            for src, dst in ((i, j), (j, i)):
                shift = min(x[src], 1.0 - x[dst])
                point = x.copy()
                point[src] -= shift
                point[dst] += shift
                moves.append(point)
            x = max(moves, key=value)
        for e in members:
            if FRAC < x[e] < 1 - FRAC:
                x[e] = 1.0 if f.monotone else float(value(_with(x, e, 1.0))
                                                    >= value(_with(x, e, 0.0)))
    return [int(e) for e in np.flatnonzero(x > 0.5)]


def _with(x: np.ndarray, e: int, v: float) -> np.ndarray:
    point = x.copy()
    point[e] = v
    return point
