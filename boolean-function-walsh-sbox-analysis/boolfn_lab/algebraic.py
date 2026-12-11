"""Algebraic immunity: resistance to algebraic attacks via low-degree annihilators."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .gf import gf2_nullspace_vector, gf2_rank
from .transforms import num_vars


def _monomials(n: int, d: int) -> list[int]:
    """Monomials (as bitmasks of variables) of degree exactly d."""
    return [sum(1 << i for i in c) for c in combinations(range(n), d)]


def _monomial_columns(n: int, max_deg: int, points: np.ndarray):
    """For each monomial of degree <= max_deg, bit-pack its values on ``points``."""
    monos: list[int] = []
    cols: list[int] = []
    for d in range(max_deg + 1):
        for m in _monomials(n, d):
            vals = (points & m) == m
            packed = 0
            for j in np.nonzero(vals)[0]:
                packed |= 1 << int(j)
            monos.append(m)
            cols.append(packed)
    return monos, cols


def has_annihilator(tt: np.ndarray, d: int) -> bool:
    """True iff some nonzero g of degree <= d satisfies f*g = 0.

    g annihilates f iff g vanishes on supp(f). The monomial evaluation vectors
    restricted to supp(f) are linearly dependent exactly when such a g exists.
    """
    n = num_vars(tt)
    support = np.nonzero(tt)[0]
    if len(support) == 0:
        return True
    _, cols = _monomial_columns(n, d, support)
    return gf2_rank(cols) < len(cols)


def find_annihilator(tt: np.ndarray, d: int) -> np.ndarray | None:
    """Return the truth table of a nonzero annihilator of f of degree <= d, or None."""
    n = num_vars(tt)
    support = np.nonzero(tt)[0]
    monos, cols = _monomial_columns(n, d, support)
    sel = gf2_nullspace_vector(cols)
    if sel is None:
        return None
    pts = np.arange(1 << n)
    g = np.zeros(1 << n, dtype=np.uint8)
    for j in sel:
        g ^= ((pts & monos[j]) == monos[j]).astype(np.uint8)
    return g


def algebraic_immunity(tt: np.ndarray) -> int:
    """AI(f) = min deg of a nonzero annihilator of f or of f + 1 (<= ceil(n/2))."""
    tt = np.asarray(tt, dtype=np.uint8)
    n = num_vars(tt)
    comp = 1 - tt
    for d in range(0, n + 1):
        if has_annihilator(tt, d) or has_annihilator(comp, d):
            return d
    return n  # pragma: no cover - unreachable, degree n always works
