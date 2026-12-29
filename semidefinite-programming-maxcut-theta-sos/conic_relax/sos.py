"""Sum-of-squares certificates and Lasserre relaxations for polynomial optimisation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np

from .solver import Block, SDPProblem, solve_sdp

Exponent = tuple[int, ...]
Polynomial = dict[Exponent, float]
"""A polynomial as a map from exponent tuples to coefficients."""


@dataclass
class SOSResult:
    """Lower bound, pseudo-moment minimiser estimate and Gram matrices."""

    lower_bound: float
    minimizer: np.ndarray
    moment_rank: int
    grams: list[np.ndarray]
    status: str


def monomials(nvars: int, degree: int) -> list[Exponent]:
    """All exponents of total degree at most ``degree``, constant first."""
    exps = [e for e in product(range(degree + 1), repeat=nvars) if sum(e) <= degree]
    return sorted(exps, key=lambda e: (sum(e), tuple(-x for x in e)))


def evaluate(poly: Polynomial, point: np.ndarray) -> float:
    """Evaluate ``poly`` at ``point``."""
    return float(sum(c * np.prod(np.asarray(point, dtype=float) ** np.array(e))
                     for e, c in poly.items()))


def poly_degree(poly: Polynomial) -> int:
    """Total degree of a polynomial."""
    return max((sum(e) for e, c in poly.items() if c != 0), default=0)


def _add(*exps: Exponent) -> Exponent:
    return tuple(map(sum, zip(*exps)))


def _localizing_matrices(basis: list[Exponent],
                         g: Polynomial) -> dict[Exponent, np.ndarray]:
    """Matrices ``A_alpha`` with ``g * m^T Q m = sum_alpha <A_alpha, Q> x^alpha``."""
    n = len(basis)
    mats: dict[Exponent, np.ndarray] = defaultdict(lambda: np.zeros((n, n)))
    for i, u in enumerate(basis):
        for j, v in enumerate(basis):
            for e, c in g.items():
                mats[_add(u, v, e)][i, j] += c
    return dict(mats)


def minimize_polynomial(poly: Polynomial, nvars: int,
                        constraints: list[Polynomial] | None = None,
                        order: int | None = None, tol: float = 1e-8) -> SOSResult:
    """Largest ``gamma`` with ``poly - gamma = s0 + sum_k s_k g_k`` and ``s_k`` SOS.

    ``constraints`` lists polynomials ``g_k`` defining ``{x : g_k(x) >= 0}``.
    ``order`` is half the certificate degree; raising it tightens the bound.
    """
    constraints = constraints or []
    need = max((poly_degree(p) + 1) // 2 for p in [poly, *constraints])
    order = need if order is None else order
    if order < need:
        raise ValueError(f"order must be at least {need} for these polynomials")
    zero = (0,) * nvars
    multipliers: list[Polynomial] = [{zero: 1.0}, *constraints]
    bases = [monomials(nvars, order - (poly_degree(g) + 1) // 2) for g in multipliers]
    mats = [_localizing_matrices(basis, g) for basis, g in zip(bases, multipliers)]
    support = [e for e in monomials(nvars, 2 * order) if e != zero]
    b = np.array([poly.get(e, 0.0) for e in support])
    blocks = []
    for basis, table in zip(bases, mats):
        empty = np.zeros((len(basis), len(basis)))
        blocks.append(Block(table.get(zero, empty),
                            np.stack([table.get(e, empty) for e in support])))
    res = solve_sdp(SDPProblem(blocks, b), tol=tol)
    bound = poly.get(zero, 0.0) - res.primal_objective
    # The dual slack of block 0 is the moment matrix with moments -y.
    moments = {e: -res.y[k] for k, e in enumerate(support)}
    moments[zero] = 1.0
    first = [tuple(int(i == v) for i in range(nvars)) for v in range(nvars)]
    point = np.array([moments[e] for e in first])
    low = monomials(nvars, max(order - 1, 1))
    matrix = np.array([[moments.get(_add(u, v), 0.0) for v in low] for u in low])
    eig = np.linalg.eigvalsh(matrix)
    rank = int(np.sum(eig > 1e-4 * eig[-1]))
    return SOSResult(bound, point, rank, res.x, res.status)


def is_sos(poly: Polynomial, nvars: int, tol: float = 1e-6) -> tuple[bool, float]:
    """Decide whether ``poly`` is a sum of squares.

    Maximises ``t`` such that ``poly = m^T Q m`` with ``Q - t I`` PSD.  Returns
    the verdict and the margin ``t``; a negative margin means no Gram matrix exists.
    """
    degree = poly_degree(poly)
    if degree % 2:
        return False, -np.inf
    basis = monomials(nvars, degree // 2)
    zero = (0,) * nvars
    table = _localizing_matrices(basis, {zero: 1.0})
    support = sorted(table)
    a = np.stack([table[e] for e in support])
    traces = np.trace(a, axis1=1, axis2=2)
    # t = s - shift with s >= 0 keeps both the primal and the dual strictly feasible.
    shift = 1.0 + float(sum(abs(c) for c in poly.values()))
    b = np.array([poly.get(e, 0.0) for e in support]) + shift * traces
    size = len(basis)
    problem = SDPProblem([Block(np.zeros((size, size)), a),
                          Block(np.array([-1.0]), traces[:, None])], b)
    res = solve_sdp(problem, tol=1e-8)
    margin = float(res.x[1][0]) - shift
    return bool(res.status != "failed" and margin >= -tol), margin
