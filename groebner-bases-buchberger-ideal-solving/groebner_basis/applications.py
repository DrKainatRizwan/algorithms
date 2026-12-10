"""Applications: ideal membership, elimination, quotient dimension, solving, colouring."""
from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np

from .buchberger import groebner_basis
from .division import reduce_poly
from .monomials import Monomial, get_order, mono_divides
from .polynomial import Poly, parse


def ideal_membership(f: Poly, generators: Sequence[Poly], order: str = "grevlex") -> bool:
    """Decide ``f in <generators>`` via the normal form modulo a Groebner basis."""
    gb = groebner_basis(generators, order)
    return reduce_poly(f.with_order(order), gb).is_zero()


def ideals_equal(a: Sequence[Poly], b: Sequence[Poly], order: str = "grevlex") -> bool:
    """Two ideals are equal iff their reduced Groebner bases coincide."""
    ga = groebner_basis(a, order)
    gb = groebner_basis(b, order)
    return {hash(p) for p in ga} == {hash(p) for p in gb} and len(ga) == len(gb)


def is_inconsistent(generators: Sequence[Poly], order: str = "grevlex") -> bool:
    """True if the system has no solutions over the algebraic closure (basis is {1})."""
    gb = groebner_basis(generators, order)
    return len(gb) == 1 and gb[0].is_constant()


def elimination_ideal(generators: Sequence[Poly], eliminate: int) -> list[Poly]:
    """Basis of the ideal ∩ k[x_eliminate, ..., x_n] using lex order (first variables eliminated)."""
    gb = groebner_basis(generators, "lex")
    return [g for g in gb if all(i >= eliminate for i in g.variables_used())]


def standard_monomials(basis: Sequence[Poly], limit_degree: int | None = None) -> list[Monomial] | None:
    """Monomials not divisible by any leading monomial: a basis of k[x]/I.

    Returns ``None`` if the quotient is infinite dimensional.
    """
    n = basis[0].nvars
    lms = [g.lm() for g in basis]
    # zero-dimensional iff every variable has a pure power among the leading monomials
    bounds = []
    for i in range(n):
        pure = [m[i] for m in lms if m[i] > 0 and sum(m) == m[i]]
        if not pure:
            return None
        bounds.append(min(pure))
    result = []
    for m in itertools.product(*[range(b) for b in bounds]):
        if not any(mono_divides(l, m) for l in lms):
            result.append(m)
    return result


def quotient_dimension(generators: Sequence[Poly], order: str = "grevlex") -> int | None:
    """Number of solutions counted with multiplicity (``None`` if infinite)."""
    gb = groebner_basis(generators, order)
    if len(gb) == 1 and gb[0].is_constant():
        return 0
    sm = standard_monomials(gb)
    return None if sm is None else len(sm)


def _roots(coeffs: dict[Monomial, complex], idx: int) -> list[complex]:
    deg = max(m[idx] for m in coeffs)
    arr = np.zeros(deg + 1, dtype=complex)
    for m, c in coeffs.items():
        arr[deg - m[idx]] += c
    while len(arr) > 1 and abs(arr[0]) < 1e-12:
        arr = arr[1:]
    if len(arr) <= 1:
        return []
    # cluster repeated roots so multiplicities do not produce duplicates
    out: list[complex] = []
    for r in np.roots(arr):
        if not any(abs(r - s) < 1e-5 for s in out):
            out.append(complex(r))
    return out


def solve_system(generators: Sequence[Poly], tol: float = 1e-6) -> list[tuple[complex, ...]]:
    """Numerically solve a zero-dimensional polynomial system.

    Computes a lex Groebner basis and back-substitutes from the last variable.
    Returns the distinct complex solutions.
    """
    n = generators[0].nvars
    gb = groebner_basis(generators, "lex")
    if len(gb) == 1 and gb[0].is_constant():
        return []
    if standard_monomials(gb) is None:
        raise ValueError("system is not zero-dimensional")
    solutions: list[tuple[complex, ...]] = []

    def rec(k: int, partial: dict[int, complex]) -> None:
        if k < 0:
            pt = tuple(partial[i] for i in range(n))
            if all(abs(g.evaluate(pt)) < tol * max(1.0, max(abs(v) for v in pt) ** g.total_degree()) for g in gb):
                if not any(max(abs(a - b) for a, b in zip(pt, s)) < 1e-5 for s in solutions):
                    solutions.append(pt)
            return
        # polynomials that, after substituting known variables, only involve x_k
        cands = []
        for g in gb:
            c = {m: v for m, v in g.terms.items()}
            cc: dict[Monomial, complex] = {}
            for m, v in c.items():
                val = complex(v)
                nm = list(m)
                for i in range(k + 1, n):
                    val *= partial[i] ** m[i]
                    nm[i] = 0
                key = tuple(nm)
                cc[key] = cc.get(key, 0) + val
            cc = {m: v for m, v in cc.items() if abs(v) > 1e-12}
            if cc and all(m[i] == 0 for m in cc for i in range(n) if i != k) and max(m[k] for m in cc) > 0:
                cands.append(cc)
        if not cands:
            return
        best = min(cands, key=lambda cc: max(m[k] for m in cc))
        for r in _roots(best, k):
            partial[k] = r
            rec(k - 1, partial)
            del partial[k]

    rec(n - 1, {})
    return sorted(solutions, key=lambda s: [(round(z.real, 6), round(z.imag, 6)) for z in s])


def three_coloring_system(n: int, edges: Sequence[tuple[int, int]]) -> list[Poly]:
    """Polynomial encoding of graph 3-colourability over cube roots of unity.

    Each vertex satisfies ``x^3 - 1`` and each edge ``x^2 + xy + y^2`` (forces x != y).
    The graph is 3-colourable iff the ideal is not the whole ring.
    """
    names = [f"x{i}" for i in range(n)]
    polys = [parse(f"{v}^3 - 1", names) for v in names]
    for u, v in edges:
        polys.append(parse(f"{names[u]}^2 + {names[u]}*{names[v]} + {names[v]}^2", names))
    return polys


def is_three_colorable(n: int, edges: Sequence[tuple[int, int]]) -> bool:
    """Decide 3-colourability using a Groebner basis computation."""
    return not is_inconsistent(three_coloring_system(n, edges))
