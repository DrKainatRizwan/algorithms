"""Multivariate division with remainder."""
from __future__ import annotations

from fractions import Fraction
from typing import Sequence

from .monomials import mono_div, mono_divides
from .polynomial import Poly


def divide(f: Poly, divisors: Sequence[Poly]) -> tuple[list[Poly], Poly]:
    """Divide ``f`` by an ordered list of polynomials.

    Returns ``(quotients, remainder)`` with ``f = sum(q_i * g_i) + r`` and no term of
    ``r`` divisible by any leading monomial of the divisors.
    """
    order = f.order
    qs = [Poly({}, f.nvars, order) for _ in divisors]
    r = Poly({}, f.nvars, order)
    lms = [g.lm() if not g.is_zero() else None for g in divisors]
    p = f
    while not p.is_zero():
        lm = p.lm()
        lc = p.terms[lm]
        for i, g in enumerate(divisors):
            if lms[i] is not None and mono_divides(lms[i], lm):
                m = mono_div(lm, lms[i])
                c = lc / g.terms[lms[i]]
                qs[i] = qs[i] + Poly({m: c}, f.nvars, order)
                p = p - g.mul_term(m, c)
                break
        else:
            term = Poly({lm: lc}, f.nvars, order)
            r = r + term
            p = p - term
    return qs, r


def reduce_poly(f: Poly, basis: Sequence[Poly]) -> Poly:
    """Remainder of ``f`` modulo ``basis`` (normal form when basis is Groebner)."""
    return divide(f, basis)[1]


def s_polynomial(f: Poly, g: Poly) -> Poly:
    """S-polynomial of two non-zero polynomials."""
    from .monomials import mono_lcm

    lf, lg = f.lm(), g.lm()
    l = mono_lcm(lf, lg)
    a = f.mul_term(mono_div(l, lf), Fraction(1) / f.terms[lf])
    b = g.mul_term(mono_div(l, lg), Fraction(1) / g.terms[lg])
    return a - b
