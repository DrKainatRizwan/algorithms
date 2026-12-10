"""Monomials as exponent tuples and admissible monomial orders."""
from __future__ import annotations

from typing import Callable

Monomial = tuple[int, ...]
OrderKey = Callable[[Monomial], tuple]


def lex_key(m: Monomial) -> tuple:
    """Lexicographic order: compare exponents left to right."""
    return m


def grlex_key(m: Monomial) -> tuple:
    """Graded lexicographic: total degree first, ties broken by lex."""
    return (sum(m), m)


def grevlex_key(m: Monomial) -> tuple:
    """Graded reverse lexicographic: total degree, then smaller last exponent wins."""
    return (sum(m), tuple(-e for e in reversed(m)))


ORDERS: dict[str, OrderKey] = {"lex": lex_key, "grlex": grlex_key, "grevlex": grevlex_key}


def get_order(name: str) -> OrderKey:
    """Return the key function for a named monomial order."""
    try:
        return ORDERS[name]
    except KeyError:
        raise ValueError(f"unknown monomial order {name!r}; choose from {sorted(ORDERS)}") from None


def mono_mul(a: Monomial, b: Monomial) -> Monomial:
    """Product of two monomials."""
    return tuple(x + y for x, y in zip(a, b))


def mono_divides(a: Monomial, b: Monomial) -> bool:
    """True if monomial ``a`` divides ``b``."""
    return all(x <= y for x, y in zip(a, b))


def mono_div(b: Monomial, a: Monomial) -> Monomial:
    """Quotient b / a; requires a | b."""
    return tuple(y - x for x, y in zip(a, b))


def mono_lcm(a: Monomial, b: Monomial) -> Monomial:
    """Least common multiple."""
    return tuple(max(x, y) for x, y in zip(a, b))


def mono_coprime(a: Monomial, b: Monomial) -> bool:
    """True if the monomials share no variable."""
    return all(x == 0 or y == 0 for x, y in zip(a, b))


def mono_degree(a: Monomial) -> int:
    """Total degree."""
    return sum(a)
