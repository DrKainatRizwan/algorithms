"""Sparse multivariate polynomials over the rationals, plus a small parser."""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Iterable, Mapping, Sequence

from .monomials import Monomial, get_order, mono_mul


class Poly:
    """Sparse polynomial: dict from exponent tuple to non-zero Fraction coefficient."""

    __slots__ = ("terms", "nvars", "order")

    def __init__(self, terms: Mapping[Monomial, Fraction | int], nvars: int, order: str = "grevlex"):
        self.nvars = nvars
        self.order = order
        self.terms: dict[Monomial, Fraction] = {}
        for m, c in terms.items():
            c = Fraction(c)
            if c != 0:
                self.terms[tuple(m)] = c

    # constructors
    @classmethod
    def constant(cls, c: Fraction | int, nvars: int, order: str = "grevlex") -> "Poly":
        return cls({(0,) * nvars: Fraction(c)}, nvars, order)

    @classmethod
    def variable(cls, i: int, nvars: int, order: str = "grevlex") -> "Poly":
        e = [0] * nvars
        e[i] = 1
        return cls({tuple(e): Fraction(1)}, nvars, order)

    def with_order(self, order: str) -> "Poly":
        """Same polynomial viewed under another monomial order."""
        return Poly(self.terms, self.nvars, order)

    # basic queries
    def is_zero(self) -> bool:
        return not self.terms

    def is_constant(self) -> bool:
        return all(sum(m) == 0 for m in self.terms)

    def sorted_monomials(self) -> list[Monomial]:
        """Monomials in decreasing order."""
        return sorted(self.terms, key=get_order(self.order), reverse=True)

    def lm(self) -> Monomial:
        """Leading monomial."""
        if not self.terms:
            raise ValueError("zero polynomial has no leading monomial")
        return max(self.terms, key=get_order(self.order))

    def lc(self) -> Fraction:
        return self.terms[self.lm()]

    def total_degree(self) -> int:
        return max((sum(m) for m in self.terms), default=-1)

    def monic(self) -> "Poly":
        if not self.terms:
            return self
        c = self.lc()
        return Poly({m: v / c for m, v in self.terms.items()}, self.nvars, self.order)

    def variables_used(self) -> set[int]:
        return {i for m in self.terms for i, e in enumerate(m) if e}

    # arithmetic
    def _coerce(self, other) -> "Poly":
        if isinstance(other, Poly):
            return other
        return Poly.constant(other, self.nvars, self.order)

    def __add__(self, other) -> "Poly":
        other = self._coerce(other)
        t = dict(self.terms)
        for m, c in other.terms.items():
            t[m] = t.get(m, Fraction(0)) + c
        return Poly(t, self.nvars, self.order)

    __radd__ = __add__

    def __neg__(self) -> "Poly":
        return Poly({m: -c for m, c in self.terms.items()}, self.nvars, self.order)

    def __sub__(self, other) -> "Poly":
        return self + (-self._coerce(other))

    def __rsub__(self, other) -> "Poly":
        return self._coerce(other) - self

    def __mul__(self, other) -> "Poly":
        other = self._coerce(other)
        t: dict[Monomial, Fraction] = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                m = mono_mul(m1, m2)
                t[m] = t.get(m, Fraction(0)) + c1 * c2
        return Poly(t, self.nvars, self.order)

    __rmul__ = __mul__

    def __pow__(self, n: int) -> "Poly":
        if n < 0:
            raise ValueError("negative exponent")
        result = Poly.constant(1, self.nvars, self.order)
        base = self
        while n:
            if n & 1:
                result = result * base
            base = base * base
            n >>= 1
        return result

    def mul_term(self, m: Monomial, c: Fraction) -> "Poly":
        """Multiply by the term c * x^m."""
        return Poly({mono_mul(k, m): v * c for k, v in self.terms.items()}, self.nvars, self.order)

    def __eq__(self, other) -> bool:
        if isinstance(other, (int, Fraction)):
            other = Poly.constant(other, self.nvars, self.order)
        return isinstance(other, Poly) and self.terms == other.terms

    def __hash__(self) -> int:
        return hash(frozenset(self.terms.items()))

    # evaluation / substitution
    def evaluate(self, point: Sequence[complex | float | Fraction]):
        """Evaluate at a point (floats, complex numbers or Fractions)."""
        total = 0
        for m, c in self.terms.items():
            term = c
            for x, e in zip(point, m):
                if e:
                    term = term * x ** e
            total = total + term
        return total

    def substitute(self, idx: int, value) -> "Poly | dict":
        """Substitute a number for variable ``idx``; returns coefficient dict keyed by monomial.

        The result is a plain dict {monomial: coefficient} with exponent ``idx`` set to 0,
        suitable for numeric (complex) back-substitution.
        """
        out: dict[Monomial, complex] = {}
        for m, c in self.terms.items():
            e = m[idx]
            nm = m[:idx] + (0,) + m[idx + 1:]
            out[nm] = out.get(nm, 0) + complex(c) * value ** e
        return out

    def __repr__(self) -> str:
        return self.to_string()

    def to_string(self, names: Sequence[str] | None = None) -> str:
        names = list(names) if names else [f"x{i}" for i in range(self.nvars)]
        if not self.terms:
            return "0"
        parts = []
        for m in self.sorted_monomials():
            c = self.terms[m]
            fac = [n if e == 1 else f"{n}^{e}" for n, e in zip(names, m) if e]
            mag = abs(c)
            if not fac:
                body = str(mag)
            else:
                body = ("" if mag == 1 else f"{mag}*") + "*".join(fac)
            parts.append(("-" if c < 0 else "+", body))
        s = ("-" if parts[0][0] == "-" else "") + parts[0][1]
        for sign, body in parts[1:]:
            s += f" {sign} {body}"
        return s


_TOKEN = re.compile(r"\s*(\d+/\d+|\d+|[A-Za-z_]\w*|[-+*^()])")


def parse(text: str, names: Sequence[str], order: str = "grevlex") -> Poly:
    """Parse an expression such as ``"x^2*y - 3*z + 1/2"`` into a :class:`Poly`."""
    n = len(names)
    index = {nm: i for i, nm in enumerate(names)}
    tokens: list[str] = []
    pos = 0
    text = text.strip()
    while pos < len(text):
        mt = _TOKEN.match(text, pos)
        if not mt:
            raise ValueError(f"bad character at position {pos} in {text!r}")
        tokens.append(mt.group(1))
        pos = mt.end()
        while pos < len(text) and text[pos].isspace():
            pos += 1
    p = 0

    def peek():
        return tokens[p] if p < len(tokens) else None

    def eat():
        nonlocal p
        t = tokens[p]
        p += 1
        return t

    def expr() -> Poly:
        v = term()
        while peek() in ("+", "-"):
            op = eat()
            r = term()
            v = v + r if op == "+" else v - r
        return v

    def term() -> Poly:
        v = unary()
        while peek() == "*":
            eat()
            v = v * unary()
        return v

    def unary() -> Poly:
        if peek() == "-":
            eat()
            return -unary()
        if peek() == "+":
            eat()
            return unary()
        return power()

    def power() -> Poly:
        b = atom()
        if peek() == "^":
            eat()
            e = eat() if peek() is not None else ""
            if not e.isdigit():
                raise ValueError("exponent must be a non-negative integer")
            b = b ** int(e)
        return b

    def atom() -> Poly:
        t = peek()
        if t is None:
            raise ValueError("unexpected end of expression")
        eat()
        if t == "(":
            v = expr()
            if peek() != ")":
                raise ValueError("missing ')'")
            eat()
            return v
        if t[0].isdigit():
            return Poly.constant(Fraction(t), n, order)
        if t in index:
            return Poly.variable(index[t], n, order)
        raise ValueError(f"unknown token {t!r}")

    result = expr()
    if p != len(tokens):
        raise ValueError(f"trailing tokens in {text!r}")
    return result


def parse_many(texts: Iterable[str], names: Sequence[str], order: str = "grevlex") -> list[Poly]:
    """Parse several expressions."""
    return [parse(t, names, order) for t in texts]
