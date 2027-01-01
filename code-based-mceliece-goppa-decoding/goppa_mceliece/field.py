"""Arithmetic in GF(2^m) and in the polynomial ring GF(2^m)[x].

Field elements are integers whose bits are coefficients over GF(2).
Polynomials are ``numpy`` arrays of field elements, lowest degree first and
with no trailing zeros, so the zero polynomial is the empty array.
"""

from __future__ import annotations

import numpy as np

# Primitive polynomials, bit i being the coefficient of x^i.
PRIMITIVE_POLYNOMIALS: dict[int, int] = {
    2: 0x7, 3: 0xB, 4: 0x13, 5: 0x25, 6: 0x43, 7: 0x89, 8: 0x11D,
    9: 0x211, 10: 0x409, 11: 0x805, 12: 0x1053, 13: 0x201B, 14: 0x4443,
}


class GF2m:
    """The finite field with ``2**m`` elements, using log/antilog tables.

    ``log[0]`` is a sentinel large enough that any index involving it lands in
    the zero-filled tail of ``exp``; vectorised products therefore need no
    special case for zero.
    """

    def __init__(self, m: int) -> None:
        if m not in PRIMITIVE_POLYNOMIALS:
            raise ValueError(f"unsupported extension degree {m}")
        self.m = m
        self.order = 1 << m
        group = self.order - 1
        sentinel = 2 * group
        self.exp = np.zeros(2 * sentinel + 1, dtype=np.int64)
        self.log = np.full(self.order, sentinel, dtype=np.int64)
        value = 1
        for i in range(group):
            self.exp[i] = self.exp[i + group] = value
            self.log[value] = i
            value <<= 1
            if value & self.order:
                value ^= PRIMITIVE_POLYNOMIALS[m]

    def mul(self, a, b):
        """Product of scalars or (broadcastable) arrays of elements."""
        return self.exp[self.log[a] + self.log[b]]

    def inv(self, a):
        """Multiplicative inverse; raises on zero."""
        if np.any(np.asarray(a) == 0):
            raise ZeroDivisionError("zero has no inverse")
        return self.exp[(self.order - 1) - self.log[a]]

    def sqrt(self, a):
        """The unique square root (squaring is a field automorphism)."""
        a = np.asarray(a)
        group = self.order - 1
        half = (self.log[a] * (self.order // 2)) % group
        return np.where(a == 0, 0, self.exp[half])


def _trim(p: np.ndarray) -> np.ndarray:
    nonzero = np.flatnonzero(p)
    return p[: nonzero[-1] + 1] if nonzero.size else p[:0]


class PolyRing:
    """Univariate polynomials over a :class:`GF2m`."""

    def __init__(self, field: GF2m) -> None:
        self.field = field

    def poly(self, coefficients) -> np.ndarray:
        """Build a normalised polynomial from low-to-high coefficients."""
        return _trim(np.array(coefficients, dtype=np.int64))

    @staticmethod
    def degree(p: np.ndarray) -> int:
        """Degree, with the zero polynomial given degree -1."""
        return len(p) - 1

    def add(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Sum (equal to the difference in characteristic two)."""
        if len(a) < len(b):
            a, b = b, a
        out = a.copy()
        out[: len(b)] ^= b
        return _trim(out)

    def mul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Schoolbook product, vectorised over the second operand."""
        if not len(a) or not len(b):
            return a[:0]
        out = np.zeros(len(a) + len(b) - 1, dtype=np.int64)
        log_b = self.field.log[b]
        for i, coefficient in enumerate(a):
            out[i : i + len(b)] ^= self.field.exp[self.field.log[coefficient] + log_b]
        return _trim(out)

    def square(self, a: np.ndarray) -> np.ndarray:
        """Squaring is linear in characteristic two."""
        if not len(a):
            return a
        out = np.zeros(2 * len(a) - 1, dtype=np.int64)
        out[::2] = self.field.mul(a, a)
        return out

    def divmod(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Quotient and remainder of ``a`` divided by ``b``."""
        if not len(b):
            raise ZeroDivisionError("polynomial division by zero")
        rem = a.copy()
        db = len(b) - 1
        quotient = np.zeros(max(len(a) - db, 0), dtype=np.int64)
        lead_inv = self.field.inv(b[-1])
        log_b = self.field.log[b]
        for i in range(len(a) - 1, db - 1, -1):
            if rem[i]:
                factor = self.field.mul(rem[i], lead_inv)
                quotient[i - db] = factor
                rem[i - db : i + 1] ^= self.field.exp[self.field.log[factor] + log_b]
        return _trim(quotient), _trim(rem[:db])

    def mod(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Remainder of ``a`` modulo ``b``."""
        return self.divmod(a, b)[1]

    def gcd(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Monic greatest common divisor."""
        while len(b):
            a, b = b, self.mod(a, b)
        return self.field.mul(a, self.field.inv(a[-1])) if len(a) else a

    def partial_xgcd(
        self, g: np.ndarray, r: np.ndarray, stop_degree: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run Euclid on ``(g, r)`` until the remainder degree is small.

        Returns ``(a, b)`` with ``a = b * r (mod g)`` and
        ``deg a <= stop_degree``.
        """
        r0, r1 = g, self.mod(r, g)
        v0, v1 = self.poly([]), self.poly([1])
        while self.degree(r1) > stop_degree:
            q, rem = self.divmod(r0, r1)
            r0, r1 = r1, rem
            v0, v1 = v1, self.add(v0, self.mul(q, v1))
        return r1, v1

    def inverse_mod(self, a: np.ndarray, g: np.ndarray) -> np.ndarray:
        """Inverse of ``a`` modulo ``g``; raises if they share a factor."""
        remainder, cofactor = self.partial_xgcd(g, a, 0)
        if not len(remainder):
            raise ZeroDivisionError("element is not invertible")
        return self.mod(self.field.mul(cofactor, self.field.inv(remainder[0])), g)

    def evaluate(self, p: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Horner evaluation at many points simultaneously."""
        acc = np.zeros(len(points), dtype=np.int64)
        for coefficient in p[::-1]:
            acc = self.field.mul(acc, points) ^ coefficient
        return acc

    def frobenius(self, a: np.ndarray, g: np.ndarray, squarings: int) -> np.ndarray:
        """Compute ``a ** (2 ** squarings) mod g``."""
        for _ in range(squarings):
            a = self.mod(self.square(a), g)
        return a

    def is_irreducible(self, f: np.ndarray) -> bool:
        """Ben-Or test: no common factor with ``x^(q^i) - x`` for i <= deg/2."""
        degree = self.degree(f)
        if degree < 1:
            return False
        x = self.poly([0, 1])
        power = self.mod(x, f)
        for _ in range(degree // 2):
            power = self.frobenius(power, f, self.field.m)
            if self.degree(self.gcd(f, self.add(power, x))) > 0:
                return False
        return True

    def random_irreducible(self, degree: int, rng: np.random.Generator) -> np.ndarray:
        """Sample a monic irreducible polynomial by rejection."""
        while True:
            candidate = self.poly(
                np.append(rng.integers(0, self.field.order, size=degree), 1)
            )
            if self.is_irreducible(candidate):
                return candidate
