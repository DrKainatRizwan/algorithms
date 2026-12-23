"""Prime-field arithmetic, number-theoretic transforms and multilinear extensions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Field:
    """The prime field F_p.

    ``generator`` must generate the multiplicative group whenever roots of
    unity are requested; it is unused by the sum-check and GKR protocols.
    """

    p: int
    generator: int = 0

    def inv(self, a: int) -> int:
        """Multiplicative inverse of a non-zero element."""
        if a % self.p == 0:
            raise ZeroDivisionError("zero has no inverse")
        return pow(a, -1, self.p)

    def batch_inverse(self, values: Sequence[int]) -> list[int]:
        """Invert many non-zero elements with one inversion (Montgomery's trick)."""
        prefix, acc = [], 1
        for v in values:
            prefix.append(acc)
            acc = acc * v % self.p
        acc = self.inv(acc)
        out = [0] * len(values)
        for i in range(len(values) - 1, -1, -1):
            out[i] = acc * prefix[i] % self.p
            acc = acc * values[i] % self.p
        return out

    def root_of_unity(self, order: int) -> int:
        """A primitive ``order``-th root of unity, ``order`` a power of two."""
        if not is_power_of_two(order) or (self.p - 1) % order or not self.generator:
            raise ValueError(f"no root of unity of order {order} in this field")
        return pow(self.generator, (self.p - 1) // order, self.p)

    def ntt(self, coeffs: Sequence[int], size: int, offset: int = 1) -> list[int]:
        """Evaluate a polynomial on the coset ``offset * <w>`` of the given size."""
        if len(coeffs) > size:
            raise ValueError("polynomial longer than the evaluation domain")
        p = self.p
        a, shift = [0] * size, 1
        for i, c in enumerate(coeffs):
            a[i] = c * shift % p
            shift = shift * offset % p
        self._transform(a, self.root_of_unity(size))
        return a

    def intt(self, values: Sequence[int], offset: int = 1) -> list[int]:
        """Recover coefficients from evaluations on ``offset * <w>``."""
        size, p = len(values), self.p
        a = list(values)
        self._transform(a, self.inv(self.root_of_unity(size)))
        scale, step = self.inv(size), self.inv(offset)
        for i in range(size):
            a[i] = a[i] * scale % p
            scale = scale * step % p
        return a

    def _transform(self, a: list[int], root: int) -> None:
        """In-place iterative radix-2 Cooley-Tukey transform."""
        n, p, j = len(a), self.p, 0
        for i in range(1, n):
            bit = n >> 1
            while j & bit:
                j ^= bit
                bit >>= 1
            j |= bit
            if i < j:
                a[i], a[j] = a[j], a[i]
        length = 2
        while length <= n:
            step, half = pow(root, n // length, p), length // 2
            twiddles = [1] * half
            for k in range(1, half):
                twiddles[k] = twiddles[k - 1] * step % p
            for start in range(0, n, length):
                for k in range(half):
                    u = a[start + k]
                    v = a[start + k + half] * twiddles[k] % p
                    a[start + k] = (u + v) % p
                    a[start + k + half] = (u - v) % p
            length <<= 1

    def poly_eval(self, coeffs: Sequence[int], x: int) -> int:
        """Horner evaluation of a coefficient vector (lowest degree first)."""
        acc = 0
        for c in reversed(coeffs):
            acc = (acc * x + c) % self.p
        return acc

    def interpolate_at(self, evals: Sequence[int], x: int) -> int:
        """Value at ``x`` of the polynomial taking ``evals[i]`` at ``i = 0..d``."""
        p, d = self.p, len(evals) - 1
        if d >= p:
            raise ValueError("field too small for this degree")
        total = 0
        for i, y in enumerate(evals):
            num, den = 1, 1
            for j in range(d + 1):
                if j != i:
                    num = num * (x - j) % p
                    den = den * (i - j) % p
            total = (total + y * num * self.inv(den)) % p
        return total

    def fold(self, table: Sequence[int], r: int) -> list[int]:
        """Fix the leading variable of a multilinear evaluation table to ``r``."""
        p, half = self.p, len(table) // 2
        return [(lo + r * (hi - lo)) % p for lo, hi in zip(table[:half], table[half:])]

    def mle_eval(self, table: Sequence[int], point: Sequence[int]) -> int:
        """Evaluate the multilinear extension of ``table`` at ``point``.

        The first coordinate corresponds to the most significant index bit.
        """
        if len(table) != 1 << len(point):
            raise ValueError("table length does not match the number of variables")
        current = [v % self.p for v in table]
        for r in point:
            current = self.fold(current, r)
        return current[0]

    def eq_table(self, point: Sequence[int]) -> list[int]:
        """Table of ``eq(point, b)`` for every Boolean vector ``b``."""
        p, table = self.p, [1]
        for r in point:
            nxt = []
            for v in table:
                high = v * r % p
                nxt.append((v - high) % p)
                nxt.append(high)
            table = nxt
        return table


def is_power_of_two(n: int) -> bool:
    """True when ``n`` is a positive power of two."""
    return n > 0 and n & (n - 1) == 0


def log2_exact(n: int) -> int:
    """Base-two logarithm of a power of two."""
    if not is_power_of_two(n):
        raise ValueError(f"{n} is not a power of two")
    return n.bit_length() - 1


#: p = 2^64 - 2^32 + 1; its multiplicative group has two-adicity 32.
GOLDILOCKS = Field(p=2**64 - 2**32 + 1, generator=7)
