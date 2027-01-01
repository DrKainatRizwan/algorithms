"""Binary irreducible Goppa codes and Patterson's decoding algorithm."""

from __future__ import annotations

from functools import cached_property

import numpy as np

from .field import GF2m, PolyRing
from .linalg import matmul, nullspace, rank


class DecodingFailure(Exception):
    """The received word is not within distance ``t`` of any codeword."""


class GoppaCode:
    """The binary code ``Γ(L, g)`` with irreducible ``g`` of degree ``t``.

    A word ``c`` belongs to the code iff ``sum c_i / (x - L_i) = 0 (mod g)``.
    The designed minimum distance is ``2t + 1``.
    """

    def __init__(self, field: GF2m, support: np.ndarray, g: np.ndarray) -> None:
        self.field = field
        self.ring = PolyRing(field)
        self.support = np.array(support, dtype=np.int64)
        self.g = g
        self.t = self.ring.degree(g)
        self.n = len(self.support)
        if len(np.unique(self.support)) != self.n:
            raise ValueError("support elements must be distinct")
        if np.any(self.ring.evaluate(g, self.support) == 0):
            raise ValueError("g must not vanish on the support")
        if self.t < 2 or not self.ring.is_irreducible(g):
            raise ValueError("g must be irreducible of degree at least 2")
        # sqrt(x) = x^(2^(mt-1)) in the field GF(2^m)[x]/g.
        self._sqrt_x = self.ring.frobenius(
            self.ring.poly([0, 1]), g, field.m * self.t - 1
        )

    @classmethod
    def random(
        cls, m: int, t: int, rng: np.random.Generator, n: int | None = None
    ) -> GoppaCode:
        """Random support ordering and random irreducible Goppa polynomial."""
        field = GF2m(m)
        n = field.order if n is None else n
        if not 0 < n <= field.order or m * t >= n:
            raise ValueError("need mt < n <= 2^m")
        support = rng.permutation(field.order)[:n]
        return cls(field, support, PolyRing(field).random_irreducible(t, rng))

    @cached_property
    def parity_check(self) -> np.ndarray:
        """Binary ``mt x n`` parity-check matrix."""
        column = self.field.inv(self.ring.evaluate(self.g, self.support))
        blocks = []
        for _ in range(self.t):
            blocks.append([(column >> bit) & 1 for bit in range(self.field.m)])
            column = self.field.mul(column, self.support)
        return np.array(blocks, dtype=np.uint8).reshape(-1, self.n)

    @cached_property
    def generator(self) -> np.ndarray:
        """Binary ``k x n`` generator matrix."""
        return nullspace(self.parity_check)

    @cached_property
    def k(self) -> int:
        """Code dimension."""
        return self.n - rank(self.parity_check)

    def syndrome_polynomial(self, word: np.ndarray) -> np.ndarray:
        """``S(x) = sum_{word_i = 1} 1/(x - L_i) mod g``.

        Uses ``1/(x - a) = (g(x) - g(a)) / (x - a) / g(a)``; the quotient comes
        from synthetic division, run for all set positions at once.
        """
        points = self.support[np.flatnonzero(word)]
        if not points.size:
            return self.ring.poly([])
        scale = self.field.inv(self.ring.evaluate(self.g, points))
        acc = np.zeros(len(points), dtype=np.int64)
        out = np.zeros(self.t, dtype=np.int64)
        for i in range(self.t, 0, -1):
            acc = self.field.mul(acc, points) ^ self.g[i]
            out[i - 1] = np.bitwise_xor.reduce(self.field.mul(acc, scale))
        return self.ring.poly(out)

    def _sqrt_mod_g(self, p: np.ndarray) -> np.ndarray:
        """Square root via ``p = p0^2 + x p1^2``."""
        even = self.ring.poly(self.field.sqrt(p[::2]))
        odd = self.ring.poly(self.field.sqrt(p[1::2]))
        return self.ring.add(
            even, self.ring.mod(self.ring.mul(self._sqrt_x, odd), self.g)
        )

    def error_locator(self, syndrome: np.ndarray) -> np.ndarray:
        """Patterson's algorithm: solve the key equation for ``sigma(x)``."""
        ring = self.ring
        if not len(syndrome):
            return ring.poly([1])
        x = ring.poly([0, 1])
        shifted = ring.add(ring.inverse_mod(syndrome, self.g), x)
        if not len(shifted):
            return x
        a, b = ring.partial_xgcd(self.g, self._sqrt_mod_g(shifted), self.t // 2)
        return ring.add(ring.square(a), ring.mul(x, ring.square(b)))

    def decode_error(self, word: np.ndarray) -> np.ndarray:
        """Return the error vector of weight ``<= t``, or raise."""
        sigma = self.error_locator(self.syndrome_polynomial(word))
        roots = self.ring.evaluate(sigma, self.support) == 0
        degree = self.ring.degree(sigma)
        if degree > self.t or int(roots.sum()) != degree:
            raise DecodingFailure("error locator does not split over the support")
        error = roots.astype(np.uint8)
        if len(self.syndrome_polynomial(word ^ error)):
            raise DecodingFailure("correction does not yield a codeword")
        return error

    def decode(self, word: np.ndarray) -> np.ndarray:
        """Return the nearest codeword within distance ``t``."""
        return word ^ self.decode_error(word)

    def contains(self, word: np.ndarray) -> bool:
        """Membership test using the binary parity-check matrix."""
        return not matmul(self.parity_check, word).any()
