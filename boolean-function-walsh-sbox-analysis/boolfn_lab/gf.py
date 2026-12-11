"""GF(2) linear algebra and GF(2^n) field arithmetic."""
from __future__ import annotations

# Default primitive/irreducible polynomials (including the leading term).
IRREDUCIBLE = {
    2: 0b111, 3: 0b1011, 4: 0b10011, 5: 0b100101, 6: 0b1000011,
    7: 0b10001001, 8: 0x11B,  # 0x11B is the AES polynomial
}


def gf2_rank(rows: list[int]) -> int:
    """Rank over GF(2) of vectors packed into Python integers (xor basis)."""
    basis: dict[int, int] = {}
    for v in rows:
        while v:
            top = v.bit_length() - 1
            if top in basis:
                v ^= basis[top]
            else:
                basis[top] = v
                break
    return len(basis)


def gf2_nullspace_vector(rows: list[int]) -> list[int] | None:
    """Return indices of a nonempty subset of ``rows`` that xor to zero, or None.

    Tracks combinations while reducing; a dependency yields a kernel vector of
    the transposed system, i.e. a nonzero annihilator coefficient vector.
    """
    basis: dict[int, tuple[int, int]] = {}
    for i, v in enumerate(rows):
        comb = 1 << i
        while v:
            top = v.bit_length() - 1
            if top in basis:
                bv, bc = basis[top]
                v ^= bv
                comb ^= bc
            else:
                basis[top] = (v, comb)
                break
        if v == 0:
            return [j for j in range(len(rows)) if (comb >> j) & 1]
    return None


class GF2n:
    """Finite field GF(2^n) with polynomial-basis representation."""

    def __init__(self, n: int, poly: int | None = None) -> None:
        self.n = n
        self.poly = poly if poly is not None else IRREDUCIBLE[n]
        self.order = 1 << n

    def mul(self, a: int, b: int) -> int:
        """Carry-less multiplication reduced modulo the field polynomial."""
        r = 0
        while b:
            if b & 1:
                r ^= a
            b >>= 1
            a <<= 1
            if a & self.order:
                a ^= self.poly
        return r

    def pow(self, a: int, e: int) -> int:
        r = 1
        while e:
            if e & 1:
                r = self.mul(r, a)
            a = self.mul(a, a)
            e >>= 1
        return r

    def inv(self, a: int) -> int:
        """Multiplicative inverse, with the convention inv(0) = 0."""
        return 0 if a == 0 else self.pow(a, self.order - 2)
