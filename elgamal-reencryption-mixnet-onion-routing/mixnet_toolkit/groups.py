"""Prime-order subgroup of Z_p^* for a safe prime p = 2q + 1.

The group of quadratic residues has prime order q and is the setting for
all ElGamal-style primitives in this package.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

_SMALL_PRIMES = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)

# Precomputed safe primes (generated with generate_safe_prime and a fixed seed).
SAFE_PRIME_64 = 9990341303051090783
SAFE_PRIME_256 = 100299801100363932320553104236705573782274601673533658669841138381304205252119


def is_probable_prime(n: int, rng: random.Random, rounds: int = 30) -> bool:
    """Miller-Rabin primality test."""
    if n < 4:
        return n in (2, 3)
    if n % 2 == 0:
        return False
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(rounds):
        a = rng.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def generate_safe_prime(bits: int, rng: random.Random) -> int:
    """Return a safe prime p = 2q+1 with exactly ``bits`` bits."""
    while True:
        q = rng.getrandbits(bits - 1) | (1 << (bits - 2)) | 1
        if is_probable_prime(q, rng) and is_probable_prime(2 * q + 1, rng):
            return 2 * q + 1


@dataclass(frozen=True)
class Group:
    """Subgroup of quadratic residues modulo a safe prime (p = 3 mod 4)."""

    p: int
    q: int
    g: int

    @classmethod
    def from_safe_prime(cls, p: int) -> "Group":
        if p % 4 != 3:
            raise ValueError("safe prime must be 3 mod 4")
        return cls(p=p, q=(p - 1) // 2, g=4)  # 4 = 2^2 generates the order-q group

    @classmethod
    def default(cls, bits: int = 256) -> "Group":
        return cls.from_safe_prime(SAFE_PRIME_256 if bits >= 256 else SAFE_PRIME_64)

    def contains(self, x: int) -> bool:
        return 0 < x < self.p and pow(x, self.q, self.p) == 1

    def mul(self, a: int, b: int) -> int:
        return a * b % self.p

    def inv(self, a: int) -> int:
        return pow(a, -1, self.p)

    def exp(self, a: int, e: int) -> int:
        return pow(a, e % self.q, self.p)

    def random_exponent(self, rng: random.Random) -> int:
        return rng.randrange(1, self.q)

    def hash_to_exponent(self, *parts: object) -> int:
        """Fiat-Shamir style hash of arbitrary values into Z_q."""
        h = hashlib.sha256()
        for part in parts:
            h.update(repr(part).encode())
            h.update(b"|")
        return int.from_bytes(h.digest(), "big") % self.q

    # --- message encoding: integers 1..q <-> group elements -------------
    def encode(self, m: int) -> int:
        if not 1 <= m <= self.q:
            raise ValueError("message out of range")
        return m * m % self.p

    def decode(self, e: int) -> int:
        r = pow(e, (self.p + 1) // 4, self.p)
        if r * r % self.p != e:
            raise ValueError("cannot decode element")
        return min(r, self.p - r)
