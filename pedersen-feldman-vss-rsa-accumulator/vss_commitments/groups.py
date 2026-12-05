"""Prime-order Schnorr groups: the order-q subgroup of Z_p^* with p = 2q + 1."""
from __future__ import annotations

import random
from dataclasses import dataclass

from .numtheory import hash_to_int, is_probable_prime, mod_inverse, random_safe_prime


@dataclass(frozen=True)
class SchnorrGroup:
    """Group of quadratic residues mod safe prime p, with independent generators g, h.

    ``h`` is derived by hashing so that nobody knows log_g(h) -- this is what makes
    Pedersen commitments computationally binding.
    """

    p: int
    q: int
    g: int
    h: int

    @classmethod
    def generate(cls, bits: int = 64, seed: int = 1) -> "SchnorrGroup":
        rng = random.Random(seed)
        p, q = random_safe_prime(bits, rng)
        g = cls._hash_to_subgroup(p, b"generator-g")
        h = cls._hash_to_subgroup(p, b"generator-h")
        return cls(p, q, g, h)

    @staticmethod
    def _hash_to_subgroup(p: int, label: bytes) -> int:
        counter = 0
        while True:
            x = hash_to_int(label, counter) % p
            e = pow(x, 2, p)  # squaring lands in the order-q subgroup
            if e not in (0, 1):
                return e
            counter += 1

    def validate(self) -> bool:
        """Check structural parameters."""
        return (
            is_probable_prime(self.p)
            and is_probable_prime(self.q)
            and self.p == 2 * self.q + 1
            and all(1 < x < self.p and pow(x, self.q, self.p) == 1 for x in (self.g, self.h))
            and self.g != self.h
        )

    def is_member(self, x: int) -> bool:
        return 0 < x < self.p and pow(x, self.q, self.p) == 1

    def exp(self, base: int, e: int) -> int:
        return pow(base, e % self.q, self.p)

    def mul(self, a: int, b: int) -> int:
        return a * b % self.p

    def inv(self, a: int) -> int:
        return mod_inverse(a, self.p)

    def rand_scalar(self, rng: random.Random) -> int:
        return rng.randrange(1, self.q)
