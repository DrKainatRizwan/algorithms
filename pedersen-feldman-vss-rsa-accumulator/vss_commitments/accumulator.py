"""RSA accumulator with membership and non-membership witnesses."""
from __future__ import annotations

import random
from dataclasses import dataclass

from .numtheory import egcd, hash_to_prime, mod_inverse, random_prime


@dataclass(frozen=True)
class NonMembershipWitness:
    a: int
    d: int  # g^b mod N with the Bezout relation a*x + b*u = 1


class RSAAccumulator:
    """Accumulator A = g^{prod x_i} mod N for elements mapped to primes."""

    def __init__(self, modulus_bits: int = 256, seed: int = 7, prime_bits: int = 64):
        rng = random.Random(seed)
        p = random_prime(modulus_bits // 2, rng)
        q = random_prime(modulus_bits // 2, rng)
        self.N = p * q
        self._phi = (p - 1) * (q - 1)  # trapdoor, used only by ``remove_with_trapdoor``
        self.g = 3
        self.prime_bits = prime_bits
        self.value = self.g
        self.primes: dict[bytes, int] = {}

    def prime_of(self, item: bytes) -> int:
        return hash_to_prime(item, self.prime_bits)

    def _product(self, skip: int | None = None) -> int:
        prod = 1
        for x in self.primes.values():
            if x != skip:
                prod *= x
        return prod

    def add(self, item: bytes) -> int:
        if item in self.primes:
            return self.value
        x = self.prime_of(item)
        self.primes[item] = x
        self.value = pow(self.value, x, self.N)
        return self.value

    def remove_with_trapdoor(self, item: bytes) -> int:
        """Delete using phi(N) (accumulator manager only)."""
        x = self.primes.pop(item)
        self.value = pow(self.value, mod_inverse(x, self._phi), self.N)
        return self.value

    def remove(self, item: bytes) -> int:
        """Delete by recomputation from the remaining set."""
        x = self.primes.pop(item)
        self.value = pow(self.g, self._product(), self.N)
        return self.value

    def membership_witness(self, item: bytes) -> int:
        x = self.primes[item]
        return pow(self.g, self._product(skip=x), self.N)

    def verify_membership(self, item: bytes, witness: int, acc: int | None = None) -> bool:
        x = self.prime_of(item)
        return pow(witness, x, self.N) == (self.value if acc is None else acc)

    def update_witness_on_add(self, witness: int, added: bytes) -> int:
        """Holder-side update when a new element is added: w' = w^{x_new}."""
        return pow(witness, self.prime_of(added), self.N)

    def update_witness_on_delete(self, witness: int, own: bytes, deleted: bytes, new_acc: int) -> int:
        """Holder-side update after deleting another element (Camenisch-Lysyanskaya)."""
        x, y = self.prime_of(own), self.prime_of(deleted)
        g_, a, b = egcd(x, y)
        if g_ != 1:
            raise ValueError("elements share a prime")
        # a*x + b*y = 1  =>  w' = w^b * A_new^a
        return self._signed_pow(witness, b) * self._signed_pow(new_acc, a) % self.N

    def _signed_pow(self, base: int, e: int) -> int:
        return pow(base, e, self.N) if e >= 0 else pow(mod_inverse(base, self.N), -e, self.N)

    def non_membership_witness(self, item: bytes) -> NonMembershipWitness:
        x = self.prime_of(item)
        u = self._product()
        g_, a, b = egcd(u, x)
        if g_ != 1:
            raise ValueError("element is in the set")
        # a*u + b*x = 1;  d = g^b
        return NonMembershipWitness(a, self._signed_pow(self.g, b))

    def verify_non_membership(self, item: bytes, w: NonMembershipWitness, acc: int | None = None) -> bool:
        x = self.prime_of(item)
        A = self.value if acc is None else acc
        lhs = self._signed_pow(A, w.a) * pow(w.d, x, self.N) % self.N
        return lhs == self.g
