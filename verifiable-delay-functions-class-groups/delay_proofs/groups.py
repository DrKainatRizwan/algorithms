"""Groups of unknown order: RSA groups and imaginary quadratic class groups."""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from typing import Generic, NamedTuple, TypeVar

from . import numtheory as nt

E = TypeVar("E")


class Group(ABC, Generic[E]):
    """Minimal finite abelian group interface used by every protocol."""

    @property
    @abstractmethod
    def identity(self) -> E:
        """Neutral element."""

    @abstractmethod
    def mul(self, a: E, b: E) -> E:
        """Group operation."""

    @abstractmethod
    def inverse(self, a: E) -> E:
        """Inverse element."""

    @abstractmethod
    def contains(self, a: E) -> bool:
        """Whether ``a`` is a canonically encoded member of the group."""

    @abstractmethod
    def encode(self, a: E) -> bytes:
        """Canonical byte encoding."""

    @abstractmethod
    def hash_to_element(self, data: bytes) -> E:
        """Map a byte string to a group element."""

    @abstractmethod
    def describe(self) -> bytes:
        """Public parameters, bound into every Fiat-Shamir challenge."""

    def square(self, a: E) -> E:
        """``a * a``."""
        return self.mul(a, a)

    def power(self, a: E, exponent: int) -> E:
        """Left-to-right square-and-multiply; negative exponents invert."""
        if exponent < 0:
            a, exponent = self.inverse(a), -exponent
        result = self.identity
        for bit in bin(exponent)[2:]:
            result = self.square(result)
            if bit == "1":
                result = self.mul(result, a)
        return result

    def repeated_square(self, a: E, count: int) -> E:
        """``a^(2^count)`` by ``count`` sequential squarings."""
        for _ in range(count):
            a = self.square(a)
        return a


class RSAGroup(Group[int]):
    """``(Z/NZ)^*``, by default taken modulo ``{1, -1}``.

    The quotient removes the element of order two that everybody knows, which
    is required for the soundness of Pietrzak's protocol.  ``quotient=False``
    is provided so that the resulting attack can be demonstrated.
    """

    def __init__(self, modulus: int, quotient: bool = True) -> None:
        if modulus < 15 or modulus % 2 == 0:
            raise ValueError("modulus must be an odd composite")
        self.modulus = modulus
        self.quotient = quotient

    @classmethod
    def generate(cls, bits: int, rng: random.Random) -> tuple["RSAGroup", int]:
        """Trusted setup with safe primes; returns the group and ``phi(N)``."""
        p = nt.safe_prime(bits // 2, rng)
        q = p
        while q == p:
            q = nt.safe_prime(bits // 2, rng)
        return cls(p * q), (p - 1) * (q - 1)

    def canonical(self, a: int) -> int:
        """Representative of the class of ``a``."""
        a %= self.modulus
        return min(a, self.modulus - a) if self.quotient else a

    @property
    def identity(self) -> int:
        return 1

    def mul(self, a: int, b: int) -> int:
        return self.canonical(a * b)

    def inverse(self, a: int) -> int:
        return self.canonical(pow(a, -1, self.modulus))

    def contains(self, a: int) -> bool:
        return (
            isinstance(a, int)
            and 0 < a < self.modulus
            and a == self.canonical(a)
            and math.gcd(a, self.modulus) == 1
        )

    def encode(self, a: int) -> bytes:
        return a.to_bytes((self.modulus.bit_length() + 7) // 8, "big")

    def hash_to_element(self, data: bytes) -> int:
        size = (self.modulus.bit_length() + 7) // 8 + 16
        value = int.from_bytes(nt.hash_bytes(b"rsa-element", data, length=size), "big")
        return self.canonical(value)

    def describe(self) -> bytes:
        return b"rsa" + bytes([self.quotient]) + nt.int_to_bytes(self.modulus)


class Form(NamedTuple):
    """Positive definite binary quadratic form ``a x^2 + b x y + c y^2``."""

    a: int
    b: int
    c: int


class ClassGroup(Group[Form]):
    """Ideal class group of discriminant ``D < 0``, ``D = 1 (mod 4)``.

    Elements are reduced forms and no trusted setup is needed.  When ``-D`` is
    a prime the class number is odd, so there is no 2-torsion.
    """

    def __init__(self, discriminant: int) -> None:
        if discriminant >= 0 or discriminant % 4 != 1:
            raise ValueError("discriminant must be negative and 1 mod 4")
        self.discriminant = discriminant

    @classmethod
    def from_seed(cls, seed: bytes, bits: int = 512) -> "ClassGroup":
        """Transparent setup: ``D = -p`` with ``p = 7 (mod 8)`` derived from ``seed``."""
        rng = random.Random(nt.hash_bytes(b"discriminant", seed))
        return cls(-nt.random_prime(bits, rng, residue=7, modulus=8))

    def reduce(self, a: int, b: int, c: int) -> Form:
        """Gauss reduction to the unique form with ``|b| <= a <= c``."""
        while True:
            # Translate x -> x + k y so that -a < b <= a.
            k = (a - b) // (2 * a)
            if k:
                c += k * (b + k * a)
                b += 2 * k * a
            if a <= c:
                break
            a, b, c = c, -b, a
        if a == c and b < 0:
            b = -b
        return Form(a, b, c)

    def form(self, a: int, b: int) -> Form:
        """Reduced form with leading coefficients ``a`` and ``b``."""
        numerator = b * b - self.discriminant
        if a <= 0 or numerator % (4 * a):
            raise ValueError("no form with these coefficients")
        return self.reduce(a, b, numerator // (4 * a))

    @property
    def identity(self) -> Form:
        return Form(1, 1, (1 - self.discriminant) // 4)

    def mul(self, x: Form, y: Form) -> Form:
        """Gauss composition (Cohen, Algorithm 5.4.7) followed by reduction."""
        if x.a > y.a:
            x, y = y, x
        a1, b1, _ = x
        a2, b2, c2 = y
        s = (b1 + b2) // 2
        n = b2 - s
        if a2 % a1 == 0:
            y1, d = 0, a1
        else:
            d, y1, _ = nt.extended_gcd(a2, a1)
        if s % d == 0:
            x2, y2, d1 = 0, -1, d
        else:
            d1, x2, v = nt.extended_gcd(s, d)
            y2 = -v
        v1, v2 = a1 // d1, a2 // d1
        r = (y1 * y2 * n - x2 * c2) % v1
        b3 = b2 + 2 * v2 * r
        a3 = v1 * v2
        return self.reduce(a3, b3, (b3 * b3 - self.discriminant) // (4 * a3))

    def inverse(self, x: Form) -> Form:
        return self.reduce(x.a, -x.b, x.c)

    def contains(self, x: Form) -> bool:
        return (
            isinstance(x, Form)
            and x.a > 0
            and x.b * x.b - 4 * x.a * x.c == self.discriminant
            and math.gcd(x.a, x.b, x.c) == 1
            and self.reduce(*x) == x
        )

    def encode(self, x: Form) -> bytes:
        # (a, b) determines the form; each is bounded by sqrt(|D| / 3).
        size = (self.discriminant.bit_length() + 1) // 2 // 8 + 1
        return x.a.to_bytes(size, "big") + x.b.to_bytes(size, "big", signed=True)

    def hash_to_element(self, data: bytes) -> Form:
        bits = max(8, self.discriminant.bit_length() // 2 - 2)
        counter = 0
        while True:
            p = nt.hash_to_prime(b"form", data, counter.to_bytes(4, "big"), bits=bits)
            counter += 1
            if nt.jacobi(self.discriminant, p) != 1:
                continue
            b = nt.sqrt_mod_prime(self.discriminant, p)
            if b % 2 == 0:
                b = p - b
            return self.form(p, b)

    def describe(self) -> bytes:
        return b"class" + nt.int_to_bytes(self.discriminant)

    def enumerate_forms(self) -> list[Form]:
        """All reduced primitive forms; its length is the class number.

        Takes ``O(|D|)`` time, so it is only useful for small test discriminants.
        """
        forms = []
        bound = math.isqrt(-self.discriminant // 3)
        for a in range(1, bound + 1):
            for b in range(-a + 1, a + 1):
                numerator = b * b - self.discriminant
                if numerator % (4 * a):
                    continue
                c = numerator // (4 * a)
                if c < a or (c == a and b < 0) or math.gcd(a, b, c) != 1:
                    continue
                forms.append(Form(a, b, c))
        return forms
