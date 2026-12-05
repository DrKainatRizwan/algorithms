"""Number-theoretic helpers: primality, modular inverses, prime generation."""
from __future__ import annotations

import hashlib
import random

_SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_probable_prime(n: int, rounds: int = 24, rng: random.Random | None = None) -> bool:
    """Miller-Rabin test. Deterministic for n < 3.3e24 via fixed bases, else adds random bases."""
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    bases = list(_SMALL_PRIMES)
    if n >= 3_317_044_064_679_887_385_961_981:
        r = rng or random.Random(n & 0xFFFFFFFF)
        bases += [r.randrange(2, n - 1) for _ in range(rounds)]
    for a in bases:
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


def egcd(a: int, b: int) -> tuple[int, int, int]:
    """Extended Euclid: returns (g, x, y) with a*x + b*y = g."""
    x0, y0, x1, y1 = 1, 0, 0, 1
    while b:
        q, a, b = a // b, b, a % b
        x0, x1 = x1, x0 - q * x1
        y0, y1 = y1, y0 - q * y1
    return a, x0, y0


def mod_inverse(a: int, m: int) -> int:
    """Modular inverse of ``a`` modulo ``m``; raises ValueError if not invertible."""
    g, x, _ = egcd(a % m, m)
    if g != 1:
        raise ValueError("value is not invertible")
    return x % m


def random_prime(bits: int, rng: random.Random) -> int:
    """Random prime with exactly ``bits`` bits."""
    while True:
        c = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if is_probable_prime(c, rng=rng):
            return c


def random_safe_prime(bits: int, rng: random.Random) -> tuple[int, int]:
    """Return (p, q) with p = 2q + 1 both prime and p of ``bits`` bits."""
    while True:
        q = random_prime(bits - 1, rng)
        p = 2 * q + 1
        if is_probable_prime(p, rng=rng):
            return p, q


def hash_to_int(data: bytes, counter: int = 0) -> int:
    """SHA-256 based hash into a non-negative integer (256 bits)."""
    return int.from_bytes(hashlib.sha256(data + counter.to_bytes(4, "big")).digest(), "big")


def hash_to_prime(data: bytes, bits: int = 128) -> int:
    """Deterministically map bytes to a prime of ``bits`` bits by counter search."""
    counter = 0
    while True:
        h = hash_to_int(data, counter)
        c = (h & ((1 << bits) - 1)) | (1 << (bits - 1)) | 1
        if is_probable_prime(c):
            return c
        counter += 1
