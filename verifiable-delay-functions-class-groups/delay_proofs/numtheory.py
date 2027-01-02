"""Number-theoretic building blocks and domain-separated hashing."""

from __future__ import annotations

import hashlib
import random

_SMALL_PRIMES = [p for p in range(2, 1000) if all(p % q for q in range(2, int(p**0.5) + 1))]


def is_probable_prime(n: int, rounds: int = 32) -> bool:
    """Miller-Rabin test with bases derived deterministically from ``n``."""
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    rng = random.Random(n)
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


def random_prime(bits: int, rng: random.Random, residue: int = 1, modulus: int = 2) -> int:
    """Random ``bits``-bit prime congruent to ``residue`` modulo ``modulus``."""
    if bits < 4:
        raise ValueError("bits must be at least 4")
    while True:
        n = rng.getrandbits(bits) | (1 << (bits - 1))
        n += (residue - n) % modulus
        if n.bit_length() == bits and is_probable_prime(n):
            return n


def safe_prime(bits: int, rng: random.Random) -> int:
    """Random prime ``p`` such that ``(p - 1) / 2`` is also prime."""
    while True:
        q = rng.getrandbits(bits - 1) | (1 << (bits - 2)) | 1
        # Sieve q and 2q + 1 together before any expensive exponentiation.
        if any(q % r == 0 or (2 * q + 1) % r == 0 for r in _SMALL_PRIMES[1:] if r < q):
            continue
        if pow(2, q - 1, q) != 1:
            continue
        if is_probable_prime(2 * q + 1) and is_probable_prime(q):
            return 2 * q + 1


def extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    """Return ``(g, u, v)`` with ``u*a + v*b = g = gcd(a, b) >= 0``."""
    u0, u1, v0, v1 = 1, 0, 0, 1
    while b:
        q, r = divmod(a, b)
        a, b = b, r
        u0, u1 = u1, u0 - q * u1
        v0, v1 = v1, v0 - q * v1
    if a < 0:
        return -a, -u0, -v0
    return a, u0, v0


def jacobi(a: int, n: int) -> int:
    """Jacobi symbol ``(a/n)`` for odd positive ``n``."""
    if n <= 0 or n % 2 == 0:
        raise ValueError("n must be odd and positive")
    a %= n
    result = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                result = -result
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def sqrt_mod_prime(a: int, p: int) -> int:
    """Square root of ``a`` modulo an odd prime ``p`` (Tonelli-Shanks)."""
    a %= p
    if a == 0:
        return 0
    if jacobi(a, p) != 1:
        raise ValueError("not a quadratic residue")
    if p % 4 == 3:
        return pow(a, (p + 1) // 4, p)
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while jacobi(z, p) != -1:
        z += 1
    c, t, r, m = pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p), s
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = t2 * t2 % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c = i, b * b % p
        t, r = t * c % p, r * b % p
    return r


def hash_bytes(*parts: bytes, length: int = 32) -> bytes:
    """SHAKE-256 over length-prefixed parts, so that encodings cannot collide."""
    h = hashlib.shake_256()
    for part in parts:
        h.update(len(part).to_bytes(8, "big"))
        h.update(part)
    return h.digest(length)


def hash_to_int(*parts: bytes, bits: int = 128) -> int:
    """Hash to an integer in ``[0, 2**bits)``."""
    size = (bits + 7) // 8
    return int.from_bytes(hash_bytes(*parts, length=size), "big") >> (8 * size - bits)


def hash_to_prime(*parts: bytes, bits: int = 128) -> int:
    """Hash to a ``bits``-bit prime by incrementing a counter until one appears."""
    counter = 0
    while True:
        n = hash_to_int(*parts, counter.to_bytes(8, "big"), bits=bits)
        n |= (1 << (bits - 1)) | 1
        if is_probable_prime(n):
            return n
        counter += 1


def int_to_bytes(n: int) -> bytes:
    """Signed big-endian encoding of an arbitrary integer."""
    return n.to_bytes(n.bit_length() // 8 + 1, "big", signed=True)
