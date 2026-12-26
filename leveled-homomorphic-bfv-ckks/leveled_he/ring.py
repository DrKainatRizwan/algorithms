"""Arithmetic in R_Q = Z_Q[X] / (X^N + 1) using a residue number system.

A ring element is an ``int64`` array of shape ``(L, N)``: row ``i`` holds the
coefficients modulo the word-sized prime ``q_i``.  Every prime is below 2^31,
so a product of two residues fits in a signed 64-bit integer.
"""

from __future__ import annotations

import numpy as np

_WITNESSES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin test, exact for all ``n`` below 3.3e24."""
    if n < 2:
        return False
    for p in _WITNESSES:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in _WITNESSES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_ntt_primes(n: int, bits: int, count: int,
                    exclude: tuple[int, ...] = ()) -> list[int]:
    """Return ``count`` primes ``p = 1 (mod 2n)`` just below ``2**bits``."""
    if bits > 31:
        raise ValueError("primes must be below 2^31")
    step = 2 * n
    candidate = ((1 << bits) - 2) // step * step + 1
    primes: list[int] = []
    while len(primes) < count:
        if candidate <= step:
            raise ValueError("not enough NTT-friendly primes of this size")
        if candidate not in exclude and is_prime(candidate):
            primes.append(candidate)
        candidate -= step
    return primes


def find_primes_near(n: int, target: int, count: int,
                     exclude: tuple[int, ...] = ()) -> list[int]:
    """Return the ``count`` primes ``p = 1 (mod 2n)`` closest to ``target``."""
    step = 2 * n
    base = target // step * step + 1
    primes: list[int] = []
    # Scan outwards, one window past the first hit of enough candidates.
    for offset in range((1 << 31) // step):
        for candidate in sorted({base - offset * step, base + offset * step}):
            if (step < candidate < 1 << 31 and candidate not in exclude
                    and is_prime(candidate)):
                primes.append(candidate)
        if len(primes) >= count + 2:
            primes.sort(key=lambda p: (abs(p - target), p))
            return primes[:count]
    raise ValueError("not enough NTT-friendly primes near the target")


def primitive_root_2n(p: int, n: int) -> int:
    """Find a primitive ``2n``-th root of unity modulo ``p`` (n a power of 2)."""
    for x in range(2, p):
        psi = pow(x, (p - 1) // (2 * n), p)
        if pow(psi, n, p) == p - 1:
            return psi
    raise ValueError("no primitive root of the requested order")


def bit_reverse_indices(n: int) -> np.ndarray:
    """Permutation mapping each index to its bit-reversed value."""
    bits = n.bit_length() - 1
    idx = np.arange(n)
    out = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        out |= ((idx >> b) & 1) << (bits - 1 - b)
    return out


class RingContext:
    """Negacyclic ring of degree ``n`` over an ordered chain of primes.

    Methods act on the first ``L`` primes, where ``L`` is read from the shape
    of the operand, so lower levels of a modulus chain need no extra setup.
    """

    def __init__(self, n: int, primes: list[int]) -> None:
        if n < 4 or n & (n - 1):
            raise ValueError("ring degree must be a power of two >= 4")
        if len(set(primes)) != len(primes):
            raise ValueError("primes must be distinct")
        if any((p - 1) % (2 * n) or p >= 1 << 31 for p in primes):
            raise ValueError("primes must be 1 mod 2n and below 2^31")
        self.n = n
        self.primes = list(primes)
        self.q = np.array(primes, dtype=np.int64)
        brv = bit_reverse_indices(n)
        fwd, inv = [], []
        for p in primes:
            psi = primitive_root_2n(p, n)
            fwd.append(self._powers(psi, p)[brv])
            inv.append(self._powers(pow(psi, -1, p), p)[brv])
        self._psi = np.array(fwd)
        self._psi_inv = np.array(inv)
        self._n_inv = np.array([pow(n, -1, p) for p in primes], dtype=np.int64)

    def select(self, indices: list[int]) -> "RingContext":
        """A view of this ring restricted to the given limbs, in that order."""
        view = object.__new__(RingContext)
        view.n = self.n
        view.primes = [self.primes[i] for i in indices]
        for name in ("q", "_psi", "_psi_inv", "_n_inv"):
            setattr(view, name, getattr(self, name)[indices])
        return view

    def divide_by_last(self, a: np.ndarray) -> np.ndarray:
        """Rounded division by the last limb's prime, dropping that limb."""
        lv = a.shape[0]
        last = self.primes[lv - 1]
        q = self.q[:lv - 1, None]
        inv = np.array([pow(last, -1, p) for p in self.primes[:lv - 1]],
                       dtype=np.int64)[:, None]
        tail = np.where(a[-1] > last // 2, a[-1] - last, a[-1])
        return (a[:-1] - tail) % q * inv % q

    def _powers(self, base: int, p: int) -> np.ndarray:
        out = np.empty(self.n, dtype=np.int64)
        acc = 1
        for i in range(self.n):
            out[i] = acc
            acc = acc * base % p
        return out

    # -- number theoretic transform ---------------------------------------
    def ntt(self, a: np.ndarray) -> np.ndarray:
        """Forward negacyclic NTT of ``(..., L, N)``; output is bit-reversed.

        Output index ``i`` holds ``a(psi^(2*brv(i)+1))``.
        """
        lv, n = a.shape[-2], self.n
        q = self.q[:lv].reshape(lv, 1, 1)
        x = a.copy()
        m, t = 1, n // 2
        while m < n:
            blocks = x.reshape(*a.shape[:-1], m, 2, t)
            u = blocks[..., 0, :]
            v = blocks[..., 1, :] * self._psi[:lv, m:2 * m, None] % q
            x = np.stack(((u + v) % q, (u - v) % q), axis=-2).reshape(a.shape)
            m, t = 2 * m, t // 2
        return x

    def intt(self, a: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`ntt` (Gentleman-Sande butterflies)."""
        lv, n = a.shape[-2], self.n
        q = self.q[:lv].reshape(lv, 1, 1)
        x = a.copy()
        m, t = n // 2, 1
        while m >= 1:
            blocks = x.reshape(*a.shape[:-1], m, 2, t)
            u, v = blocks[..., 0, :], blocks[..., 1, :]
            diff = (u - v) % q * self._psi_inv[:lv, m:2 * m, None] % q
            x = np.stack(((u + v) % q, diff), axis=-2).reshape(a.shape)
            m, t = m // 2, 2 * t
        return x * self._n_inv[:lv, None] % self.q[:lv, None]

    # -- ring operations ---------------------------------------------------
    def reduce(self, a: np.ndarray) -> np.ndarray:
        """Reduce an ``(..., L, N)`` array into canonical residues."""
        return a % self.q[:a.shape[-2], None]

    def add(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return self.reduce(a + b)

    def sub(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return self.reduce(a - b)

    def neg(self, a: np.ndarray) -> np.ndarray:
        return self.reduce(-a)

    def mul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Negacyclic polynomial product."""
        return self.intt(self.reduce(self.ntt(a) * self.ntt(b)))

    def automorphism(self, a: np.ndarray, k: int) -> np.ndarray:
        """Apply the Galois map ``X -> X^k`` for odd ``k``."""
        if k % 2 == 0:
            raise ValueError("Galois elements must be odd")
        exps = np.arange(self.n) * k % (2 * self.n)
        out = np.empty_like(a)
        out[..., exps % self.n] = np.where(exps >= self.n, -a, a)
        return self.reduce(out)

    # -- conversions -------------------------------------------------------
    def modulus(self, level: int) -> int:
        """Product of the first ``level`` primes."""
        out = 1
        for p in self.primes[:level]:
            out *= p
        return out

    def from_ints(self, coeffs: np.ndarray, level: int) -> np.ndarray:
        """Map signed integer coefficients (int64 or object) into RNS form."""
        return np.stack([(coeffs % p).astype(np.int64)
                         for p in self.primes[:level]])

    def to_ints(self, a: np.ndarray) -> np.ndarray:
        """CRT reconstruction into centred Python integers (object array)."""
        lv = a.shape[0]
        big = self.modulus(lv)
        total = np.zeros(self.n, dtype=object)
        for row, p in zip(a, self.primes[:lv]):
            part = big // p
            total += (row * pow(part, -1, p) % p).astype(object) * part
        total %= big
        return np.where(total > big // 2, total - big, total)
