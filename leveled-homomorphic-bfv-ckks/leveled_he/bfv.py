"""The Brakerski/Fan-Vercauteren scheme: exact arithmetic modulo ``t``.

A plaintext is a vector of ``N`` integers arranged as two rows of ``N/2``
slots.  Addition and multiplication act slot-wise, Galois automorphisms rotate
the rows or swap them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import keys
from .ring import RingContext, bit_reverse_indices, find_ntt_primes


@dataclass
class BFVCiphertext:
    parts: list[np.ndarray]  # c0 + c1*s (+ c2*s^2 before relinearisation)

    @property
    def degree(self) -> int:
        return len(self.parts) - 1


def slot_positions(n: int) -> np.ndarray:
    """NTT output index of each slot: row 0 uses psi^(3^j), row 1 psi^(-3^j)."""
    brv = bit_reverse_indices(n)
    pos = np.empty(n, dtype=np.int64)
    k = 1
    for j in range(n // 2):
        pos[j] = brv[(k - 1) // 2]
        pos[j + n // 2] = brv[(2 * n - k - 1) // 2]
        k = k * 3 % (2 * n)
    return pos


class BFV:
    """A BFV instance holding its own key material."""

    def __init__(self, n: int = 2048, t: int = 65537, prime_bits: int = 30,
                 levels: int = 4, seed: int | None = None) -> None:
        self.n, self.t = n, t
        self.rng = np.random.default_rng(seed)
        self.ring = RingContext(n, find_ntt_primes(n, prime_bits, levels, (t,)))
        self.levels = levels
        special = find_ntt_primes(n, 31, 1, (t, *self.ring.primes))
        self.key_ring = RingContext(n, self.ring.primes + special)
        self.Q = self.ring.modulus(levels)
        self.plain_ring = RingContext(n, [t])  # requires t = 1 (mod 2n)
        self._pos = slot_positions(n)
        # Auxiliary basis large enough for the exact integer tensor product.
        need = 2 * n * self.Q * self.Q
        count = need.bit_length() // 30 + 1
        self.wide = RingContext(n, find_ntt_primes(n, 31, count))
        self.sk = keys.generate_secret_key(self.ring, self.rng)
        self.pk = keys.generate_public_key(self.ring, self.sk, self.rng)
        s = self.ring.from_ints(self.sk.coeffs, levels)
        self.relin_key = keys.generate_switch_key(
            self.key_ring, self.sk, self.ring.mul(s, s), self.rng)
        self.galois_keys: dict[int, keys.KeySwitchKey] = {}

    # -- encoding ----------------------------------------------------------
    def encode(self, values: np.ndarray | list[int]) -> np.ndarray:
        """Pack up to ``N`` integers into a polynomial with coefficients mod t."""
        vec = np.asarray(values, dtype=np.int64)
        if vec.ndim != 1 or vec.size > self.n:
            raise ValueError("expected at most N values")
        evals = np.zeros((1, self.n), dtype=np.int64)
        evals[0, self._pos[:vec.size]] = vec % self.t
        return self.plain_ring.intt(evals)[0]

    def decode(self, plain: np.ndarray) -> np.ndarray:
        """Return slot values as centred residues modulo ``t``."""
        slots = self.plain_ring.ntt(plain[None, :])[0][self._pos]
        return np.where(slots > self.t // 2, slots - self.t, slots)

    def _scaled(self, plain: np.ndarray) -> np.ndarray:
        """``round(Q * m / t)`` in RNS form."""
        m = plain.astype(object)
        return self.ring.from_ints((2 * self.Q * m + self.t) // (2 * self.t),
                                   self.levels)

    # -- encryption --------------------------------------------------------
    def encrypt(self, values: np.ndarray | list[int]) -> BFVCiphertext:
        ring, lv = self.ring, self.levels
        u = ring.from_ints(keys.sample_ternary(self.rng, self.n), lv)
        e1 = ring.from_ints(keys.sample_error(self.rng, self.n), lv)
        e2 = ring.from_ints(keys.sample_error(self.rng, self.n), lv)
        c0 = ring.add(ring.add(ring.mul(self.pk.b, u), e1),
                      self._scaled(self.encode(values)))
        c1 = ring.add(ring.mul(self.pk.a, u), e2)
        return BFVCiphertext([c0, c1])

    def _phase(self, ct: BFVCiphertext) -> np.ndarray:
        """Evaluate ``c0 + c1*s + ...`` as centred integers."""
        s = self.ring.from_ints(self.sk.coeffs, self.levels)
        acc = ct.parts[-1]
        for part in reversed(ct.parts[:-1]):
            acc = self.ring.add(self.ring.mul(acc, s), part)
        return self.ring.to_ints(acc)

    def decrypt(self, ct: BFVCiphertext) -> np.ndarray:
        x = self._phase(ct)
        m = (2 * self.t * x + self.Q) // (2 * self.Q) % self.t
        return self.decode(m.astype(np.int64))

    def noise_budget(self, ct: BFVCiphertext) -> int:
        """Bits of head-room left; decryption is unreliable once this is 0.

        Uses the invariant noise ``[t * phase]_Q``, so it needs the secret key.
        """
        v = self.t * self._phase(ct) % self.Q
        v = np.where(v > self.Q // 2, self.Q - v, v)
        return max(0, self.Q.bit_length() - int(max(v)).bit_length() - 1)

    # -- evaluation --------------------------------------------------------
    def add(self, x: BFVCiphertext, y: BFVCiphertext) -> BFVCiphertext:
        long, short = sorted((x, y), key=lambda c: -c.degree)
        parts = list(long.parts)
        for i, part in enumerate(short.parts):
            parts[i] = self.ring.add(parts[i], part)
        return BFVCiphertext(parts)

    def negate(self, x: BFVCiphertext) -> BFVCiphertext:
        return BFVCiphertext([self.ring.neg(p) for p in x.parts])

    def sub(self, x: BFVCiphertext, y: BFVCiphertext) -> BFVCiphertext:
        return self.add(x, self.negate(y))

    def add_plain(self, x: BFVCiphertext,
                  values: np.ndarray | list[int]) -> BFVCiphertext:
        c0 = self.ring.add(x.parts[0], self._scaled(self.encode(values)))
        return BFVCiphertext([c0, *x.parts[1:]])

    def mul_plain(self, x: BFVCiphertext,
                  values: np.ndarray | list[int]) -> BFVCiphertext:
        m = self.encode(values)
        m = np.where(m > self.t // 2, m - self.t, m)
        poly = self.ring.from_ints(m, self.levels)
        return BFVCiphertext([self.ring.mul(p, poly) for p in x.parts])

    def multiply(self, x: BFVCiphertext, y: BFVCiphertext,
                 relinearize: bool = True) -> BFVCiphertext:
        """Tensor over the integers, scale by ``t/Q`` and optionally relinearise."""
        if x.degree != 1 or y.degree != 1:
            raise ValueError("relinearise operands before multiplying")
        wide, size = self.wide, len(self.wide.primes)

        def lift(p: np.ndarray) -> np.ndarray:
            return wide.ntt(wide.from_ints(self.ring.to_ints(p), size))

        a0, a1 = (lift(p) for p in x.parts)
        b0, b1 = (lift(p) for p in y.parts)
        cross = wide.reduce(a0 * b1) + wide.reduce(a1 * b0)
        parts = []
        for spectrum in (a0 * b0, cross, a1 * b1):
            exact = wide.to_ints(wide.intt(wide.reduce(spectrum)))
            scaled = (2 * self.t * exact + self.Q) // (2 * self.Q)
            parts.append(self.ring.from_ints(scaled, self.levels))
        ct = BFVCiphertext(parts)
        return self.relinearize(ct) if relinearize else ct

    def relinearize(self, x: BFVCiphertext) -> BFVCiphertext:
        if x.degree == 1:
            return x
        k0, k1 = keys.key_switch(self.key_ring, x.parts[2], self.relin_key)
        return BFVCiphertext([self.ring.add(x.parts[0], k0),
                              self.ring.add(x.parts[1], k1)])

    # -- rotations ---------------------------------------------------------
    def _galois_element(self, step: int) -> int:
        return pow(3, step % (self.n // 2), 2 * self.n)

    def make_galois_keys(self, steps: list[int], swap: bool = False) -> None:
        """Generate keys for the given row rotations (and row swap)."""
        elements = [self._galois_element(k) for k in steps]
        if swap:
            elements.append(2 * self.n - 1)
        s = self.ring.from_ints(self.sk.coeffs, self.levels)
        for g in elements:
            if g != 1 and g not in self.galois_keys:
                self.galois_keys[g] = keys.generate_switch_key(
                    self.key_ring, self.sk, self.ring.automorphism(s, g),
                    self.rng)

    def _apply_galois(self, x: BFVCiphertext, g: int) -> BFVCiphertext:
        if g == 1:
            return x
        if g not in self.galois_keys:
            raise KeyError(f"no Galois key for element {g}")
        if x.degree != 1:
            raise ValueError("relinearise before rotating")
        c0, c1 = (self.ring.automorphism(p, g) for p in x.parts)
        k0, k1 = keys.key_switch(self.key_ring, c1, self.galois_keys[g])
        return BFVCiphertext([self.ring.add(c0, k0), k1])

    def rotate(self, x: BFVCiphertext, step: int) -> BFVCiphertext:
        """Rotate both rows left by ``step`` positions."""
        return self._apply_galois(x, self._galois_element(step))

    def swap_rows(self, x: BFVCiphertext) -> BFVCiphertext:
        return self._apply_galois(x, 2 * self.n - 1)
