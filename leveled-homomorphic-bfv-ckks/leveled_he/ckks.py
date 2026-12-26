"""The Cheon-Kim-Kim-Song scheme: approximate arithmetic on complex vectors.

``N/2`` complex slots are embedded at the roots ``zeta^(3^j)`` of ``X^N + 1``,
scaled by ``Delta`` and rounded.  Each multiplication squares the scale and
:meth:`CKKS.rescale` divides it back down by dropping one prime.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import keys
from .ring import RingContext, find_ntt_primes, find_primes_near


@dataclass
class CKKSCiphertext:
    c0: np.ndarray
    c1: np.ndarray
    scale: float

    @property
    def level(self) -> int:
        """Number of primes remaining (multiplicative depth left + 1)."""
        return self.c0.shape[0]


class CKKS:
    """A CKKS instance with a modulus chain ``q0, q1, ..., q_depth``."""

    def __init__(self, n: int = 2048, depth: int = 4, scale_bits: int = 26,
                 first_bits: int = 31, seed: int | None = None) -> None:
        self.n, self.slots = n, n // 2
        self.scale = float(1 << scale_bits)
        self.rng = np.random.default_rng(seed)
        first, special = find_ntt_primes(n, first_bits, 2)
        # Primes close to Delta keep the scale stable across rescaling.
        rest = find_primes_near(n, 1 << scale_bits, depth, (first, special))
        self.ring = RingContext(n, [first, *rest])
        self.key_ring = RingContext(n, [first, *rest, special])
        self.top = depth + 1
        exps = np.empty(self.slots, dtype=np.int64)
        k = 1
        for j in range(self.slots):
            exps[j] = k
            k = k * 3 % (2 * n)
        self._index = (exps - 1) // 2
        self._conj_index = (2 * n - exps - 1) // 2
        self._twist = np.exp(1j * np.pi * np.arange(n) / n)
        self.sk = keys.generate_secret_key(self.ring, self.rng)
        self.pk = keys.generate_public_key(self.ring, self.sk, self.rng)
        s = self.ring.from_ints(self.sk.coeffs, self.top)
        self.relin_key = keys.generate_switch_key(
            self.key_ring, self.sk, self.ring.mul(s, s), self.rng)
        self.galois_keys: dict[int, keys.KeySwitchKey] = {}

    # -- encoding ----------------------------------------------------------
    def embed_inverse(self, values: np.ndarray) -> np.ndarray:
        """Real coefficients whose evaluations at the slot roots equal values."""
        vec = np.zeros(self.slots, dtype=complex)
        arr = np.asarray(values, dtype=complex)
        if arr.ndim == 0:
            vec[:] = arr
        elif arr.ndim == 1 and arr.size <= self.slots:
            vec[:arr.size] = arr
        else:
            raise ValueError("expected a scalar or at most N/2 values")
        evals = np.empty(self.n, dtype=complex)
        evals[self._index] = vec
        evals[self._conj_index] = np.conj(vec)
        return (np.fft.fft(evals) / self.n * np.conj(self._twist)).real

    def embed(self, coeffs: np.ndarray) -> np.ndarray:
        """Evaluate a real-coefficient polynomial at the slot roots."""
        evals = np.fft.ifft(coeffs * self._twist) * self.n
        return evals[self._index]

    def encode(self, values: np.ndarray, scale: float | None = None,
               level: int | None = None) -> np.ndarray:
        scale = self.scale if scale is None else scale
        level = self.top if level is None else level
        coeffs = np.rint(self.embed_inverse(values) * scale)
        if np.abs(coeffs).max() >= 2.0 ** 62:
            raise OverflowError("encoded values are too large for this scale")
        return self.ring.from_ints(coeffs.astype(np.int64), level)

    def decode(self, poly: np.ndarray, scale: float) -> np.ndarray:
        return self.embed(self.ring.to_ints(poly).astype(float) / scale)

    # -- encryption --------------------------------------------------------
    def encrypt(self, values: np.ndarray) -> CKKSCiphertext:
        ring, lv = self.ring, self.top
        u = ring.from_ints(keys.sample_ternary(self.rng, self.n), lv)
        e1 = ring.from_ints(keys.sample_error(self.rng, self.n), lv)
        e2 = ring.from_ints(keys.sample_error(self.rng, self.n), lv)
        c0 = ring.add(ring.add(ring.mul(self.pk.b, u), e1), self.encode(values))
        c1 = ring.add(ring.mul(self.pk.a, u), e2)
        return CKKSCiphertext(c0, c1, self.scale)

    def decrypt_poly(self, ct: CKKSCiphertext) -> np.ndarray:
        """Noisy plaintext polynomial ``c0 + c1*s`` in RNS form."""
        s = self.ring.from_ints(self.sk.coeffs, ct.level)
        return self.ring.add(ct.c0, self.ring.mul(ct.c1, s))

    def decrypt(self, ct: CKKSCiphertext) -> np.ndarray:
        return self.decode(self.decrypt_poly(ct), ct.scale)

    # -- level and scale management ---------------------------------------
    def drop_to(self, ct: CKKSCiphertext, level: int) -> CKKSCiphertext:
        """Discard primes without changing the scale."""
        if not 1 <= level <= ct.level:
            raise ValueError("cannot raise the level of a ciphertext")
        return CKKSCiphertext(ct.c0[:level], ct.c1[:level], ct.scale)

    def rescale(self, ct: CKKSCiphertext) -> CKKSCiphertext:
        """Divide by the last prime with rounding, consuming one level."""
        if ct.level < 2:
            raise ValueError("modulus chain exhausted")
        last = self.ring.primes[ct.level - 1]
        return CKKSCiphertext(self.ring.divide_by_last(ct.c0),
                              self.ring.divide_by_last(ct.c1), ct.scale / last)

    def _align(self, x: CKKSCiphertext,
               y: CKKSCiphertext) -> tuple[CKKSCiphertext, CKKSCiphertext]:
        level = min(x.level, y.level)
        return self.drop_to(x, level), self.drop_to(y, level)

    # -- evaluation --------------------------------------------------------
    def add(self, x: CKKSCiphertext, y: CKKSCiphertext) -> CKKSCiphertext:
        x, y = self._align(x, y)
        if abs(x.scale - y.scale) > 1e-9 * x.scale:
            raise ValueError("scales differ; use match_scale first")
        return CKKSCiphertext(self.ring.add(x.c0, y.c0),
                              self.ring.add(x.c1, y.c1), x.scale)

    def add_plain(self, x: CKKSCiphertext,
                  values: np.ndarray) -> CKKSCiphertext:
        m = self.encode(values, x.scale, x.level)
        return CKKSCiphertext(self.ring.add(x.c0, m), x.c1, x.scale)

    def mul_plain(self, x: CKKSCiphertext, values: np.ndarray,
                  scale: float | None = None) -> CKKSCiphertext:
        """Slot-wise product with a plaintext (not rescaled)."""
        scale = self.scale if scale is None else scale
        m = self.encode(values, scale, x.level)
        return CKKSCiphertext(self.ring.mul(x.c0, m), self.ring.mul(x.c1, m),
                              x.scale * scale)

    def match_scale(self, x: CKKSCiphertext, level: int,
                    scale: float) -> CKKSCiphertext:
        """Bring ``x`` to exactly ``(level, scale)`` at the cost of one level."""
        x = self.drop_to(x, level + 1)
        plain_scale = scale * self.ring.primes[level] / x.scale
        out = self.rescale(self.mul_plain(x, 1.0, plain_scale))
        out.scale = scale
        return out

    def multiply(self, x: CKKSCiphertext, y: CKKSCiphertext,
                 rescale: bool = True) -> CKKSCiphertext:
        """Ciphertext product with relinearisation."""
        x, y = self._align(x, y)
        ring = self.ring
        d0 = ring.mul(x.c0, y.c0)
        d1 = ring.add(ring.mul(x.c0, y.c1), ring.mul(x.c1, y.c0))
        k0, k1 = keys.key_switch(self.key_ring, ring.mul(x.c1, y.c1),
                                 self.relin_key)
        out = CKKSCiphertext(ring.add(d0, k0), ring.add(d1, k1),
                             x.scale * y.scale)
        return self.rescale(out) if rescale else out

    # -- Galois operations -------------------------------------------------
    def _galois_element(self, step: int) -> int:
        return pow(3, step % self.slots, 2 * self.n)

    def make_galois_keys(self, steps: list[int],
                         conjugation: bool = False) -> None:
        elements = [self._galois_element(k) for k in steps]
        if conjugation:
            elements.append(2 * self.n - 1)
        s = self.ring.from_ints(self.sk.coeffs, self.top)
        for g in elements:
            if g != 1 and g not in self.galois_keys:
                self.galois_keys[g] = keys.generate_switch_key(
                    self.key_ring, self.sk, self.ring.automorphism(s, g),
                    self.rng)

    def _apply_galois(self, x: CKKSCiphertext, g: int) -> CKKSCiphertext:
        if g == 1:
            return x
        if g not in self.galois_keys:
            raise KeyError(f"no Galois key for element {g}")
        c0 = self.ring.automorphism(x.c0, g)
        c1 = self.ring.automorphism(x.c1, g)
        k0, k1 = keys.key_switch(self.key_ring, c1, self.galois_keys[g])
        return CKKSCiphertext(self.ring.add(c0, k0), k1, x.scale)

    def rotate(self, x: CKKSCiphertext, step: int) -> CKKSCiphertext:
        """Rotate the slot vector left by ``step``."""
        return self._apply_galois(x, self._galois_element(step))

    def conjugate(self, x: CKKSCiphertext) -> CKKSCiphertext:
        return self._apply_galois(x, 2 * self.n - 1)
