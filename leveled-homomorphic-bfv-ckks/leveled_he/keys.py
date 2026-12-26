"""Key generation, noise sampling and hybrid RNS key switching.

Key switching turns a term ``d * s'`` (decryptable only with ``s'``) into a
pair ``(k0, k1)`` with ``k0 + k1*s = d*s' + small``.  The digits of ``d`` are
its residues modulo each ciphertext prime.  Key ``i`` encrypts
``P * e_i * s'`` modulo ``Q*P``, where ``P`` is an extra "special" prime and
``e_i`` is the CRT idempotent of limb ``i`` (1 in row ``i``, 0 elsewhere).
Dividing the result by ``P`` shrinks the accumulated noise by the same factor.
The idempotent property survives dropping primes, so one key serves all levels.

The key ring passed to these functions lists the ciphertext primes followed by
``P``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ring import RingContext

ERROR_ETA = 8  # centred binomial parameter, standard deviation 2


@dataclass
class SecretKey:
    coeffs: np.ndarray  # ternary integer vector of length N


@dataclass
class PublicKey:
    b: np.ndarray  # -(a*s + e)
    a: np.ndarray


@dataclass
class KeySwitchKey:
    """NTT-domain key of shape ``(limbs, 2, limbs + 1, N)``."""

    data: np.ndarray


def sample_ternary(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(-1, 2, size=n)


def sample_error(rng: np.random.Generator, n: int,
                 eta: int = ERROR_ETA) -> np.ndarray:
    """Centred binomial noise with variance ``eta / 2``."""
    return rng.binomial(eta, 0.5, size=n) - rng.binomial(eta, 0.5, size=n)


def sample_uniform(rng: np.random.Generator, ring: RingContext,
                   level: int) -> np.ndarray:
    return np.stack([rng.integers(0, p, size=ring.n)
                     for p in ring.primes[:level]])


def generate_secret_key(ring: RingContext,
                        rng: np.random.Generator) -> SecretKey:
    return SecretKey(sample_ternary(rng, ring.n))


def generate_public_key(ring: RingContext, sk: SecretKey,
                        rng: np.random.Generator) -> PublicKey:
    level = len(ring.primes)
    s = ring.from_ints(sk.coeffs, level)
    a = sample_uniform(rng, ring, level)
    e = ring.from_ints(sample_error(rng, ring.n), level)
    return PublicKey(ring.neg(ring.add(ring.mul(a, s), e)), a)


def generate_switch_key(key_ring: RingContext, sk: SecretKey,
                        source: np.ndarray,
                        rng: np.random.Generator) -> KeySwitchKey:
    """Build a key from the secret ``source`` (RNS form over Q) to ``sk``."""
    total = len(key_ring.primes)
    special = key_ring.primes[-1]
    s = key_ring.from_ints(sk.coeffs, total)
    data = np.empty((total - 1, 2, total, key_ring.n), dtype=np.int64)
    for i, p in enumerate(key_ring.primes[:-1]):
        a = sample_uniform(rng, key_ring, total)
        e = key_ring.from_ints(sample_error(rng, key_ring.n), total)
        b = key_ring.neg(key_ring.add(key_ring.mul(a, s), e))
        b[i] = (b[i] + source[i] * (special % p)) % p
        data[i, 0] = key_ring.ntt(b)
        data[i, 1] = key_ring.ntt(a)
    return KeySwitchKey(data)


def key_switch(key_ring: RingContext, d: np.ndarray,
               key: KeySwitchKey) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(k0, k1)`` with ``k0 + k1*s ~ d*source`` at the level of ``d``."""
    level = d.shape[0]
    limbs = [*range(level), len(key_ring.primes) - 1]
    ring = key_ring.select(limbs)
    acc = np.zeros((2, level + 1, ring.n), dtype=np.int64)
    for i in range(level):
        p = ring.primes[i]
        digit = np.where(d[i] > p // 2, d[i] - p, d[i])
        spectrum = ring.ntt(ring.from_ints(digit, level + 1))
        acc = (acc + spectrum * key.data[i][:, limbs]) % ring.q[:, None]
    out = ring.intt(acc)
    return ring.divide_by_last(out[0]), ring.divide_by_last(out[1])
