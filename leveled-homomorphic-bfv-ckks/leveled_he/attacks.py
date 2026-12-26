"""Passive key recovery against CKKS when decryptions are shared.

Decryption returns ``m' = c0 + c1*s`` including the noise.  Anyone who sees a
ciphertext together with its decryption can therefore solve the linear equation
``s = (m' - c0) / c1`` in the ring (Li and Micciancio, 2021).  Adding large
fresh noise before releasing results ("noise flooding") breaks the equation at
the price of precision.
"""

from __future__ import annotations

import numpy as np

from .ckks import CKKS, CKKSCiphertext


def recover_secret_from_decryption(scheme: CKKS, ct: CKKSCiphertext,
                                   released: np.ndarray) -> np.ndarray | None:
    """Try to recover the ternary secret from public data only.

    ``released`` is the full vector of ``N/2`` decrypted slots.  Returns the
    secret coefficients, or ``None`` if the solution is not ternary.
    """
    ring = scheme.ring
    m_prime = scheme.encode(released, ct.scale, ct.level)
    rhs = ring.ntt(ring.sub(m_prime, ct.c0))
    c1_hat = ring.ntt(ct.c1)
    for i, p in enumerate(ring.primes[:ct.level]):
        if np.any(c1_hat[i] == 0):
            continue  # c1 is not invertible modulo this prime
        inverse = np.array([pow(int(v), -1, p) for v in c1_hat[i]])
        spectrum = np.zeros((i + 1, ring.n), dtype=np.int64)
        spectrum[i] = rhs[i] * inverse % p
        s = ring.intt(spectrum)[i]
        s = np.where(s > p // 2, s - p, s)
        return s if np.abs(s).max() <= 1 else None
    return None


class FloodedDecryptor:
    """Release decryptions only after adding Gaussian noise of width ``sigma``.

    ``sigma`` is measured in units of polynomial coefficients; provable
    security needs it to exceed the ciphertext noise by a factor of about
    ``2^(lambda/2)``, far more than this demonstration requires.
    """

    def __init__(self, scheme: CKKS, sigma: float,
                 seed: int | None = None) -> None:
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        self.scheme = scheme
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)

    def decrypt(self, ct: CKKSCiphertext) -> np.ndarray:
        ring = self.scheme.ring
        noise = np.rint(self.rng.normal(0.0, self.sigma, ring.n))
        noisy = ring.add(self.scheme.decrypt_poly(ct),
                         ring.from_ints(noise.astype(np.int64), ct.level))
        return self.scheme.decode(noisy, ct.scale)
