"""Binary-input channel models and log-likelihood-ratio (LLR) front ends.

Conventions: bit 0 maps to BPSK symbol +1 and bit 1 to -1.  An LLR is
``log P(y|0) / P(y|1)``, so a positive LLR favours the bit 0.
"""
from __future__ import annotations

import numpy as np

#: LLR magnitude used for noiseless observations (a "certain" bit).
LLR_CERTAIN = 30.0


def bpsk(bits: np.ndarray) -> np.ndarray:
    """Map bits {0,1} to symbols {+1,-1}."""
    return 1.0 - 2.0 * np.asarray(bits, dtype=float)


def ebn0_to_sigma(ebn0_db: float, rate: float) -> float:
    """Noise standard deviation of a unit-energy BPSK/AWGN channel.

    ``sigma^2 = 1 / (2 R Eb/N0)`` with Eb/N0 given in dB.
    """
    if not 0 < rate <= 1:
        raise ValueError("rate must lie in (0, 1]")
    ebn0 = 10.0 ** (ebn0_db / 10.0)
    return float(np.sqrt(1.0 / (2.0 * rate * ebn0)))


def awgn_channel(bits: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Transmit ``bits`` over BPSK/AWGN and return the channel LLRs ``2y/sigma^2``."""
    y = bpsk(bits) + sigma * rng.standard_normal(np.shape(bits))
    return 2.0 * y / sigma ** 2


def bec_channel(bits: np.ndarray, eps: float, rng: np.random.Generator) -> np.ndarray:
    """Binary erasure channel with erasure probability ``eps``; erased bits get LLR 0."""
    bits = np.asarray(bits)
    erased = rng.random(bits.shape) < eps
    llr = LLR_CERTAIN * bpsk(bits)
    llr[erased] = 0.0
    return llr


def bsc_channel(bits: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    """Binary symmetric channel with crossover ``p``; returns the matching LLRs."""
    bits = np.asarray(bits)
    flips = (rng.random(bits.shape) < p).astype(bits.dtype)
    received = bits ^ flips
    mag = np.log((1.0 - p) / p)
    return mag * bpsk(received)
