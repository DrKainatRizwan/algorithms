"""Anonymity measurement and timing-correlation attacks on mixes."""
from __future__ import annotations

import numpy as np


def entropy_bits(p: np.ndarray) -> float:
    """Shannon entropy in bits of a probability vector."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def simulate_sg_mix(n: int, rate: float, mean_delay: float, seed: int
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Stop-and-go mix: Poisson arrivals, i.i.d. exponential delays."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1.0 / rate, n))
    departures = arrivals + rng.exponential(mean_delay, n)
    return arrivals, departures


def timing_attack(arrivals: np.ndarray, departures: np.ndarray, mean_delay: float
                  ) -> tuple[float, float]:
    """Bayesian adversary linking each output to inputs by delay likelihood.

    Returns (top-1 accuracy, mean posterior entropy in bits). Message j enters
    at arrivals[j] and leaves at departures[j]; the adversary sees only times.
    """
    n = len(arrivals)
    delta = departures[:, None] - arrivals[None, :]
    like = np.where(delta >= 0, np.exp(-np.clip(delta, 0, None) / mean_delay) / mean_delay, 0.0)
    post = like / np.maximum(like.sum(axis=1, keepdims=True), 1e-300)
    acc = float((post.argmax(axis=1) == np.arange(n)).mean())
    ent = float(np.mean([entropy_bits(row) for row in post]))
    return acc, ent


def batch_mix_cascade_entropy(n: int, mixes: int, corrupt: set[int], seed: int,
                              trials: int = 3000) -> float:
    """Empirical entropy of the target's final position through a mix cascade.

    Corrupt mixes reveal their permutation (the adversary undoes them), so only
    honest mixes contribute uncertainty. With one honest mix the position is
    uniform (log2 n bits); with none it is fully known (0 bits).
    """
    honest = [m for m in range(mixes) if m not in corrupt]
    if not honest:
        return 0.0
    rng = np.random.default_rng(seed)
    counts = np.zeros(n)
    for _ in range(trials):
        loc = 0
        for _m in honest:
            perm = rng.permutation(n)
            loc = int(perm[loc])
        counts[loc] += 1
    return entropy_bits(counts / counts.sum())
