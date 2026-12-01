"""Synthetic stream generators and error evaluation helpers."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

STREAM_KINDS = ("uniform", "normal", "lognormal", "sorted", "reversed", "zipf", "bimodal")


def make_stream(kind: str, n: int, seed: int = 0) -> np.ndarray:
    """Generate n floats of the requested shape (deterministic given seed)."""
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        return rng.random(n)
    if kind == "normal":
        return rng.normal(size=n)
    if kind == "lognormal":
        return rng.lognormal(0.0, 1.5, size=n)
    if kind == "sorted":
        return np.arange(n, dtype=float)
    if kind == "reversed":
        return np.arange(n, dtype=float)[::-1].copy()
    if kind == "zipf":
        return rng.zipf(1.8, size=n).astype(float)
    if kind == "bimodal":
        mix = rng.random(n) < 0.3
        return np.where(mix, rng.normal(-5, 0.5, n), rng.normal(5, 1.0, n))
    raise ValueError(f"unknown stream kind {kind!r}")


def evaluate_rank_error(
    quantile_fn: Callable[[float], float],
    data: Sequence[float],
    qs: Sequence[float] = tuple(np.linspace(0.01, 0.99, 99)),
) -> float:
    """Maximum normalised rank error of quantile_fn over the query set.

    The error of an answer v for target q is the distance between q and the
    interval [F(v-), F(v)] of normalised ranks that v occupies, so ties are
    not penalised.
    """
    arr = np.sort(np.asarray(data, dtype=float))
    n = len(arr)
    worst = 0.0
    for q in qs:
        v = quantile_fn(float(q))
        lo = np.searchsorted(arr, v, side="left") / n
        hi = np.searchsorted(arr, v, side="right") / n
        err = 0.0 if lo <= q <= hi else min(abs(q - lo), abs(q - hi))
        worst = max(worst, err)
    return worst
