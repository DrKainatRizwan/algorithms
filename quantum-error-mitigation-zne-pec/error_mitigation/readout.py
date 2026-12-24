"""Measurement (readout) errors and their mitigation.

Errors are modelled as independent per qubit, so the ``2^n x 2^n`` assignment
matrix is a tensor product and can be applied in ``O(n 2^n)`` time without
ever being formed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def apply_local(matrices: Sequence[np.ndarray], vector: np.ndarray) -> np.ndarray:
    """Apply ``matrices[0] (x) matrices[1] (x) ...`` to ``vector``."""
    n = len(matrices)
    tensor = np.asarray(vector, dtype=float).reshape((2,) * n)
    for q, matrix in enumerate(matrices):
        tensor = np.moveaxis(np.tensordot(matrix, tensor, axes=(1, q)), 0, q)
    return tensor.reshape(-1)


@dataclass(frozen=True)
class ReadoutModel:
    """Per-qubit flip probabilities ``e0 = P(1|0)`` and ``e1 = P(0|1)``."""

    e0: tuple[float, ...]
    e1: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.e0) != len(self.e1):
            raise ValueError("e0 and e1 must have equal length")
        if any(not 0.0 <= e < 0.5 for e in self.e0 + self.e1):
            raise ValueError("flip probabilities must lie in [0, 0.5)")

    def matrices(self) -> list[np.ndarray]:
        """Column-stochastic ``A[measured, true]`` for each qubit."""
        return [np.array([[1 - a, b], [a, 1 - b]]) for a, b in zip(self.e0, self.e1)]

    def corrupt(self, probs: np.ndarray) -> np.ndarray:
        return apply_local(self.matrices(), probs)

    def sample(self, probs: np.ndarray, shots: int, rng: np.random.Generator) -> np.ndarray:
        """Empirical frequencies of ``shots`` noisy measurements."""
        noisy = np.clip(self.corrupt(probs), 0.0, None)
        return rng.multinomial(shots, noisy / noisy.sum()) / shots


def calibrate(device: ReadoutModel, shots: int, rng: np.random.Generator) -> ReadoutModel:
    """Estimate the flip rates by preparing ``|0...0>`` and ``|1...1>``."""
    n = len(device.e0)
    rates = []
    for prepared in (0, 1):
        probs = np.zeros(2**n)
        probs[-1 if prepared else 0] = 1.0
        freq = device.sample(probs, shots, rng).reshape((2,) * n)
        flipped = 1 - prepared
        rates.append(
            tuple(
                float(min(np.take(freq, flipped, axis=q).sum(), 0.499))
                for q in range(n)
            )
        )
    return ReadoutModel(rates[0], rates[1])


def invert(model: ReadoutModel, measured: np.ndarray) -> np.ndarray:
    """Unconstrained inversion; unbiased but may return negative entries."""
    return apply_local([np.linalg.inv(a) for a in model.matrices()], measured)


def project_to_simplex(vector: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex (sort-based)."""
    ordered = np.sort(vector)[::-1]
    cumulative = np.cumsum(ordered) - 1.0
    rank = np.nonzero(ordered - cumulative / np.arange(1, len(vector) + 1) > 0)[0][-1]
    return np.maximum(vector - cumulative[rank] / (rank + 1), 0.0)


def bayesian_unfold(model: ReadoutModel, measured: np.ndarray, iterations: int = 50) -> np.ndarray:
    """D'Agostini iterative unfolding, an EM algorithm that stays non-negative."""
    matrices = model.matrices()
    transposed = [a.T for a in matrices]
    estimate = np.full(len(measured), 1.0 / len(measured))
    for _ in range(iterations):
        predicted = apply_local(matrices, estimate)
        ratio = np.divide(measured, predicted, out=np.zeros_like(predicted), where=predicted > 0)
        estimate = estimate * apply_local(transposed, ratio)
    return estimate / estimate.sum()
