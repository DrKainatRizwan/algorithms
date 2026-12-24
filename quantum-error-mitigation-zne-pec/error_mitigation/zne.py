"""Zero-noise extrapolation: noise amplification by folding, then fitting."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .circuits import Circuit, Gate


def fold_gates(circuit: Circuit, scale: float, seed: int | None = None) -> Circuit:
    """Replace gates ``G`` by ``G (G^+ G)^m`` until the length is ~``scale`` x.

    Every gate receives the same number of whole folds; the remainder is
    spread over a subset of gates, taken from the end of the circuit or, when
    ``seed`` is given, uniformly at random.
    """
    if scale < 1.0:
        raise ValueError("scale factor must be at least 1")
    n = len(circuit)
    if n == 0:
        return Circuit(circuit.n_qubits)
    total_folds = int(round((scale - 1.0) * n / 2.0))
    whole, extra = divmod(total_folds, n)
    if seed is None:
        chosen = set(range(n - extra, n))
    else:
        rng = np.random.default_rng(seed)
        chosen = set(rng.choice(n, size=extra, replace=False).tolist())
    gates: list[Gate] = []
    for i, gate in enumerate(circuit):
        gates.append(gate)
        for _ in range(whole + (i in chosen)):
            gates.extend((gate.inverse(), gate))
    return Circuit(circuit.n_qubits, gates)


def achieved_scale(original: Circuit, folded: Circuit) -> float:
    """Actual length ratio, which can differ from the requested scale."""
    return len(folded) / len(original)


def richardson_weights(scales: Sequence[float]) -> np.ndarray:
    """Lagrange weights that evaluate the interpolating polynomial at zero."""
    x = np.asarray(scales, dtype=float)
    if len(np.unique(x)) != len(x):
        raise ValueError("scale factors must be distinct")
    weights = np.ones_like(x)
    for i in range(len(x)):
        for k in range(len(x)):
            if k != i:
                weights[i] *= x[k] / (x[k] - x[i])
    return weights


def richardson(scales: Sequence[float], values: Sequence[float]) -> float:
    return float(richardson_weights(scales) @ np.asarray(values, dtype=float))


def polynomial_fit(scales: Sequence[float], values: Sequence[float], degree: int = 1) -> float:
    """Least-squares polynomial of the given degree, evaluated at zero."""
    if len(scales) <= degree:
        raise ValueError("need more points than the polynomial degree")
    design = np.vander(np.asarray(scales, dtype=float), degree + 1, increasing=True)
    coeffs, *_ = np.linalg.lstsq(design, np.asarray(values, dtype=float), rcond=None)
    return float(coeffs[0])


def exponential_fit(
    scales: Sequence[float], values: Sequence[float], asymptote: float | None = None
) -> float:
    """Fit ``a + b exp(-c x)`` with ``c > 0`` and return ``a + b``.

    With a known asymptote ``a`` the model is linearised with a logarithm.
    Otherwise ``c`` is found by a refined grid search, solving the linear
    least-squares problem for ``(a, b)`` at each candidate.
    """
    x = np.asarray(scales, dtype=float)
    y = np.asarray(values, dtype=float)
    if asymptote is not None:
        shifted = y - asymptote
        sign = np.sign(shifted[0])
        if sign == 0 or np.any(np.sign(shifted) != sign):
            raise ValueError("values must lie strictly on one side of the asymptote")
        slope, intercept = np.polyfit(x, np.log(np.abs(shifted)), 1)
        return float(asymptote + sign * np.exp(intercept))
    if len(x) < 3:
        raise ValueError("three points are needed to fit an unknown asymptote")

    def solve(c: float) -> tuple[float, float]:
        design = np.column_stack([np.ones_like(x), np.exp(-c * x)])
        coeffs, *_ = np.linalg.lstsq(design, y, rcond=None)
        return float(np.sum((design @ coeffs - y) ** 2)), float(coeffs.sum())

    low, high = 1e-3, 5.0
    for _ in range(4):
        grid = np.linspace(low, high, 101)
        best = int(np.argmin([solve(c)[0] for c in grid]))
        low, high = grid[max(best - 1, 0)], grid[min(best + 1, 100)]
    return solve(0.5 * (low + high))[1]


@dataclass(frozen=True)
class ZNEResult:
    value: float
    scales: tuple[float, ...]
    noisy_values: tuple[float, ...]


def zero_noise_extrapolate(
    circuit: Circuit,
    executor: Callable[[Circuit], float],
    scales: Sequence[float] = (1.0, 3.0, 5.0),
    extrapolator: Callable[[Sequence[float], Sequence[float]], float] = richardson,
) -> ZNEResult:
    """Run ``executor`` on folded copies of ``circuit`` and extrapolate."""
    folded = [fold_gates(circuit, s) for s in scales]
    actual = tuple(achieved_scale(circuit, f) for f in folded)
    values = tuple(executor(f) for f in folded)
    return ZNEResult(float(extrapolator(actual, values)), actual, values)
