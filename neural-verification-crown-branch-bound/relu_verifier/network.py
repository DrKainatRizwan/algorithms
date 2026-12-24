"""Feed-forward ReLU networks, linear output specifications and PGD falsification.

A network with layers ``(W_1, b_1) ... (W_L, b_L)`` computes
``z_k = W_k a_{k-1} + b_k`` and ``a_k = max(z_k, 0)`` for ``k < L``; the output
is ``z_L``.  A specification ``(c, d)`` over an input box holds when
``c . f(x) + d >= 0`` for every ``x`` in the box.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class Network:
    """Fully connected ReLU network stored as lists of weights and biases."""

    weights: list[np.ndarray]
    biases: list[np.ndarray]

    def __post_init__(self) -> None:
        if not self.weights or len(self.weights) != len(self.biases):
            raise ValueError("weights and biases must be non-empty and aligned")
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            if w.ndim != 2 or b.shape != (w.shape[0],):
                raise ValueError(f"layer {i} has inconsistent shapes")
            if i and w.shape[1] != self.weights[i - 1].shape[0]:
                raise ValueError(f"layer {i} does not compose with layer {i - 1}")

    @classmethod
    def random(cls, sizes: Sequence[int], seed: int = 0) -> "Network":
        """He-initialised network with layer widths ``sizes``."""
        rng = np.random.default_rng(seed)
        weights = [rng.normal(0.0, np.sqrt(2.0 / n), (m, n))
                   for n, m in zip(sizes[:-1], sizes[1:])]
        biases = [rng.normal(0.0, 0.3, m) for m in sizes[1:]]
        return cls(weights, biases)

    @property
    def depth(self) -> int:
        """Number of affine layers."""
        return len(self.weights)

    @property
    def input_dim(self) -> int:
        return self.weights[0].shape[1]

    @property
    def output_dim(self) -> int:
        return self.weights[-1].shape[0]

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Evaluate a single input or a batch (rows)."""
        a = x
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            a = np.maximum(a @ w.T + b, 0.0)
        return a @ self.weights[-1].T + self.biases[-1]

    def input_gradient(self, x: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Gradient of ``c . f(x)`` with respect to a single input ``x``."""
        a, masks = x, []
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            z = w @ a + b
            masks.append(z > 0)
            a = np.where(masks[-1], z, 0.0)
        g = self.weights[-1].T @ c
        for w, mask in zip(reversed(self.weights[:-1]), reversed(masks)):
            g = w.T @ (g * mask)
        return g


@dataclass(frozen=True)
class Spec:
    """Linear output property ``c . f(x) + d >= 0``."""

    c: np.ndarray
    d: float = 0.0

    def value(self, net: Network, x: np.ndarray) -> float:
        return float(net.forward(x) @ self.c + self.d)


def robustness_specs(label: int, num_classes: int) -> list[Spec]:
    """One margin specification ``f_label - f_k >= 0`` for every ``k != label``."""
    specs = []
    for k in range(num_classes):
        if k != label:
            c = np.zeros(num_classes)
            c[label], c[k] = 1.0, -1.0
            specs.append(Spec(c))
    return specs


def pgd_attack(net: Network, spec: Spec, lower: np.ndarray, upper: np.ndarray,
               steps: int = 40, restarts: int = 5,
               seed: int = 0) -> tuple[float, np.ndarray]:
    """Minimise the specification by signed gradient descent inside the box.

    Returns the smallest value found and its input.  A negative value is a
    genuine counterexample; a positive one proves nothing.
    """
    rng = np.random.default_rng(seed)
    radius = (upper - lower) / 2
    best_x = (lower + upper) / 2
    best = spec.value(net, best_x)
    for restart in range(restarts):
        x = best_x.copy() if restart == 0 else rng.uniform(lower, upper)
        for step in range(steps):
            g = net.input_gradient(x, spec.c)
            x = np.clip(x - np.sign(g) * radius * 0.25 * (1 - step / steps), lower, upper)
            value = spec.value(net, x)
            if value < best:
                best, best_x = value, x.copy()
    return best, best_x
