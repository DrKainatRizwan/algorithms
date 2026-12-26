"""Synthetic image data and a fully connected classifier with manual gradients."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _prototypes(n_classes: int, side: int, rng: np.random.Generator) -> np.ndarray:
    """Return smooth zero-mean class templates built from low-frequency cosines."""
    grid = (np.arange(side) + 0.5) / side
    protos = np.zeros((n_classes, side, side))
    for c in range(n_classes):
        for u in range(4):
            for v in range(4):
                if u == 0 and v == 0:
                    continue
                wave = np.outer(np.cos(np.pi * u * grid), np.cos(np.pi * v * grid))
                protos[c] += rng.normal() * wave
        protos[c] /= np.abs(protos[c]).max()
    return protos


def make_dataset(
    n: int,
    n_classes: int = 5,
    side: int = 12,
    noise: float = 0.15,
    contrast: float = 0.3,
    seed: int = 0,
    template_seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``n`` flattened images in ``[0, 1]`` with labels.

    Templates depend only on ``template_seed`` so that training and test sets
    drawn with different ``seed`` values share the same classes.
    """
    protos = _prototypes(n_classes, side, np.random.default_rng(template_seed))
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, size=n)
    amp = contrast * rng.uniform(0.7, 1.3, size=(n, 1, 1))
    x = 0.5 + amp * protos[y] + noise * rng.standard_normal((n, side, side))
    return np.clip(x, 0.0, 1.0).reshape(n, side * side), y


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax with the usual max shift for stability."""
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    """Multi-layer perceptron with ReLU activations and softmax cross-entropy.

    ``sizes`` lists layer widths from input to output, e.g. ``(144, 64, 5)``.
    """

    def __init__(self, sizes: Sequence[int], seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.weights = [
            rng.standard_normal((a, b)) * np.sqrt(2.0 / a)
            for a, b in zip(sizes[:-1], sizes[1:])
        ]
        self.biases = [np.zeros(b) for b in sizes[1:]]

    def _forward(self, x: np.ndarray) -> list[np.ndarray]:
        acts = [x - 0.5]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = acts[-1] @ w + b
            acts.append(z if i == len(self.weights) - 1 else np.maximum(z, 0.0))
        return acts

    def logits(self, x: np.ndarray) -> np.ndarray:
        """Unnormalised class scores for a batch (or a single vector)."""
        return self._forward(np.atleast_2d(x))[-1]

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predicted labels for a batch."""
        return self.logits(x).argmax(axis=1)

    def _backward(
        self, acts: list[np.ndarray], delta: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        """Backpropagate ``delta = dL/dlogits``; also return ``dL/dx``."""
        gw: list[np.ndarray] = [np.empty(0)] * len(self.weights)
        gb: list[np.ndarray] = [np.empty(0)] * len(self.weights)
        for i in range(len(self.weights) - 1, -1, -1):
            gw[i] = acts[i].T @ delta
            gb[i] = delta.sum(axis=0)
            delta = delta @ self.weights[i].T
            if i > 0:
                delta = delta * (acts[i] > 0)
        return gw, gb, delta

    def input_gradient(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Gradient of the per-example cross-entropy with respect to inputs."""
        acts = self._forward(np.atleast_2d(x))
        delta = softmax(acts[-1])
        delta[np.arange(len(delta)), y] -= 1.0
        return self._backward(acts, delta)[2]

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        epochs: int = 15,
        lr: float = 3e-3,
        batch: int = 64,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> "MLP":
        """Train with mini-batch Adam and L2 regularisation."""
        rng = np.random.default_rng(seed)
        params = self.weights + self.biases
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch):
                idx = order[start:start + batch]
                acts = self._forward(x[idx])
                delta = softmax(acts[-1])
                delta[np.arange(len(idx)), y[idx]] -= 1.0
                gw, gb, _ = self._backward(acts, delta / len(idx))
                grads = [g + weight_decay * w for g, w in zip(gw, self.weights)] + gb
                step += 1
                for p, g, mi, vi in zip(params, grads, m, v):
                    mi *= 0.9
                    mi += 0.1 * g
                    vi *= 0.999
                    vi += 0.001 * g * g
                    p -= lr * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
        return self

    def accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
        """Fraction of correctly classified examples."""
        return float((self.predict(x) == y).mean())
