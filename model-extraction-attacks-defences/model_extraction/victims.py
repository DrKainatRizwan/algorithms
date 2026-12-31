"""Target models that the attacks try to steal."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax, numerically stabilised."""
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def make_blobs(n: int, dim: int, classes: int, seed: int,
               centre_seed: int = 7,
               spread: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian mixture with two clusters per class (not linearly separable).

    ``centre_seed`` fixes the distribution, ``seed`` fixes the sample drawn.
    Smaller ``spread`` (of the cluster centres) makes the classes overlap more.
    """
    centres = np.random.default_rng(centre_seed).normal(0.0, spread, (2 * classes, dim))
    rng = np.random.default_rng(seed)
    comp = rng.integers(0, 2 * classes, n)
    return centres[comp] + rng.normal(0.0, 0.8, (n, dim)), comp % classes


@dataclass
class SoftmaxRegression:
    """Multinomial logistic regression ``softmax(Wx + b)``."""

    weights: np.ndarray
    bias: np.ndarray

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Class probabilities for each row of ``x``."""
        return softmax(x @ self.weights.T + self.bias)

    @classmethod
    def random(cls, dim: int, classes: int, seed: int) -> "SoftmaxRegression":
        """A model with standard normal parameters."""
        rng = np.random.default_rng(seed)
        return cls(rng.normal(size=(classes, dim)), rng.normal(size=classes))


@dataclass
class ReLUNet:
    """One-hidden-layer network ``f(x) = v . relu(Wx + b) + c`` with scalar output."""

    w: np.ndarray
    b: np.ndarray
    v: np.ndarray
    c: float = 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Raw scalar outputs (logits) for each row of ``x``."""
        return np.maximum(x @ self.w.T + self.b, 0.0) @ self.v + self.c

    @classmethod
    def random(cls, dim: int, hidden: int, seed: int) -> "ReLUNet":
        """Random network whose hyperplanes pass near the origin."""
        rng = np.random.default_rng(seed)
        return cls(rng.normal(size=(hidden, dim)), rng.normal(size=hidden),
                   rng.normal(size=hidden), float(rng.normal()))


class MLP:
    """Two-layer ReLU classifier trained with Adam on soft or hard targets."""

    def __init__(self, dim: int, hidden: int, classes: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.params = [
            rng.normal(0.0, np.sqrt(2.0 / dim), (dim, hidden)), np.zeros(hidden),
            rng.normal(0.0, np.sqrt(1.0 / hidden), (hidden, classes)), np.zeros(classes),
        ]
        self.seed = seed

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Class probabilities for each row of ``x``."""
        w1, b1, w2, b2 = self.params
        return softmax(np.maximum(x @ w1 + b1, 0.0) @ w2 + b2)

    def input_gradient(self, x: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Gradient of the chosen class probability with respect to each input."""
        w1, _, w2, _ = self.params
        p = self.predict_proba(x)
        pk = p[np.arange(len(x)), labels][:, None]
        dz = -p * pk
        dz[np.arange(len(x)), labels] += pk[:, 0]
        active = (x @ w1 + self.params[1]) > 0
        return ((dz @ w2.T) * active) @ w1.T

    def fit(self, x: np.ndarray, targets: np.ndarray, epochs: int = 60,
            lr: float = 0.01, batch: int = 64, decay: float = 1e-4) -> "MLP":
        """Minimise cross-entropy against the target distributions ``targets``."""
        rng = np.random.default_rng(self.seed + 1)
        m = [np.zeros_like(p) for p in self.params]
        s = [np.zeros_like(p) for p in self.params]
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch):
                idx = order[start:start + batch]
                xb = x[idx]
                w1, b1, w2, b2 = self.params
                z = xb @ w1 + b1
                h = np.maximum(z, 0.0)
                dz2 = (softmax(h @ w2 + b2) - targets[idx]) / len(idx)
                dz1 = (dz2 @ w2.T) * (z > 0)
                grads = [xb.T @ dz1 + decay * w1, dz1.sum(0),
                         h.T @ dz2 + decay * w2, dz2.sum(0)]
                step += 1
                for i, g in enumerate(grads):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    s[i] = 0.999 * s[i] + 0.001 * g * g
                    m_hat = m[i] / (1 - 0.9 ** step)
                    s_hat = s[i] / (1 - 0.999 ** step)
                    self.params[i] -= lr * m_hat / (np.sqrt(s_hat) + 1e-8)
        return self


def train_mlp(x: np.ndarray, labels: np.ndarray, classes: int, hidden: int = 32,
              seed: int = 0, epochs: int = 40) -> MLP:
    """Train an :class:`MLP` on integer labels."""
    model = MLP(x.shape[1], hidden, classes, seed)
    return model.fit(x, np.eye(classes)[labels], epochs=epochs)


@dataclass
class Node:
    """Internal node (``feature``/``threshold``) or leaf (``leaf_id``)."""

    feature: int = -1
    threshold: float = 0.0
    left: "Node | None" = None
    right: "Node | None" = None
    leaf_id: int = -1


@dataclass
class DecisionTree:
    """Axis-aligned tree on the unit hypercube.

    Each leaf returns a distinct identifier, modelling APIs whose confidence
    values are unique per leaf.
    """

    root: Node
    dim: int
    n_leaves: int = field(default=0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Leaf identifier for each row of ``x``."""
        out = np.empty(len(x), dtype=int)
        for i, row in enumerate(x):
            node = self.root
            while node.leaf_id < 0:
                node = node.left if row[node.feature] < node.threshold else node.right
            out[i] = node.leaf_id
        return out

    @classmethod
    def random(cls, dim: int, depth: int, seed: int) -> "DecisionTree":
        """Grow a full tree, splitting each cell away from its edges."""
        rng = np.random.default_rng(seed)
        count = 0

        def grow(lo: np.ndarray, hi: np.ndarray, level: int) -> Node:
            nonlocal count
            if level == depth:
                count += 1
                return Node(leaf_id=count - 1)
            j = int(rng.integers(dim))
            t = float(lo[j] + (hi[j] - lo[j]) * rng.uniform(0.25, 0.75))
            left_hi, right_lo = hi.copy(), lo.copy()
            left_hi[j] = right_lo[j] = t
            return Node(j, t, grow(lo, left_hi, level + 1), grow(right_lo, hi, level + 1))

        root = grow(np.zeros(dim), np.ones(dim), 0)
        return cls(root, dim, count)
