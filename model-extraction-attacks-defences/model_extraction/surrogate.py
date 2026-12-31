"""Learning-based extraction: train a substitute model on the oracle's answers."""

from __future__ import annotations

import numpy as np

from .oracle import Oracle
from .victims import MLP

STRATEGIES = ("random", "uncertainty", "jacobian")


def fidelity(a: MLP, b: MLP, x: np.ndarray) -> float:
    """Fraction of inputs on which two classifiers predict the same label."""
    return float(np.mean(a.predict_proba(x).argmax(1) == b.predict_proba(x).argmax(1)))


def _select(strategy: str, model: MLP, x: np.ndarray, n: int,
            rng: np.random.Generator, scale: float) -> np.ndarray:
    """Choose the next ``n`` query inputs."""
    dim = x.shape[1]
    if strategy == "random":
        return rng.normal(0.0, scale, (n, dim))
    if strategy == "uncertainty":
        pool = rng.normal(0.0, scale, (10 * n, dim))
        top2 = np.sort(model.predict_proba(pool), axis=1)[:, -2:]
        return pool[np.argsort(top2[:, 1] - top2[:, 0])[:n]]
    # Jacobian-based augmentation: step from old points along the gradient sign.
    base = x[rng.choice(len(x), n, replace=n > len(x))]
    labels = model.predict_proba(base).argmax(1)
    step = rng.choice([-1.0, 1.0], (n, 1)) * 0.5
    return base + step * np.sign(model.input_gradient(base, labels))


def extract_surrogate(oracle: Oracle, dim: int, budget: int, strategy: str = "random",
                      hidden: int = 48, rounds: int = 4, scale: float = 3.0,
                      seed: int = 0, epochs: int = 40) -> MLP:
    """Spend exactly ``budget`` queries and return the substitute classifier.

    The oracle may return probabilities or one-hot labels; either is used
    directly as the training target.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    if budget < rounds:
        raise ValueError("budget must be at least the number of rounds")
    rng = np.random.default_rng(seed)
    sizes = [len(part) for part in np.array_split(np.arange(budget), rounds)]
    x = rng.normal(0.0, scale, (sizes[0], dim))
    y = oracle(x)
    model = MLP(dim, hidden, y.shape[1], seed).fit(x, y, epochs=epochs)
    for n in sizes[1:]:
        fresh = _select(strategy, model, x, n, rng, scale)
        x, y = np.vstack([x, fresh]), np.vstack([y, oracle(fresh)])
        model = MLP(dim, hidden, y.shape[1], seed).fit(x, y, epochs=epochs)
    return model
