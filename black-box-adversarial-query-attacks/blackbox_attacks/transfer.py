"""Transfer attacks through a locally trained substitute model."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .models import MLP
from .oracle import Oracle


def train_substitute(
    oracle: Oracle,
    seed_x: np.ndarray,
    sizes: Sequence[int],
    rounds: int = 3,
    lam: float = 0.1,
    epochs: int = 20,
    max_set: int = 4000,
    seed: int = 0,
) -> MLP:
    """Jacobian-based dataset augmentation (Papernot et al., 2017).

    The oracle labels the current set, a substitute is fitted, and new points
    ``x + lam * sign(grad_x J(x, label))`` are synthesised. The sign of the step
    alternates every round.
    """
    x = np.atleast_2d(seed_x).copy()
    y = oracle.labels(x)
    model = MLP(sizes, seed=seed)
    for r in range(rounds):
        model.fit(x, y, epochs=epochs, seed=seed + r)
        if r == rounds - 1 or len(x) >= max_set:
            break
        direction = 1.0 if r % 2 == 0 else -1.0
        new = np.clip(x + direction * lam * np.sign(model.input_gradient(x, y)), 0, 1)
        new = new[: max_set - len(x)]
        x = np.concatenate([x, new])
        y = np.concatenate([y, oracle.labels(new)])
    model.fit(x, y, epochs=epochs, seed=seed + rounds)
    return model


def mi_fgsm(
    models: Sequence[MLP],
    x: np.ndarray,
    y: np.ndarray,
    eps: float,
    steps: int = 10,
    decay: float = 1.0,
) -> np.ndarray:
    """Momentum iterative FGSM on an ensemble of surrogates (Dong et al., 2018).

    Operates on a batch and needs no queries to the victim.
    """
    x = np.atleast_2d(x)
    y = np.atleast_1d(y)
    x_adv = x.copy()
    velocity = np.zeros_like(x)
    alpha = eps / steps
    for _ in range(steps):
        grad = sum(m.input_gradient(x_adv, y) for m in models) / len(models)
        grad = grad / (np.abs(grad).sum(axis=1, keepdims=True) + 1e-12)
        velocity = decay * velocity + grad
        x_adv = x_adv + alpha * np.sign(velocity)
        x_adv = np.clip(np.clip(x_adv, x - eps, x + eps), 0, 1)
    return x_adv
