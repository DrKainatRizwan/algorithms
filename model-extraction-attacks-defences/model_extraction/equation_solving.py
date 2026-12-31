"""Exact recovery of linear models from probabilities or from labels alone."""

from __future__ import annotations

import numpy as np

from .oracle import Oracle
from .victims import SoftmaxRegression


def extract_softmax(oracle: Oracle, dim: int, n_queries: int | None = None,
                    seed: int = 0) -> SoftmaxRegression:
    """Solve ``log(p_k / p_0) = (w_k - w_0).x + (b_k - b_0)`` by least squares.

    With exact probabilities ``dim + 1`` queries in general position suffice.
    The result is expressed relative to class 0, which leaves every predicted
    probability unchanged.
    """
    n = n_queries or dim + 1
    if n < dim + 1:
        raise ValueError("need at least dim + 1 queries")
    x = np.random.default_rng(seed).normal(size=(n, dim))
    p = oracle(x)
    classes = p.shape[1]
    design = np.hstack([x, np.ones((n, 1))])
    weights = np.zeros((classes, dim))
    bias = np.zeros(classes)
    for k in range(1, classes):
        # Rounded APIs can report exact zeros, which carry no usable equation.
        keep = (p[:, k] > 0) & (p[:, 0] > 0)
        target = np.log(p[keep, k]) - np.log(p[keep, 0])
        theta = np.linalg.lstsq(design[keep], target, rcond=None)[0]
        weights[k], bias[k] = theta[:-1], theta[-1]
    return SoftmaxRegression(weights, bias)


def extract_label_only_linear(oracle: Oracle, dim: int, n_boundary: int | None = None,
                              tol: float = 1e-10, seed: int = 0,
                              scale: float = 3.0) -> tuple[np.ndarray, float]:
    """Recover ``(w, b)`` of ``sign(w.x + b)`` using only 0/1 labels.

    Points on the decision boundary are located by bisection between inputs of
    opposite label (Lowd and Meek); the hyperplane through them is the null
    vector of ``[X, 1]``. ``oracle`` must return one label per row. The answer
    is normalised to ``||w|| = 1``.
    """
    rng = np.random.default_rng(seed)
    probe = rng.normal(0.0, scale, (64, dim))
    for _ in range(20):
        labels = oracle(probe)
        if 0 < labels.sum() < len(labels):
            break
        scale *= 2.0
        probe = rng.normal(0.0, scale, (64, dim))
    else:
        raise RuntimeError("could not find inputs of both classes")
    positive, negative = probe[labels == 1], probe[labels == 0]
    m = n_boundary or dim + 4
    a = positive[rng.integers(len(positive), size=m)]
    b = negative[rng.integers(len(negative), size=m)]
    while np.max(np.linalg.norm(a - b, axis=1)) > tol:
        mid = 0.5 * (a + b)
        is_pos = oracle(mid)[:, None] == 1
        a, b = np.where(is_pos, mid, a), np.where(is_pos, b, mid)
    design = np.hstack([0.5 * (a + b), np.ones((m, 1))])
    null = np.linalg.svd(design)[2][-1]
    null /= np.linalg.norm(null[:-1])
    if positive[0] @ null[:-1] + null[-1] < 0:
        null = -null
    return null[:-1], float(null[-1])
