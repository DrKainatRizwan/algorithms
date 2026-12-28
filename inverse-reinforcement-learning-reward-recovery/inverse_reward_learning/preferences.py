"""Reward learning from pairwise trajectory preferences.

A Bradley-Terry model states that trajectory ``i`` is preferred to ``j`` with
probability ``sigmoid(w @ (phi_i - phi_j))``.  This is the linear form of
T-REX (Brown et al., 2019).  Queries can be chosen actively by the D-optimal
criterion on a Laplace approximation of the posterior.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .mdp import Array


def sigmoid(x: Array) -> Array:
    """Logistic function evaluated without overflow."""
    return np.exp(-np.logaddexp(0.0, -x))


def fit_bradley_terry(
    differences: Array, labels: Array, l2: float = 1e-2, iterations: int = 50
) -> tuple[Array, Array]:
    """Newton's method for penalised logistic regression without intercept.

    Args:
        differences: ``(n, K)`` feature differences ``phi_i - phi_j``.
        labels: ``1`` if ``i`` was preferred, else ``0``.
        l2: ridge penalty; must be positive so that the optimum is finite.
        iterations: maximum Newton steps.

    Returns:
        The MAP weights and the Hessian there (the Laplace precision).
    """
    if l2 <= 0:
        raise ValueError("l2 must be positive")
    k = differences.shape[1]

    def loss(w: Array) -> float:
        z = differences @ w
        return float(np.sum(np.logaddexp(0.0, z) - labels * z) + 0.5 * l2 * w @ w)

    w = np.zeros(k)
    for _ in range(iterations):
        p = sigmoid(differences @ w)
        grad = differences.T @ (p - labels) + l2 * w
        hess = (differences * (p * (1 - p))[:, None]).T @ differences
        hess += l2 * np.eye(k)
        if np.linalg.norm(grad) < 1e-8:
            break
        direction = np.linalg.solve(hess, grad)
        t = 1.0
        while t > 1e-8 and loss(w - t * direction) > loss(w) - 1e-4 * t * grad @ direction:
            t *= 0.5
        w = w - t * direction
    p = sigmoid(differences @ w)
    hess = (differences * (p * (1 - p))[:, None]).T @ differences + l2 * np.eye(k)
    return w, hess


def information_scores(candidates: Array, weights: Array, precision: Array) -> Array:
    """Log-determinant gain ``log(1 + p(1-p) x' H^-1 x)`` of each query."""
    p = sigmoid(candidates @ weights)
    solved = np.linalg.solve(precision, candidates.T).T
    leverage = np.sum(candidates * solved, axis=1)
    return np.log1p(p * (1 - p) * leverage)


def learn_from_preferences(
    features: Array,
    oracle: Callable[[int, int], int],
    n_queries: int,
    active: bool = True,
    l2: float = 0.1,
    pool: int = 200,
    seed: int = 0,
) -> Array:
    """Query an annotator about pairs of trajectories and fit the reward.

    Args:
        features: ``(n, K)`` summed features of the available trajectories.
        oracle: returns ``1`` if the first index is preferred, else ``0``.
        n_queries: annotation budget.
        active: choose the most informative pair from a random pool instead
            of a uniformly random pair.
        l2: prior precision of the weights.
        pool: candidate pairs examined per active query.
        seed: random seed.
    """
    n = len(features)
    if n < 2 or n_queries < 1:
        raise ValueError("need two trajectories and a positive budget")
    rng = np.random.default_rng(seed)
    diffs: list[Array] = []
    labels: list[int] = []
    w = np.zeros(features.shape[1])
    precision = l2 * np.eye(features.shape[1])
    for _ in range(n_queries):
        size = pool if active else 1
        first = rng.integers(n, size=size)
        second = (first + rng.integers(1, n, size=size)) % n
        pick = 0
        if active:
            cand = features[first] - features[second]
            pick = int(np.argmax(information_scores(cand, w, precision)))
        i, j = int(first[pick]), int(second[pick])
        diffs.append(features[i] - features[j])
        labels.append(oracle(i, j))
        w, precision = fit_bradley_terry(np.array(diffs), np.array(labels), l2)
    return w
