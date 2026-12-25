"""Cheap upper and lower bounds on the optimal POMDP value function."""

from __future__ import annotations

import numpy as np

from .exact import AlphaSet
from .model import POMDP


def mdp_q(model: POMDP, tol: float = 1e-9, max_iter: int = 10_000) -> np.ndarray:
    """Q-values of the fully observable MDP.

    Iteration starts above the fixed point, so every iterate is an upper bound.
    """
    top = max(model.R.max(), 0.0) / (1 - model.gamma)
    Q = np.where(model.terminal[:, None], 0.0, top)
    for _ in range(max_iter):
        new = model.R + model.gamma * (model.T @ Q.max(axis=1)).T
        if np.max(np.abs(new - Q)) < tol:
            return new
        Q = new
    return Q


def qmdp_vectors(model: POMDP) -> AlphaSet:
    """QMDP policy: one vector per action, assuming uncertainty vanishes next step."""
    Q = mdp_q(model)
    return AlphaSet(Q.T.copy(), np.arange(model.n_actions))


def fib_q(model: POMDP, tol: float = 1e-8, max_iter: int = 2000) -> np.ndarray:
    """Fast Informed Bound (Hauskrecht, 2000), tighter than QMDP.

    The maximisation over next actions is taken once per observation rather
    than once per next state.
    """
    Q = mdp_q(model)
    for _ in range(max_iter):
        new = np.empty_like(Q)
        for a in range(model.n_actions):
            total = np.zeros(model.n_states)
            for o in range(model.n_obs):
                inner = model.T[a] @ (model.Z[a][:, o][:, None] * Q)
                total += inner.max(axis=1)
            new[:, a] = model.R[:, a] + model.gamma * total
        done = np.max(np.abs(new - Q)) < tol
        Q = new
        if done:
            break
    return Q


def blind_policy_vectors(model: POMDP) -> AlphaSet:
    """Lower bound from the policies that repeat a single action forever."""
    eye = np.eye(model.n_states)
    vectors = np.array([np.linalg.solve(eye - model.gamma * model.T[a], model.R[:, a])
                        for a in range(model.n_actions)])
    return AlphaSet(vectors, np.arange(model.n_actions))


class SawtoothBound:
    """Point-based upper bound with sawtooth interpolation.

    Stores values at the simplex corners plus a set of interior belief points.
    Each interior point induces a cone-shaped correction to the corner
    hyperplane; the bound is the lowest of these and of the initial FIB vectors.
    """

    def __init__(self, model: POMDP, q_init: np.ndarray | None = None) -> None:
        self.q_init = fib_q(model) if q_init is None else q_init
        self.corners = self.q_init.max(axis=1)
        self.points = np.empty((0, model.n_states))
        self.values = np.empty(0)

    def value(self, b: np.ndarray) -> float:
        base = float(b @ self.corners)
        best = min(base, float(np.max(b @ self.q_init)))
        if len(self.values):
            drop = self.values - self.points @ self.corners
            ratio = np.where(self.points > 0,
                             b / np.where(self.points > 0, self.points, 1.0), np.inf)
            best = min(best, base + float(np.min(drop * ratio.min(axis=1))))
        return best

    def add(self, b: np.ndarray, value: float) -> None:
        """Record that ``value`` is an upper bound at belief ``b``."""
        support = np.flatnonzero(b > 1e-12)
        if len(support) == 1:
            s = int(support[0])
            self.corners[s] = min(self.corners[s], value)
            return
        if value >= self.value(b) - 1e-10:
            return
        if len(self.values):
            same = np.all(np.abs(self.points - b) < 1e-12, axis=1)
            self.points, self.values = self.points[~same], self.values[~same]
        self.points = np.vstack([self.points, b])
        self.values = np.append(self.values, value)
