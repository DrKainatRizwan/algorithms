"""Finite-horizon tabular MDPs with state features and exact planning.

Rewards are linear in state features, ``r(s) = features[s] @ w``, and a return
is ``sum_{t < H} gamma**t * r(s_t)``.  The value of any policy is therefore
``w @ mu``, where ``mu`` is its vector of discounted feature expectations.
Policies are time dependent arrays of shape ``(H, S, A)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


def logsumexp(x: Array, axis: int = -1) -> Array:
    """Numerically stable ``log(sum(exp(x)))`` along ``axis``."""
    peak = np.max(x, axis=axis, keepdims=True)
    total = np.log(np.sum(np.exp(x - peak), axis=axis, keepdims=True)) + peak
    return np.squeeze(total, axis=axis)


@dataclass(frozen=True)
class TabularMDP:
    """A controlled Markov chain together with a feature map.

    Attributes:
        transitions: ``P[a, s, s']``, probability of ``s'`` after ``a`` in ``s``.
        features: ``(S, K)`` matrix of state features.
        start: initial state distribution of length ``S``.
        horizon: number of decisions per episode.
        gamma: discount factor in ``(0, 1]``.
    """

    transitions: Array
    features: Array
    start: Array
    horizon: int
    gamma: float = 1.0

    def __post_init__(self) -> None:
        a, s, s2 = self.transitions.shape
        if s != s2 or self.features.shape[0] != s or self.start.shape != (s,):
            raise ValueError("inconsistent state dimension")
        if np.any(self.transitions < 0) or not np.allclose(
            self.transitions.sum(axis=2), 1.0
        ):
            raise ValueError("transition rows must be distributions")
        if not np.isclose(self.start.sum(), 1.0) or a < 1:
            raise ValueError("invalid start distribution or action set")
        if self.horizon < 1 or not 0.0 < self.gamma <= 1.0:
            raise ValueError("invalid horizon or discount")

    @property
    def n_states(self) -> int:
        return self.transitions.shape[1]

    @property
    def n_actions(self) -> int:
        return self.transitions.shape[0]

    @property
    def n_features(self) -> int:
        return self.features.shape[1]

    def reward(self, weights: Array) -> Array:
        """State reward vector induced by ``weights``."""
        return self.features @ weights


def q_values(mdp: TabularMDP, reward: Array) -> tuple[Array, Array]:
    """Optimal ``Q[t, s, a]`` and ``V[t, s]`` by backward induction."""
    q = np.empty((mdp.horizon, mdp.n_states, mdp.n_actions))
    v = np.zeros((mdp.horizon + 1, mdp.n_states))
    for t in range(mdp.horizon - 1, -1, -1):
        q[t] = reward[:, None] + mdp.gamma * (mdp.transitions @ v[t + 1]).T
        v[t] = q[t].max(axis=1)
    return q, v[:-1]


def greedy_policy(q: Array, tol: float = 1e-9) -> Array:
    """Greedy policy that splits probability evenly over tied actions."""
    best = q >= q.max(axis=-1, keepdims=True) - tol
    return best / best.sum(axis=-1, keepdims=True)


def boltzmann_policy(q: Array, beta: float) -> Array:
    """Noisily rational policy ``pi(a) proportional to exp(beta * Q(a))``."""
    z = beta * q
    return np.exp(z - logsumexp(z)[..., None])


def occupancy(mdp: TabularMDP, policy: Array) -> Array:
    """State visitation probabilities ``d[t, s]`` under ``policy``."""
    d = np.zeros((mdp.horizon, mdp.n_states))
    d[0] = mdp.start
    for t in range(mdp.horizon - 1):
        flow = d[t][:, None] * policy[t]  # (S, A)
        d[t + 1] = np.einsum("sa,asn->n", flow, mdp.transitions)
    return d


def feature_expectations(mdp: TabularMDP, policy: Array) -> Array:
    """Exact discounted feature expectations of ``policy``."""
    discounts = mdp.gamma ** np.arange(mdp.horizon)
    return (discounts @ occupancy(mdp, policy)) @ mdp.features


def policy_value(mdp: TabularMDP, policy: Array, reward: Array) -> float:
    """Expected discounted return of ``policy`` under ``reward``."""
    discounts = mdp.gamma ** np.arange(mdp.horizon)
    return float(discounts @ occupancy(mdp, policy) @ reward)
