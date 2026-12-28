"""Apprenticeship learning by feature expectation matching.

``projection_method`` is the projection variant of Abbeel and Ng (2004); it
is Frank-Wolfe applied to the distance between the expert's feature
expectations and the convex hull of achievable ones.  ``mwal`` is the
multiplicative-weights game solver of Syed and Schapire (2008), which can
even improve on a sub-optimal demonstrator when reward signs are known.

Both return a *mixed* policy: draw one component at the start of an episode
with the given probability and follow it throughout.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mdp import Array, TabularMDP, feature_expectations, greedy_policy, q_values


@dataclass
class MixedPolicy:
    """A lottery over deterministic policies."""

    policies: list[Array]
    probabilities: Array
    mus: Array
    reward_weights: Array
    margins: list[float] = field(default_factory=list)

    @property
    def feature_expectations(self) -> Array:
        return self.probabilities @ self.mus

    def value(self, weights: Array) -> float:
        """Expected return under the linear reward ``weights``."""
        return float(weights @ self.feature_expectations)


def best_response(mdp: TabularMDP, weights: Array) -> tuple[Array, Array]:
    """Optimal policy for ``weights`` and its feature expectations."""
    q, _ = q_values(mdp, mdp.reward(weights))
    policy = greedy_policy(q)
    return policy, feature_expectations(mdp, policy)


def projection_method(
    mdp: TabularMDP,
    expert_mu: Array,
    iterations: int = 100,
    epsilon: float = 1e-3,
) -> MixedPolicy:
    """Abbeel-Ng projection algorithm.

    Stops once the mixture is within ``epsilon`` of the expert in feature
    space, which bounds the value gap for every ``||w||_2 <= 1``.
    """
    uniform = np.full(
        (mdp.horizon, mdp.n_states, mdp.n_actions), 1.0 / mdp.n_actions
    )
    policies = [uniform]
    mus = [feature_expectations(mdp, uniform)]
    probs = [1.0]
    bar = mus[0].copy()
    margins: list[float] = []
    direction = expert_mu - bar
    for _ in range(iterations):
        direction = expert_mu - bar
        margins.append(float(np.linalg.norm(direction)))
        if margins[-1] <= epsilon:
            break
        policy, mu = best_response(mdp, direction)
        step = mu - bar
        denom = float(step @ step)
        alpha = 0.0 if denom == 0 else float(np.clip(step @ direction / denom, 0, 1))
        if alpha <= 0.0:  # the expert lies outside the achievable polytope
            break
        probs = [p * (1.0 - alpha) for p in probs] + [alpha]
        policies.append(policy)
        mus.append(mu)
        bar = bar + alpha * step
    norm = np.linalg.norm(direction)
    weights = direction / norm if norm > 0 else direction
    return MixedPolicy(policies, np.array(probs), np.array(mus), weights, margins)


def mwal(
    mdp: TabularMDP,
    expert_mu: Array,
    signs: Array | None = None,
    iterations: int = 100,
) -> MixedPolicy:
    """Multiplicative weights apprenticeship learning.

    Args:
        mdp: environment with features in ``[0, 1]``.
        expert_mu: demonstrator feature expectations.
        signs: optional ``+1 / -1`` per feature giving the known direction of
            preference.  Without it both directions are kept, so the learner
            can only try to match the expert.
        iterations: number of game rounds.
    """
    k = mdp.n_features
    if signs is None:
        basis = np.vstack([np.eye(k), -np.eye(k)])
    else:
        basis = np.diag(np.asarray(signs, dtype=float))
    scale = float(np.sum(mdp.gamma ** np.arange(mdp.horizon)))
    n = len(basis)
    eta = np.sqrt(8.0 * np.log(max(n, 2)) / iterations)
    log_weights = np.zeros(n)
    policies, mus, margins = [], [], []
    mean_w = np.zeros(k)
    for _ in range(iterations):
        lam = np.exp(log_weights - log_weights.max())
        lam /= lam.sum()
        w = lam @ basis
        policy, mu = best_response(mdp, w)
        policies.append(policy)
        mus.append(mu)
        mean_w += w / iterations
        payoff = basis @ (mu - expert_mu) / scale
        log_weights -= eta * payoff
        margins.append(float(np.min(basis @ (np.mean(mus, axis=0) - expert_mu))))
    probs = np.full(iterations, 1.0 / iterations)
    return MixedPolicy(policies, probs, np.array(mus), mean_w, margins)
