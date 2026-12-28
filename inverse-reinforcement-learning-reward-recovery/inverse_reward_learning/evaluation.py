"""Ways of judging a learned reward.

Rewards are only identifiable up to transformations that leave behaviour
unchanged, such as positive rescaling and potential-based shaping (Ng, Harada
and Russell, 1999).  Comparing raw weights is therefore misleading.  Regret
measures behaviour directly; the EPIC distance (Gleave et al., 2021) compares
reward functions after cancelling shaping and scale.
"""

from __future__ import annotations

import numpy as np

from .mdp import Array, TabularMDP, greedy_policy, policy_value, q_values


def optimal_value(mdp: TabularMDP, reward: Array) -> float:
    """Best achievable expected return."""
    _, v = q_values(mdp, reward)
    return float(mdp.start @ v[0])


def regret(mdp: TabularMDP, true_reward: Array, learned_reward: Array) -> float:
    """Return lost, under the true reward, by planning with the learned one."""
    q, _ = q_values(mdp, learned_reward)
    achieved = policy_value(mdp, greedy_policy(q), true_reward)
    return optimal_value(mdp, true_reward) - achieved


def normalised_return(mdp: TabularMDP, policy: Array, true_reward: Array) -> float:
    """Score of ``policy``: 0 for uniformly random, 1 for optimal."""
    uniform = np.full_like(policy, 1.0 / mdp.n_actions)
    low = policy_value(mdp, uniform, true_reward)
    high = optimal_value(mdp, true_reward)
    if np.isclose(high, low):
        return 1.0
    return (policy_value(mdp, policy, true_reward) - low) / (high - low)


def shape_reward(reward: Array, potential: Array, gamma: float) -> Array:
    """Add ``gamma * phi(s') - phi(s)`` to an ``(S, A, S)`` reward."""
    return reward + gamma * potential[None, None, :] - potential[:, None, None]


def canonicalise(reward: Array, gamma: float) -> Array:
    """EPIC canonical form with uniform state and action distributions."""
    from_state = reward.mean(axis=(1, 2))  # E[R(x, A, S')] for each x
    total = from_state.mean()
    return (
        reward
        + gamma * from_state[None, None, :]
        - from_state[:, None, None]
        - gamma * total
    )


def epic_distance(first: Array, second: Array, gamma: float = 0.95) -> float:
    """Pearson distance between canonicalised ``(S, A, S)`` rewards, in [0, 1]."""
    x = canonicalise(first, gamma).ravel()
    y = canonicalise(second, gamma).ravel()
    x = x - x.mean()
    y = y - y.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    if norm == 0:
        raise ValueError("distance is undefined for a constant canonical reward")
    rho = float(np.clip(x @ y / norm, -1.0, 1.0))
    return float(np.sqrt((1.0 - rho) / 2.0))


def as_transition_reward(state_reward: Array, n_actions: int) -> Array:
    """Lift ``r(s)`` to the ``(S, A, S)`` form used by :func:`epic_distance`."""
    n = len(state_reward)
    return np.broadcast_to(state_reward[:, None, None], (n, n_actions, n)).copy()
