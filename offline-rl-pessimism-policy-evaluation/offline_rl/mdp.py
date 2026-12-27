"""Finite Markov decision processes with exact solvers, plus benchmark environments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TabularMDP:
    """A finite MDP.

    Attributes:
        transition: array ``(S, A, S)`` of next-state probabilities.
        reward: array ``(S, A)`` of expected rewards.
        initial: initial-state distribution of length ``S``.
        gamma: discount factor in ``[0, 1)``.
        reward_noise: standard deviation of Gaussian noise added to sampled
            rewards.  Sampled rewards are not clipped, so concentration bounds
            that assume bounded rewards require ``reward_noise == 0``.
    """

    transition: np.ndarray
    reward: np.ndarray
    initial: np.ndarray
    gamma: float = 0.95
    reward_noise: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.gamma < 1.0:
            raise ValueError("gamma must lie in [0, 1)")
        if not np.allclose(self.transition.sum(axis=2), 1.0):
            raise ValueError("transition rows must sum to one")
        if not np.isclose(self.initial.sum(), 1.0):
            raise ValueError("initial distribution must sum to one")

    @property
    def n_states(self) -> int:
        return self.transition.shape[0]

    @property
    def n_actions(self) -> int:
        return self.transition.shape[1]

    def evaluate(self, policy: np.ndarray) -> np.ndarray:
        """Exact infinite-horizon state values of a stochastic policy ``(S, A)``."""
        p_pi = np.einsum("sa,san->sn", policy, self.transition)
        r_pi = np.sum(policy * self.reward, axis=1)
        return np.linalg.solve(np.eye(self.n_states) - self.gamma * p_pi, r_pi)

    def value(self, policy: np.ndarray, horizon: int | None = None) -> float:
        """Expected discounted return from the initial distribution.

        With ``horizon`` set, only the first ``horizon`` rewards are counted,
        which is the quantity that trajectory-based estimators target.
        """
        if horizon is None:
            return float(self.initial @ self.evaluate(policy))
        v = np.zeros(self.n_states)
        for _ in range(horizon):
            v = np.sum(policy * (self.reward + self.gamma * self.transition @ v), axis=1)
        return float(self.initial @ v)

    def optimal_policy(self) -> np.ndarray:
        """Deterministic optimal policy obtained by exact policy iteration."""
        actions = np.zeros(self.n_states, dtype=int)
        while True:
            v = self.evaluate(one_hot(actions, self.n_actions))
            q = self.reward + self.gamma * self.transition @ v
            current = q[np.arange(self.n_states), actions]
            better = q.max(axis=1) > current + 1e-10
            if not better.any():
                return one_hot(actions, self.n_actions)
            actions = np.where(better, q.argmax(axis=1), actions)


def one_hot(actions: np.ndarray, n_actions: int) -> np.ndarray:
    """Turn a vector of actions into a deterministic ``(S, A)`` policy matrix."""
    return np.eye(n_actions)[actions]


def cliff_grid(size: int = 5, slip: float = 0.1, gamma: float = 0.95) -> TabularMDP:
    """Square grid with a cliff along the bottom edge.

    The agent starts bottom-left and must reach bottom-right.  Falling costs -1
    and returns the agent to the start; the goal pays +1 once and leads to an
    absorbing state.  With probability ``slip`` a uniformly random move is made.
    """
    n = size * size
    sink = n
    start = (size - 1) * size
    goal = n - 1
    cliff = set(range(start + 1, goal))
    moves = ((-1, 0), (1, 0), (0, -1), (0, 1))
    transition = np.zeros((n + 1, 4, n + 1))
    reward = np.zeros((n + 1, 4))
    for s in range(n + 1):
        for a in range(4):
            if s in (goal, sink):
                transition[s, a, sink] = 1.0
                reward[s, a] = 1.0 if s == goal else 0.0
                continue
            row, col = divmod(s, size)
            for b, (dr, dc) in enumerate(moves):
                prob = slip / 4 + (1.0 - slip if a == b else 0.0)
                nr = min(max(row + dr, 0), size - 1)
                nc = min(max(col + dc, 0), size - 1)
                target = nr * size + nc
                if target in cliff:
                    reward[s, a] -= prob
                    target = start
                transition[s, a, target] += prob
    initial = np.zeros(n + 1)
    initial[start] = 1.0
    return TabularMDP(transition, reward, initial, gamma)


def garnet(
    n_states: int = 30,
    n_actions: int = 4,
    branching: int = 3,
    gamma: float = 0.9,
    seed: int = 0,
) -> TabularMDP:
    """Random GARNET MDP: each state-action pair reaches ``branching`` successors."""
    rng = np.random.default_rng(seed)
    transition = np.zeros((n_states, n_actions, n_states))
    for s in range(n_states):
        for a in range(n_actions):
            successors = rng.choice(n_states, size=branching, replace=False)
            transition[s, a, successors] = rng.dirichlet(np.ones(branching))
    reward = rng.random((n_states, n_actions))
    initial = np.full(n_states, 1.0 / n_states)
    return TabularMDP(transition, reward, initial, gamma)


def noisy_arm_chain(length: int = 6, n_actions: int = 8, noise: float = 1.0) -> TabularMDP:
    """Chain where greedy planners are lured by rarely tried, noisy actions.

    Action 0 advances along the chain and pays 0.5.  Every other action has
    mean reward 0.3 and also advances, but all rewards carry Gaussian noise, so
    a few lucky samples make an inferior action look excellent.
    """
    transition = np.zeros((length, n_actions, length))
    for s in range(length):
        transition[s, :, (s + 1) % length] = 1.0
    reward = np.full((length, n_actions), 0.3)
    reward[:, 0] = 0.5
    initial = np.zeros(length)
    initial[0] = 1.0
    return TabularMDP(transition, reward, initial, 0.9, reward_noise=noise)
