"""Behaviour policies, trajectory logging and maximum-likelihood models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mdp import TabularMDP


@dataclass
class Dataset:
    """Fixed-length trajectories stored as ``(episodes, horizon)`` arrays."""

    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    behaviour_probs: np.ndarray
    n_states: int
    n_actions: int

    @property
    def n_episodes(self) -> int:
        return self.states.shape[0]

    @property
    def horizon(self) -> int:
        return self.states.shape[1]

    def subset(self, indices: np.ndarray) -> "Dataset":
        """Select (possibly repeated) episodes, e.g. for splits or bootstraps."""
        return Dataset(
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.behaviour_probs[indices],
            self.n_states,
            self.n_actions,
        )


def _sample_rows(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one categorical sample from each row of ``probs``."""
    cdf = np.cumsum(probs, axis=1)
    u = rng.random((probs.shape[0], 1)) * cdf[:, -1:]
    return np.minimum((cdf <= u).sum(axis=1), probs.shape[1] - 1)


def collect(
    mdp: TabularMDP,
    policy: np.ndarray,
    n_episodes: int,
    horizon: int,
    rng: np.random.Generator,
) -> Dataset:
    """Roll out ``n_episodes`` trajectories of the behaviour ``policy``."""
    shape = (n_episodes, horizon)
    states = np.zeros(shape, dtype=int)
    actions = np.zeros(shape, dtype=int)
    next_states = np.zeros(shape, dtype=int)
    rewards = np.zeros(shape)
    probs = np.zeros(shape)
    current = rng.choice(mdp.n_states, size=n_episodes, p=mdp.initial)
    for t in range(horizon):
        action = _sample_rows(policy[current], rng)
        successor = _sample_rows(mdp.transition[current, action], rng)
        noise = mdp.reward_noise * rng.standard_normal(n_episodes)
        states[:, t] = current
        actions[:, t] = action
        next_states[:, t] = successor
        rewards[:, t] = mdp.reward[current, action] + noise
        probs[:, t] = policy[current, action]
        current = successor
    return Dataset(states, actions, rewards, next_states, probs, mdp.n_states, mdp.n_actions)


@dataclass
class EmpiricalModel:
    """Count-based (maximum-likelihood) model of the logged transitions.

    State-action pairs never observed get a zero reward and a self-loop; every
    planner is expected to consult ``counts`` before trusting those entries.
    """

    counts: np.ndarray
    transition: np.ndarray
    reward: np.ndarray

    @classmethod
    def fit(cls, data: Dataset) -> "EmpiricalModel":
        s = data.states.ravel()
        a = data.actions.ravel()
        joint = np.zeros((data.n_states, data.n_actions, data.n_states))
        np.add.at(joint, (s, a, data.next_states.ravel()), 1.0)
        reward_sum = np.zeros((data.n_states, data.n_actions))
        np.add.at(reward_sum, (s, a), data.rewards.ravel())
        counts = joint.sum(axis=2)
        safe = np.maximum(counts, 1.0)
        transition = joint / safe[..., None]
        unseen_s, unseen_a = np.nonzero(counts == 0)
        transition[unseen_s, unseen_a, unseen_s] = 1.0
        return cls(counts, transition, reward_sum / safe)

    def behaviour(self) -> np.ndarray:
        """Estimated behaviour policy; uniform in states never visited."""
        totals = self.counts.sum(axis=1, keepdims=True)
        uniform = np.full_like(self.counts, 1.0 / self.counts.shape[1])
        return np.where(totals > 0, self.counts / np.maximum(totals, 1.0), uniform)


def epsilon_greedy(policy: np.ndarray, epsilon: float) -> np.ndarray:
    """Mix ``policy`` with the uniform policy."""
    return (1.0 - epsilon) * policy + epsilon / policy.shape[1]


def softmax_policy(q: np.ndarray, temperature: float) -> np.ndarray:
    """Boltzmann policy over action values."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    z = q / temperature
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)
