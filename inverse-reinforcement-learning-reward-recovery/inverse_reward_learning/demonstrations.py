"""Gridworld benchmarks, trajectory sampling and behaviour cloning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mdp import Array, TabularMDP

MOVES = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))  # stay, up, down, left, right


@dataclass(frozen=True)
class Trajectory:
    """One episode: ``states[t]`` was visited and ``actions[t]`` taken there."""

    states: Array
    actions: Array

    def __len__(self) -> int:
        return len(self.states)


def terrain_gridworld(
    size: int = 8,
    n_terrains: int = 4,
    slip: float = 0.1,
    horizon: int = 16,
    gamma: float = 1.0,
    seed: int = 0,
) -> TabularMDP:
    """Square grid whose cells carry a one-hot terrain type.

    Terrain ``0`` is the most common (plain ground); the last terrain is a
    rare target.  With probability ``slip`` the chosen move is replaced by a
    uniformly random one.  Different seeds give different maps over the same
    feature space, which is what reward transfer needs.
    """
    if n_terrains < 2 or size < 2 or not 0.0 <= slip <= 1.0:
        raise ValueError("invalid gridworld parameters")
    rng = np.random.default_rng(seed)
    n = size * size
    common = np.linspace(2.0, 1.0, n_terrains - 1)
    probs = np.append(common / common.sum() * 0.92, 0.08)
    kinds = rng.choice(n_terrains, size=n, p=probs)
    # Guarantee that every terrain appears at least once.
    kinds[rng.choice(n, size=n_terrains, replace=False)] = np.arange(n_terrains)
    intended = np.zeros((len(MOVES), n, n))
    for s in range(n):
        row, col = divmod(s, size)
        for a, (dr, dc) in enumerate(MOVES):
            r2 = min(max(row + dr, 0), size - 1)
            c2 = min(max(col + dc, 0), size - 1)
            intended[a, s, r2 * size + c2] = 1.0
    transitions = (1.0 - slip) * intended + slip * intended.mean(axis=0)
    return TabularMDP(
        transitions=transitions,
        features=np.eye(n_terrains)[kinds],
        start=np.full(n, 1.0 / n),
        horizon=horizon,
        gamma=gamma,
    )


def sample_trajectories(
    mdp: TabularMDP, policy: Array, n: int, seed: int = 0
) -> list[Trajectory]:
    """Roll out ``n`` independent episodes of a time dependent policy."""
    rng = np.random.default_rng(seed)
    cum_p = np.cumsum(mdp.transitions, axis=2)
    cum_pi = np.cumsum(policy, axis=2)

    def draw(cdf: Array) -> int:
        return int(min(np.searchsorted(cdf, rng.random() * cdf[-1], "right"),
                       len(cdf) - 1))

    episodes = []
    for _ in range(n):
        states = np.empty(mdp.horizon, dtype=int)
        actions = np.empty(mdp.horizon, dtype=int)
        s = draw(np.cumsum(mdp.start))
        for t in range(mdp.horizon):
            a = draw(cum_pi[t, s])
            states[t], actions[t] = s, a
            s = draw(cum_p[a, s])
        episodes.append(Trajectory(states, actions))
    return episodes


def trajectory_features(mdp: TabularMDP, trajectory: Trajectory) -> Array:
    """Discounted sum of features along one trajectory."""
    discounts = mdp.gamma ** np.arange(len(trajectory))
    return discounts @ mdp.features[trajectory.states]


def empirical_feature_expectations(
    mdp: TabularMDP, demos: list[Trajectory]
) -> Array:
    """Monte-Carlo estimate of the demonstrator's feature expectations."""
    if not demos:
        raise ValueError("need at least one demonstration")
    return np.mean([trajectory_features(mdp, d) for d in demos], axis=0)


def action_counts(mdp: TabularMDP, demos: list[Trajectory]) -> Array:
    """Counts ``N[t, s, a]`` of the demonstrated decisions."""
    counts = np.zeros((mdp.horizon, mdp.n_states, mdp.n_actions))
    for demo in demos:
        np.add.at(counts, (np.arange(len(demo)), demo.states, demo.actions), 1.0)
    return counts


def behaviour_cloning(
    mdp: TabularMDP, demos: list[Trajectory], smoothing: float = 0.1
) -> Array:
    """Stationary tabular imitation policy with additive smoothing.

    Unvisited states fall back to the uniform policy.  This is the baseline
    that reward learning is meant to beat: it cannot transfer to a new map.
    """
    if smoothing <= 0:
        raise ValueError("smoothing must be positive")
    counts = action_counts(mdp, demos).sum(axis=0) + smoothing
    stationary = counts / counts.sum(axis=1, keepdims=True)
    return np.repeat(stationary[None], mdp.horizon, axis=0)
