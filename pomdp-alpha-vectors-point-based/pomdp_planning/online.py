"""Online Monte-Carlo planning (POMCP) and simulation-based policy evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from .model import POMDP


class _Node:
    """A history node with visit statistics for each action."""

    __slots__ = ("visits", "n", "q", "children")

    def __init__(self, n_actions: int) -> None:
        self.visits = 0
        self.n = np.zeros(n_actions, dtype=int)
        self.q = np.zeros(n_actions)
        self.children: dict[tuple[int, int], _Node] = {}


class Policy(Protocol):
    """Stateful agent interface used by :func:`evaluate_policy`."""

    def reset(self) -> None: ...
    def act(self) -> int: ...
    def observe(self, action: int, obs: int) -> None: ...


class POMCP:
    """Partially Observable Monte-Carlo Planning (Silver and Veness, 2010).

    UCT over action-observation histories with a particle belief. Only the
    generative model ``model.step`` is queried during search. Rollouts are
    uniformly random unless ``rollout_action`` supplies a default action
    (domain knowledge that can reduce the variance of leaf estimates a lot).
    """

    def __init__(self, model: POMDP, simulations: int = 1000, exploration: float = 20.0,
                 depth: int = 30, particles: int = 500, seed: int = 0,
                 rollout_action: int | None = None) -> None:
        self.model = model
        self.simulations = simulations
        self.exploration = exploration
        self.depth = depth
        self.n_particles = particles
        self.rng = np.random.default_rng(seed)
        self.rollout_action = rollout_action
        self.reset()

    def reset(self) -> None:
        self.particles = self.rng.choice(self.model.n_states, size=self.n_particles,
                                         p=self.model.b0)
        self.root = _Node(self.model.n_actions)

    def belief(self) -> np.ndarray:
        """Empirical distribution of the particle set."""
        counts = np.bincount(self.particles, minlength=self.model.n_states)
        return counts / counts.sum()

    def act(self) -> int:
        """Search from the current belief and return the greedy root action."""
        for s in self.rng.choice(self.particles, size=self.simulations):
            self._simulate(int(s), self.root, 0)
        q = np.where(self.root.n > 0, self.root.q, -np.inf)
        return int(np.argmax(q))

    def _select(self, node: _Node) -> int:
        untried = np.flatnonzero(node.n == 0)
        if untried.size:
            return int(self.rng.choice(untried))
        bonus = self.exploration * np.sqrt(np.log(node.visits) / node.n)
        return int(np.argmax(node.q + bonus))

    def _rollout(self, s: int, depth: int) -> float:
        total, discount = 0.0, 1.0
        for _ in range(depth, self.depth):
            if self.model.terminal[s]:
                break
            a = (self.rollout_action if self.rollout_action is not None
                 else int(self.rng.integers(self.model.n_actions)))
            s, _, r = self.model.step(s, a, self.rng)
            total += discount * r
            discount *= self.model.gamma
        return total

    def _simulate(self, s: int, node: _Node, depth: int) -> float:
        if depth >= self.depth or self.model.terminal[s]:
            return 0.0
        a = self._select(node)
        s2, o, r = self.model.step(s, a, self.rng)
        child = node.children.get((a, o))
        if child is None:
            node.children[(a, o)] = _Node(self.model.n_actions)
            ret = r + self.model.gamma * self._rollout(s2, depth + 1)
        else:
            ret = r + self.model.gamma * self._simulate(s2, child, depth + 1)
        node.visits += 1
        node.n[a] += 1
        node.q[a] += (ret - node.q[a]) / node.n[a]
        return ret

    def observe(self, action: int, obs: int) -> None:
        """Advance the particle filter and re-root the search tree."""
        moved = np.array([self.model.step(int(s), action, self.rng)[0]
                          for s in self.particles])
        weights = self.model.Z[action][moved, obs]
        if weights.sum() <= 0:
            # Particle deprivation: recover from states that can emit the reading.
            weights = self.model.Z[action][:, obs]
            moved = np.arange(self.model.n_states)
        self.particles = self.rng.choice(moved, size=self.n_particles,
                                         p=weights / weights.sum())
        self.root = self.root.children.get((action, obs), _Node(self.model.n_actions))


class BeliefAgent:
    """Tracks the exact belief and applies a belief-to-action rule."""

    def __init__(self, model: POMDP, rule: Callable[[np.ndarray], int]) -> None:
        self.model = model
        self.rule = rule
        self.reset()

    def reset(self) -> None:
        self.b = self.model.b0.copy()

    def act(self) -> int:
        return self.rule(self.b)

    def observe(self, action: int, obs: int) -> None:
        self.b = self.model.update(self.b, action, obs)


@dataclass
class Evaluation:
    """Monte-Carlo estimate of the discounted return."""

    mean: float
    stderr: float
    mean_length: float

    def interval(self, z: float = 1.96) -> tuple[float, float]:
        return self.mean - z * self.stderr, self.mean + z * self.stderr


def evaluate_policy(model: POMDP, policy: Policy | Callable[[np.ndarray], int],
                    episodes: int = 200, horizon: int = 100, seed: int = 0) -> Evaluation:
    """Simulate episodes and average the discounted return.

    ``policy`` is either a stateful agent or a function from belief to action.
    """
    agent: Policy = (policy if hasattr(policy, "act")
                     else BeliefAgent(model, policy))  # type: ignore[arg-type]
    rng = np.random.default_rng(seed)
    returns, lengths = np.zeros(episodes), np.zeros(episodes)
    for ep in range(episodes):
        agent.reset()
        s = model.sample_state(model.b0, rng)
        discount = 1.0
        for t in range(horizon):
            if model.terminal[s]:
                break
            a = agent.act()
            s, o, r = model.step(s, a, rng)
            agent.observe(a, o)
            returns[ep] += discount * r
            discount *= model.gamma
            lengths[ep] = t + 1
    stderr = float(returns.std(ddof=1) / np.sqrt(episodes)) if episodes > 1 else 0.0
    return Evaluation(float(returns.mean()), stderr, float(lengths.mean()))
