"""Control with eligibility traces: SARSA(lambda), Watkins's Q(lambda) and
true online SARSA(lambda), all with linear action values.

Action values are ``q(s, a) = W[a] @ x(s)`` where ``x`` is any state
feature map (one-hot for tabular problems, tile coding otherwise).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

FeatureFn = Callable[[object], np.ndarray]


@dataclass
class TraceAgent:
    """Linear action-value learner with eligibility traces.

    ``method`` selects the update rule: ``"sarsa"`` (accumulating or
    replacing traces), ``"watkins"`` (Q(lambda), traces cut after
    exploratory actions) or ``"true_online"`` (dutch traces).
    """

    n_features: int
    n_actions: int
    alpha: float = 0.1
    gamma: float = 1.0
    lam: float = 0.9
    epsilon: float = 0.1
    method: str = "sarsa"
    trace: str = "accumulating"
    seed: int = 0
    W: np.ndarray = field(init=False)
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        if self.method not in ("sarsa", "watkins", "true_online"):
            raise ValueError(f"unknown method {self.method!r}")
        if self.trace not in ("accumulating", "replacing"):
            raise ValueError(f"unknown trace {self.trace!r}")
        self.W = np.zeros((self.n_actions, self.n_features))
        self.rng = np.random.default_rng(self.seed)

    # -- policy -------------------------------------------------------
    def q_values(self, x: np.ndarray) -> np.ndarray:
        return self.W @ x

    def greedy(self, x: np.ndarray) -> int:
        q = self.q_values(x)
        best = np.flatnonzero(q >= q.max() - 1e-9)
        return int(self.rng.choice(best))

    def act(self, x: np.ndarray) -> int:
        """Epsilon-greedy action with random tie-breaking."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy(x)

    # -- learning -----------------------------------------------------
    def run_episode(self, env, features: FeatureFn, max_steps: int = 10_000,
                    learn: bool = True) -> tuple[float, int]:
        """Play one episode; returns ``(total reward, steps)``."""
        gamma, lam, alpha = self.gamma, self.lam, self.alpha
        Z = np.zeros_like(self.W)
        q_old = 0.0
        x = features(env.reset())
        a = self.act(x)
        total, steps = 0.0, 0
        for _ in range(max_steps):
            s2, r, done = env.step(a)
            total += r
            steps += 1
            x2 = features(s2) if not done else np.zeros_like(x)
            a2 = self.act(x2) if not done else 0
            if not learn:
                x, a = x2, a2
                if done:
                    break
                continue
            q = float(self.W[a] @ x)
            if done:
                q2 = 0.0
            elif self.method == "watkins":
                q2 = float(self.q_values(x2).max())
            else:
                q2 = float(self.W[a2] @ x2)
            delta = r + gamma * q2 - q

            if self.method == "true_online":
                Z *= gamma * lam
                Z[a] += (1.0 - alpha * gamma * lam * float(Z[a] @ x)) * x
                self.W += alpha * (delta + q - q_old) * Z
                self.W[a] -= alpha * (q - q_old) * x
                q_old = q2
            else:
                Z *= gamma * lam
                if self.trace == "accumulating":
                    Z[a] += x
                else:
                    active = x > 0
                    Z[:, active] = 0.0
                    Z[a, active] = 1.0
                self.W += alpha * delta * Z
                if self.method == "watkins" and not done:
                    if self.W[a2] @ x2 < self.q_values(x2).max() - 1e-12:
                        Z[:] = 0.0  # exploratory action: cut the traces
            x, a = x2, a2
            if done:
                break
        return total, steps

    def train(self, env, features: FeatureFn, episodes: int,
              max_steps: int = 10_000) -> list[float]:
        """Run ``episodes`` learning episodes; return per-episode returns."""
        return [self.run_episode(env, features, max_steps)[0]
                for _ in range(episodes)]


def greedy_path(agent: TraceAgent, env, features: FeatureFn,
                max_steps: int = 200) -> tuple[list[int], bool]:
    """Follow the greedy policy; return visited states and goal flag."""
    s = env.reset()
    path = [s]
    for _ in range(max_steps):
        a = agent.greedy(features(s))
        s, _, done = env.step(a)
        path.append(s)
        if done:
            return path, True
    return path, False
