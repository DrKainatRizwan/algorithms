"""Small environments used to study eligibility traces.

* :class:`RandomWalk`   - the classic N-state chain for prediction.
* :class:`CliffWalking` - 4x12 gridworld with a cliff, for control.
* :class:`MountainCar`  - continuous-state task solved with tile coding.

All environments share a minimal interface: ``reset() -> state`` and
``step(action) -> (next_state, reward, done)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Episode:
    """One finished episode for prediction.

    ``X[t]`` is the feature vector of state ``S_t`` (``t = 0..T-1``) and
    ``R[t]`` the reward ``R_{t+1}`` received after leaving it.  The state
    ``S_T`` is terminal and has an implicit all-zero feature vector.
    """

    X: np.ndarray
    R: np.ndarray

    def __len__(self) -> int:
        return len(self.R)


class RandomWalk:
    """Symmetric random walk on ``n`` non-terminal states.

    Terminating on the left gives ``left_reward`` and on the right
    ``right_reward``.  Start in the middle state.
    """

    def __init__(self, n: int = 19, left_reward: float = -1.0,
                 right_reward: float = 1.0, seed: int = 0) -> None:
        if n < 3 or n % 2 == 0:
            raise ValueError("n must be odd and >= 3")
        self.n = n
        self.left_reward = left_reward
        self.right_reward = right_reward
        self.rng = np.random.default_rng(seed)
        self.state = n // 2

    def reset(self) -> int:
        self.state = self.n // 2
        return self.state

    def step(self, action: int = 0) -> tuple[int | None, float, bool]:
        move = -1 if self.rng.random() < 0.5 else 1
        s = self.state + move
        if s < 0:
            return None, self.left_reward, True
        if s >= self.n:
            return None, self.right_reward, True
        self.state = s
        return s, 0.0, False

    def run_episode(self) -> Episode:
        """Sample a full episode with one-hot features."""
        s = self.reset()
        states: list[int] = []
        rewards: list[float] = []
        while True:
            states.append(s)
            s2, r, done = self.step()
            rewards.append(r)
            if done:
                break
            s = s2  # type: ignore[assignment]
        X = np.zeros((len(states), self.n))
        X[np.arange(len(states)), states] = 1.0
        return Episode(X, np.array(rewards))

    def true_values(self, gamma: float = 1.0) -> np.ndarray:
        """Exact state values by solving the Bellman linear system."""
        n = self.n
        P = np.zeros((n, n))
        b = np.zeros(n)
        for i in range(n):
            for move in (-1, 1):
                j = i + move
                if j < 0:
                    b[i] += 0.5 * self.left_reward
                elif j >= n:
                    b[i] += 0.5 * self.right_reward
                else:
                    P[i, j] += 0.5
        return np.linalg.solve(np.eye(n) - gamma * P, b)


class CliffWalking:
    """Sutton & Barto's cliff-walking gridworld (4 rows x 12 columns)."""

    ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left
    n_actions = 4

    def __init__(self, rows: int = 4, cols: int = 12) -> None:
        self.rows, self.cols = rows, cols
        self.start = (rows - 1, 0)
        self.goal = (rows - 1, cols - 1)
        self.n_states = rows * cols
        self.pos = self.start

    def encode(self, pos: tuple[int, int]) -> int:
        return pos[0] * self.cols + pos[1]

    def is_cliff(self, pos: tuple[int, int]) -> bool:
        return pos[0] == self.rows - 1 and 0 < pos[1] < self.cols - 1

    def reset(self) -> int:
        self.pos = self.start
        return self.encode(self.pos)

    def step(self, action: int) -> tuple[int, float, bool]:
        dr, dc = self.ACTIONS[action]
        r = min(max(self.pos[0] + dr, 0), self.rows - 1)
        c = min(max(self.pos[1] + dc, 0), self.cols - 1)
        new = (r, c)
        if self.is_cliff(new):
            self.pos = self.start
            return self.encode(self.pos), -100.0, False
        self.pos = new
        return self.encode(new), -1.0, new == self.goal


class MountainCar:
    """Mountain car with the standard Sutton & Barto dynamics."""

    n_actions = 3
    x_range = (-1.2, 0.6)
    v_range = (-0.07, 0.07)

    def __init__(self, seed: int = 0, max_steps: int = 1000) -> None:
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.x = -0.5
        self.v = 0.0
        self.t = 0

    def reset(self) -> tuple[float, float]:
        self.x = float(self.rng.uniform(-0.6, -0.4))
        self.v = 0.0
        self.t = 0
        return self.x, self.v

    def step(self, action: int) -> tuple[tuple[float, float], float, bool]:
        self.v += 0.001 * (action - 1) - 0.0025 * math.cos(3 * self.x)
        self.v = min(max(self.v, self.v_range[0]), self.v_range[1])
        self.x += self.v
        if self.x <= self.x_range[0]:
            self.x, self.v = self.x_range[0], 0.0
        self.t += 1
        done = self.x >= self.x_range[1] or self.t >= self.max_steps
        return (self.x, self.v), -1.0, done

    @property
    def reached_goal(self) -> bool:
        return self.x >= self.x_range[1]
