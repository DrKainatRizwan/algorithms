"""Discrete discounted POMDP model, Bayes filtering and generative sampling."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field

import numpy as np


@dataclass
class POMDP:
    """A finite POMDP with a discounted infinite-horizon objective.

    Attributes:
        T: transition tensor, ``T[a, s, s2] = P(s2 | s, a)``.
        Z: observation tensor, ``Z[a, s2, o] = P(o | a, s2)``.
        R: expected immediate reward, ``R[s, a]``.
        gamma: discount factor in ``(0, 1)``.
        b0: initial belief.
        terminal: mask of absorbing zero-reward states that end an episode.
    """

    T: np.ndarray
    Z: np.ndarray
    R: np.ndarray
    gamma: float
    b0: np.ndarray
    terminal: np.ndarray | None = None
    name: str = "pomdp"
    action_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.T = np.asarray(self.T, dtype=float)
        self.Z = np.asarray(self.Z, dtype=float)
        self.R = np.asarray(self.R, dtype=float)
        self.b0 = np.asarray(self.b0, dtype=float)
        n_a, n_s = self.T.shape[0], self.T.shape[1]
        if self.T.shape != (n_a, n_s, n_s) or self.Z.shape[:2] != (n_a, n_s):
            raise ValueError("inconsistent transition/observation shapes")
        if self.R.shape != (n_s, n_a) or self.b0.shape != (n_s,):
            raise ValueError("inconsistent reward/belief shapes")
        for name, dist in (("T", self.T), ("Z", self.Z), ("b0", self.b0)):
            if np.any(dist < -1e-12) or not np.allclose(dist.sum(axis=-1), 1.0):
                raise ValueError(f"{name} is not a probability distribution")
        if not 0.0 < self.gamma < 1.0:
            raise ValueError("gamma must lie in (0, 1)")
        if self.terminal is None:
            self.terminal = np.zeros(n_s, dtype=bool)
        if not self.action_names:
            self.action_names = [f"a{i}" for i in range(n_a)]
        # Plain lists make single-sample draws several times faster than numpy.
        self._t_cdf = np.cumsum(self.T, axis=-1).tolist()
        self._z_cdf = np.cumsum(self.Z, axis=-1).tolist()
        self._rewards = self.R.tolist()

    @property
    def n_states(self) -> int:
        return self.T.shape[1]

    @property
    def n_actions(self) -> int:
        return self.T.shape[0]

    @property
    def n_obs(self) -> int:
        return self.Z.shape[2]

    def observation_probs(self, b: np.ndarray, a: int) -> np.ndarray:
        """Return ``P(o | b, a)`` for every observation."""
        return (b @ self.T[a]) @ self.Z[a]

    def update(self, b: np.ndarray, a: int, o: int) -> np.ndarray:
        """Bayes filter: posterior belief after taking ``a`` and observing ``o``."""
        joint = (b @ self.T[a]) * self.Z[a][:, o]
        total = joint.sum()
        if total <= 0.0:
            raise ValueError("observation has zero probability under this belief")
        return joint / total

    def successors(self, b: np.ndarray, a: int) -> tuple[np.ndarray, np.ndarray]:
        """All posteriors at once: ``(P(o), beliefs[o, s])``.

        Rows belonging to impossible observations are zero.
        """
        joint = ((b @ self.T[a])[:, None] * self.Z[a]).T
        probs = joint.sum(axis=1)
        beliefs = np.divide(joint, probs[:, None], out=np.zeros_like(joint),
                            where=probs[:, None] > 0)
        return probs, beliefs

    def step(self, s: int, a: int, rng: np.random.Generator) -> tuple[int, int, float]:
        """Sample ``(next_state, observation, reward)`` from the generative model."""
        s2 = min(bisect_right(self._t_cdf[a][s], rng.random()), len(self._t_cdf[a]) - 1)
        row = self._z_cdf[a][s2]
        o = min(bisect_right(row, rng.random()), len(row) - 1)
        return s2, o, self._rewards[s][a]

    def sample_state(self, b: np.ndarray, rng: np.random.Generator) -> int:
        """Draw a state from a belief."""
        return int(rng.choice(self.n_states, p=b / b.sum()))
