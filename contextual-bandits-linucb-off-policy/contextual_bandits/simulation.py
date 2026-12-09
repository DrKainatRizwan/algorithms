"""Online interaction loop and regret bookkeeping."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class RunResult:
    """Per-round pseudo-regret and cumulative regret of one run."""
    regret: np.ndarray

    @property
    def cumulative(self) -> np.ndarray:
        return np.cumsum(self.regret)


def run_online(env, policy, horizon: int, seed: int = 0) -> RunResult:
    """Play ``horizon`` rounds; regret uses expected (noise-free) rewards."""
    rng = np.random.default_rng(seed)
    X = env.sample_contexts(horizon)
    means = env.mean_rewards(X)
    best = means.max(axis=1)
    regret = np.empty(horizon)
    for t in range(horizon):
        a = policy.select(X[t], rng)
        r = env.sample_reward(X[t], a)
        policy.update(X[t], a, r)
        regret[t] = best[t] - means[t, a]
    return RunResult(regret)


def run_many(make_env: Callable[[int], object], make_policy: Callable[[object], object],
             horizon: int, seeds: list[int]) -> np.ndarray:
    """Mean cumulative regret curve across seeds."""
    curves = []
    for s in seeds:
        env = make_env(s)
        curves.append(run_online(env, make_policy(env), horizon, seed=s).cumulative)
    return np.mean(curves, axis=0)
