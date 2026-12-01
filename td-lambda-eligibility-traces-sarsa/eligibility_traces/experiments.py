"""Reusable experiment drivers used by the demo and the benchmarks."""
from __future__ import annotations

import numpy as np

from .control import TraceAgent
from .envs import CliffWalking, MountainCar, RandomWalk
from .features import TileCoder
from .prediction import (n_step_td, offline_lambda_return, rms_error,
                         td_lambda, true_online_td_lambda)


def random_walk_rms(method: str, lam: float, alpha: float, n_states: int = 19,
                    episodes: int = 10, runs: int = 20, seed: int = 0) -> float:
    """Average RMS error over the first ``episodes`` episodes and ``runs`` runs."""
    errs = []
    for run in range(runs):
        env = RandomWalk(n_states, seed=seed + run)
        v = env.true_values()
        w = np.zeros(n_states)
        for _ in range(episodes):
            ep = env.run_episode()
            if method == "offline":
                w = offline_lambda_return(ep, w, alpha, 1.0, lam)
            elif method == "accumulating":
                w = td_lambda(ep, w, alpha, 1.0, lam, "accumulating")
            elif method == "replacing":
                w = td_lambda(ep, w, alpha, 1.0, lam, "replacing")
            elif method == "true_online":
                w = true_online_td_lambda(ep, w, alpha, 1.0, lam)
            elif method == "n_step":
                w = n_step_td(ep, w, alpha, 1.0, int(lam))
            else:
                raise ValueError(method)
            errs.append(rms_error(w, v))
    return float(np.mean(errs))


def best_over_alpha(method: str, lam: float, alphas, **kw) -> tuple[float, float]:
    """Return ``(best_alpha, best_rms)`` over a grid of step sizes."""
    results = [(random_walk_rms(method, lam, a, **kw), a) for a in alphas]
    err, a = min(results)
    return a, err


def cliff_learning(method: str, lam: float, episodes: int = 100, runs: int = 5,
                   alpha: float = 0.1, seed: int = 0) -> float:
    """Mean return per episode on the cliff (online performance)."""
    env = CliffWalking()
    tot = []
    for run in range(runs):
        agent = TraceAgent(env.n_states, env.n_actions, alpha=alpha, gamma=1.0,
                           lam=lam, epsilon=0.1, method=method, seed=seed + run)
        feats = lambda s: np.eye(env.n_states)[s]  # noqa: E731
        tot.append(np.mean(agent.train(env, feats, episodes)))
    return float(np.mean(tot))


def mountain_car_steps(method: str, lam: float, episodes: int = 20,
                       alpha: float = 0.5, seed: int = 0) -> list[int]:
    """Steps-to-goal per episode with tile coding."""
    env = MountainCar(seed=seed, max_steps=1000)
    coder = TileCoder([-1.2, -0.07], [0.6, 0.07], bins=8, n_tilings=8)
    agent = TraceAgent(coder.size, env.n_actions, alpha=alpha / coder.n_tilings,
                       gamma=1.0, lam=lam, epsilon=0.0, method=method,
                       trace="replacing", seed=seed)
    steps = []
    for _ in range(episodes):
        _, n = agent.run_episode(env, coder.features, max_steps=1000)
        steps.append(n)
    return steps
