"""Successive Halving and Hyperband."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .objectives import Objective
from .results import Evaluation, SearchResult


def bracket_schedule(n: int, min_budget: float, max_budget: float, eta: int) -> list[tuple[int, float]]:
    """Rung sizes and budgets ``[(n_i, r_i)]`` for one halving run.

    ``n_i = floor(n / eta^i)`` configurations are trained for ``r_i = min_budget * eta^i``
    until the budget would exceed ``max_budget`` or a single configuration remains.
    """
    if eta < 2:
        raise ValueError("eta must be >= 2")
    if not 0 < min_budget <= max_budget:
        raise ValueError("need 0 < min_budget <= max_budget")
    sched: list[tuple[int, float]] = []
    i = 0
    while True:
        n_i = max(1, n // eta ** i)
        r_i = min_budget * eta ** i
        if r_i > max_budget * (1 + 1e-9):
            break
        sched.append((n_i, min(r_i, max_budget)))
        if n_i == 1:
            break
        i += 1
    return sched


def successive_halving(objective: Objective, n_configs: int, min_budget: float,
                       eta: int = 3, rng: np.random.Generator | None = None,
                       configs: list[dict[str, Any]] | None = None,
                       resume: bool = True, bracket: int = 0,
                       first_trial_id: int = 0) -> SearchResult:
    """Run one Successive Halving bracket.

    Parameters
    ----------
    n_configs : number of random configurations to start with (ignored if ``configs`` given).
    min_budget : budget of the first rung; each rung multiplies it by ``eta``.
    resume : if True a promoted trial is charged only the *additional* budget
        (checkpoint continuation); otherwise it is retrained from scratch.
    """
    if configs is None:
        if rng is None:
            raise ValueError("rng required when configs not given")
        configs = [objective.space.sample(rng) for _ in range(n_configs)]
    sched = bracket_schedule(len(configs), min_budget, objective.max_budget, eta)
    res = SearchResult(max_budget=objective.max_budget)
    alive = list(range(len(configs)))
    prev_budget = 0.0
    for rung, (n_i, r_i) in enumerate(sched):
        alive = alive[:n_i]
        scored: list[tuple[float, int]] = []
        for k in alive:
            loss = objective(configs[k], r_i)
            cost = r_i - prev_budget if resume else r_i
            res.evaluations.append(Evaluation(first_trial_id + k, configs[k], r_i, loss, cost, bracket, rung))
            scored.append((loss, k))
        scored.sort()  # ties broken by trial index -> deterministic
        keep = sched[rung + 1][0] if rung + 1 < len(sched) else 0
        alive = [k for _, k in scored[:keep]]
        prev_budget = r_i
    return res


def hyperband_brackets(min_budget: float, max_budget: float, eta: int = 3) -> list[tuple[int, int, float]]:
    """Hyperband bracket list ``[(s, n, r)]`` from most exploratory to most conservative."""
    ratio = max_budget / min_budget
    s_max = 0
    while eta ** (s_max + 1) <= ratio * (1 + 1e-9):
        s_max += 1
    out = []
    for s in range(s_max, -1, -1):
        n = int(math.ceil((s_max + 1) / (s + 1) * eta ** s))
        r = max_budget / eta ** s
        out.append((s, n, r))
    return out


def hyperband(objective: Objective, min_budget: float, eta: int = 3,
              rng: np.random.Generator | None = None, repeats: int = 1,
              resume: bool = True) -> SearchResult:
    """Hyperband (Li et al., 2017): hedge over the exploration/exploitation trade-off.

    Runs every bracket from aggressive early stopping (many configurations, tiny
    budgets) to plain full-budget random search, ``repeats`` times.
    """
    if rng is None:
        raise ValueError("rng required")
    total = SearchResult(max_budget=objective.max_budget)
    next_id = 0
    for _ in range(repeats):
        for s, n, r in hyperband_brackets(min_budget, objective.max_budget, eta):
            sub = successive_halving(objective, n, r, eta, rng, resume=resume,
                                     bracket=s, first_trial_id=next_id)
            next_id += n
            total.evaluations.extend(sub.evaluations)
    return total
