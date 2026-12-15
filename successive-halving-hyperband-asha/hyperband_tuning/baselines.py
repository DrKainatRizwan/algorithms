"""Baseline: random search at full fidelity."""

from __future__ import annotations

import numpy as np

from .objectives import Objective
from .results import Evaluation, SearchResult


def random_search(objective: Objective, n_configs: int, rng: np.random.Generator) -> SearchResult:
    """Evaluate ``n_configs`` random configurations at the maximum budget."""
    res = SearchResult(max_budget=objective.max_budget)
    for tid in range(n_configs):
        cfg = objective.space.sample(rng)
        loss = objective(cfg, objective.max_budget)
        res.evaluations.append(Evaluation(tid, cfg, objective.max_budget, loss, objective.max_budget))
    return res
