"""Gibbs sampling: a stochastic baseline for approximate marginals."""
from __future__ import annotations

from typing import Mapping

import numpy as np

from .model import DiscreteModel


def gibbs_marginals(model: DiscreteModel, n_sweeps: int = 2000, burn_in: int = 200,
                    evidence: Mapping[int, int] | None = None,
                    rng: np.random.Generator | None = None) -> dict[int, np.ndarray]:
    """Estimate single-variable marginals by systematic-scan Gibbs sampling."""
    rng = rng or np.random.default_rng(0)
    evidence = dict(evidence or {})
    free = [v for v in model.variables if v not in evidence]
    state = {v: int(rng.integers(model.cards[v])) for v in free}
    state.update(evidence)
    touching = {v: [f for f in model.factors if v in f.vars] for v in free}
    counts = {v: np.zeros(model.cards[v]) for v in model.variables}
    kept = 0
    for sweep in range(n_sweeps + burn_in):
        for v in free:
            w = np.ones(model.cards[v])
            for f in touching[v]:
                idx = tuple(slice(None) if u == v else state[u] for u in f.vars)
                w = w * f.table[idx]
            w = w / w.sum()
            state[v] = int(rng.choice(model.cards[v], p=w))
        if sweep >= burn_in:
            kept += 1
            for v in model.variables:
                counts[v][state[v]] += 1
    return {v: c / kept for v, c in counts.items()}
