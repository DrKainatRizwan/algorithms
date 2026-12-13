"""Comparison helpers used by the demo and README."""
from __future__ import annotations

import time

import numpy as np

from .aco_tsp import ACOConfig, ALGORITHMS
from .problems import TSPInstance


def compare_tsp(inst: TSPInstance, iterations: int = 60, seeds: tuple[int, ...] = (0, 1, 2),
                use_local_search: bool = False, n_ants: int = 15) -> dict[str, dict[str, float]]:
    """Mean/best tour length and wall time of each variant over several seeds."""
    out: dict[str, dict[str, float]] = {}
    for name, cls in ALGORITHMS.items():
        lens, t0 = [], time.perf_counter()
        for s in seeds:
            cfg = ACOConfig(n_ants=n_ants, seed=s, use_local_search=use_local_search)
            lens.append(cls(inst, cfg).run(iterations).best_length)
        out[name] = {"mean": float(np.mean(lens)), "best": float(np.min(lens)),
                     "seconds": time.perf_counter() - t0}
    return out
