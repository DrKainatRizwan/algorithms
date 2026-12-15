"""Run all solvers over the test problems and tabulate evaluation counts."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .functions import PROBLEMS
from .model_based import model_trust_region
from .pattern import pattern_search, random_pattern_search
from .powell import powell
from .simplex import nelder_mead

SOLVERS: dict[str, Callable] = {
    "nelder-mead": lambda f, x0, b: nelder_mead(f, x0, max_evals=b),
    "nm-classic": lambda f, x0, b: nelder_mead(f, x0, max_evals=b, adaptive=False),
    "powell": lambda f, x0, b: powell(f, x0, max_evals=b),
    "pattern": lambda f, x0, b: pattern_search(f, x0, max_evals=b),
    "rand-pattern": lambda f, x0, b: random_pattern_search(f, x0, max_evals=b),
    "model-tr": lambda f, x0, b: model_trust_region(f, x0, max_evals=b),
}


def run_benchmark(budget: int = 4000, problems: list[str] | None = None) -> dict:
    """Return {problem: {solver: (final_f, nfev, distance_to_minimiser)}}."""
    out: dict = {}
    for name in problems or list(PROBLEMS):
        f, _, x0, xs = PROBLEMS[name]
        out[name] = {}
        for sname, run in SOLVERS.items():
            r = run(f, x0, budget)
            out[name][sname] = (r.fun, r.nfev, float(np.linalg.norm(r.x - xs)))
    return out


def format_table(res: dict) -> str:
    solvers = list(SOLVERS)
    lines = ["problem      " + "".join(f"{s:>14}" for s in solvers)]
    for p, row in res.items():
        lines.append(f"{p:<13}" + "".join(f"{row[s][0]:>14.2e}" for s in solvers))
    return "\n".join(lines)
