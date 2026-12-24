"""Complete verification by best-first branch-and-bound.

Two branching domains are provided: ReLU activation phases (beta-CROWN style,
with an exact LP at fully decided leaves) and axis-aligned input bisection.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass

import numpy as np

from .bounds import (Bounds, Optimised, Splits, intermediate_bounds, no_splits,
                     optimise_bound, relaxation)
from .exact import lp_relaxation
from .network import Network, Spec, pgd_attack, robustness_specs


@dataclass
class Result:
    status: str                              # "verified", "falsified" or "unknown"
    lower_bound: float                       # certified lower bound on the minimum
    counterexample: np.ndarray | None = None
    nodes: int = 0                           # subproblems bounded
    lp_calls: int = 0


def _unstable_free(bounds: Bounds, splits: Splits) -> list[tuple[int, int]]:
    return [(j, int(i)) for j, (l, u) in enumerate(bounds)
            for i in np.flatnonzero((l < 0) & (u > 0) & (splits[j] == 0))]


def choose_neuron(candidates: list[tuple[int, int]], bounds: Bounds, opt: Optimised,
                  heuristic: str, rng: np.random.Generator) -> tuple[int, int]:
    """Pick the unstable neuron to split.

    ``"babsr"`` scores the slack the upper relaxation contributes to the bound,
    ``|min(A, 0)| * (-s l)``; ``"width"`` takes the largest relaxation gap;
    ``"random"`` is a control.
    """
    if heuristic == "random":
        return candidates[int(rng.integers(len(candidates)))]
    if heuristic not in ("babsr", "width"):
        raise ValueError(f"unknown heuristic {heuristic!r}")
    gaps = [relaxation(l, u)[1] for l, u in bounds]

    def score(key: tuple[int, int]) -> tuple[float, float]:
        j, i = key
        gap = float(gaps[j][i])
        if heuristic == "width":
            return gap, 0.0
        return max(-float(opt.post_coef[j][0][i]), 0.0) * gap, gap

    return max(candidates, key=score)


def verify(net: Network, spec: Spec, lower: np.ndarray, upper: np.ndarray,
           max_nodes: int = 2000, iterations: int = 15, heuristic: str = "babsr",
           attack: bool = True, seed: int = 0) -> Result:
    """Decide ``spec`` over the box with ReLU-splitting branch-and-bound."""
    rng = np.random.default_rng(seed)
    if attack:
        value, x = pgd_attack(net, spec, lower, upper, seed=seed)
        if value < 0:
            return Result("falsified", -np.inf, x)

    ties = itertools.count()
    queue: list = []
    nodes = lp_calls = 0
    proven = np.inf                          # smallest bound among closed leaves

    def process(splits: Splits, parent: Optimised | None) -> np.ndarray | None:
        """Bound one subproblem; return a counterexample if one is found."""
        nonlocal nodes, lp_calls, proven
        nodes += 1
        bounds = intermediate_bounds(net, lower, upper, "crown", splits)
        if bounds is None:
            return None
        opt = optimise_bound(net, spec, bounds, lower, upper, splits, iterations,
                             alpha=parent.alpha if parent else None,
                             beta=parent.beta if parent else None)
        if opt.lower >= 0:
            proven = min(proven, opt.lower)
            return None
        if spec.value(net, opt.candidate) < 0:
            return opt.candidate
        free = _unstable_free(bounds, splits)
        if not free:                         # network is affine here: LP is exact
            lp_calls += 1
            lp = lp_relaxation(net, spec, lower, upper, bounds, splits)
            if lp.x is None:
                return None
            if lp.value < -1e-7:
                return lp.x
            proven = min(proven, lp.value)
            return None
        heapq.heappush(queue, (opt.lower, next(ties), splits, bounds, opt, free))
        return None

    witness = process(no_splits(net), None)
    while witness is None and queue and nodes + 2 <= max_nodes:
        _, _, splits, bounds, opt, free = heapq.heappop(queue)
        j, i = choose_neuron(free, bounds, opt, heuristic, rng)
        for sign in (1, -1):
            child = [s.copy() for s in splits]
            child[j][i] = sign
            witness = process(child, opt)
            if witness is not None:
                break

    if witness is not None:
        return Result("falsified", -np.inf, witness, nodes, lp_calls)
    if queue:
        return Result("unknown", min(queue[0][0], proven), None, nodes, lp_calls)
    return Result("verified", proven, None, nodes, lp_calls)


def verify_input_split(net: Network, spec: Spec, lower: np.ndarray, upper: np.ndarray,
                       max_nodes: int = 5000, iterations: int = 0) -> Result:
    """Branch on input coordinates; effective when the input dimension is tiny.

    The bisected coordinate maximises ``|coefficient| * width`` of the linear
    lower bound.  This is sound, and complete up to the node budget whenever the
    true minimum is bounded away from zero.
    """
    ties = itertools.count()
    queue: list = []
    nodes = 0
    proven = np.inf

    def process(lo: np.ndarray, hi: np.ndarray) -> np.ndarray | None:
        nonlocal nodes, proven
        nodes += 1
        bounds = intermediate_bounds(net, lo, hi, "crown")
        assert bounds is not None
        opt = optimise_bound(net, spec, bounds, lo, hi, iterations=iterations)
        if opt.lower >= 0:
            proven = min(proven, opt.lower)
            return None
        for x in (opt.candidate, (lo + hi) / 2):
            if spec.value(net, x) < 0:
                return x
        heapq.heappush(queue, (opt.lower, next(ties), lo, hi, opt.input_coef))
        return None

    witness = process(lower, upper)
    while witness is None and queue and nodes + 2 <= max_nodes:
        _, _, lo, hi, coef = heapq.heappop(queue)
        k = int(np.argmax((np.abs(coef) + 1e-12) * (hi - lo)))
        middle = (lo[k] + hi[k]) / 2
        left, right = hi.copy(), lo.copy()
        left[k] = right[k] = middle
        witness = process(lo, left)
        if witness is None:
            witness = process(right, hi)

    if witness is not None:
        return Result("falsified", -np.inf, witness, nodes)
    if queue:
        return Result("unknown", min(queue[0][0], proven), None, nodes)
    return Result("verified", proven, None, nodes)


def verify_robustness(net: Network, x: np.ndarray, label: int, epsilon: float,
                      clip: tuple[float, float] | None = None, **options) -> Result:
    """Certify that ``label`` stays the arg-max on the l-infinity ball."""
    lower, upper = x - epsilon, x + epsilon
    if clip is not None:
        lower, upper = np.clip(lower, *clip), np.clip(upper, *clip)
    total = Result("verified", np.inf)
    for spec in robustness_specs(label, net.output_dim):
        r = verify(net, spec, lower, upper, **options)
        total.nodes += r.nodes
        total.lp_calls += r.lp_calls
        total.lower_bound = min(total.lower_bound, r.lower_bound)
        if r.status == "falsified":
            total.status, total.counterexample = "falsified", r.counterexample
            break
        if r.status == "unknown":
            total.status = "unknown"
    return total
