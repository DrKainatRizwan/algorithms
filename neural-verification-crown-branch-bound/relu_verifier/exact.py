"""LP (triangle) relaxation and exact verification by activation enumeration."""

from __future__ import annotations

import numpy as np

from .bounds import Bounds, Splits, intermediate_bounds, no_splits, relaxation
from .network import Network, Spec
from .simplex import LPResult, solve_lp


def lp_relaxation(net: Network, spec: Spec, lower: np.ndarray, upper: np.ndarray,
                  bounds: Bounds, splits: Splits | None = None) -> LPResult:
    """Minimise the specification over the triangle relaxation.

    Variables are the input followed by every hidden post-activation.  When no
    neuron is unstable the program is exact on the split region.  The returned
    ``x`` is restricted to the network input.
    """
    splits = no_splits(net) if splits is None else splits
    sizes = [net.input_dim] + [w.shape[0] for w in net.weights[:-1]]
    offset = np.concatenate([[0], np.cumsum(sizes)])
    n = int(offset[-1])
    var_lo, var_hi = np.empty(n), np.empty(n)
    var_lo[: sizes[0]], var_hi[: sizes[0]] = lower, upper
    rows: list[np.ndarray] = []
    rhs: list[float] = []

    for j in range(net.depth - 1):
        l, u = bounds[j]
        slope, _, unstable = relaxation(l, u)
        var_lo[offset[j + 1]: offset[j + 2]] = np.maximum(l, 0)
        var_hi[offset[j + 1]: offset[j + 2]] = np.maximum(u, 0)
        for i in range(sizes[j + 1]):
            z = np.zeros(n)                      # z_i = z . v + bias
            z[offset[j]: offset[j + 1]] = net.weights[j][i]
            bias = float(net.biases[j][i])
            a = np.zeros(n)
            a[offset[j + 1] + i] = 1.0
            active = not unstable[i] and l[i] >= 0
            if active or unstable[i]:            # a >= z
                rows.append(z - a)
                rhs.append(-bias)
            if active:                           # a <= z
                rows.append(a - z)
                rhs.append(bias)
            elif unstable[i]:                    # a <= s (z - l)
                rows.append(a - slope[i] * z)
                rhs.append(slope[i] * (bias - l[i]))
            if splits[j][i] > 0:                 # z >= 0
                rows.append(-z)
                rhs.append(bias)
            elif splits[j][i] < 0:               # z <= 0
                rows.append(z)
                rhs.append(-bias)

    objective = np.zeros(n)
    objective[offset[-2]:] = net.weights[-1].T @ spec.c
    constant = float(spec.c @ net.biases[-1] + spec.d)
    A = np.array(rows) if rows else np.zeros((0, n))
    result = solve_lp(objective, A, np.array(rhs), var_lo, var_hi)
    if result.x is None:
        return result
    return LPResult("optimal", result.value + constant, result.x[: sizes[0]])


def exact_minimum(net: Network, spec: Spec, lower: np.ndarray,
                  upper: np.ndarray) -> tuple[float, np.ndarray, int]:
    """Global minimum of the specification over the box.

    Depth-first enumeration of activation patterns of the unstable neurons,
    pruning infeasible prefixes and subtrees whose LP bound cannot improve on
    the incumbent.  Exponential in the worst case; intended as ground truth for
    small networks.  Returns ``(minimum, minimiser, LPs solved)``.
    """
    best_x = (lower + upper) / 2
    best = spec.value(net, best_x)
    solved = 0
    stack = [no_splits(net)]
    while stack:
        splits = stack.pop()
        bounds = intermediate_bounds(net, lower, upper, "crown", splits)
        if bounds is None:
            continue
        lp = lp_relaxation(net, spec, lower, upper, bounds, splits)
        solved += 1
        if lp.x is None or lp.value >= best - 1e-9:
            continue
        true_value = spec.value(net, lp.x)
        if true_value < best:
            best, best_x = true_value, lp.x
        for j, (l, u) in enumerate(bounds):
            free = np.flatnonzero((l < 0) & (u > 0) & (splits[j] == 0))
            if free.size:
                for sign in (1, -1):
                    child = [s.copy() for s in splits]
                    child[j][free[0]] = sign
                    stack.append(child)
                break
    return best, best_x, solved
