"""Bound propagation: interval arithmetic, CROWN and alpha/beta-CROWN.

All routines return *lower* bounds; upper bounds follow by negating the
objective.  ``bounds[j]`` is the pair ``(l, u)`` of pre-activation bounds of
hidden layer ``j`` and ``splits[j]`` holds ``+1`` (neuron forced active),
``-1`` (forced inactive) or ``0`` (free).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .network import Network, Spec

Bounds = list[tuple[np.ndarray, np.ndarray]]
Splits = list[np.ndarray]


def no_splits(net: Network) -> Splits:
    return [np.zeros(w.shape[0], dtype=np.int8) for w in net.weights[:-1]]


def interval_affine(w: np.ndarray, b: np.ndarray, lower: np.ndarray,
                    upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact range of each row of ``w x + b`` over a box."""
    mid, rad = (lower + upper) / 2, (upper - lower) / 2
    centre, spread = w @ mid + b, np.abs(w) @ rad
    return centre - spread, centre + spread


def ibp_bounds(net: Network, lower: np.ndarray, upper: np.ndarray) -> Bounds:
    """Interval bound propagation; the last entry bounds the network output."""
    result: Bounds = []
    lo, hi = lower, upper
    for w, b in zip(net.weights, net.biases):
        l, u = interval_affine(w, b, lo, hi)
        result.append((l, u))
        lo, hi = np.maximum(l, 0), np.maximum(u, 0)
    return result


def relaxation(l: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upper line ``s z + t`` of ReLU on ``[l, u]`` and the unstable mask."""
    unstable = (l < 0) & (u > 0)
    slope = np.where(l >= 0, 1.0, 0.0)
    slope[unstable] = u[unstable] / (u[unstable] - l[unstable])
    intercept = np.where(unstable, -slope * l, 0.0)
    return slope, intercept, unstable


def default_alpha(l: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Area-minimising lower slope used by CROWN/DeepPoly."""
    return np.where(u > -l, 1.0, 0.0)


@dataclass
class Backward:
    """Result of one backward pass for ``m`` objectives."""

    lower: np.ndarray            # (m,) certified lower bounds
    input_coef: np.ndarray       # (m, n0) linear bound coefficients on the input
    post_coef: list[np.ndarray]  # per hidden layer: coefficients on a_j


def backward_bounds(net: Network, C: np.ndarray, layer: int, bounds: Bounds,
                    lower: np.ndarray, upper: np.ndarray,
                    alpha: list[np.ndarray] | None = None,
                    beta: list[np.ndarray] | None = None,
                    splits: Splits | None = None) -> Backward:
    """Lower-bound ``C z_layer`` by substituting linear relaxations backwards.

    ``bounds`` must cover every hidden layer before ``layer``.  A split
    constraint ``s z >= 0`` enters through the Lagrangian term ``-beta s z``,
    which keeps the bound valid for any ``beta >= 0``.
    """
    A = C
    const = np.zeros(C.shape[0])
    post: list[np.ndarray] = [np.empty(0)] * layer
    for j in range(layer, -1, -1):
        const = const + A @ net.biases[j]
        A = A @ net.weights[j]
        if j == 0:
            break
        l, u = bounds[j - 1]
        slope, intercept, unstable = relaxation(l, u)
        low = default_alpha(l, u) if alpha is None else alpha[j - 1]
        low = np.where(unstable, low, slope)
        post[j - 1] = A
        negative = np.minimum(A, 0)
        const = const + negative @ intercept
        A = np.maximum(A, 0) * low + negative * slope
        if beta is not None and splits is not None:
            A = A - beta[j - 1] * splits[j - 1]
    mid, rad = (lower + upper) / 2, (upper - lower) / 2
    return Backward(const + A @ mid - np.abs(A) @ rad, A, post)


def intermediate_bounds(net: Network, lower: np.ndarray, upper: np.ndarray,
                        method: str = "crown",
                        splits: Splits | None = None) -> Bounds | None:
    """Pre-activation bounds of all hidden layers.

    ``method`` is ``"ibp"`` or ``"crown"`` (the tighter of CROWN and one
    interval step).  Returns ``None`` when the split constraints are provably
    infeasible on this box.
    """
    if method not in ("ibp", "crown"):
        raise ValueError("method must be 'ibp' or 'crown'")
    result: Bounds = []
    lo, hi = lower, upper
    for j in range(net.depth - 1):
        w, b = net.weights[j], net.biases[j]
        l, u = interval_affine(w, b, lo, hi)
        if method == "crown" and j > 0:
            eye = np.eye(w.shape[0])
            both = backward_bounds(net, np.vstack([eye, -eye]), j, result, lower, upper).lower
            l = np.maximum(l, both[: len(l)])
            u = np.minimum(u, -both[len(l):])
        if splits is not None:
            l = np.where(splits[j] > 0, np.maximum(l, 0), l)
            u = np.where(splits[j] < 0, np.minimum(u, 0), u)
        if np.any(l > u + 1e-9):
            return None
        u = np.maximum(u, l)
        result.append((l, u))
        lo, hi = np.maximum(l, 0), np.maximum(u, 0)
    return result


@dataclass
class Optimised:
    """Best bound found by projected gradient ascent on the relaxation."""

    lower: float
    alpha: list[np.ndarray]
    beta: list[np.ndarray]
    candidate: np.ndarray        # input minimising the best linear bound
    input_coef: np.ndarray
    post_coef: list[np.ndarray]
    history: list[float]


def _relaxed_forward(net: Network, x: np.ndarray, bounds: Bounds,
                     alpha: list[np.ndarray], post: list[np.ndarray]) -> list[np.ndarray]:
    """Pre-activations of the linearised network selected by the backward pass."""
    zs, a = [], x
    for j in range(net.depth - 1):
        z = net.weights[j] @ a + net.biases[j]
        zs.append(z)
        l, u = bounds[j]
        slope, intercept, unstable = relaxation(l, u)
        low = np.where(unstable, alpha[j], slope)
        a = np.where(post[j][0] >= 0, low * z, slope * z + intercept)
    return zs


def optimise_bound(net: Network, spec: Spec, bounds: Bounds, lower: np.ndarray,
                   upper: np.ndarray, splits: Splits | None = None,
                   iterations: int = 30, step: float = 0.25,
                   alpha: list[np.ndarray] | None = None,
                   beta: list[np.ndarray] | None = None) -> Optimised:
    """alpha-CROWN (and beta-CROWN when ``splits`` are present).

    Adam ascent on the lower slopes and split multipliers.  The gradient comes
    from Danskin's theorem: run the relaxed network forward from the minimising
    corner.  Every iterate is a valid bound, so the best one is returned.
    ``iterations=0`` is plain CROWN.
    """
    splits = no_splits(net) if splits is None else splits
    alpha = ([default_alpha(l, u) for l, u in bounds] if alpha is None
             else [a.copy() for a in alpha])
    beta = ([np.zeros(len(s)) for s in splits] if beta is None
            else [b.copy() for b in beta])
    hidden = net.depth - 1
    params = alpha + beta
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]
    best: Optimised | None = None
    history: list[float] = []
    for it in range(iterations + 1):
        out = backward_bounds(net, spec.c[None, :], net.depth - 1, bounds,
                              lower, upper, alpha, beta, splits)
        value = float(out.lower[0] + spec.d)
        history.append(value)
        x = np.where(out.input_coef[0] > 0, lower, upper)
        if best is None or value > best.lower:
            best = Optimised(value, [a.copy() for a in alpha], [b.copy() for b in beta],
                             x, out.input_coef[0], out.post_coef, history)
        # A split subproblem only needs a non-negative bound to be closed.
        if it == iterations or value >= 0 and any(s.any() for s in splits):
            break
        zs = _relaxed_forward(net, x, bounds, alpha, out.post_coef)
        grads = [np.maximum(out.post_coef[j][0], 0) * zs[j] for j in range(hidden)]
        grads += [-splits[j] * zs[j] for j in range(hidden)]
        rate = step * (0.95 ** it)
        for i, (p, g) in enumerate(zip(params, grads)):
            m1[i] = 0.8 * m1[i] + 0.2 * g
            m2[i] = 0.99 * m2[i] + 0.01 * g * g
            direction = (m1[i] / (1 - 0.8 ** (it + 1))) / (
                np.sqrt(m2[i] / (1 - 0.99 ** (it + 1))) + 1e-9)
            p += rate * direction
            if i < hidden:
                np.clip(p, 0.0, 1.0, out=p)
            else:
                np.maximum(p, 0.0, out=p)
    assert best is not None
    return best
