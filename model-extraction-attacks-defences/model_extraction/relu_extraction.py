"""Functionally exact extraction of one-hidden-layer ReLU networks.

The network is piecewise linear and bends exactly where one neuron switches.
Finding those critical points and measuring the bend in several directions
reveals each neuron's weights (Milli et al. 2019; Jagielski et al. 2020;
Carlini et al. 2020).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .oracle import Oracle

_SLOPE_STEP = 1e-6
_PROBE = 1e-4


@dataclass
class ExtractedReLUNet:
    """``sum_j s_j relu(a_j.x + beta_j) + q.x + c``."""

    a: np.ndarray
    beta: np.ndarray
    signs: np.ndarray
    q: np.ndarray
    c: float
    residual: float

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the stolen network on each row of ``x``."""
        hidden = np.maximum(x @ self.a.T + self.beta, 0.0) @ self.signs
        return hidden + x @ self.q + self.c


def find_critical_points(oracle: Oracle, start: np.ndarray, direction: np.ndarray,
                         lo: float, hi: float, tol: float = 1e-8) -> list[np.ndarray]:
    """Locate the kinks of ``t -> f(start + t * direction)`` on ``[lo, hi]``.

    If the tangent lines at both ends of an interval meet on the graph and the
    slopes there agree with those of the ends, a kink has been found; otherwise
    the interval is bisected. Kinks that cancel exactly can still be missed on
    one line, which is why the attack searches many.
    """

    def probe(t: float) -> tuple[float, float]:
        pts = np.vstack([start + t * direction, start + (t + _SLOPE_STEP) * direction])
        y = oracle(pts)
        return float(y[0]), float((y[1] - y[0]) / _SLOPE_STEP)

    found: list[np.ndarray] = []
    stack = [(lo, probe(lo), hi, probe(hi))]
    while stack:
        a, (fa, ma), b, (fb, mb) = stack.pop()
        scale = 1.0 + abs(fa) + abs(fb)
        if abs(ma - mb) < 1e-6 and abs(fa + ma * (b - a) - fb) < tol * scale:
            continue
        if abs(ma - mb) >= 1e-6:
            t = (fb - fa + ma * a - mb * b) / (ma - mb)
            if a < t < b:
                point = start + t * direction
                # Two kinks can also meet on the graph, so confirm both slopes.
                _, right = probe(t + _SLOPE_STEP)
                left = probe(t - 2 * _SLOPE_STEP)[1]
                if (abs(float(oracle(point)[0]) - (fa + ma * (t - a))) < tol * scale
                        and abs(left - ma) < 1e-5 and abs(right - mb) < 1e-5):
                    found.append(point)
                    continue
        if b - a > 1e-5:
            mid = 0.5 * (a + b)
            at_mid = probe(mid)
            stack.append((a, (fa, ma), mid, at_mid))
            stack.append((mid, at_mid, b, (fb, mb)))
    return found


def _bend(oracle: Oracle, x: np.ndarray, directions: np.ndarray, eps: float) -> np.ndarray:
    """Return ``v_j |w_j . u|`` for each direction ``u`` at a critical point ``x``.

    With ``S(e) = f(x + e u) + f(x - e u)`` the difference ``S(2e) - S(e)``
    cancels both the linear part and the small error in locating ``x``.
    """
    steps = [2 * eps, -2 * eps, eps, -eps]
    pts = np.vstack([x + s * directions for s in steps])
    y = oracle(pts).reshape(4, len(directions))
    return (y[0] + y[1] - y[2] - y[3]) / eps


def recover_neuron(oracle: Oracle, x: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """Recover ``(a, beta, sign)`` for the neuron that switches at ``x``.

    ``a`` equals ``|v| w`` up to an overall sign; that ambiguity is harmless
    because ``relu(-z) = relu(z) - z`` and the linear term is fitted later.
    Returns ``None`` when other kinks are too close to give a clean reading.
    """
    dim = len(x)
    basis = np.eye(dim)
    coarse = _bend(oracle, x, basis, _PROBE)
    fine = _bend(oracle, x, basis, _PROBE / 2)
    size = float(np.max(np.abs(coarse)))
    if size < 1e-4 or np.max(np.abs(coarse - fine)) > 1e-5 * size:
        return None
    ref = int(np.argmax(np.abs(coarse)))
    sign = float(np.sign(coarse[ref]))
    mags = np.abs(coarse)
    pair = np.abs(_bend(oracle, x, basis + basis[ref], _PROBE))
    same = np.abs(pair - (mags[ref] + mags)) <= np.abs(pair - np.abs(mags[ref] - mags))
    a = np.where(same, mags, -mags)
    a[ref] = mags[ref]
    return a, float(-a @ x), sign


def extract_relu_network(oracle: Oracle, dim: int, max_lines: int = 200,
                         radius: float = 6.0, tol: float = 1e-5,
                         seed: int = 0) -> ExtractedReLUNet:
    """Steal a scalar-output ReLU network with one hidden layer.

    Random lines are searched until the recovered neurons plus an affine term
    reproduce fresh oracle outputs to within ``tol``. The measured maximum
    error is stored in ``residual`` so callers can tell success from failure.
    """
    rng = np.random.default_rng(seed)
    neurons: list[tuple[np.ndarray, float, float]] = []

    def known(a: np.ndarray, beta: float) -> bool:
        row = np.append(a, beta)
        for other, other_beta, _ in neurons:
            ref = np.append(other, other_beta)
            gap = min(np.linalg.norm(row - ref), np.linalg.norm(row + ref))
            if gap < 1e-4 * np.linalg.norm(ref):
                return True
        return False

    def fit() -> ExtractedReLUNet:
        a = np.array([n[0] for n in neurons]).reshape(len(neurons), dim)
        beta = np.array([n[1] for n in neurons])
        signs = np.array([n[2] for n in neurons])
        x = rng.uniform(-radius / 2, radius / 2, (max(4 * dim, 64), dim))
        rest = oracle(x) - np.maximum(x @ a.T + beta, 0.0) @ signs
        design = np.hstack([x, np.ones((len(x), 1))])
        theta = np.linalg.lstsq(design, rest, rcond=None)[0]
        residual = float(np.max(np.abs(design @ theta - rest)))
        return ExtractedReLUNet(a, beta, signs, theta[:-1], float(theta[-1]), residual)

    model = fit()
    for line in range(1, max_lines + 1):
        start = rng.uniform(-1.0, 1.0, dim)
        direction = rng.normal(size=dim)
        direction /= np.linalg.norm(direction)
        for point in find_critical_points(oracle, start, direction, -radius, radius):
            # Skip points already explained by a recovered hyperplane.
            if any(abs(a @ point + b) < 1e-5 * np.linalg.norm(a) for a, b, _ in neurons):
                continue
            result = recover_neuron(oracle, point)
            if result is not None and not known(result[0], result[1]):
                neurons.append(result)
        if line % 5 == 0 or line == max_lines:
            model = fit()
            if model.residual < tol:
                break
    return model
