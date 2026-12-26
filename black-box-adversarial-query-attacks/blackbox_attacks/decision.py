"""Decision-based attacks that only see the predicted label.

Both start from a misclassified point and shrink its L2 distance to the clean
input while staying on the adversarial side of the decision boundary.
"""

from __future__ import annotations

import numpy as np

from .oracle import AttackResult, Oracle, QueryBudgetExceeded


def find_adversarial_start(
    oracle: Oracle, y: int, dim: int, rng: np.random.Generator, trials: int = 100
) -> np.ndarray | None:
    """Draw uniform noise until the oracle assigns a label other than ``y``."""
    for _ in range(trials):
        cand = rng.uniform(0, 1, size=dim)
        if int(oracle.labels(cand)[0]) != y:
            return cand
    return None


def binary_search_boundary(
    oracle: Oracle, x: np.ndarray, x_adv: np.ndarray, y: int, tol: float = 1e-3
) -> np.ndarray:
    """Bisect the segment ``[x, x_adv]`` and return the adversarial end point."""
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if int(oracle.labels((1 - mid) * x + mid * x_adv)[0]) != y:
            hi = mid
        else:
            lo = mid
    return (1 - hi) * x + hi * x_adv


def boundary_attack(
    oracle: Oracle,
    x: np.ndarray,
    y: int,
    x_init: np.ndarray | None = None,
    max_iters: int = 2000,
    spherical_step: float = 0.1,
    source_step: float = 0.1,
    seed: int = 0,
) -> AttackResult:
    """Boundary Attack random walk (Brendel, Rauber and Bethge, 2018).

    Each proposal takes a random step orthogonal to the source direction,
    re-projects onto the sphere around ``x`` and then contracts towards ``x``.
    Step sizes adapt to the recent acceptance rates.
    """
    rng = np.random.default_rng(seed)
    start = oracle.queries
    history: list[tuple[int, float]] = []
    best: np.ndarray | None = None
    try:
        init = x_init if x_init is not None else find_adversarial_start(oracle, y, x.size, rng)
        if init is None or int(oracle.labels(init)[0]) == y:
            return AttackResult.build(x, x.copy(), False, oracle.queries - start)
        best = init
        best = binary_search_boundary(oracle, x, init, y)
        sphere_hits: list[bool] = []
        source_hits: list[bool] = []
        for _ in range(max_iters):
            diff = x - best
            dist = np.linalg.norm(diff)
            unit = diff / (dist + 1e-12)
            noise = rng.standard_normal(x.size)
            noise -= (noise @ unit) * unit
            noise *= spherical_step * dist / np.linalg.norm(noise)
            moved = best + noise - x
            on_sphere = x + moved * dist / np.linalg.norm(moved)
            on_sphere = np.clip(on_sphere, 0, 1)
            sphere_ok = int(oracle.labels(on_sphere)[0]) != y
            sphere_hits.append(sphere_ok)
            if sphere_ok:
                cand = np.clip(on_sphere + source_step * (x - on_sphere), 0, 1)
                ok = int(oracle.labels(cand)[0]) != y
                source_hits.append(ok)
                if ok:
                    best = cand
                    history.append((oracle.queries - start, float(np.linalg.norm(best - x))))
            if len(sphere_hits) >= 20:
                rate = np.mean(sphere_hits)
                spherical_step *= 1.3 if rate > 0.5 else 0.75 if rate < 0.2 else 1.0
                spherical_step = min(spherical_step, 1.0)
                sphere_hits.clear()
            if len(source_hits) >= 10:
                rate = np.mean(source_hits)
                source_step *= 1.3 if rate > 0.5 else 0.75 if rate < 0.2 else 1.0
                source_step = min(source_step, 0.5)
                source_hits.clear()
    except QueryBudgetExceeded:
        pass
    if best is None:
        return AttackResult.build(x, x.copy(), False, oracle.queries - start)
    return AttackResult.build(x, best, True, oracle.queries - start, history)


def estimate_normal(
    oracle: Oracle, x_b: np.ndarray, y: int, delta: float, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Monte-Carlo estimate of the unit normal to the boundary at ``x_b``.

    Probes ``x_b + delta * u`` on a sphere and averages the directions weighted
    by the baseline-corrected indicator of misclassification.
    """
    u = rng.standard_normal((n, x_b.size))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    probes = np.clip(x_b + delta * u, 0, 1)
    u = (probes - x_b) / delta
    phi = np.where(oracle.labels(probes) != y, 1.0, -1.0)
    mean = phi.mean()
    weights = phi if abs(mean) == 1.0 else phi - mean
    grad = weights @ u / n
    return grad / (np.linalg.norm(grad) + 1e-12)


def hopskipjump(
    oracle: Oracle,
    x: np.ndarray,
    y: int,
    x_init: np.ndarray | None = None,
    iterations: int = 30,
    init_samples: int = 50,
    max_samples: int = 200,
    seed: int = 0,
) -> AttackResult:
    """HopSkipJumpAttack for the L2 norm (Chen, Jordan and Wainwright, 2020).

    Alternates gradient-direction estimation at the boundary, a geometric
    step-size search and a bisection back onto the boundary.
    """
    rng = np.random.default_rng(seed)
    start = oracle.queries
    history: list[tuple[int, float]] = []
    best: np.ndarray | None = None
    d = x.size
    tol = 1.0 / (d * np.sqrt(d))
    try:
        init = x_init if x_init is not None else find_adversarial_start(oracle, y, d, rng)
        if init is None or int(oracle.labels(init)[0]) == y:
            return AttackResult.build(x, x.copy(), False, oracle.queries - start)
        best = init
        current = binary_search_boundary(oracle, x, init, y, tol)
        best = current
        for t in range(1, iterations + 1):
            dist = float(np.linalg.norm(current - x))
            delta = 0.1 if t == 1 else max(np.sqrt(d) * tol * dist, 1e-3)
            n = min(int(init_samples * np.sqrt(t)), max_samples)
            normal = estimate_normal(oracle, current, y, delta, n, rng)
            step = dist / np.sqrt(t)
            while step > 1e-6:
                cand = np.clip(current + step * normal, 0, 1)
                if int(oracle.labels(cand)[0]) != y:
                    break
                step /= 2
            else:
                cand = current
            current = binary_search_boundary(oracle, x, cand, y, tol)
            if np.linalg.norm(current - x) < np.linalg.norm(best - x):
                best = current
            history.append((oracle.queries - start, float(np.linalg.norm(best - x))))
    except QueryBudgetExceeded:
        pass
    if best is None:
        return AttackResult.build(x, x.copy(), False, oracle.queries - start)
    return AttackResult.build(x, best, True, oracle.queries - start, history)
