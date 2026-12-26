"""Score-based attacks: NES gradient estimation, SimBA and Square Attack.

All three minimise the classification margin of the true class using only the
probabilities returned by the oracle. Attacks are untargeted.
"""

from __future__ import annotations

import numpy as np

from .oracle import AttackResult, Oracle, QueryBudgetExceeded


def nes_attack(
    oracle: Oracle,
    x: np.ndarray,
    y: int,
    eps: float,
    step: float | None = None,
    sigma: float = 0.01,
    samples: int = 20,
    max_iters: int = 500,
    momentum: float = 0.5,
    seed: int = 0,
) -> AttackResult:
    """L-infinity attack with antithetic evolution-strategy gradient estimates.

    ``g = 1/(n sigma) * sum_i (f(x + sigma u_i) - f(x - sigma u_i)) u_i / 2``
    with ``n = samples // 2`` Gaussian directions, followed by a signed step
    projected onto the ``eps`` ball (Ilyas et al., 2018).
    """
    rng = np.random.default_rng(seed)
    step = eps / 4 if step is None else step
    start = oracle.queries
    x_adv = x.copy()
    velocity = np.zeros_like(x)
    history: list[tuple[int, float]] = []
    success = False
    half = max(samples // 2, 1)
    try:
        for _ in range(max_iters):
            current = float(oracle.margin(x_adv, y)[0])
            history.append((oracle.queries - start, current))
            if current < 0:
                success = True
                break
            u = rng.standard_normal((half, x.size))
            probes = np.concatenate([x_adv + sigma * u, x_adv - sigma * u])
            f = oracle.margin(np.clip(probes, 0, 1), y)
            grad = (f[:half] - f[half:]) @ u / (2 * sigma * half)
            velocity = momentum * velocity + (1 - momentum) * grad
            x_adv = x_adv - step * np.sign(velocity)
            x_adv = np.clip(np.clip(x_adv, x - eps, x + eps), 0, 1)
    except QueryBudgetExceeded:
        pass
    return AttackResult.build(x, x_adv, success, oracle.queries - start, history)


def dct_basis(side: int, freq: int | None = None) -> np.ndarray:
    """Orthonormal 2-D DCT-II basis vectors as rows of length ``side**2``.

    Only the ``freq x freq`` lowest frequencies are returned when ``freq`` is set.
    """
    freq = side if freq is None else freq
    n = np.arange(side)
    one_d = np.sqrt(2.0 / side) * np.cos(np.pi * (n + 0.5)[None, :] * n[:, None] / side)
    one_d[0] /= np.sqrt(2.0)
    return np.array(
        [np.outer(one_d[u], one_d[v]).ravel() for u in range(freq) for v in range(freq)]
    )


def simba_attack(
    oracle: Oracle,
    x: np.ndarray,
    y: int,
    step: float = 0.25,
    basis: np.ndarray | None = None,
    max_iters: int = 2000,
    seed: int = 0,
) -> AttackResult:
    """Simple Black-box Attack (Guo et al., 2019).

    Walks through orthonormal directions in random order, keeping ``+step`` or
    ``-step`` whenever it lowers the margin. Without ``basis`` the pixel basis is
    used. Each direction is used once per pass, so before clipping the L2 norm
    after ``T`` accepted steps is ``step * sqrt(T)``.
    """
    rng = np.random.default_rng(seed)
    basis = np.eye(x.size) if basis is None else basis
    start = oracle.queries
    x_adv = x.copy()
    history: list[tuple[int, float]] = []
    success = False
    try:
        best = float(oracle.margin(x_adv, y)[0])
        history.append((oracle.queries - start, best))
        order = rng.permutation(len(basis))
        for it in range(max_iters):
            if best < 0:
                break
            if it and it % len(basis) == 0:
                order = rng.permutation(len(basis))
            q = basis[order[it % len(basis)]]
            sign = rng.choice([-1.0, 1.0])
            for direction in (sign, -sign):
                cand = np.clip(x_adv + direction * step * q, 0, 1)
                value = float(oracle.margin(cand, y)[0])
                if value < best:
                    x_adv, best = cand, value
                    history.append((oracle.queries - start, best))
                    break
        success = best < 0
    except QueryBudgetExceeded:
        success = bool(history) and history[-1][1] < 0
    return AttackResult.build(x, x_adv, success, oracle.queries - start, history)


def square_fraction(p_init: float, it: int, max_iters: int) -> float:
    """Piecewise-constant schedule for the fraction of pixels in each square."""
    progress = it / max(max_iters, 1)
    halvings = sum(progress > t for t in (0.001, 0.005, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8))
    return p_init / 2**halvings


def square_attack(
    oracle: Oracle,
    x: np.ndarray,
    y: int,
    eps: float,
    p_init: float = 0.3,
    max_iters: int = 2000,
    seed: int = 0,
) -> AttackResult:
    """L-infinity Square Attack for single-channel images (Andriushchenko et al.).

    Starts from vertical stripes of amplitude ``eps`` and then repaints random
    squares to ``x +/- eps``, accepting a proposal only if the margin decreases.
    """
    side = int(round(np.sqrt(x.size)))
    if side * side != x.size:
        raise ValueError("square_attack expects a flattened square image")
    rng = np.random.default_rng(seed)
    img = x.reshape(side, side)
    start = oracle.queries
    stripes = eps * rng.choice([-1.0, 1.0], size=side)
    x_adv = np.clip(img + stripes[None, :], 0, 1).ravel()
    history: list[tuple[int, float]] = []
    success = False
    try:
        best = float(oracle.margin(x_adv, y)[0])
        history.append((oracle.queries - start, best))
        for it in range(max_iters):
            if best < 0:
                break
            area = square_fraction(p_init, it, max_iters) * x.size
            h = int(np.clip(round(np.sqrt(area)), 1, side - 1))
            r, c = rng.integers(0, side - h + 1, size=2)
            cand = x_adv.reshape(side, side).copy()
            value_sign = rng.choice([-1.0, 1.0])
            cand[r:r + h, c:c + h] = np.clip(img[r:r + h, c:c + h] + value_sign * eps, 0, 1)
            if np.array_equal(cand.ravel(), x_adv):
                continue
            value = float(oracle.margin(cand.ravel(), y)[0])
            if value < best:
                x_adv, best = cand.ravel(), value
                history.append((oracle.queries - start, best))
        success = best < 0
    except QueryBudgetExceeded:
        success = bool(history) and history[-1][1] < 0
    if not history:  # budget too small to evaluate even the initial stripes
        x_adv = x.copy()
    return AttackResult.build(x, x_adv, success, oracle.queries - start, history)
