"""Linear-quadratic regulator: finite-horizon recursion and infinite-horizon DARE solvers."""
from __future__ import annotations

import numpy as np

Array = np.ndarray


def finite_horizon_lqr(A: Array, B: Array, Q: Array, R: Array, Qf: Array,
                       horizon: int) -> tuple[list[Array], list[Array]]:
    """Backward Riccati recursion.

    Returns ``(K, P)`` with ``K[t]`` the gain for ``u_t = -K[t] x_t`` and ``P[t]``
    the cost-to-go matrix (``len(P) == horizon + 1``).
    """
    P = [None] * (horizon + 1)
    K = [None] * horizon
    P[horizon] = np.array(Qf, dtype=float)
    for t in range(horizon - 1, -1, -1):
        S = R + B.T @ P[t + 1] @ B
        K[t] = np.linalg.solve(S, B.T @ P[t + 1] @ A)
        Acl = A - B @ K[t]
        P[t] = Q + K[t].T @ R @ K[t] + Acl.T @ P[t + 1] @ Acl
        P[t] = 0.5 * (P[t] + P[t].T)
    return K, P


def dare_iteration(A: Array, B: Array, Q: Array, R: Array, tol: float = 1e-12,
                   max_iter: int = 100000) -> Array:
    """Solve the DARE by iterating the Riccati map to its fixed point."""
    P = np.array(Q, dtype=float)
    for _ in range(max_iter):
        S = R + B.T @ P @ B
        Pn = Q + A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(S, B.T @ P @ A)
        Pn = 0.5 * (Pn + Pn.T)
        if np.max(np.abs(Pn - P)) < tol * max(1.0, np.max(np.abs(Pn))):
            return Pn
        P = Pn
    raise RuntimeError("Riccati iteration did not converge")


def dare_doubling(A: Array, B: Array, Q: Array, R: Array, tol: float = 1e-13,
                  max_iter: int = 60) -> Array:
    """Structure-preserving doubling algorithm: quadratic convergence to the DARE solution."""
    n = A.shape[0]
    Ak = np.array(A, dtype=float)
    Gk = B @ np.linalg.solve(R, B.T)
    Hk = np.array(Q, dtype=float)
    I = np.eye(n)
    for _ in range(max_iter):
        W = np.linalg.solve(I + Gk @ Hk, I)
        AW = Ak @ W
        Hn = Hk + Ak.T @ Hk @ W @ Ak
        Gn = Gk + AW @ Gk @ Ak.T
        An = AW @ Ak
        Hn = 0.5 * (Hn + Hn.T)
        done = np.max(np.abs(Hn - Hk)) < tol * max(1.0, np.max(np.abs(Hn)))
        Ak, Gk, Hk = An, 0.5 * (Gn + Gn.T), Hn
        if done:
            return Hk
    raise RuntimeError("doubling algorithm did not converge")


def lqr_gain(A: Array, B: Array, Q: Array, R: Array) -> tuple[Array, Array]:
    """Infinite-horizon gain ``K`` (``u = -K x``) and cost matrix ``P``."""
    P = dare_doubling(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K, P


def spectral_radius(M: Array) -> float:
    """Largest eigenvalue magnitude."""
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def controllability_matrix(A: Array, B: Array) -> Array:
    """``[B, AB, ..., A^{n-1} B]``."""
    n = A.shape[0]
    blocks = [B]
    for _ in range(n - 1):
        blocks.append(A @ blocks[-1])
    return np.hstack(blocks)


def is_controllable(A: Array, B: Array) -> bool:
    """Kalman rank test."""
    return int(np.linalg.matrix_rank(controllability_matrix(A, B))) == A.shape[0]


def lqr_cost(A: Array, B: Array, Q: Array, R: Array, K: Array, x0: Array,
             horizon: int, Qf: Array | None = None) -> float:
    """Cost of simulating ``u = -K x`` for ``horizon`` steps from ``x0``."""
    x = np.array(x0, dtype=float)
    total = 0.0
    for _ in range(horizon):
        u = -K @ x
        total += 0.5 * (x @ Q @ x + u @ R @ u)
        x = A @ x + B @ u
    if Qf is not None:
        total += 0.5 * x @ Qf @ x
    return float(total)
