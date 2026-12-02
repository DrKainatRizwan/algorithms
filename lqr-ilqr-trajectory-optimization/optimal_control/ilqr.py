"""Iterative LQR (Gauss-Newton differential dynamic programming) with regularisation and line search."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .costs import QuadraticCost
from .dynamics import System

Array = np.ndarray


@dataclass
class ILQRResult:
    """Output of :func:`ilqr`."""

    X: Array
    U: Array
    K: Array
    k: Array
    cost: float
    cost_history: list[float] = field(default_factory=list)
    converged: bool = False
    iterations: int = 0


def backward_pass(system: System, cost: QuadraticCost, X: Array, U: Array, mu: float
                  ) -> tuple[Array, Array, tuple[float, float]] | None:
    """Riccati-like sweep around ``(X, U)``.

    Returns feedforward ``k``, feedback ``K`` and the expected-improvement
    coefficients ``(dv1, dv2)``, or ``None`` if ``Quu`` lost positive definiteness.
    """
    N, m, n = len(U), system.m, system.n
    k = np.zeros((N, m))
    K = np.zeros((N, m, n))
    Vx, Vxx = cost.terminal_derivs(X[-1])
    dv1 = dv2 = 0.0
    for t in range(N - 1, -1, -1):
        A, B = system.jacobians(X[t], U[t])
        lx, lu, lxx, luu = cost.stage_derivs(X[t], U[t])
        Qx = lx + A.T @ Vx
        Qu = lu + B.T @ Vx
        Vreg = Vxx + mu * np.eye(n)
        Qxx = lxx + A.T @ Vxx @ A
        Quu = luu + B.T @ Vreg @ B
        Qux = B.T @ Vreg @ A
        Quu = 0.5 * (Quu + Quu.T)
        try:
            L = np.linalg.cholesky(Quu)
        except np.linalg.LinAlgError:
            return None
        solve = lambda rhs: np.linalg.solve(L.T, np.linalg.solve(L, rhs))
        k[t] = -solve(Qu)
        K[t] = -solve(Qux)
        dv1 += float(k[t] @ Qu)
        dv2 += 0.5 * float(k[t] @ Quu @ k[t])
        Vx = Qx + K[t].T @ Quu @ k[t] + K[t].T @ Qu + Qux.T @ k[t]
        Vxx = Qxx + K[t].T @ Quu @ K[t] + K[t].T @ Qux + Qux.T @ K[t]
        Vxx = 0.5 * (Vxx + Vxx.T)
    return k, K, (dv1, dv2)


def forward_pass(system: System, cost: QuadraticCost, X: Array, U: Array, k: Array, K: Array,
                 alpha: float, u_min: Array | None = None, u_max: Array | None = None
                 ) -> tuple[Array, Array, float]:
    """Roll out the closed-loop update ``u = ubar + alpha k + K (x - xbar)``."""
    N = len(U)
    Xn = np.zeros_like(X)
    Un = np.zeros_like(U)
    Xn[0] = X[0]
    for t in range(N):
        u = U[t] + alpha * k[t] + K[t] @ (Xn[t] - X[t])
        if u_min is not None or u_max is not None:
            u = np.clip(u, u_min, u_max)
        Un[t] = u
        Xn[t + 1] = system.step(Xn[t], u)
    return Xn, Un, cost.total(Xn, Un)


def ilqr(system: System, cost: QuadraticCost, x0: Array, U_init: Array, max_iter: int = 100,
         tol: float = 1e-7, u_min: Array | None = None, u_max: Array | None = None,
         mu_init: float = 1e-6, mu_max: float = 1e10, verbose: bool = False) -> ILQRResult:
    """Minimise ``cost`` over control sequences by iterated LQ approximation.

    Each iteration linearises the dynamics and quadratises the cost along the
    current trajectory, performs a regularised backward pass (Levenberg-Marquardt
    damping ``mu`` on ``Vxx``), then a backtracking line search on the feedforward
    step.  Control bounds are enforced by clipping inside the rollout.
    """
    x0 = np.asarray(x0, dtype=float)
    U = np.array(U_init, dtype=float)
    if u_min is not None or u_max is not None:
        U = np.clip(U, u_min, u_max)
    X = system.rollout(x0, U)
    J = cost.total(X, U)
    history = [J]
    mu, dmu = mu_init, 2.0
    alphas = 1.1 ** (-np.arange(10) ** 2)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        bp = backward_pass(system, cost, X, U, mu)
        while bp is None:
            mu = max(mu * dmu * 2.0, 1e-6)
            if mu > mu_max:
                break
            bp = backward_pass(system, cost, X, U, mu)
        if bp is None:
            break
        k, K, (dv1, dv2) = bp
        accepted = False
        for alpha in alphas:
            Xn, Un, Jn = forward_pass(system, cost, X, U, k, K, alpha, u_min, u_max)
            expected = -(alpha * dv1 + alpha ** 2 * dv2)
            actual = J - Jn
            if actual > 0 and (expected <= 1e-12 or actual / expected > 1e-4):
                accepted = True
                break
        if accepted:
            dJ = J - Jn
            X, U, J = Xn, Un, Jn
            history.append(J)
            mu = max(mu / 2.0, 1e-9) if alpha > 0.5 else mu
            if verbose:
                print(f"iter {it:3d}  cost {J:.6e}  mu {mu:.1e}  alpha {alpha:.3f}")
            if dJ < tol * max(1.0, abs(J)):
                converged = True
                break
        else:
            mu = max(mu * 4.0, 1e-4)
            if mu > mu_max:
                break
            if np.max(np.abs(k)) < 1e-10:
                converged = True
                break
    bp = backward_pass(system, cost, X, U, max(mu, 1e-9))
    if bp is None:
        k = np.zeros_like(U)
        K = np.zeros((len(U), system.m, system.n))
    else:
        k, K, _ = bp
    return ILQRResult(X, U, K, k, J, history, converged, it)


def closed_loop(system: System, X: Array, U: Array, K: Array, x0: Array, noise: Array | None = None,
                u_min: Array | None = None, u_max: Array | None = None) -> tuple[Array, Array]:
    """Execute the time-varying feedback law ``u = U[t] + K[t](x - X[t])`` with optional additive
    state disturbances ``noise[t]`` applied after each step."""
    N = len(U)
    Xs = np.zeros((N + 1, system.n))
    Us = np.zeros_like(U)
    Xs[0] = x0
    for t in range(N):
        u = U[t] + K[t] @ (Xs[t] - X[t])
        if u_min is not None or u_max is not None:
            u = np.clip(u, u_min, u_max)
        Us[t] = u
        Xs[t + 1] = system.step(Xs[t], u)
        if noise is not None:
            Xs[t + 1] = Xs[t + 1] + noise[t]
    return Xs, Us
