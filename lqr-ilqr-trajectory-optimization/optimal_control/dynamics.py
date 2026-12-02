"""Discrete-time dynamical systems with Jacobians.

Every system exposes ``step(x, u) -> x_next`` and ``jacobians(x, u) -> (A, B)``
where ``A = df/dx`` and ``B = df/du``.  Nonlinear systems default to central
finite differences; linear systems return their exact matrices.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

Array = np.ndarray


def rk4_step(f: Callable[[Array, Array], Array], x: Array, u: Array, dt: float) -> Array:
    """One classical Runge-Kutta step of ``xdot = f(x, u)`` with u held constant."""
    k1 = f(x, u)
    k2 = f(x + 0.5 * dt * k1, u)
    k3 = f(x + 0.5 * dt * k2, u)
    k4 = f(x + dt * k3, u)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def matrix_exponential(M: Array, terms: int = 18) -> Array:
    """Matrix exponential by scaling and squaring with a Taylor series."""
    M = np.asarray(M, dtype=float)
    norm = np.linalg.norm(M, np.inf)
    s = max(0, int(np.ceil(np.log2(norm))) + 1) if norm > 0.5 else 0
    Ms = M / (2.0 ** s)
    E = np.eye(M.shape[0])
    term = np.eye(M.shape[0])
    for k in range(1, terms):
        term = term @ Ms / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


def c2d(Ac: Array, Bc: Array, dt: float) -> tuple[Array, Array]:
    """Exact zero-order-hold discretisation via the block matrix exponential."""
    n, m = Bc.shape
    block = np.zeros((n + m, n + m))
    block[:n, :n] = Ac
    block[:n, n:] = Bc
    E = matrix_exponential(block * dt)
    return E[:n, :n], E[:n, n:]


class System:
    """Base class: subclasses implement :meth:`step`."""

    n: int
    m: int

    def step(self, x: Array, u: Array) -> Array:  # pragma: no cover - interface
        raise NotImplementedError

    def jacobians(self, x: Array, u: Array, eps: float = 1e-6) -> tuple[Array, Array]:
        """Central finite-difference Jacobians (A, B)."""
        A = np.zeros((self.n, self.n))
        B = np.zeros((self.n, self.m))
        for i in range(self.n):
            d = np.zeros(self.n)
            d[i] = eps
            A[:, i] = (self.step(x + d, u) - self.step(x - d, u)) / (2 * eps)
        for j in range(self.m):
            d = np.zeros(self.m)
            d[j] = eps
            B[:, j] = (self.step(x, u + d) - self.step(x, u - d)) / (2 * eps)
        return A, B

    def rollout(self, x0: Array, U: Array) -> Array:
        """States ``x_0..x_N`` produced by applying the control sequence ``U`` (N x m)."""
        X = np.zeros((len(U) + 1, self.n))
        X[0] = x0
        for t, u in enumerate(U):
            X[t + 1] = self.step(X[t], u)
        return X


@dataclass
class LinearSystem(System):
    """``x+ = A x + B u``."""

    A: Array
    B: Array

    def __post_init__(self) -> None:
        self.A = np.asarray(self.A, dtype=float)
        self.B = np.asarray(self.B, dtype=float)
        self.n, self.m = self.B.shape

    def step(self, x: Array, u: Array) -> Array:
        return self.A @ x + self.B @ u

    def jacobians(self, x: Array, u: Array, eps: float = 1e-6) -> tuple[Array, Array]:
        return self.A, self.B


class DoubleIntegrator(LinearSystem):
    """Point mass with position/velocity state and force input (exact ZOH)."""

    def __init__(self, dt: float = 0.1) -> None:
        super().__init__(np.array([[1.0, dt], [0.0, 1.0]]), np.array([[0.5 * dt * dt], [dt]]))


class Pendulum(System):
    """Damped torque-driven pendulum; angle 0 = hanging down, pi = upright.

    State ``(theta, omega)``; dynamics ``m l^2 theta'' = u - b theta' - m g l sin(theta)``.
    """

    n, m = 2, 1

    def __init__(self, dt: float = 0.05, mass: float = 1.0, length: float = 1.0,
                 gravity: float = 9.81, damping: float = 0.1) -> None:
        self.dt, self.mass, self.length, self.g, self.b = dt, mass, length, gravity, damping

    def deriv(self, x: Array, u: Array) -> Array:
        ml2 = self.mass * self.length ** 2
        acc = (u[0] - self.b * x[1] - self.mass * self.g * self.length * np.sin(x[0])) / ml2
        return np.array([x[1], acc])

    def step(self, x: Array, u: Array) -> Array:
        return rk4_step(self.deriv, x, u, self.dt)

    def energy(self, x: Array) -> float:
        """Total mechanical energy (zero at rest, hanging down)."""
        return 0.5 * self.mass * self.length ** 2 * x[1] ** 2 + \
            self.mass * self.g * self.length * (1 - np.cos(x[0]))


class Unicycle(System):
    """Kinematic unicycle: state ``(px, py, heading)``, input ``(speed, turn rate)``."""

    n, m = 3, 2

    def __init__(self, dt: float = 0.1) -> None:
        self.dt = dt

    def step(self, x: Array, u: Array) -> Array:
        th = x[2]
        return np.array([x[0] + self.dt * u[0] * np.cos(th),
                         x[1] + self.dt * u[0] * np.sin(th),
                         th + self.dt * u[1]])

    def jacobians(self, x: Array, u: Array, eps: float = 1e-6) -> tuple[Array, Array]:
        th, dt = x[2], self.dt
        A = np.array([[1, 0, -dt * u[0] * np.sin(th)],
                      [0, 1, dt * u[0] * np.cos(th)],
                      [0, 0, 1.0]])
        B = np.array([[dt * np.cos(th), 0.0],
                      [dt * np.sin(th), 0.0],
                      [0.0, dt]])
        return A, B
