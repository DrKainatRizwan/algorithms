"""Stage and terminal costs with analytic derivatives."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Array = np.ndarray


@dataclass
class CircleObstacle:
    """Soft circular keep-out zone on the first two state coordinates."""

    center: Array
    radius: float
    weight: float = 50.0

    def penalty(self, x: Array) -> tuple[float, Array, Array]:
        """Value, gradient and Gauss-Newton Hessian of ``0.5 w max(0, r-d)^2``."""
        n = len(x)
        diff = x[:2] - self.center
        d = float(np.linalg.norm(diff))
        pen = self.radius - d
        g = np.zeros(n)
        H = np.zeros((n, n))
        if pen <= 0.0 or d < 1e-12:
            return 0.0, g, H
        unit = diff / d
        g[:2] = -self.weight * pen * unit
        H[:2, :2] = self.weight * np.outer(unit, unit)
        return 0.5 * self.weight * pen ** 2, g, H


@dataclass
class QuadraticCost:
    """Tracking cost ``0.5 (x-xg)'Q(x-xg) + 0.5 u'Ru`` with terminal ``0.5 (x-xg)'Qf(x-xg)``.

    Optional soft obstacles add a penalty on the planar position.
    """

    Q: Array
    R: Array
    Qf: Array
    x_goal: Array
    obstacles: list[CircleObstacle] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.Q = np.asarray(self.Q, dtype=float)
        self.R = np.asarray(self.R, dtype=float)
        self.Qf = np.asarray(self.Qf, dtype=float)
        self.x_goal = np.asarray(self.x_goal, dtype=float)

    def stage(self, x: Array, u: Array) -> float:
        e = x - self.x_goal
        c = 0.5 * e @ self.Q @ e + 0.5 * u @ self.R @ u
        return float(c + sum(o.penalty(x)[0] for o in self.obstacles))

    def terminal(self, x: Array) -> float:
        e = x - self.x_goal
        return float(0.5 * e @ self.Qf @ e)

    def stage_derivs(self, x: Array, u: Array) -> tuple[Array, Array, Array, Array]:
        """``(lx, lu, lxx, luu)`` (no cross term for this cost family)."""
        e = x - self.x_goal
        lx = self.Q @ e
        lxx = self.Q.copy()
        for o in self.obstacles:
            _, g, H = o.penalty(x)
            lx = lx + g
            lxx = lxx + H
        return lx, self.R @ u, lxx, self.R

    def terminal_derivs(self, x: Array) -> tuple[Array, Array]:
        return self.Qf @ (x - self.x_goal), self.Qf.copy()

    def total(self, X: Array, U: Array) -> float:
        """Trajectory cost for states ``X`` (N+1 rows) and controls ``U`` (N rows)."""
        return float(sum(self.stage(X[t], U[t]) for t in range(len(U))) + self.terminal(X[-1]))
