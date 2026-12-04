"""Smooth convex objectives with gradients and (where available) exact line search."""
from __future__ import annotations

import numpy as np


class Objective:
    """Interface: value, gradient, and step-size along a direction."""

    def value(self, x: np.ndarray) -> float:
        raise NotImplementedError

    def grad(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def line_search(self, x: np.ndarray, d: np.ndarray, gamma_max: float) -> float:
        """Minimise f(x + gamma d) on [0, gamma_max] by golden-section search."""
        phi = lambda t: self.value(x + t * d)
        a, b = 0.0, gamma_max
        r = (np.sqrt(5) - 1) / 2
        c, e = b - r * (b - a), a + r * (b - a)
        fc, fe = phi(c), phi(e)
        for _ in range(60):
            if fc < fe:
                b, e, fe = e, c, fc
                c = b - r * (b - a)
                fc = phi(c)
            else:
                a, c, fc = c, e, fe
                e = a + r * (b - a)
                fe = phi(e)
        best = (a + b) / 2
        return float(min((0.0, best, gamma_max), key=phi))


class Quadratic(Objective):
    """f(x) = 1/2 x^T A x + b^T x with closed-form line search."""

    def __init__(self, a: np.ndarray, b: np.ndarray) -> None:
        self.a, self.b = a, b

    def value(self, x):
        return float(0.5 * x @ self.a @ x + self.b @ x)

    def grad(self, x):
        return self.a @ x + self.b

    def line_search(self, x, d, gamma_max):
        curv = d @ self.a @ d
        if curv <= 0:
            return gamma_max
        return float(np.clip(-(self.grad(x) @ d) / curv, 0.0, gamma_max))


class LeastSquares(Objective):
    """f(x) = 1/(2m) ||Ax - y||^2."""

    def __init__(self, a: np.ndarray, y: np.ndarray) -> None:
        self.a, self.y = a, y

    def value(self, x):
        r = self.a @ x - self.y
        return float(r @ r / (2 * len(self.y)))

    def grad(self, x):
        return self.a.T @ (self.a @ x - self.y) / len(self.y)

    def line_search(self, x, d, gamma_max):
        ad = self.a @ d
        curv = ad @ ad / len(self.y)
        if curv <= 0:
            return gamma_max
        return float(np.clip(-(self.grad(x) @ d) / curv, 0.0, gamma_max))


class Logistic(Objective):
    """Mean logistic loss with labels in {-1, +1}."""

    def __init__(self, a: np.ndarray, y: np.ndarray) -> None:
        self.a, self.y = a, y

    def value(self, x):
        z = -self.y * (self.a @ x)
        return float(np.mean(np.logaddexp(0.0, z)))

    def grad(self, x):
        z = -self.y * (self.a @ x)
        s = 0.5 * (1 + np.tanh(z / 2))  # stable sigmoid
        return self.a.T @ (-self.y * s) / len(self.y)


class MatrixCompletion(Objective):
    """f(X) = 1/(2|Omega|) sum_{(i,j) in Omega} (X_ij - M_ij)^2."""

    def __init__(self, shape: tuple[int, int], rows: np.ndarray, cols: np.ndarray,
                 vals: np.ndarray) -> None:
        self.shape, self.rows, self.cols, self.vals = shape, rows, cols, vals

    def value(self, x):
        r = x[self.rows, self.cols] - self.vals
        return float(r @ r / (2 * len(self.vals)))

    def grad(self, x):
        g = np.zeros(self.shape)
        g[self.rows, self.cols] = (x[self.rows, self.cols] - self.vals) / len(self.vals)
        return g

    def line_search(self, x, d, gamma_max):
        dd = d[self.rows, self.cols]
        curv = dd @ dd / len(self.vals)
        if curv <= 0:
            return gamma_max
        return float(np.clip(-(self.grad(x) * d).sum() / curv, 0.0, gamma_max))
