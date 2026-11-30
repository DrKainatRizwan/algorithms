"""Numerical differentiation, gradient checking and second-order products."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .tensor import Tensor


def numerical_gradient(f: Callable[[np.ndarray], float], x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference gradient of scalar function ``f`` at ``x``."""
    x = np.array(x, dtype=np.float64)
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        hi = f(x)
        x[i] = old - eps
        lo = f(x)
        x[i] = old
        g[i] = (hi - lo) / (2 * eps)
    return g


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(np.linalg.norm(a) + np.linalg.norm(b), 1e-12)
    return float(np.linalg.norm(a - b) / denom)


def gradcheck(fn: Callable[..., Tensor], inputs: Sequence[np.ndarray],
              eps: float = 1e-6, tol: float = 1e-5) -> tuple[bool, list[float]]:
    """Compare autodiff gradients of scalar ``fn(*tensors)`` against finite differences.

    Returns ``(ok, per_input_relative_errors)``.
    """
    tensors = [Tensor(np.array(a, dtype=float), requires_grad=True) for a in inputs]
    fn(*tensors).backward()
    errors = []
    for k, t in enumerate(tensors):
        def scalar(z: np.ndarray, k=k) -> float:
            args = [Tensor(a) for a in inputs]
            args[k] = Tensor(z)
            return float(fn(*args).data)
        num = numerical_gradient(scalar, inputs[k], eps)
        errors.append(relative_error(t.grad, num))
    return all(e < tol for e in errors), errors


def grad(fn: Callable[[Tensor], Tensor], x: np.ndarray) -> np.ndarray:
    """Gradient of scalar ``fn`` at ``x``."""
    t = Tensor(np.array(x, dtype=float), requires_grad=True)
    fn(t).backward()
    return t.grad


def hessian_vector_product(fn: Callable[[Tensor], Tensor], x: np.ndarray, v: np.ndarray,
                           eps: float = 1e-5) -> np.ndarray:
    """H v via a central difference of reverse-mode gradients (O(1) backward passes)."""
    x = np.asarray(x, dtype=float)
    return (grad(fn, x + eps * v) - grad(fn, x - eps * v)) / (2 * eps)


def hessian(fn: Callable[[Tensor], Tensor], x: np.ndarray) -> np.ndarray:
    """Dense Hessian assembled column-by-column from Hessian-vector products."""
    x = np.asarray(x, dtype=float)
    n = x.size
    cols = [hessian_vector_product(fn, x, np.eye(n)[i].reshape(x.shape)).ravel() for i in range(n)]
    H = np.stack(cols, axis=1)
    return 0.5 * (H + H.T)


def jacobian(fn: Callable[[Tensor], Tensor], x: np.ndarray) -> np.ndarray:
    """Jacobian of vector-valued ``fn`` via one backward pass per output row."""
    x = np.asarray(x, dtype=float)
    out = fn(Tensor(x)).data
    J = np.zeros((out.size, x.size))
    for i in range(out.size):
        t = Tensor(x.copy(), requires_grad=True)
        seed = np.zeros(out.size)
        seed[i] = 1.0
        fn(t).backward(seed.reshape(out.shape))
        J[i] = t.grad.ravel()
    return J
