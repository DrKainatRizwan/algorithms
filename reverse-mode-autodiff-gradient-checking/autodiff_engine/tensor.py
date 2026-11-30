"""Reverse-mode automatic differentiation on top of numpy arrays.

A :class:`Tensor` wraps an ``ndarray`` and records the operation that produced
it. Calling :meth:`Tensor.backward` walks the recorded graph in reverse
topological order and accumulates vector-Jacobian products into ``.grad``.
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np

ArrayLike = "Tensor | np.ndarray | float | int | Sequence[float]"


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum ``grad`` over the axes that numpy broadcasting expanded to reach ``shape``."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    """N-dimensional array that tracks the computation graph for backprop."""

    __array_priority__ = 1000

    def __init__(self, data, requires_grad: bool = False,
                 _parents: tuple["Tensor", ...] = (), _op: str = "") -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad or any(p.requires_grad for p in _parents)
        self.grad: np.ndarray | None = None
        self._parents = _parents
        self._backward: Callable[[np.ndarray], Iterable[np.ndarray | None]] | None = None
        self._op = _op

    # ------------------------------------------------------------------ utils
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def T(self) -> "Tensor":
        return self.transpose()

    def item(self) -> float:
        return float(self.data)

    def detach(self) -> "Tensor":
        return Tensor(self.data.copy())

    def zero_grad(self) -> None:
        self.grad = None

    def __repr__(self) -> str:
        return f"Tensor({self.data!r}, requires_grad={self.requires_grad})"

    @staticmethod
    def _wrap(x) -> "Tensor":
        return x if isinstance(x, Tensor) else Tensor(x)

    def _make(self, data, parents: tuple["Tensor", ...], op: str,
              backward: Callable[[np.ndarray], Iterable[np.ndarray | None]]) -> "Tensor":
        out = Tensor(data, _parents=parents, _op=op)
        if out.requires_grad:
            out._backward = backward
        return out

    # ------------------------------------------------------------- arithmetic
    def __add__(self, other) -> "Tensor":
        o = Tensor._wrap(other)
        return self._make(self.data + o.data, (self, o), "add",
                          lambda g: (unbroadcast(g, self.shape), unbroadcast(g, o.shape)))

    __radd__ = __add__

    def __neg__(self) -> "Tensor":
        return self._make(-self.data, (self,), "neg", lambda g: (-g,))

    def __sub__(self, other) -> "Tensor":
        return self + (-Tensor._wrap(other))

    def __rsub__(self, other) -> "Tensor":
        return Tensor._wrap(other) + (-self)

    def __mul__(self, other) -> "Tensor":
        o = Tensor._wrap(other)
        return self._make(self.data * o.data, (self, o), "mul",
                          lambda g: (unbroadcast(g * o.data, self.shape),
                                     unbroadcast(g * self.data, o.shape)))

    __rmul__ = __mul__

    def __truediv__(self, other) -> "Tensor":
        o = Tensor._wrap(other)
        return self._make(self.data / o.data, (self, o), "div",
                          lambda g: (unbroadcast(g / o.data, self.shape),
                                     unbroadcast(-g * self.data / o.data ** 2, o.shape)))

    def __rtruediv__(self, other) -> "Tensor":
        return Tensor._wrap(other) / self

    def __pow__(self, p: float) -> "Tensor":
        if not isinstance(p, (int, float)):
            raise TypeError("only constant exponents are supported")
        return self._make(self.data ** p, (self,), "pow",
                          lambda g: (g * p * self.data ** (p - 1),))

    def __matmul__(self, other) -> "Tensor":
        o = Tensor._wrap(other)
        if self.ndim < 1 or o.ndim < 1:
            raise ValueError("matmul needs at least 1-D operands")

        def back(g: np.ndarray):
            a, b = self.data, o.data
            a2 = a if a.ndim > 1 else a[None, :]
            b2 = b if b.ndim > 1 else b[:, None]
            g2 = np.asarray(g)
            if a.ndim == 1 and b.ndim == 1:
                g2 = g2.reshape(1, 1)
            elif a.ndim == 1:
                g2 = np.expand_dims(g2, -2)
            elif b.ndim == 1:
                g2 = np.expand_dims(g2, -1)
            ga = g2 @ np.swapaxes(b2, -1, -2)
            gb = np.swapaxes(a2, -1, -2) @ g2
            ga = unbroadcast(ga, a2.shape).reshape(a.shape)
            gb = unbroadcast(gb, b2.shape).reshape(b.shape)
            return ga, gb

        return self._make(self.data @ o.data, (self, o), "matmul", back)

    # ------------------------------------------------------------ elementwise
    def exp(self) -> "Tensor":
        e = np.exp(self.data)
        return self._make(e, (self,), "exp", lambda g: (g * e,))

    def log(self) -> "Tensor":
        return self._make(np.log(self.data), (self,), "log", lambda g: (g / self.data,))

    def tanh(self) -> "Tensor":
        t = np.tanh(self.data)
        return self._make(t, (self,), "tanh", lambda g: (g * (1 - t ** 2),))

    def sigmoid(self) -> "Tensor":
        s = 1.0 / (1.0 + np.exp(-np.clip(self.data, -500, 500)))
        return self._make(s, (self,), "sigmoid", lambda g: (g * s * (1 - s),))

    def relu(self) -> "Tensor":
        mask = self.data > 0
        return self._make(self.data * mask, (self,), "relu", lambda g: (g * mask,))

    def sqrt(self) -> "Tensor":
        return self ** 0.5

    def abs(self) -> "Tensor":
        sign = np.sign(self.data)
        return self._make(np.abs(self.data), (self,), "abs", lambda g: (g * sign,))

    # ------------------------------------------------------------- reductions
    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        def back(g: np.ndarray):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return (np.broadcast_to(g, self.shape).copy(),)
        return self._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum", back)

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        if axis is None:
            n = self.data.size
        else:
            axes = (axis,) if isinstance(axis, int) else axis
            n = int(np.prod([self.shape[a] for a in axes]))
        return self.sum(axis, keepdims) / n

    def max(self, axis: int | None = None, keepdims: bool = False) -> "Tensor":
        """Maximum; ties share the gradient equally."""
        m = self.data.max(axis=axis, keepdims=True)
        mask = (self.data == m).astype(float)
        mask /= mask.sum(axis=axis, keepdims=True)

        def back(g: np.ndarray):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return (mask * g,)
        out = m if keepdims else (m.squeeze(axis=axis) if axis is not None else m.reshape(()))
        return self._make(out, (self,), "max", back)

    # ---------------------------------------------------------------- shaping
    def reshape(self, *shape) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        old = self.shape
        return self._make(self.data.reshape(shape), (self,), "reshape",
                          lambda g: (g.reshape(old),))

    def transpose(self, axes: tuple[int, ...] | None = None) -> "Tensor":
        inv = None if axes is None else tuple(np.argsort(axes))
        return self._make(self.data.transpose(axes), (self,), "transpose",
                          lambda g: (g.transpose(inv),))

    def __getitem__(self, idx) -> "Tensor":
        def back(g: np.ndarray):
            full = np.zeros(self.shape)
            np.add.at(full, idx, g)
            return (full,)
        return self._make(self.data[idx], (self,), "index", back)

    # --------------------------------------------------------------- backward
    def backward(self, grad: np.ndarray | None = None) -> None:
        """Accumulate d(self)/d(leaf) into ``.grad`` of every leaf requiring grad."""
        if grad is None:
            if self.data.size != 1:
                raise ValueError("grad must be given for non-scalar outputs")
            grad = np.ones_like(self.data)
        order: list[Tensor] = []
        seen: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:  # iterative DFS: deep graphs must not hit the recursion limit
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if id(p) not in seen:
                    stack.append((p, False))
        grads: dict[int, np.ndarray] = {id(self): np.asarray(grad, dtype=np.float64)}
        for node in reversed(order):
            g = grads.get(id(node))
            if g is None:
                continue
            if node._backward is None:
                if node.requires_grad:
                    node.grad = g.copy() if node.grad is None else node.grad + g
                continue
            for parent, pg in zip(node._parents, node._backward(g)):
                if pg is None or not parent.requires_grad:
                    continue
                grads[id(parent)] = grads[id(parent)] + pg if id(parent) in grads else pg
