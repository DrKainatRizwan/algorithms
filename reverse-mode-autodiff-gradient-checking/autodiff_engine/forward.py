"""Forward-mode differentiation with dual numbers, used as an independent oracle."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Dual:
    """Value and directional derivative (``val + eps * der``)."""

    val: float
    der: float = 0.0

    @staticmethod
    def _w(x) -> "Dual":
        return x if isinstance(x, Dual) else Dual(float(x), 0.0)

    def __add__(self, o): o = Dual._w(o); return Dual(self.val + o.val, self.der + o.der)
    __radd__ = __add__
    def __neg__(self): return Dual(-self.val, -self.der)
    def __sub__(self, o): return self + (-Dual._w(o))
    def __rsub__(self, o): return Dual._w(o) - self

    def __mul__(self, o):
        o = Dual._w(o)
        return Dual(self.val * o.val, self.der * o.val + self.val * o.der)
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = Dual._w(o)
        return Dual(self.val / o.val, (self.der * o.val - self.val * o.der) / o.val ** 2)

    def __rtruediv__(self, o): return Dual._w(o) / self
    def __pow__(self, p: float):
        return Dual(self.val ** p, p * self.val ** (p - 1) * self.der)


def dexp(x: Dual) -> Dual:
    e = math.exp(x.val)
    return Dual(e, e * x.der)


def dlog(x: Dual) -> Dual:
    return Dual(math.log(x.val), x.der / x.val)


def dtanh(x: Dual) -> Dual:
    t = math.tanh(x.val)
    return Dual(t, (1 - t * t) * x.der)


def dsin(x: Dual) -> Dual:
    return Dual(math.sin(x.val), math.cos(x.val) * x.der)


def jvp(f, x: list[float], v: list[float]) -> float:
    """Directional derivative of scalar ``f`` at ``x`` along ``v`` (one forward sweep)."""
    return f([Dual(a, b) for a, b in zip(x, v)]).der


def gradient_forward(f, x: list[float]) -> list[float]:
    """Full gradient via n forward sweeps (cost O(n) passes, vs one for reverse mode)."""
    n = len(x)
    return [jvp(f, x, [1.0 if i == j else 0.0 for j in range(n)]) for i in range(n)]
