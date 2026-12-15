"""Derivative-free univariate minimisation: bracketing and Brent's method."""
from __future__ import annotations

from typing import Callable

import numpy as np

_GOLD = 0.3819660112501051
_GROW = 1.6180339887498949


def bracket(phi: Callable[[float], float], a: float = 0.0, b: float = 1.0,
            max_iter: int = 60) -> tuple[float, float, float, float, float, float]:
    """Find (xa, xb, xc, fa, fb, fc) with fb <= fa, fb <= fc and xb between xa, xc."""
    fa, fb = phi(a), phi(b)
    if fb > fa:
        a, b, fa, fb = b, a, fb, fa
    c = b + _GROW * (b - a)
    fc = phi(c)
    for _ in range(max_iter):
        if fc >= fb:
            break
        a, fa, b, fb = b, fb, c, fc
        c = b + _GROW * (b - a) * 1.5
        fc = phi(c)
    lo, hi = (a, c) if a < c else (c, a)
    if a < c:
        return a, b, c, fa, fb, fc
    return c, b, a, fc, fb, fa


def brent(phi: Callable[[float], float], xa: float, xb: float, xc: float,
          tol: float = 1e-8, max_iter: int = 100) -> tuple[float, float]:
    """Brent's minimiser on a bracket; combines parabolic steps and golden section."""
    a, b = (xa, xc) if xa < xc else (xc, xa)
    x = w = v = xb
    fx = fw = fv = phi(x)
    d = e = 0.0
    for _ in range(max_iter):
        m = 0.5 * (a + b)
        tol1 = tol * abs(x) + 1e-12
        tol2 = 2 * tol1
        if abs(x - m) <= tol2 - 0.5 * (b - a):
            break
        use_golden = True
        if abs(e) > tol1:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2 * (q - r)
            if q > 0:
                p = -p
            q = abs(q)
            if abs(p) < abs(0.5 * q * e) and q * (a - x) < p < q * (b - x):
                e, d = d, p / q
                u = x + d
                if u - a < tol2 or b - u < tol2:
                    d = tol1 if m >= x else -tol1
                use_golden = False
        if use_golden:
            e = (b - x) if x < m else (a - x)
            d = _GOLD * e
        u = x + (d if abs(d) >= tol1 else (tol1 if d > 0 else -tol1))
        fu = phi(u)
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v, w, x = w, x, u
            fv, fw, fx = fw, fx, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, w, fv, fw = w, u, fw, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
    return x, fx


def line_minimize(f: Callable[[np.ndarray], float], x: np.ndarray, d: np.ndarray,
                  fx: float | None = None, step: float = 1.0,
                  tol: float = 1e-8) -> tuple[np.ndarray, float, float]:
    """Minimise f along x + t d. Returns (new_x, new_f, t)."""
    phi = lambda t: f(x + t * d)
    xa, xb, xc, *_ = bracket(phi, 0.0, step)
    t, ft = brent(phi, xa, xb, xc, tol=tol)
    if fx is not None and ft > fx:
        return x, fx, 0.0
    return x + t * d, ft, t
