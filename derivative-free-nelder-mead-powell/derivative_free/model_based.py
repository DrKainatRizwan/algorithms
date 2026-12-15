"""Model-based trust-region method using quadratic interpolation/regression models."""
from __future__ import annotations

import numpy as np

from .common import BudgetExhausted, CountedObjective, Objective, Result


def _features(Y: np.ndarray) -> np.ndarray:
    """Quadratic monomial basis [1, y_i, y_i y_j (i<=j)] with sqrt2-free scaling."""
    m, n = Y.shape
    cols = [np.ones(m)] + [Y[:, i] for i in range(n)]
    for i in range(n):
        for j in range(i, n):
            cols.append(Y[:, i] * Y[:, j] * (0.5 if i == j else 1.0))
    return np.column_stack(cols)


def fit_quadratic(Y: np.ndarray, fv: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Minimum-norm (in the Hessian) least squares quadratic model through (Y, fv).

    Returns (c, g, H) with m(s) = c + g.s + 0.5 s.H.s. When fewer points than
    coefficients are available the lstsq minimum-norm solution is used, which
    is the standard underdetermined-interpolation fallback.
    """
    n = Y.shape[1]
    A = _features(Y)
    coef, *_ = np.linalg.lstsq(A, fv, rcond=None)
    c, g = coef[0], coef[1 : n + 1]
    H = np.zeros((n, n))
    k = n + 1
    for i in range(n):
        for j in range(i, n):
            H[i, j] = H[j, i] = coef[k]
            k += 1
    return float(c), g, H


def solve_trust_region(g: np.ndarray, H: np.ndarray, radius: float) -> np.ndarray:
    """Minimise g.s + 0.5 s.H.s over ||s|| <= radius (exact, eigen-decomposition)."""
    with np.errstate(all="ignore"):
        return _solve_tr(g, H, radius)


def _solve_tr(g: np.ndarray, H: np.ndarray, radius: float) -> np.ndarray:
    """Minimise g.s + 0.5 s.H.s over ||s|| <= radius (eigen-decomposition, exact)."""
    w, V = np.linalg.eigh(H)
    gt = V.T @ g
    lam_min = w[0]

    def step(lam: float) -> np.ndarray:
        return -V @ (gt / np.maximum(w + lam, 1e-300))

    lo = max(0.0, -lam_min) + 1e-12
    if lam_min > 0:
        s = step(0.0)
        if np.linalg.norm(s) <= radius:
            return s
        lo = 0.0
    # norm(step(lam)) is decreasing in lam > -lam_min; bisect on ||s|| = radius
    hi = max(lo, 1.0)
    while np.linalg.norm(step(hi)) > radius:
        hi *= 2.0
        if hi > 1e18:
            break
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if lam_min <= 0 and mid <= -lam_min:
            lo = mid
            continue
        if np.linalg.norm(step(mid)) > radius:
            lo = mid
        else:
            hi = mid
    s = step(hi)
    nrm = np.linalg.norm(s)
    if lam_min <= 0 and nrm < 0.99 * radius:  # hard case: add negative-curvature direction
        v = V[:, 0]
        s = s + v * np.sqrt(max(radius**2 - nrm**2, 0.0)) * (1 if v @ g <= 0 else -1)
    return s


def model_trust_region(f: Objective, x0, *, radius: float = 1.0, max_evals: int = 2000,
                       tol: float = 1e-8, eta: float = 0.1, max_points: int | None = None,
                       seed: int = 0) -> Result:
    """Derivative-free trust region in the spirit of Powell's NEWUOA/BOBYQA family.

    A quadratic is regressed on the sample points near the incumbent, minimised
    inside the trust region, and the ratio of actual to predicted reduction
    drives acceptance and radius updates. When the model is judged unreliable,
    a random-direction geometry-improving sample is added.
    """
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    p = (n + 1) * (n + 2) // 2
    cap = max_points or 2 * p
    rng = np.random.default_rng(seed)
    obj = CountedObjective(f, max_evals)
    nit = 0
    try:
        fx = obj(x)
        X, F = [x.copy()], [fx]
        # initial design: axes both ways
        for i in range(n):
            for sgn in (1.0, -1.0):
                y = x.copy()
                y[i] += sgn * radius
                X.append(y)
                F.append(obj(y))
        j = int(np.argmin(F))
        x, fx = X[j].copy(), F[j]
        while radius > tol:
            nit += 1
            P, Fv = np.array(X), np.array(F)
            dist = np.linalg.norm(P - x, axis=1)
            idx = np.argsort(dist)[:cap]
            idx = idx[dist[idx] <= 4 * radius]
            if len(idx) < n + 1:
                idx = np.argsort(dist)[: n + 1]
            c, g, H = fit_quadratic(P[idx] - x, Fv[idx])
            s = solve_trust_region(g, H, radius)
            pred = -(g @ s + 0.5 * s @ H @ s)
            if pred <= 1e-14 * (1 + abs(fx)) or np.linalg.norm(s) < 1e-3 * radius:
                # model sees no progress: improve geometry then shrink
                d = rng.standard_normal(n)
                y = x + radius * d / np.linalg.norm(d)
                fy = obj(y)
                X.append(y)
                F.append(fy)
                if fy < fx:
                    x, fx = y, fy
                else:
                    radius *= 0.5
                continue
            y = x + s
            fy = obj(y)
            X.append(y)
            F.append(fy)
            rho = (fx - fy) / pred
            if rho > eta:
                x, fx = y, fy
                if rho > 0.7 and np.linalg.norm(s) > 0.9 * radius:
                    radius *= 2.0
            else:
                # failure: if the model is under-determined, improve geometry
                # (sample a point near the incumbent) without shrinking
                if len(idx) < p:
                    d = rng.standard_normal(n)
                    z = x + 0.7 * radius * d / np.linalg.norm(d)
                    fz = obj(z)
                    X.append(z)
                    F.append(fz)
                    if fz < fx:
                        x, fx = z, fz
                else:
                    radius *= 0.5 if rho < 0.0 else 0.7
        return obj.result(nit, True, "trust-region radius below tolerance")
    except BudgetExhausted:
        return obj.result(nit, False, "evaluation budget exhausted")
