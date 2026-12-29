"""Primal-dual interior-point method for block-structured semidefinite programs.

The standard form solved here is::

    primal:  min  <C, X>     s.t.  <A_i, X> = b_i,   X in K
    dual:    max  b^T y      s.t.  Z = C - sum_i y_i A_i in K

where ``K`` is a product of semidefinite cones and non-negative orthants.
The search direction is the HKM direction with Mehrotra's predictor-corrector,
started from an infeasible interior point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Block:
    """One cone block.

    For a semidefinite block ``c`` is ``(n, n)`` and ``a`` is ``(m, n, n)``.
    For a linear (non-negative orthant) block ``c`` is ``(n,)`` and ``a`` is ``(m, n)``.
    """

    c: np.ndarray
    a: np.ndarray

    def __post_init__(self) -> None:
        self.c = np.asarray(self.c, dtype=float)
        self.a = np.asarray(self.a, dtype=float)
        if self.c.ndim not in (1, 2) or self.a.shape[1:] != self.c.shape:
            raise ValueError("constraint tensor does not match the cost shape")
        if self.c.ndim == 2:
            self.c = sym(self.c)
            self.a = sym(self.a)

    @property
    def is_psd(self) -> bool:
        """True for a semidefinite block."""
        return self.c.ndim == 2

    @property
    def dim(self) -> int:
        """Order of the cone."""
        return self.c.shape[0]

    def apply(self, x: np.ndarray) -> np.ndarray:
        """The linear map ``X -> (<A_i, X>)_i``."""
        return self.a.reshape(len(self.a), -1) @ x.ravel()

    def adjoint(self, y: np.ndarray) -> np.ndarray:
        """The adjoint map ``y -> sum_i y_i A_i``."""
        return np.tensordot(y, self.a, axes=1)


@dataclass
class SDPProblem:
    """A semidefinite program in block standard form."""

    blocks: list[Block]
    b: np.ndarray

    def __post_init__(self) -> None:
        self.b = np.asarray(self.b, dtype=float)
        if not self.blocks:
            raise ValueError("at least one block is required")
        if any(len(blk.a) != len(self.b) for blk in self.blocks):
            raise ValueError("every block needs one matrix per constraint")


@dataclass
class SDPResult:
    """Solution and convergence information returned by :func:`solve_sdp`."""

    status: str
    x: list[np.ndarray]
    y: np.ndarray
    z: list[np.ndarray]
    primal_objective: float
    dual_objective: float
    primal_residual: float
    dual_residual: float
    iterations: int
    history: list[float]

    @property
    def gap(self) -> float:
        """Relative duality gap."""
        scale = 1.0 + abs(self.primal_objective) + abs(self.dual_objective)
        return abs(self.primal_objective - self.dual_objective) / scale


def sym(m: np.ndarray) -> np.ndarray:
    """Symmetric part of a matrix or a stack of matrices."""
    return 0.5 * (m + np.swapaxes(m, -1, -2))


def inner(u: list[np.ndarray], v: list[np.ndarray]) -> float:
    """Block-wise trace inner product."""
    return float(sum(np.vdot(a, b) for a, b in zip(u, v)))


def max_step(x: np.ndarray, dx: np.ndarray) -> float:
    """Largest ``alpha`` keeping ``x + alpha * dx`` in the cone (may be ``inf``)."""
    if x.ndim == 1:
        neg = dx < 0
        return float(np.min(-x[neg] / dx[neg])) if neg.any() else np.inf
    low = np.linalg.cholesky(x)
    half = np.linalg.solve(low, dx)
    scaled = np.linalg.solve(low, half.T)
    smallest = np.linalg.eigvalsh(sym(scaled))[0]
    return float(-1.0 / smallest) if smallest < 0 else np.inf


def _inverse(z: np.ndarray) -> np.ndarray:
    if z.ndim == 1:
        return 1.0 / z
    low_inv = np.linalg.inv(np.linalg.cholesky(z))
    return low_inv.T @ low_inv


def _product(x: np.ndarray, r: np.ndarray, zinv: np.ndarray) -> np.ndarray:
    """``X R Z^-1`` for either block type."""
    return x * r * zinv if x.ndim == 1 else x @ r @ zinv


def _schur_complement(blocks: list[Block], x: list[np.ndarray],
                      zinv: list[np.ndarray]) -> np.ndarray:
    """Assemble ``M_ij = tr(A_i X A_j Z^-1)``."""
    m = len(blocks[0].a)
    schur = np.zeros((m, m))
    for blk, xk, zk in zip(blocks, x, zinv):
        if blk.is_psd:
            scaled = np.swapaxes(xk @ blk.a @ zk, 1, 2)
            schur += blk.a.reshape(m, -1) @ scaled.reshape(m, -1).T
        else:
            schur += (blk.a * (xk * zk)) @ blk.a.T
    return sym(schur)


def _solve_spd(mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Cholesky solve with a least-squares fallback for rank-deficient systems."""
    try:
        low = np.linalg.cholesky(mat)
        return np.linalg.solve(low.T, np.linalg.solve(low, rhs))
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(mat, rhs, rcond=None)[0]


def _initial_point(problem: SDPProblem) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Scaled identities large enough relative to the data."""
    x, z = [], []
    for blk in problem.blocks:
        n = blk.dim
        norms = np.linalg.norm(blk.a.reshape(len(blk.a), -1), axis=1)
        xi = max(10.0, np.sqrt(n),
                 np.sqrt(n) * float(np.max((1 + np.abs(problem.b)) / (1 + norms))))
        eta = max(10.0, np.sqrt(n), float(norms.max()), float(np.linalg.norm(blk.c)))
        unit = np.eye(n) if blk.is_psd else np.ones(n)
        x.append(xi * unit)
        z.append(eta * unit)
    return x, z


def solve_sdp(problem: SDPProblem, tol: float = 1e-8, max_iter: int = 80) -> SDPResult:
    """Solve ``problem`` to relative accuracy ``tol``.

    ``status`` is ``"optimal"`` when feasibility and gap are all below ``tol``,
    ``"near_optimal"`` when they are below ``sqrt(tol)``, and ``"failed"``
    otherwise (for instance on infeasible or unbounded data).
    """
    blocks, b = problem.blocks, problem.b
    x, z = _initial_point(problem)
    y = np.zeros(len(b))
    degree = sum(blk.dim for blk in blocks)
    c_norm = 1 + np.sqrt(sum(np.vdot(blk.c, blk.c) for blk in blocks))
    history: list[float] = []
    best: tuple[float, list, np.ndarray, list, float, float] | None = None
    iteration = 0

    for iteration in range(max_iter + 1):
        rp = b - sum(blk.apply(xk) for blk, xk in zip(blocks, x))
        rd = [blk.c - zk - blk.adjoint(y) for blk, zk in zip(blocks, z)]
        pobj = inner([blk.c for blk in blocks], x)
        dobj = float(b @ y)
        pres = float(np.linalg.norm(rp)) / (1 + float(np.linalg.norm(b)))
        dres = float(np.sqrt(inner(rd, rd))) / c_norm
        mu = inner(x, z) / degree
        gap = max(abs(pobj - dobj), mu * degree) / (1 + abs(pobj) + abs(dobj))
        error = max(pres, dres, gap)
        history.append(error)
        if best is None or error < best[0]:
            best = (error, x, y, z, pres, dres)
        if error < tol or iteration == max_iter or not np.isfinite(error):
            break
        try:
            x, y, z = _step(blocks, x, y, z, rp, rd, mu, degree)
        except np.linalg.LinAlgError:
            break

    assert best is not None
    error, x, y, z, pres, dres = best
    if error < tol:
        status = "optimal"
    elif error < np.sqrt(tol):
        status = "near_optimal"
    else:
        status = "failed"
    return SDPResult(status, x, y, z, inner([blk.c for blk in blocks], x), float(b @ y),
                     pres, dres, iteration, history)


def _step(blocks: list[Block], x: list[np.ndarray], y: np.ndarray, z: list[np.ndarray],
          rp: np.ndarray, rd: list[np.ndarray], mu: float, degree: int,
          ) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
    """One predictor-corrector iteration."""
    zinv = [_inverse(zk) for zk in z]
    schur = _schur_complement(blocks, x, zinv)

    def direction(sigma_mu: float, corr: list[np.ndarray] | None):
        base = []
        for k, (xk, zi, r) in enumerate(zip(x, zinv, rd)):
            t = sigma_mu * zi - xk - _product(xk, r, zi)
            if corr is not None:
                t = t - corr[k]
            base.append(t)
        rhs = rp - sum(blk.apply(t) for blk, t in zip(blocks, base))
        dy = _solve_spd(schur, rhs)
        dz = [r - blk.adjoint(dy) for blk, r in zip(blocks, rd)]
        dx = []
        for k, (blk, xk, zi) in enumerate(zip(blocks, x, zinv)):
            d = sigma_mu * zi - xk - _product(xk, dz[k], zi)
            if corr is not None:
                d = d - corr[k]
            dx.append(sym(d) if blk.is_psd else d)
        return dx, dy, dz

    def lengths(dx, dz, fraction: float) -> tuple[float, float]:
        primal = min(max_step(a, d) for a, d in zip(x, dx))
        dual = min(max_step(a, d) for a, d in zip(z, dz))
        return min(1.0, fraction * primal), min(1.0, fraction * dual)

    dxa, _, dza = direction(0.0, None)
    ap, ad = lengths(dxa, dza, 1.0)
    mu_aff = inner([a + ap * d for a, d in zip(x, dxa)],
                   [a + ad * d for a, d in zip(z, dza)]) / degree
    sigma = float(np.clip((mu_aff / mu) ** 3, 1e-6, 0.8))
    corr = [_product(dxk, dzk, zi) if dxk.ndim == 2 else dxk * dzk * zi
            for dxk, dzk, zi in zip(dxa, dza, zinv)]
    dx, dy, dz = direction(sigma * mu, corr)
    ap, ad = lengths(dx, dz, 0.98)
    return ([a + ap * d for a, d in zip(x, dx)], y + ad * dy,
            [a + ad * d for a, d in zip(z, dz)])
