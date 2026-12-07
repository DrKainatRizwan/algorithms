"""Two-site DMRG ground-state search over an MPS/MPO pair.

Each local problem is solved with a Lanczos iteration on the effective
Hamiltonian (never formed as a matrix), warm-started from the current two-site
tensor.  The SVD after each local solve truncates the bond adaptively.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .mpo import MPO, grow_left as _grow_left, grow_right as _grow_right
from .mps import MPS, _truncation_rank


@dataclass
class DMRGResult:
    """Outcome of a DMRG run."""

    mps: MPS
    energy: float
    energies: list[float] = field(default_factory=list)  # energy after each sweep
    max_truncation: list[float] = field(default_factory=list)  # worst discarded weight per sweep
    converged: bool = False


def lanczos_ground(matvec: Callable[[np.ndarray], np.ndarray], v0: np.ndarray,
                   max_iter: int = 40, tol: float = 1e-12) -> tuple[float, np.ndarray]:
    """Lowest eigenpair of a Hermitian operator by Lanczos with full reorthogonalisation."""
    shape = v0.shape
    v = v0.reshape(-1) / np.linalg.norm(v0)
    dim = v.size
    basis = [v]
    alphas: list[float] = []
    betas: list[float] = []
    prev = np.inf
    for it in range(min(max_iter, dim)):
        w = matvec(basis[-1].reshape(shape)).reshape(-1)
        a = float(np.vdot(basis[-1], w).real)
        alphas.append(a)
        w = w - a * basis[-1] - (betas[-1] * basis[-2] if betas else 0.0)
        for b in basis:  # full reorthogonalisation keeps the Krylov basis honest
            w = w - np.vdot(b, w) * b
        t = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
        evals = np.linalg.eigvalsh(t)
        beta = float(np.linalg.norm(w))
        if abs(evals[0] - prev) < tol or beta < 1e-12 or len(basis) == dim:
            break
        prev = evals[0]
        betas.append(beta)
        basis.append(w / beta)
    t = np.diag(alphas) + np.diag(betas[:len(alphas) - 1], 1) + np.diag(betas[:len(alphas) - 1], -1)
    evals, evecs = np.linalg.eigh(t)
    vec = sum(c * b for c, b in zip(evecs[:, 0], basis[:len(alphas)]))
    vec = vec / np.linalg.norm(vec)
    return float(evals[0]), vec.reshape(shape)


def _effective_apply(lenv: np.ndarray, w1: np.ndarray, w2: np.ndarray, renv: np.ndarray,
                     theta: np.ndarray) -> np.ndarray:
    t = np.tensordot(lenv, theta, axes=(2, 0))           # x w b c z
    t = np.tensordot(t, w1, axes=([1, 2], [0, 2]))       # x c z s v
    t = np.tensordot(t, w2, axes=([4, 1], [0, 2]))       # x z s t u
    return np.tensordot(t, renv, axes=([4, 1], [1, 2]))  # x s t X


def dmrg(mpo: MPO, chi_max: int, sweeps: int = 8, cutoff: float = 1e-12,
         init: MPS | None = None, seed: int = 0, tol: float = 1e-10) -> DMRGResult:
    """Variational ground state of ``mpo`` with bond dimension at most ``chi_max``."""
    n = mpo.n
    if n < 2:
        raise ValueError("DMRG needs at least two sites")
    rng = np.random.default_rng(seed)
    psi = init.copy() if init is not None else MPS.random(n, min(chi_max, 4), rng)
    psi.canonicalize(n - 1)
    psi.move_center(0)  # now right-canonical with centre at 0

    ones = np.ones((1, 1, 1), dtype=complex)
    lenv: list[np.ndarray] = [ones] + [ones] * n
    renv: list[np.ndarray] = [ones] * (n + 1)
    for i in range(n - 1, 1, -1):
        renv[i] = _grow_right(renv[i + 1], psi.tensors[i], mpo.tensors[i])

    result = DMRGResult(psi, 0.0)
    last = np.inf
    energy = 0.0
    for _ in range(sweeps):
        worst = 0.0
        for direction in ("right", "left"):
            sites = range(n - 1) if direction == "right" else range(n - 2, -1, -1)
            for i in sites:
                theta = np.einsum("lax,xbr->labr", psi.tensors[i], psi.tensors[i + 1])
                w1, w2 = mpo.tensors[i], mpo.tensors[i + 1]
                le, re = lenv[i], renv[i + 2]
                energy, theta = lanczos_ground(
                    lambda v: _effective_apply(le, w1, w2, re, v), theta)
                l, _, _, r = theta.shape
                u, s, vh = np.linalg.svd(theta.reshape(l * 2, 2 * r), full_matrices=False)
                k, err = _truncation_rank(s, chi_max, cutoff)
                worst = max(worst, err)
                s = s[:k] / np.linalg.norm(s[:k])
                if direction == "right":
                    psi.tensors[i] = u[:, :k].reshape(l, 2, k)
                    psi.tensors[i + 1] = (s[:, None] * vh[:k]).reshape(k, 2, r)
                    lenv[i + 1] = _grow_left(lenv[i], psi.tensors[i], w1)
                    psi.center = i + 1
                else:
                    psi.tensors[i] = (u[:, :k] * s).reshape(l, 2, k)
                    psi.tensors[i + 1] = vh[:k].reshape(k, 2, r)
                    renv[i + 1] = _grow_right(renv[i + 2], psi.tensors[i + 1], w2)
                    psi.center = i
        result.energies.append(float(energy))
        result.max_truncation.append(worst)
        if abs(last - energy) < tol:
            result.converged = True
            break
        last = energy
    psi.move_center(0)
    result.mps = psi
    result.energy = float(mpo.expectation(psi).real)
    return result
