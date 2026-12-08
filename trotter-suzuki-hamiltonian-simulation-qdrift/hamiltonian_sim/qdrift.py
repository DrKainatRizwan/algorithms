"""qDRIFT: randomised Hamiltonian simulation whose cost depends on ``lambda`` only.

Each of ``N`` steps samples a term ``j`` with probability ``|h_j| / lambda`` and
applies ``exp(-i sign(h_j) P_j lambda t / N)``.  The *average* channel differs
from the exact evolution by at most ``2 lambda^2 t^2 / N`` in diamond norm
(Campbell 2019), independent of the number of terms.
"""
from __future__ import annotations

import numpy as np

from .exact import exact_unitary
from .pauli import PauliSum


def qdrift_sequence(h: PauliSum, t: float, n_samples: int,
                    rng: np.random.Generator) -> list[tuple[int, float]]:
    """Sample ``(term_index, angle)`` pairs for one qDRIFT circuit."""
    lam = h.one_norm
    probs = np.abs(h.coefficients) / lam
    picks = rng.choice(len(h), size=n_samples, p=probs)
    tau = lam * t / n_samples
    return [(int(j), float(np.sign(h.terms[int(j)][0]) * tau)) for j in picks]


def evolve_qdrift(h: PauliSum, psi: np.ndarray, t: float, n_samples: int,
                  seed: int | None = None) -> np.ndarray:
    """One random qDRIFT circuit applied to ``psi``."""
    rng = np.random.default_rng(seed)
    out = psi.astype(complex)
    for j, theta in qdrift_sequence(h, t, n_samples, rng):
        out = h.terms[j][1].rotate(out, theta)
    return out


def qdrift_samples_needed(h: PauliSum, t: float, eps: float) -> int:
    """``N = ceil(2 lambda^2 t^2 / eps)`` for diamond-norm error ``eps``."""
    return int(np.ceil(2.0 * h.one_norm ** 2 * t * t / eps))


def _superop(u: np.ndarray) -> np.ndarray:
    return np.kron(u, u.conj())


def qdrift_channel(h: PauliSum, t: float, n_samples: int) -> np.ndarray:
    """Exact averaged qDRIFT channel as a superoperator on row-major ``vec(rho)``."""
    lam = h.one_norm
    tau = lam * t / n_samples
    dim = 1 << h.n
    step = np.zeros((dim * dim, dim * dim), dtype=complex)
    for c, p in h.terms:
        theta = np.sign(c) * tau
        u = np.cos(theta) * np.eye(dim) - 1j * np.sin(theta) * p.to_matrix()
        step += (abs(c) / lam) * _superop(u)
    return np.linalg.matrix_power(step, n_samples)


def qdrift_channel_error(h: PauliSum, t: float, n_samples: int) -> float:
    """Spectral-norm distance between the averaged channel and exact evolution."""
    exact = _superop(exact_unitary(h, t))
    return float(np.linalg.norm(qdrift_channel(h, t, n_samples) - exact, 2))


def sampled_state_error(h: PauliSum, psi: np.ndarray, t: float, n_samples: int,
                        trials: int, seed: int = 0) -> tuple[float, float]:
    """Trace distances to the exact state: ``(mean over single circuits, averaged ensemble)``.

    Infidelity is linear in the state so it cannot tell the two apart; trace
    distance can.  Averaging many circuits cancels the random (coherent) part
    of the error, leaving only the smaller bias of the mean channel.
    """
    from .exact import evolve_exact

    target = evolve_exact(h, psi, t)
    proj = np.outer(target, target.conj())
    rho = np.zeros_like(proj)
    single = 0.0
    for k in range(trials):
        out = evolve_qdrift(h, psi, t, n_samples, seed=seed + k)
        state = np.outer(out, out.conj())
        rho += state / trials
        single += 0.5 * np.abs(np.linalg.eigvalsh(state - proj)).sum() / trials
    avg = 0.5 * float(np.abs(np.linalg.eigvalsh(rho - proj)).sum())
    return single, avg
