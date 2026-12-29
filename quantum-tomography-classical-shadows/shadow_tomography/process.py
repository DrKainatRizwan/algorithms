"""Quantum process tomography in the Choi representation.

The Choi matrix is ``J = sum_ij |i><j| (x) E(|i><j|)`` with the input system
first, so a channel is completely positive iff ``J >= 0`` and trace preserving
iff the partial trace over the output equals the identity.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from .measurements import basis_rotation, born_probabilities, pauli_settings
from .states import PAULIS, kron_all


def choi_from_kraus(kraus: list[np.ndarray]) -> np.ndarray:
    """Choi matrix of the channel ``rho -> sum_k K rho K^dagger``."""
    dim = kraus[0].shape[1]
    omega = np.eye(dim).reshape(dim * dim)
    total = 0
    for k in kraus:
        v = np.kron(np.eye(dim), k) @ omega
        total = total + np.outer(v, v.conj())
    return total


def apply_choi(choi: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """``E(rho) = tr_in[J (rho^T (x) I)]``."""
    d_in = rho.shape[0]
    d_out = choi.shape[0] // d_in
    j = choi.reshape(d_in, d_out, d_in, d_out)
    return np.einsum("iajb,ij->ab", j, rho)


def amplitude_damping(gamma: float) -> list[np.ndarray]:
    """Kraus operators of single-qubit energy relaxation."""
    return [
        np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex),
        np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex),
    ]


def depolarising_kraus(p: float) -> list[np.ndarray]:
    """Kraus operators of ``rho -> (1-p) rho + p I/2``."""
    weights = [1 - 3 * p / 4, p / 4, p / 4, p / 4]
    return [np.sqrt(w) * PAULIS[c] for w, c in zip(weights, "IXYZ")]


def informationally_complete_inputs(n: int) -> list[np.ndarray]:
    """Product states built from the six Pauli eigenstates."""
    single = [(PAULIS["I"] + s * PAULIS[c]) / 2 for c in "XYZ" for s in (1, -1)]
    return [kron_all(list(f)) for f in product(single, repeat=n)]


def partial_trace_output(choi: np.ndarray, d_in: int) -> np.ndarray:
    d_out = choi.shape[0] // d_in
    return np.einsum("iaja->ij", choi.reshape(d_in, d_out, d_in, d_out))


def project_cptp(
    choi: np.ndarray, d_in: int, max_iter: int = 1000, tol: float = 1e-10
) -> np.ndarray:
    """Frobenius projection onto CPTP maps using Dykstra's alternating scheme."""
    d_out = choi.shape[0] // d_in
    x = (choi + choi.conj().T) / 2
    p = np.zeros_like(x)
    q = np.zeros_like(x)
    for _ in range(max_iter):
        w, v = np.linalg.eigh(x + p)
        y = (v * np.clip(w, 0, None)) @ v.conj().T
        p = x + p - y
        z = y + q
        excess = partial_trace_output(z, d_in) - np.eye(d_in)
        x_next = z - np.kron(excess, np.eye(d_out)) / d_out
        q = z - x_next
        gap = np.linalg.norm(x_next - y)
        x = x_next
        if gap < tol:
            break
    return x


def process_tomography(
    kraus: list[np.ndarray],
    shots: int,
    rng: np.random.Generator | None = None,
    physical: bool = True,
) -> np.ndarray:
    """Reconstruct the Choi matrix of an ``n``-qubit channel from simulated data.

    Every input state is sent through the channel and measured in every Pauli
    basis. The Choi matrix is fitted by least squares and, if ``physical``,
    projected onto the CPTP set. ``rng=None`` uses exact probabilities.
    """
    dim = kraus[0].shape[1]
    n = dim.bit_length() - 1
    truth = choi_from_kraus(kraus)
    design, observed = [], []
    for state in informationally_complete_inputs(n):
        output = apply_choi(truth, state)
        for setting in pauli_settings(n):
            u = basis_rotation(setting)
            p = born_probabilities(output, u)
            freq = p if rng is None else rng.multinomial(shots, p) / shots
            for o in range(dim):
                effect = np.outer(u[o].conj(), u[o])
                operator = np.kron(state.T, effect)
                design.append(operator.T.ravel())  # tr(A J) = vec(A^T) . vec(J)
                observed.append(freq[o])
    solution = np.linalg.lstsq(np.array(design), np.array(observed), rcond=None)[0]
    choi = solution.reshape(dim * dim, dim * dim)
    choi = (choi + choi.conj().T) / 2
    return project_cptp(choi, dim) if physical else choi


def average_gate_fidelity(choi: np.ndarray, unitary: np.ndarray) -> float:
    """``(d F_pro + 1)/(d + 1)`` of a channel relative to an ideal gate."""
    dim = unitary.shape[0]
    ideal = choi_from_kraus([unitary])
    process = np.real(np.trace(ideal @ choi)) / dim**2
    return float((dim * process + 1) / (dim + 1))
