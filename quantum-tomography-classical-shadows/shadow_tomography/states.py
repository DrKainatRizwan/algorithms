"""Density matrices, Pauli operators and distance measures.

Qubit 0 is the most significant bit of a basis-state index, so the Pauli
string ``"XZ"`` means ``X`` on qubit 0 and ``Z`` on qubit 1.
"""

from __future__ import annotations

from itertools import product

import numpy as np

PAULIS: dict[str, np.ndarray] = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def n_qubits_of(rho: np.ndarray) -> int:
    """Return the number of qubits of a ``2^n x 2^n`` operator."""
    dim = rho.shape[0]
    n = dim.bit_length() - 1
    if rho.ndim != 2 or rho.shape[1] != dim or 1 << n != dim:
        raise ValueError(f"expected a square power-of-two matrix, got {rho.shape}")
    return n


def kron_all(factors: list[np.ndarray]) -> np.ndarray:
    """Kronecker product of the factors, left to right."""
    out = np.ones((1, 1), dtype=complex)
    for factor in factors:
        out = np.kron(out, factor)
    return out


def pauli_matrix(label: str) -> np.ndarray:
    """Dense matrix of a Pauli string such as ``"XIZ"``."""
    return kron_all([PAULIS[c] for c in label])


def all_pauli_labels(n: int) -> list[str]:
    """All ``4^n`` Pauli strings, identity first."""
    return ["".join(p) for p in product("IXYZ", repeat=n)]


def projector(psi: np.ndarray) -> np.ndarray:
    """Rank-one density matrix of a (not necessarily normalised) vector."""
    psi = np.asarray(psi, dtype=complex)
    psi = psi / np.linalg.norm(psi)
    return np.outer(psi, psi.conj())


def ghz_state(n: int) -> np.ndarray:
    """State vector ``(|0...0> + |1...1>) / sqrt(2)``."""
    psi = np.zeros(1 << n, dtype=complex)
    psi[0] = psi[-1] = 1 / np.sqrt(2)
    return psi


def w_state(n: int) -> np.ndarray:
    """Equal superposition of all computational states of Hamming weight one."""
    psi = np.zeros(1 << n, dtype=complex)
    psi[[1 << q for q in range(n)]] = 1 / np.sqrt(n)
    return psi


def haar_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-distributed unitary via QR of a Ginibre matrix (Mezzadri 2007)."""
    z = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


def random_density_matrix(n: int, rank: int, rng: np.random.Generator) -> np.ndarray:
    """Random state of the given rank drawn from the induced Ginibre ensemble."""
    dim = 1 << n
    if not 1 <= rank <= dim:
        raise ValueError("rank must lie in [1, 2^n]")
    g = rng.standard_normal((dim, rank)) + 1j * rng.standard_normal((dim, rank))
    rho = g @ g.conj().T
    return rho / np.trace(rho).real


def depolarise(rho: np.ndarray, p: float) -> np.ndarray:
    """Global depolarising noise ``(1-p) rho + p I/d``."""
    if not 0 <= p <= 1:
        raise ValueError("p must be a probability")
    dim = rho.shape[0]
    return (1 - p) * rho + p * np.eye(dim) / dim


def expectation(rho: np.ndarray, observable: np.ndarray) -> float:
    """``tr(O rho)`` for Hermitian ``O``."""
    return float(np.real(np.sum(observable * rho.T)))


def purity(rho: np.ndarray) -> float:
    """``tr(rho^2)``."""
    return float(np.real(np.sum(rho * rho.T)))


def sqrtm_psd(a: np.ndarray) -> np.ndarray:
    """Principal square root of a positive semidefinite matrix."""
    w, v = np.linalg.eigh(a)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T


def fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Uhlmann fidelity ``(tr sqrt(sqrt(rho) sigma sqrt(rho)))^2``."""
    root = sqrtm_psd(rho)
    w = np.linalg.eigvalsh(root @ sigma @ root)
    # Round-off eigenvalues would be amplified by the square root.
    w[w < 1e-14] = 0.0
    return float(min(1.0, np.sum(np.sqrt(w)) ** 2))


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Half the trace norm of ``rho - sigma``."""
    return float(0.5 * np.sum(np.abs(np.linalg.eigvalsh(rho - sigma))))


def partial_trace(rho: np.ndarray, keep: list[int]) -> np.ndarray:
    """Reduced state on the qubits in ``keep`` (returned in ascending order)."""
    n = n_qubits_of(rho)
    keep = sorted(keep)
    tensor = rho.reshape([2] * (2 * n))
    remaining = n
    for q in sorted(set(range(n)) - set(keep), reverse=True):
        tensor = np.trace(tensor, axis1=q, axis2=q + remaining)
        remaining -= 1
    dim = 1 << len(keep)
    return tensor.reshape(dim, dim)
