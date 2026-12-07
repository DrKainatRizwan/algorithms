"""Standard single- and two-qubit gate matrices.

Two-qubit gates are returned as ``(2, 2, 2, 2)`` tensors ``U[a', b', a, b]``
(output indices first), with the first qubit being the more significant one.
"""
from __future__ import annotations

import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.diag([1, 1j]).astype(complex)
T = np.diag([1, np.exp(1j * np.pi / 4)]).astype(complex)

PAULIS = {"I": I2, "X": X, "Y": Y, "Z": Z}


def rx(theta: float) -> np.ndarray:
    """Rotation about X by ``theta``."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def ry(theta: float) -> np.ndarray:
    """Rotation about Y by ``theta``."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(theta: float) -> np.ndarray:
    """Rotation about Z by ``theta``."""
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)]).astype(complex)


def phase(phi: float) -> np.ndarray:
    """Phase gate diag(1, e^{i phi})."""
    return np.diag([1, np.exp(1j * phi)]).astype(complex)


def _as_tensor(m: np.ndarray) -> np.ndarray:
    return m.reshape(2, 2, 2, 2).astype(complex)


CNOT = _as_tensor(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]))
CZ = _as_tensor(np.diag([1, 1, 1, -1]))
SWAP = _as_tensor(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]))


def cphase(phi: float) -> np.ndarray:
    """Controlled phase gate."""
    return _as_tensor(np.diag([1, 1, 1, np.exp(1j * phi)]))


def rzz(theta: float) -> np.ndarray:
    """exp(-i theta/2 Z⊗Z)."""
    e = np.exp(-0.5j * theta)
    return _as_tensor(np.diag([e, np.conj(e), np.conj(e), e]))


def is_unitary(m: np.ndarray, tol: float = 1e-10) -> bool:
    """Check unitarity of a gate given as a matrix or a (2,2,2,2) tensor."""
    d = 2 if m.ndim == 2 and m.shape[0] == 2 else 4
    mm = m.reshape(d, d)
    return bool(np.allclose(mm.conj().T @ mm, np.eye(d), atol=tol))


def random_unitary(rng: np.random.Generator, dim: int = 4) -> np.ndarray:
    """Haar-random unitary via QR of a complex Ginibre matrix."""
    z = (rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


def random_two_qubit(rng: np.random.Generator) -> np.ndarray:
    """Haar-random two-qubit gate as a (2,2,2,2) tensor."""
    return _as_tensor(random_unitary(rng, 4))
