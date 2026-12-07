"""Matrix product operators for nearest-neighbour spin-1/2 Hamiltonians."""
from __future__ import annotations

import numpy as np

from . import gates as G
from .mps import MPS


class MPO:
    """MPO with tensors ``W[wl, s_out, s_in, wr]``."""

    def __init__(self, tensors: list[np.ndarray]):
        self.tensors = [np.asarray(t, dtype=complex) for t in tensors]

    @property
    def n(self) -> int:
        return len(self.tensors)

    def bond_dim(self) -> int:
        return max(t.shape[3] for t in self.tensors)

    def to_dense(self) -> np.ndarray:
        """Contract to a dense ``2^n x 2^n`` matrix (small ``n`` only)."""
        if self.n > 12:
            raise ValueError("dense MPO contraction limited to n <= 12")
        cur = self.tensors[0][0]  # (s, t, wr)
        cur = cur.transpose(2, 0, 1)  # (wr, S, T)
        for w in self.tensors[1:]:
            cur = np.einsum("vST,vsto->oSsTt", cur, w)
            o, a, b, c, d = cur.shape
            cur = cur.reshape(o, a * b, c * d)
        return cur[0]

    def expectation(self, psi: MPS) -> complex:
        """<psi|H|psi> / <psi|psi> via an environment sweep."""
        env = np.zeros((1, 1, 1), dtype=complex)
        env[0, 0, 0] = 1.0
        for w, t in zip(self.tensors, psi.tensors):
            env = grow_left(env, t, w)
        return complex(env[0, 0, 0] / psi.overlap(psi))


def grow_left(env: np.ndarray, a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Extend a left environment ``env[bra, mpo, ket]`` over one site (BLAS-backed)."""
    t = np.tensordot(env, a, axes=(2, 0))                    # x w b r
    t = np.tensordot(t, w, axes=([1, 2], [0, 2]))            # x r a v
    return np.tensordot(a.conj(), t, axes=([0, 1], [0, 2])).transpose(0, 2, 1)  # s v r


def grow_right(env: np.ndarray, a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Extend a right environment ``env[bra, mpo, ket]`` over one site (BLAS-backed)."""
    t = np.tensordot(a, env, axes=(2, 2))                    # y b s v
    t = np.tensordot(w, t, axes=([2, 3], [1, 3]))            # w a y s
    return np.tensordot(a.conj(), t, axes=([1, 2], [1, 3]))  # x w y


def _hamiltonian_mpo(n: int, jx: float, jy: float, jz: float, hx: float, hz: float) -> MPO:
    """MPO of  sum_i (jx XX + jy YY + jz ZZ)_{i,i+1} + sum_i (hx X + hz Z)_i.

    Bond dimension 5 finite-state machine: state 0 = nothing emitted yet,
    1/2/3 = an X/Y/Z is pending, 4 = finished.
    """
    d = 5
    w = np.zeros((d, 2, 2, d), dtype=complex)
    w[0, :, :, 0] = G.I2
    w[0, :, :, 1] = G.X
    w[0, :, :, 2] = G.Y
    w[0, :, :, 3] = G.Z
    w[0, :, :, 4] = hx * G.X + hz * G.Z
    w[1, :, :, 4] = jx * G.X
    w[2, :, :, 4] = jy * G.Y
    w[3, :, :, 4] = jz * G.Z
    w[4, :, :, 4] = G.I2
    if n == 1:
        return MPO([w[0:1, :, :, 4:5].copy()])
    ts = [w[0:1].copy()] + [w.copy() for _ in range(n - 2)] + [w[:, :, :, 4:5].copy()]
    return MPO(ts)


def heisenberg_mpo(n: int, j: float = 1.0, jz: float | None = None, h: float = 0.0) -> MPO:
    """XXZ chain  J(XX+YY) + Jz ZZ + h Z  in Pauli normalisation (antiferromagnet for J>0)."""
    return _hamiltonian_mpo(n, j, j, j if jz is None else jz, 0.0, h)


def tfim_mpo(n: int, j: float = 1.0, g: float = 1.0) -> MPO:
    """Transverse-field Ising chain  -J sum ZZ - g sum X  (critical at g = J)."""
    return _hamiltonian_mpo(n, 0.0, 0.0, -j, -g, 0.0)


def dense_hamiltonian(n: int, jx: float, jy: float, jz: float, hx: float = 0.0,
                      hz: float = 0.0) -> np.ndarray:
    """Independent Kronecker-product construction used as a test oracle."""
    def op(pairs: dict[int, np.ndarray]) -> np.ndarray:
        m = np.array([[1.0]], dtype=complex)
        for i in range(n):
            m = np.kron(m, pairs.get(i, G.I2))
        return m

    h = np.zeros((2**n, 2**n), dtype=complex)
    for i in range(n - 1):
        h += jx * op({i: G.X, i + 1: G.X}) + jy * op({i: G.Y, i + 1: G.Y})
        h += jz * op({i: G.Z, i + 1: G.Z})
    for i in range(n):
        h += hx * op({i: G.X}) + hz * op({i: G.Z})
    return h


def tfim_exact_energy(n: int, j: float = 1.0, g: float = 1.0) -> float:
    """Exact ground energy of the open TFIM via Jordan-Wigner / Majorana free fermions."""
    m = np.zeros((2 * n, 2 * n))
    for a in range(2 * n - 1):
        t = g if a % 2 == 0 else j
        m[a, a + 1], m[a + 1, a] = t, -t
    eig = np.linalg.eigvalsh(1j * m)
    return float(-np.sum(eig[eig > 0]))
