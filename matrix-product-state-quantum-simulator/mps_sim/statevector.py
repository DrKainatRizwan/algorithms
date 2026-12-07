"""Dense state-vector reference simulator (qubit 0 is the most significant bit)."""
from __future__ import annotations

import numpy as np


class StateVector:
    """A dense ``n``-qubit pure state stored as an array of shape ``(2,)*n``."""

    def __init__(self, n: int, bits: str | None = None):
        if n < 1:
            raise ValueError("need at least one qubit")
        self.n = n
        self.psi = np.zeros((2,) * n, dtype=complex)
        idx = tuple(int(b) for b in (bits if bits is not None else "0" * n))
        if len(idx) != n:
            raise ValueError("bitstring length mismatch")
        self.psi[idx] = 1.0

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> "StateVector":
        n = int(np.log2(vec.size))
        if 2**n != vec.size:
            raise ValueError("vector length must be a power of two")
        sv = cls(n)
        sv.psi = np.asarray(vec, dtype=complex).reshape((2,) * n).copy()
        return sv

    def vector(self) -> np.ndarray:
        """Flattened amplitudes."""
        return self.psi.reshape(-1)

    def apply1(self, gate: np.ndarray, q: int) -> None:
        """Apply a 2x2 gate to qubit ``q``."""
        self.psi = np.moveaxis(np.tensordot(gate, self.psi, axes=([1], [q])), 0, q)

    def apply2(self, gate: np.ndarray, q1: int, q2: int) -> None:
        """Apply a (2,2,2,2) gate with first leg on ``q1`` and second on ``q2`` (any pair)."""
        if q1 == q2:
            raise ValueError("qubits must differ")
        out = np.tensordot(gate, self.psi, axes=([2, 3], [q1, q2]))
        self.psi = np.moveaxis(out, [0, 1], [q1, q2])

    def norm(self) -> float:
        return float(np.linalg.norm(self.psi))

    def expect_pauli(self, ops: dict[int, np.ndarray]) -> complex:
        """<psi| prod_q O_q |psi> for single-qubit operators ``ops[q]``."""
        phi = self.psi.copy()
        for q, o in ops.items():
            phi = np.moveaxis(np.tensordot(o, phi, axes=([1], [q])), 0, q)
        return complex(np.vdot(self.psi, phi))

    def entropy(self, cut: int) -> float:
        """Von Neumann entropy (nats) of the first ``cut`` qubits."""
        m = self.psi.reshape(2**cut, -1)
        s = np.linalg.svd(m, compute_uv=False)
        p = s**2
        p = p[p > 1e-15]
        return float(-np.sum(p * np.log(p)))

    def probabilities(self) -> np.ndarray:
        return np.abs(self.vector()) ** 2


def fidelity(a: np.ndarray, b: np.ndarray) -> float:
    """|<a|b>|^2 for (assumed normalised) vectors."""
    return float(abs(np.vdot(a, b)) ** 2)
