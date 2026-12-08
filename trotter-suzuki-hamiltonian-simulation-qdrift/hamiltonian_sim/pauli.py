"""Pauli strings and Pauli-sum Hamiltonians acting on state vectors.

Conventions
-----------
Qubit ``q`` corresponds to bit ``q`` (least significant first) of the basis-state
index.  A label such as ``"XZI"`` lists qubit 0 first, so qubit 0 carries ``X``.

A Pauli string is stored in symplectic form ``(x, z)``: two bit masks.  The
operator is ``i^{|x & z|} X^x Z^z`` which makes every string Hermitian (a
``Y`` is ``i X Z``).  Application to a state vector is therefore one index
permutation, one sign pattern and one global phase -- ``O(2^n)`` with no
matrices ever built.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

_LETTERS = {"I": (0, 0), "X": (1, 0), "Z": (0, 1), "Y": (1, 1)}


def _popcount(v: int) -> int:
    return bin(v).count("1")


@lru_cache(maxsize=None)
def _parity_table(n: int, mask: int) -> np.ndarray:
    """Return array of (-1)^{popcount(b & mask)} for all b in [0, 2^n)."""
    idx = np.arange(1 << n, dtype=np.int64)
    par = np.zeros(1 << n, dtype=np.int64)
    m = mask
    bit = 0
    while m:
        if m & 1:
            par ^= (idx >> bit) & 1
        m >>= 1
        bit += 1
    out = 1 - 2 * par
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class PauliString:
    """A tensor product of single-qubit Paulis (without coefficient)."""

    n: int
    x: int
    z: int

    @staticmethod
    def from_label(label: str) -> "PauliString":
        x = z = 0
        for q, ch in enumerate(label.upper()):
            if ch not in _LETTERS:
                raise ValueError(f"bad Pauli letter {ch!r}")
            bx, bz = _LETTERS[ch]
            x |= bx << q
            z |= bz << q
        return PauliString(len(label), x, z)

    @property
    def label(self) -> str:
        inv = {v: k for k, v in _LETTERS.items()}
        return "".join(inv[((self.x >> q) & 1, (self.z >> q) & 1)] for q in range(self.n))

    @property
    def weight(self) -> int:
        """Number of non-identity factors."""
        return _popcount(self.x | self.z)

    @property
    def num_y(self) -> int:
        return _popcount(self.x & self.z)

    def commutes_with(self, other: "PauliString") -> bool:
        """Symplectic inner product test."""
        return (_popcount(self.x & other.z) + _popcount(self.z & other.x)) % 2 == 0

    def apply(self, psi: np.ndarray) -> np.ndarray:
        """Return ``P psi``; ``psi`` has shape ``(2^n,)`` or ``(2^n, k)``."""
        size = 1 << self.n
        if psi.shape[0] != size:
            raise ValueError("state has wrong dimension")
        sign = _parity_table(self.n, self.z)
        phase = (1j) ** (self.num_y % 4)
        if psi.ndim == 2:
            sign = sign[:, None]
        scaled = psi * sign * phase
        out = np.empty_like(scaled, dtype=complex)
        idx = np.arange(size) ^ self.x
        out[idx] = scaled
        return out

    def rotate(self, psi: np.ndarray, theta: float) -> np.ndarray:
        """Return ``exp(-i theta P) psi = cos(theta) psi - i sin(theta) P psi``."""
        return np.cos(theta) * psi - 1j * np.sin(theta) * self.apply(psi)

    def to_matrix(self) -> np.ndarray:
        return self.apply(np.eye(1 << self.n, dtype=complex))

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.label


class PauliSum:
    """Hermitian operator ``H = sum_j h_j P_j`` with real coefficients."""

    def __init__(self, n: int, terms: list[tuple[float, PauliString]]):
        self.n = n
        self.terms: list[tuple[float, PauliString]] = []
        for c, p in terms:
            if p.n != n:
                raise ValueError("term acts on wrong number of qubits")
            self.terms.append((float(c), p))

    @staticmethod
    def from_dict(spec: dict[str, float]) -> "PauliSum":
        items = [(c, PauliString.from_label(k)) for k, c in spec.items()]
        if not items:
            raise ValueError("empty Hamiltonian")
        return PauliSum(items[0][1].n, items)

    def __len__(self) -> int:
        return len(self.terms)

    @property
    def coefficients(self) -> np.ndarray:
        return np.array([c for c, _ in self.terms])

    @property
    def one_norm(self) -> float:
        """Sum of absolute coefficients, ``lambda`` in qDRIFT."""
        return float(np.abs(self.coefficients).sum())

    def simplified(self, tol: float = 1e-14) -> "PauliSum":
        """Merge duplicate strings and drop negligible terms."""
        acc: dict[tuple[int, int], float] = {}
        for c, p in self.terms:
            acc[(p.x, p.z)] = acc.get((p.x, p.z), 0.0) + c
        out = [(c, PauliString(self.n, x, z)) for (x, z), c in acc.items() if abs(c) > tol]
        return PauliSum(self.n, out)

    def apply(self, psi: np.ndarray) -> np.ndarray:
        out = np.zeros(psi.shape, dtype=complex)
        for c, p in self.terms:
            out += c * p.apply(psi)
        return out

    def to_matrix(self) -> np.ndarray:
        return self.apply(np.eye(1 << self.n, dtype=complex))

    def expectation(self, psi: np.ndarray) -> float:
        return float(np.real(np.vdot(psi, self.apply(psi))))

    def commutator_norm(self, j: int, k: int) -> float:
        """Exact ``|| [H_j, H_k] ||`` for terms ``j`` and ``k``.

        Two Pauli strings either commute or anticommute; in the latter case
        ``[P, Q] = 2PQ`` and ``PQ`` is unitary, giving ``2|h_j h_k|``.
        """
        cj, pj = self.terms[j]
        ck, pk = self.terms[k]
        return 0.0 if pj.commutes_with(pk) else 2.0 * abs(cj * ck)

    def commutator_sum(self) -> float:
        """``sum_{j<k} || [H_j, H_k] ||`` -- the first-order Trotter error constant."""
        total = 0.0
        for j in range(len(self.terms)):
            for k in range(j + 1, len(self.terms)):
                total += self.commutator_norm(j, k)
        return total

    def commuting_groups(self) -> list[list[int]]:
        """Greedy partition of term indices into mutually commuting groups."""
        groups: list[list[int]] = []
        for i, (_, p) in enumerate(self.terms):
            for g in groups:
                if all(p.commutes_with(self.terms[k][1]) for k in g):
                    g.append(i)
                    break
            else:
                groups.append([i])
        return groups
