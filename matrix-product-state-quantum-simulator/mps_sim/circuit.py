"""Quantum circuits executable on the dense and the MPS back ends.

Non-adjacent two-qubit gates are routed on the MPS back end with a SWAP network:
the first qubit is swapped next to the second, the gate is applied, and the
swaps are undone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import gates as G
from .mps import MPS
from .statevector import StateVector


@dataclass(frozen=True)
class Op:
    """A gate application: ``gate`` on ``qubits`` (one or two)."""

    gate: np.ndarray
    qubits: tuple[int, ...]
    name: str = ""


class Circuit:
    """An ordered list of gates on ``n`` qubits."""

    def __init__(self, n: int):
        self.n = n
        self.ops: list[Op] = []

    def _check(self, *qs: int) -> None:
        for q in qs:
            if not 0 <= q < self.n:
                raise IndexError(f"qubit {q} out of range")
        if len(set(qs)) != len(qs):
            raise ValueError("duplicate qubits")

    def add1(self, gate: np.ndarray, q: int, name: str = "") -> "Circuit":
        self._check(q)
        self.ops.append(Op(gate, (q,), name))
        return self

    def add2(self, gate: np.ndarray, q1: int, q2: int, name: str = "") -> "Circuit":
        self._check(q1, q2)
        self.ops.append(Op(gate, (q1, q2), name))
        return self

    # convenience wrappers
    def h(self, q: int) -> "Circuit":
        return self.add1(G.H, q, "H")

    def x(self, q: int) -> "Circuit":
        return self.add1(G.X, q, "X")

    def cnot(self, c: int, t: int) -> "Circuit":
        return self.add2(G.CNOT, c, t, "CNOT")

    def cz(self, a: int, b: int) -> "Circuit":
        return self.add2(G.CZ, a, b, "CZ")

    def __len__(self) -> int:
        return len(self.ops)

    def depth(self) -> int:
        """Circuit depth under greedy layer packing."""
        level = [0] * self.n
        for op in self.ops:
            d = max(level[q] for q in op.qubits) + 1
            for q in op.qubits:
                level[q] = d
        return max(level, default=0)

    # --------------------------------------------------------------- execution
    def run_dense(self, bits: str | None = None) -> StateVector:
        """Exact simulation on a dense state vector."""
        sv = StateVector(self.n, bits)
        for op in self.ops:
            if len(op.qubits) == 1:
                sv.apply1(op.gate, op.qubits[0])
            else:
                sv.apply2(op.gate, *op.qubits)
        return sv

    def run_mps(self, max_bond: int | None = None, cutoff: float = 0.0,
                bits: str | None = None) -> MPS:
        """Simulate with an MPS, truncating every two-site update."""
        mps = MPS.product(self.n, bits)
        for op in self.ops:
            if len(op.qubits) == 1:
                mps.apply1(op.gate, op.qubits[0])
            else:
                apply_two_qubit(mps, op.gate, op.qubits[0], op.qubits[1], max_bond, cutoff)
        return mps


def apply_two_qubit(mps: MPS, gate: np.ndarray, q1: int, q2: int,
                    max_bond: int | None = None, cutoff: float = 0.0) -> None:
    """Apply a gate to arbitrary qubits ``q1`` (first leg), ``q2`` (second leg)."""
    if abs(q1 - q2) == 1:
        if q1 < q2:
            mps.apply2(gate, q1, max_bond, cutoff)
        else:  # reverse leg order so the left site carries the first tensor index
            mps.apply2(np.einsum("pqab->qpba", gate), q2, max_bond, cutoff)
        return
    lo, hi = min(q1, q2), max(q1, q2)
    # Move the qubit at ``lo`` rightwards until it sits at hi-1.
    for k in range(lo, hi - 1):
        mps.apply2(G.SWAP, k, max_bond, cutoff)
    if q1 < q2:
        mps.apply2(gate, hi - 1, max_bond, cutoff)
    else:
        mps.apply2(np.einsum("pqab->qpba", gate), hi - 1, max_bond, cutoff)
    for k in range(hi - 2, lo - 1, -1):
        mps.apply2(G.SWAP, k, max_bond, cutoff)


# ---------------------------------------------------------------- circuit builders
def ghz_circuit(n: int) -> Circuit:
    """Prepare (|0..0> + |1..1>)/sqrt(2)."""
    c = Circuit(n).h(0)
    for i in range(n - 1):
        c.cnot(i, i + 1)
    return c


def qft_circuit(n: int, swaps: bool = True) -> Circuit:
    """Quantum Fourier transform (long-range controlled phases are routed by SWAPs)."""
    c = Circuit(n)
    for j in range(n):
        c.h(j)
        for k in range(j + 1, n):
            c.add2(G.cphase(np.pi / 2 ** (k - j)), k, j, "CP")
    if swaps:
        for j in range(n // 2):
            c.add2(G.SWAP, j, n - 1 - j, "SWAP")
    return c


def random_brickwork(n: int, depth: int, rng: np.random.Generator) -> Circuit:
    """Haar-random brickwork circuit on a line: the hardest case for an MPS."""
    c = Circuit(n)
    for layer in range(depth):
        for i in range(layer % 2, n - 1, 2):
            c.add2(G.random_two_qubit(rng), i, i + 1, "U")
    return c


def shallow_variational(n: int, layers: int, rng: np.random.Generator) -> Circuit:
    """Hardware-efficient ansatz: RY rotations plus a CZ ladder (low entanglement growth)."""
    c = Circuit(n)
    for _ in range(layers):
        for q in range(n):
            c.add1(G.ry(rng.uniform(-0.5, 0.5)), q, "RY")
        for q in range(0, n - 1):
            c.cz(q, q + 1)
    return c
