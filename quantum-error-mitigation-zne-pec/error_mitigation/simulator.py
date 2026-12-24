"""Noise channels and an exact density-matrix simulator.

The density matrix is stored as a tensor with ``2n`` axes of size two: axes
``0..n-1`` index rows and axes ``n..2n-1`` index columns.  A ``k``-qubit gate
followed by its noise is a single ``4^k x 4^k`` superoperator, contracted on
the ``2k`` affected axes in ``O(4^n 4^k)`` time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import reduce
from itertools import product
from typing import Callable, Sequence

import numpy as np

from .circuits import PAULIS, Circuit, Gate, Observable


def pauli_basis(k: int) -> list[np.ndarray]:
    """All ``4^k`` Pauli matrices on ``k`` qubits, identity first."""
    return [reduce(np.kron, combo) for combo in product(PAULIS.values(), repeat=k)]


def depolarizing_kraus(p: float, k: int) -> list[np.ndarray]:
    """``rho -> (1 - p) rho + p I / 2^k`` on ``k`` qubits."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must lie in [0, 1]")
    basis = pauli_basis(k)
    other = p / len(basis)
    weights = [1.0 - other * (len(basis) - 1)] + [other] * (len(basis) - 1)
    return [np.sqrt(w) * m for w, m in zip(weights, basis)]


def amplitude_damping_kraus(gamma: float) -> list[np.ndarray]:
    """Energy relaxation towards ``|0>`` with decay probability ``gamma``."""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must lie in [0, 1]")
    return [
        np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex),
        np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex),
    ]


def superoperator(kraus: Sequence[np.ndarray]) -> np.ndarray:
    """Row-stacking superoperator ``sum K (x) conj(K)``."""
    return sum(np.kron(k, k.conj()) for k in kraus)


@dataclass(frozen=True)
class NoiseModel:
    """Gate-level noise: depolarising, optionally followed by damping.

    Attributes:
        p1: depolarising probability after every single-qubit gate.
        p2: depolarising probability after every two-qubit gate.
        damping: amplitude-damping probability on each qubit a gate touches.
    """

    p1: float = 0.0
    p2: float = 0.0
    damping: float = 0.0

    def depolarizing_rate(self, gate: Gate) -> float:
        return self.p1 if len(gate.qubits) == 1 else self.p2

    def channel(self, gate: Gate) -> np.ndarray:
        """Superoperator of the noise following ``gate``."""
        k = len(gate.qubits)
        result = superoperator(depolarizing_kraus(self.depolarizing_rate(gate), k))
        if self.damping > 0:
            single = amplitude_damping_kraus(self.damping)
            joint = [reduce(np.kron, c) for c in product(single, repeat=k)]
            result = superoperator(joint) @ result
        return result


def apply_superoperator(rho: np.ndarray, sup: np.ndarray, qubits: Sequence[int]) -> np.ndarray:
    """Apply a ``k``-qubit superoperator to the tensor-form density matrix."""
    n, k = rho.ndim // 2, len(qubits)
    axes = list(qubits) + [n + q for q in qubits]
    tensor = sup.reshape((2,) * (4 * k))
    out = np.tensordot(tensor, rho, axes=(list(range(2 * k, 4 * k)), axes))
    return np.moveaxis(out, list(range(2 * k)), axes)


def zero_state(n_qubits: int) -> np.ndarray:
    rho = np.zeros((2,) * (2 * n_qubits), dtype=complex)
    rho[(0,) * (2 * n_qubits)] = 1.0
    return rho


def simulate(
    circuit: Circuit,
    noise: NoiseModel | None = None,
    after_gate: Callable[[int, Gate], np.ndarray | None] | None = None,
) -> np.ndarray:
    """Return the output density matrix (``2^n x 2^n``) from ``|0...0>``.

    ``after_gate(index, gate)`` may return a further superoperator applied to
    the same qubits after the noise; error cancellation uses this hook.
    """
    rho = zero_state(circuit.n_qubits)
    cache: dict[Gate, np.ndarray] = {}
    for index, gate in enumerate(circuit):
        sup = cache.get(gate)
        if sup is None:
            sup = superoperator([gate.matrix()])
            if noise is not None:
                sup = noise.channel(gate) @ sup
            cache[gate] = sup
        if after_gate is not None:
            extra = after_gate(index, gate)
            if extra is not None:
                sup = extra @ sup
        rho = apply_superoperator(rho, sup, gate.qubits)
    dim = 2**circuit.n_qubits
    return rho.reshape(dim, dim)


def expectation(rho: np.ndarray, observable: Observable) -> float:
    """``Tr(rho O)``."""
    return float(np.real(np.sum(rho * observable.matrix().T)))


def ideal_expectation(circuit: Circuit, observable: Observable) -> float:
    """Noiseless expectation value from a state-vector simulation."""
    n = circuit.n_qubits
    state = np.zeros((2,) * n, dtype=complex)
    state[(0,) * n] = 1.0
    for gate in circuit:
        k = len(gate.qubits)
        tensor = gate.matrix().reshape((2,) * (2 * k))
        state = np.tensordot(tensor, state, axes=(list(range(k, 2 * k)), list(gate.qubits)))
        state = np.moveaxis(state, list(range(k)), list(gate.qubits))
    vector = state.reshape(-1)
    return float(np.real(np.vdot(vector, observable.matrix() @ vector)))


def sampled_expectation(
    rho: np.ndarray, observable: Observable, shots: int, rng: np.random.Generator
) -> float:
    """Finite-shot estimate, measuring every Pauli term ``shots`` times.

    Each term is a ``+/-1`` variable, so its outcomes are binomial with
    success probability ``(1 + <P>) / 2``.
    """
    if shots <= 0:
        raise ValueError("shots must be positive")
    total = 0.0
    for string, coeff in observable.terms.items():
        exact = expectation(rho, Observable({string: 1.0}))
        prob = min(max((1.0 + exact) / 2.0, 0.0), 1.0)
        total += coeff * (2.0 * rng.binomial(shots, prob) / shots - 1.0)
    return total
