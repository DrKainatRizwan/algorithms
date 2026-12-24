"""Clifford data regression, virtual distillation and symmetry verification."""
from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from typing import Callable

import numpy as np

from .circuits import PAULIS, Circuit, Gate, Observable
from .simulator import ideal_expectation

_QUARTER = np.pi / 2.0


def is_clifford(gate: Gate, tol: float = 1e-9) -> bool:
    """Fixed gates here are Clifford; rotations only at multiples of pi/2."""
    if not gate.is_rotation:
        return True
    turns = float(gate.angle) / _QUARTER  # type: ignore[arg-type]
    return abs(turns - round(turns)) < tol


def near_clifford_circuit(
    circuit: Circuit, keep: int, rng: np.random.Generator, sigma: float = 0.5
) -> Circuit:
    """Snap all but ``keep`` non-Clifford rotations to Clifford angles.

    A rotation is replaced by ``m pi/2`` with probability proportional to
    ``exp(-||U(angle) - U(m pi/2)||_F^2 / sigma^2)``.
    """
    positions = [i for i, g in enumerate(circuit) if not is_clifford(g)]
    kept = set()
    if positions:
        kept = set(rng.choice(positions, size=min(keep, len(positions)), replace=False).tolist())
    gates = list(circuit.gates)
    for i in positions:
        if i in kept:
            continue
        gate = gates[i]
        options = [Gate(gate.name, gate.qubits, m * _QUARTER) for m in range(4)]
        dist = np.array(
            [np.linalg.norm(gate.matrix() - o.matrix()) ** 2 for o in options]
        )
        weight = np.exp(-(dist - dist.min()) / sigma**2)
        gates[i] = options[rng.choice(4, p=weight / weight.sum())]
    return Circuit(circuit.n_qubits, gates)


@dataclass(frozen=True)
class CDRResult:
    value: float
    slope: float
    intercept: float
    training_noisy: np.ndarray
    training_ideal: np.ndarray


def clifford_data_regression(
    circuit: Circuit,
    observable: Observable,
    executor: Callable[[Circuit], float],
    n_training: int = 30,
    keep: int = 4,
    sigma: float = 0.5,
    seed: int = 0,
) -> CDRResult:
    """Learn ``ideal ~ slope * noisy + intercept`` on near-Clifford circuits.

    The exact training labels come from state-vector simulation, which stands
    in for the stabiliser-based simulator one would use at scale.
    """
    rng = np.random.default_rng(seed)
    training = [near_clifford_circuit(circuit, keep, rng, sigma) for _ in range(n_training)]
    noisy = np.array([executor(c) for c in training])
    ideal = np.array([ideal_expectation(c, observable) for c in training])
    if np.ptp(noisy) < 1e-9:
        slope, intercept = 1.0, float(np.mean(ideal - noisy))
    else:
        slope, intercept = (float(v) for v in np.polyfit(noisy, ideal, 1))
    return CDRResult(slope * executor(circuit) + intercept, slope, intercept, noisy, ideal)


def virtual_distillation(rho: np.ndarray, observable: Observable, copies: int = 2) -> float:
    """``Tr(rho^M O) / Tr(rho^M)``, amplifying the dominant eigenvector."""
    if copies < 1:
        raise ValueError("copies must be positive")
    power = np.linalg.matrix_power(rho, copies)
    return float(np.real(np.trace(power @ observable.matrix()) / np.trace(power)))


def parity_operator(n_qubits: int, pauli: str = "X") -> np.ndarray:
    return reduce(np.kron, [PAULIS[pauli]] * n_qubits)


def symmetry_verify(
    rho: np.ndarray, symmetry: np.ndarray, sector: int = 1
) -> tuple[np.ndarray, float]:
    """Project ``rho`` onto a parity sector.

    Returns the renormalised state and the acceptance probability, whose
    inverse is the sampling overhead of post-selection.
    """
    if sector not in (1, -1):
        raise ValueError("sector must be +1 or -1")
    projector = 0.5 * (np.eye(len(rho)) + sector * symmetry)
    projected = projector @ rho @ projector
    acceptance = float(np.real(np.trace(projected)))
    if acceptance < 1e-12:
        raise ValueError("state has no weight in the requested sector")
    return projected / acceptance, acceptance
