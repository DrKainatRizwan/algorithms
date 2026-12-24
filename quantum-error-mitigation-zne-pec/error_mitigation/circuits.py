"""Gates, circuits, Pauli observables and the benchmark circuit families.

Qubit 0 is the most significant bit of a computational-basis index.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import reduce
from typing import Iterator, Mapping, Sequence

import numpy as np

_S2 = 1.0 / np.sqrt(2.0)

PAULIS: dict[str, np.ndarray] = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}

_FIXED: dict[str, np.ndarray] = {
    **PAULIS,
    "H": np.array([[_S2, _S2], [_S2, -_S2]], dtype=complex),
    "S": np.diag([1, 1j]).astype(complex),
    "SDG": np.diag([1, -1j]).astype(complex),
    "CNOT": np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex
    ),
    "CZ": np.diag([1, 1, 1, -1]).astype(complex),
}

_ROTATION_GENERATORS: dict[str, np.ndarray] = {
    "RX": PAULIS["X"],
    "RY": PAULIS["Y"],
    "RZ": PAULIS["Z"],
    "RZZ": np.kron(PAULIS["Z"], PAULIS["Z"]),
}


@dataclass(frozen=True)
class Gate:
    """A named gate acting on ``qubits``; rotations carry an angle."""

    name: str
    qubits: tuple[int, ...]
    angle: float | None = None

    def __post_init__(self) -> None:
        if self.name in _ROTATION_GENERATORS:
            if self.angle is None:
                raise ValueError(f"{self.name} requires an angle")
        elif self.name not in _FIXED:
            raise ValueError(f"unknown gate {self.name!r}")
        arity = 2 if self.name in ("CNOT", "CZ", "RZZ") else 1
        if len(self.qubits) != arity or len(set(self.qubits)) != arity:
            raise ValueError(f"{self.name} needs {arity} distinct qubit(s)")

    @property
    def is_rotation(self) -> bool:
        return self.name in _ROTATION_GENERATORS

    def matrix(self) -> np.ndarray:
        """Unitary of the gate; rotations are ``exp(-i angle P / 2)``."""
        if not self.is_rotation:
            return _FIXED[self.name]
        generator = _ROTATION_GENERATORS[self.name]
        half = 0.5 * float(self.angle)  # type: ignore[arg-type]
        identity = np.eye(generator.shape[0])
        return np.cos(half) * identity - 1j * np.sin(half) * generator

    def inverse(self) -> "Gate":
        if self.is_rotation:
            return Gate(self.name, self.qubits, -float(self.angle))  # type: ignore[arg-type]
        swapped = {"S": "SDG", "SDG": "S"}
        return Gate(swapped.get(self.name, self.name), self.qubits)


@dataclass
class Circuit:
    """An ordered list of gates on ``n_qubits`` qubits."""

    n_qubits: int
    gates: list[Gate] = field(default_factory=list)

    def add(self, name: str, *qubits: int, angle: float | None = None) -> "Circuit":
        """Append a gate and return ``self`` for chaining."""
        if any(q < 0 or q >= self.n_qubits for q in qubits):
            raise ValueError("qubit index out of range")
        self.gates.append(Gate(name, tuple(qubits), angle))
        return self

    def inverse(self) -> "Circuit":
        return Circuit(self.n_qubits, [g.inverse() for g in reversed(self.gates)])

    def __len__(self) -> int:
        return len(self.gates)

    def __iter__(self) -> Iterator[Gate]:
        return iter(self.gates)


@dataclass(frozen=True)
class Observable:
    """A real linear combination of Pauli strings such as ``{"ZZI": 0.5}``."""

    terms: Mapping[str, float]

    def __post_init__(self) -> None:
        if not self.terms:
            raise ValueError("observable needs at least one term")
        lengths = {len(s) for s in self.terms}
        if len(lengths) != 1 or any(set(s) - set("IXYZ") for s in self.terms):
            raise ValueError("terms must be equal-length strings over IXYZ")

    @property
    def n_qubits(self) -> int:
        return len(next(iter(self.terms)))

    def matrix(self) -> np.ndarray:
        """Dense matrix representation."""
        return sum(
            c * reduce(np.kron, [PAULIS[ch] for ch in s])
            for s, c in self.terms.items()
        )

    @classmethod
    def average(cls, n_qubits: int, pauli: str, sites: Sequence[int] | None = None) -> "Observable":
        """Site-averaged single-qubit Pauli, e.g. the magnetisation."""
        sites = range(n_qubits) if sites is None else sites
        terms = {
            "I" * q + pauli + "I" * (n_qubits - q - 1): 1.0 / len(sites) for q in sites
        }
        return cls(terms)


def tfim_circuit(n_qubits: int, steps: int, dt: float = 0.25, j: float = 1.0, h: float = 0.8) -> Circuit:
    """First-order Trotter circuit of the open transverse-field Ising chain.

    The Hamiltonian is ``-J sum Z_i Z_{i+1} - h sum X_i`` and the initial
    state is ``|+...+>``, so the global parity ``X...X`` is conserved.
    """
    circuit = Circuit(n_qubits)
    for q in range(n_qubits):
        circuit.add("H", q)
    for _ in range(steps):
        for q in range(n_qubits - 1):
            circuit.add("RZZ", q, q + 1, angle=-2.0 * j * dt)
        for q in range(n_qubits):
            circuit.add("RX", q, angle=-2.0 * h * dt)
    return circuit


def random_circuit(n_qubits: int, depth: int, seed: int = 0) -> Circuit:
    """Brickwork circuit of random single-qubit rotations and CNOTs."""
    rng = np.random.default_rng(seed)
    circuit = Circuit(n_qubits)
    for layer in range(depth):
        for q in range(n_qubits):
            name = ("RX", "RY", "RZ")[rng.integers(3)]
            circuit.add(name, q, angle=float(rng.uniform(-np.pi, np.pi)))
        for q in range(layer % 2, n_qubits - 1, 2):
            circuit.add("CNOT", q, q + 1)
    return circuit
