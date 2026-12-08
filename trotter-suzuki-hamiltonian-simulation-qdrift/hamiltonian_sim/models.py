"""Standard spin Hamiltonians used for benchmarking product formulas."""
from __future__ import annotations

import numpy as np

from .pauli import PauliString, PauliSum


def _two_body(n: int, a: int, b: int, letter: str) -> PauliString:
    chars = ["I"] * n
    chars[a] = letter
    chars[b] = letter
    return PauliString.from_label("".join(chars))


def _one_body(n: int, a: int, letter: str) -> PauliString:
    chars = ["I"] * n
    chars[a] = letter
    return PauliString.from_label("".join(chars))


def transverse_field_ising(n: int, j: float = 1.0, h: float = 1.0, periodic: bool = False) -> PauliSum:
    """``H = -J sum Z_i Z_{i+1} - h sum X_i``."""
    if n < 2:
        raise ValueError("need at least two spins")
    terms = []
    bonds = n if (periodic and n > 2) else n - 1
    for i in range(bonds):
        terms.append((-j, _two_body(n, i, (i + 1) % n, "Z")))
    for i in range(n):
        terms.append((-h, _one_body(n, i, "X")))
    return PauliSum(n, terms)


def heisenberg(n: int, jx: float = 1.0, jy: float = 1.0, jz: float = 1.0,
               periodic: bool = False) -> PauliSum:
    """XYZ chain ``H = sum Jx XX + Jy YY + Jz ZZ`` on nearest neighbours."""
    if n < 2:
        raise ValueError("need at least two spins")
    terms = []
    bonds = n if (periodic and n > 2) else n - 1
    for i in range(bonds):
        for coef, letter in ((jx, "X"), (jy, "Y"), (jz, "Z")):
            if coef != 0.0:
                terms.append((coef, _two_body(n, i, (i + 1) % n, letter)))
    return PauliSum(n, terms)


def random_pauli_hamiltonian(n: int, num_terms: int, seed: int = 0, max_weight: int = 3) -> PauliSum:
    """Random sparse Pauli Hamiltonian with Gaussian coefficients."""
    rng = np.random.default_rng(seed)
    seen: set[tuple[int, int]] = set()
    terms = []
    while len(terms) < num_terms:
        w = int(rng.integers(1, min(max_weight, n) + 1))
        qubits = rng.choice(n, size=w, replace=False)
        chars = ["I"] * n
        for q in qubits:
            chars[int(q)] = "XYZ"[int(rng.integers(3))]
        p = PauliString.from_label("".join(chars))
        if (p.x, p.z) in seen:
            continue
        seen.add((p.x, p.z))
        terms.append((float(rng.normal()), p))
    return PauliSum(n, terms)


def product_state(n: int, bits: int = 0) -> np.ndarray:
    """Computational basis state ``|bits>``."""
    psi = np.zeros(1 << n, dtype=complex)
    psi[bits] = 1.0
    return psi


def random_state(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    return v / np.linalg.norm(v)
