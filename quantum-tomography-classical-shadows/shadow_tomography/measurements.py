"""Simulation of local Pauli-basis measurements."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .states import kron_all, n_qubits_of

_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_SDG = np.diag([1, -1j])

#: Unitary rotating each Pauli eigenbasis onto the computational basis.
ROTATIONS: dict[str, np.ndarray] = {"X": _H, "Y": _H @ _SDG, "Z": np.eye(2, dtype=complex)}


def pauli_settings(n: int) -> list[str]:
    """All ``3^n`` product measurement bases."""
    return ["".join(s) for s in product("XYZ", repeat=n)]


def basis_rotation(setting: str) -> np.ndarray:
    """Unitary applied before a computational-basis readout in ``setting``."""
    return kron_all([ROTATIONS[c] for c in setting])


def born_probabilities(rho: np.ndarray, unitary: np.ndarray) -> np.ndarray:
    """Outcome distribution ``diag(U rho U^dagger)``, clipped and renormalised."""
    p = np.real(np.einsum("ij,jk,ik->i", unitary, rho, unitary.conj(), optimize=True))
    p = np.clip(p, 0, None)
    return p / p.sum()


def outcome_bits(outcomes: np.ndarray, n: int) -> np.ndarray:
    """Expand integer outcomes into an array of bits, qubit 0 first."""
    shifts = np.arange(n - 1, -1, -1)
    return (np.asarray(outcomes)[..., None] >> shifts) & 1


@dataclass
class TomographyData:
    """Outcome counts for a list of Pauli settings.

    ``counts[s, o]`` is the number of times outcome ``o`` was seen in
    ``settings[s]``.
    """

    settings: list[str]
    counts: np.ndarray

    @property
    def n_qubits(self) -> int:
        return len(self.settings[0])

    @property
    def total_shots(self) -> float:
        return float(self.counts.sum())

    def frequencies(self) -> np.ndarray:
        """Relative frequencies within each setting."""
        return self.counts / self.counts.sum(axis=1, keepdims=True)

    def effect_vectors(self) -> np.ndarray:
        """Vectors ``v_k`` with effect ``|v_k><v_k|`` for every (setting, outcome).

        The rows follow the order of ``counts.ravel()``.
        """
        return np.concatenate([basis_rotation(s).conj() for s in self.settings])


def simulate_tomography(
    rho: np.ndarray,
    shots_per_setting: int,
    rng: np.random.Generator | None = None,
    settings: list[str] | None = None,
) -> TomographyData:
    """Sample Pauli measurements of ``rho``.

    With ``rng=None`` the exact probabilities are recorded instead of samples,
    which gives the infinite-statistics limit.
    """
    n = n_qubits_of(rho)
    settings = settings or pauli_settings(n)
    if shots_per_setting < 1:
        raise ValueError("need at least one shot per setting")
    rows = []
    for setting in settings:
        p = born_probabilities(rho, basis_rotation(setting))
        if rng is None:
            rows.append(p * shots_per_setting)
        else:
            rows.append(rng.multinomial(shots_per_setting, p).astype(float))
    return TomographyData(list(settings), np.array(rows))
