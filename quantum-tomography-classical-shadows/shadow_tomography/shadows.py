"""Classical shadows (Huang, Kueng, Preskill 2020) and locally biased variants."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .measurements import ROTATIONS, basis_rotation, born_probabilities, outcome_bits
from .states import haar_unitary, kron_all, n_qubits_of

_BASES = "XYZ"


def median_of_means(samples: np.ndarray, groups: int) -> float:
    """Median of the means of ``groups`` nearly equal blocks."""
    if not 1 <= groups <= len(samples):
        raise ValueError("groups must lie in [1, len(samples)]")
    return float(np.median([b.mean() for b in np.array_split(samples, groups)]))


@dataclass
class PauliShadow:
    """Snapshots from random single-qubit Pauli measurements.

    ``bases[m, q]`` is 0, 1 or 2 for X, Y, Z; ``bits[m, q]`` is the readout.
    ``bias[q]`` is the sampling distribution over bases for qubit ``q``.
    """

    bases: np.ndarray
    bits: np.ndarray
    bias: np.ndarray

    def __len__(self) -> int:
        return len(self.bases)

    @property
    def n_qubits(self) -> int:
        return self.bases.shape[1]

    def pauli_samples(self, label: str) -> np.ndarray:
        """Unbiased single-shot estimates of ``<label>``."""
        samples = np.ones(len(self))
        for q, c in enumerate(label):
            if c == "I":
                continue
            a = _BASES.index(c)
            if self.bias[q, a] <= 0:
                raise ValueError(f"basis {c} is never sampled on qubit {q}")
            hit = self.bases[:, q] == a
            samples *= hit * (1 - 2 * self.bits[:, q]) / self.bias[q, a]
        return samples

    def estimate_pauli(self, label: str, groups: int = 1) -> float:
        """Estimate a Pauli expectation, optionally by median of means."""
        return median_of_means(self.pauli_samples(label), groups)

    def estimate_hamiltonian(self, terms: dict[str, float], groups: int = 1) -> float:
        """Estimate ``<sum_P c_P P>`` from one common set of snapshots."""
        total = np.zeros(len(self))
        for label, coeff in terms.items():
            total += coeff * self.pauli_samples(label)
        return median_of_means(total, groups)

    def purity(self, qubits: list[int]) -> float:
        """U-statistic estimate of ``tr(rho_A^2)`` for the subsystem ``A``.

        Requires unbiased (uniform) basis sampling.
        """
        if not np.allclose(self.bias, 1 / 3):
            raise ValueError("purity estimation requires uniform basis sampling")
        m = len(self)
        kernel = np.ones((m, m))
        for q in qubits:
            same_basis = self.bases[:, q, None] == self.bases[None, :, q]
            same_bit = self.bits[:, q, None] == self.bits[None, :, q]
            # tr of the product of two single-qubit snapshots 3|s><s| - I.
            kernel *= np.where(same_basis, np.where(same_bit, 5.0, -4.0), 0.5)
        np.fill_diagonal(kernel, 0.0)
        return float(kernel.sum() / (m * (m - 1)))

    def renyi_entropy(self, qubits: list[int]) -> float:
        """Second Renyi entropy of a subsystem in bits."""
        dim = 1 << len(qubits)
        return float(-np.log2(np.clip(self.purity(qubits), 1 / dim, 1.0)))

    def reconstruct(self) -> np.ndarray:
        """Average of the snapshots; an unbiased but non-physical state estimate."""
        dim = 1 << self.n_qubits
        total = np.zeros((dim, dim), dtype=complex)
        rows = np.concatenate([self.bases, self.bits], axis=1)
        unique, counts = np.unique(rows, axis=0, return_counts=True)
        n = self.n_qubits
        for row, count in zip(unique, counts):
            factors = []
            for q in range(n):
                v = ROTATIONS[_BASES[row[q]]][row[n + q]].conj()
                inverse = 1 / self.bias[q, row[q]]
                # Pauli component along the measured axis is weighted by 1/bias.
                bloch = 2 * np.outer(v, v.conj()) - np.eye(2)
                factors.append((np.eye(2) + inverse * bloch) / 2)
            total += count * kron_all(factors)
        return total / len(self)


def collect_pauli_shadow(
    rho: np.ndarray,
    snapshots: int,
    rng: np.random.Generator,
    bias: np.ndarray | None = None,
) -> PauliShadow:
    """Measure ``snapshots`` copies of ``rho`` in independently drawn product bases."""
    n = n_qubits_of(rho)
    if bias is None:
        bias = np.full((n, 3), 1 / 3)
    bases = np.stack(
        [rng.choice(3, size=snapshots, p=bias[q]) for q in range(n)], axis=1
    )
    bits = np.zeros_like(bases)
    unique, inverse = np.unique(bases, axis=0, return_inverse=True)
    for i, row in enumerate(unique):
        where = np.nonzero(inverse.ravel() == i)[0]
        setting = "".join(_BASES[a] for a in row)
        p = born_probabilities(rho, basis_rotation(setting))
        outcomes = rng.choice(len(p), size=len(where), p=p)
        bits[where] = outcome_bits(outcomes, n)
    return PauliShadow(bases, bits, np.asarray(bias, float))


@dataclass
class GlobalShadow:
    """Snapshots from Haar-random global rotations.

    Each row of ``vectors`` is the state ``U^dagger |b>``. The Haar measure is
    a unitary 3-design, so the statistics of the first three moments match
    those of random Clifford circuits.
    """

    vectors: np.ndarray

    def __len__(self) -> int:
        return len(self.vectors)

    def observable_samples(self, observable: np.ndarray) -> np.ndarray:
        """Single-shot estimates ``(d+1) <phi|O|phi> - tr O``."""
        dim = self.vectors.shape[1]
        overlap = np.einsum(
            "mi,ij,mj->m", self.vectors.conj(), observable, self.vectors, optimize=True
        )
        return (dim + 1) * overlap.real - np.trace(observable).real

    def estimate(self, observable: np.ndarray, groups: int = 1) -> float:
        return median_of_means(self.observable_samples(observable), groups)


def collect_global_shadow(
    rho: np.ndarray, snapshots: int, rng: np.random.Generator
) -> GlobalShadow:
    """Collect snapshots using a fresh global random unitary per copy."""
    dim = 1 << n_qubits_of(rho)
    vectors = np.empty((snapshots, dim), dtype=complex)
    for m in range(snapshots):
        u = haar_unitary(dim, rng)
        outcome = rng.choice(dim, p=born_probabilities(rho, u))
        vectors[m] = u[outcome].conj()
    return GlobalShadow(vectors)


def bias_cost(terms: dict[str, float], bias: np.ndarray) -> float:
    """Diagonal variance proxy ``sum_P c_P^2 / prod_q bias_q(P_q)``."""
    cost = 0.0
    for label, coeff in terms.items():
        if set(label) == {"I"}:
            continue  # the identity is known exactly
        prob = 1.0
        for q, c in enumerate(label):
            if c != "I":
                prob *= bias[q, _BASES.index(c)]
        cost += coeff**2 / prob
    return cost


def optimise_bias(
    terms: dict[str, float], sweeps: int = 100, floor: float = 1e-3
) -> np.ndarray:
    """Locally biased basis distributions (Hadfield et al. 2020).

    Block-coordinate descent on :func:`bias_cost`: with the other qubits fixed
    the optimum is ``bias_q(a) proportional to sqrt(S_a)``, where ``S_a``
    collects the terms that use basis ``a`` on qubit ``q``.
    """
    n = len(next(iter(terms)))
    bias = np.full((n, 3), 1 / 3)
    for _ in range(sweeps):
        for q in range(n):
            s = np.zeros(3)
            for label, coeff in terms.items():
                if label[q] == "I":
                    continue
                weight = coeff**2
                for r, c in enumerate(label):
                    if r != q and c != "I":
                        weight /= bias[r, _BASES.index(c)]
                s[_BASES.index(label[q])] += weight
            if s.sum() > 0:
                new = np.sqrt(s) / np.sqrt(s).sum()
                new = np.where(s > 0, np.maximum(new, floor), 0.0)
                bias[q] = new / new.sum()
    return bias
