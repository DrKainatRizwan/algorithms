"""Probabilistic error cancellation for Pauli noise.

A Pauli channel ``rho -> sum_P p_P P rho P`` is diagonal in the Pauli basis
with eigenvalues ``lambda_Q = sum_P chi(P, Q) p_P``, where ``chi`` is ``+1``
for commuting and ``-1`` for anticommuting pairs.  Its inverse is the signed
mixture with weights ``q_P = 4^-k sum_Q chi(P, Q) / lambda_Q``.  Sampling
``P`` with probability ``|q_P| / gamma`` and weighting the outcome by
``gamma sign(q_P)`` is unbiased, at a variance cost of order ``gamma^2``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .circuits import Circuit, Observable
from .simulator import NoiseModel, expectation, pauli_basis, simulate, superoperator


def commutation_signs(k: int) -> np.ndarray:
    """Matrix ``chi[P, Q] = +1`` if ``P`` and ``Q`` commute, else ``-1``."""
    basis = pauli_basis(k)
    dim = 2**k
    return np.array(
        [[np.real(np.trace(p @ q @ p @ q)) / dim for q in basis] for p in basis]
    ).round()


def depolarizing_probabilities(p: float, k: int) -> np.ndarray:
    """Pauli error distribution of the ``k``-qubit depolarising channel."""
    size = 4**k
    probs = np.full(size, p / size)
    probs[0] = 1.0 - p * (size - 1) / size
    return probs


def inverse_quasiprobability(probs: np.ndarray) -> np.ndarray:
    """Signed weights of the inverse of the Pauli channel ``probs``."""
    k = int(round(np.log2(len(probs)) / 2))
    if 4**k != len(probs) or not np.isclose(probs.sum(), 1.0):
        raise ValueError("expected a distribution over 4^k Paulis")
    chi = commutation_signs(k)
    eigenvalues = chi @ probs
    if np.any(np.abs(eigenvalues) < 1e-12):
        raise ValueError("channel is not invertible")
    return chi @ (1.0 / eigenvalues) / len(probs)


@dataclass(frozen=True)
class PECResult:
    value: float
    std_error: float
    gamma: float
    distinct_circuits: int


class ProbabilisticErrorCanceller:
    """Cancel the depolarising noise described by ``assumed``.

    ``assumed`` is the experimenter's characterisation of the device; it may
    differ from the noise actually simulated, which then leaves a bias.
    """

    def __init__(self, assumed: NoiseModel) -> None:
        self.assumed = assumed
        self._quasi = {
            k: inverse_quasiprobability(depolarizing_probabilities(p, k))
            for k, p in ((1, assumed.p1), (2, assumed.p2))
        }
        self._paulis = {k: [superoperator([m]) for m in pauli_basis(k)] for k in (1, 2)}

    def gamma(self, circuit: Circuit) -> float:
        """Total one-norm, the product of the per-gate one-norms."""
        return float(
            np.prod([np.abs(self._quasi[len(g.qubits)]).sum() for g in circuit])
        )

    def exact(self, circuit: Circuit, noise: NoiseModel, observable: Observable) -> float:
        """The infinite-sample limit: insert each inverse channel exactly."""
        inverses = {
            k: sum(w * s for w, s in zip(self._quasi[k], self._paulis[k]))
            for k in (1, 2)
        }
        rho = simulate(circuit, noise, lambda _, g: inverses[len(g.qubits)])
        return expectation(rho, observable)

    def estimate(
        self,
        circuit: Circuit,
        noise: NoiseModel,
        observable: Observable,
        samples: int,
        seed: int = 0,
        single_shot: bool = False,
    ) -> PECResult:
        """Monte-Carlo estimate from ``samples`` randomly modified circuits.

        With ``single_shot`` each sampled circuit is measured only once per
        Pauli term; otherwise its exact noisy expectation is used.  Identical
        sampled circuits are simulated once.
        """
        if samples < 2:
            raise ValueError("need at least two samples")
        rng = np.random.default_rng(seed)
        gamma = self.gamma(circuit)
        choices = np.zeros((samples, len(circuit)), dtype=np.int64)
        signs = np.ones(samples)
        for i, gate in enumerate(circuit):
            quasi = self._quasi[len(gate.qubits)]
            prob = np.abs(quasi) / np.abs(quasi).sum()
            choices[:, i] = rng.choice(len(quasi), size=samples, p=prob)
            signs *= np.where(quasi[choices[:, i]] < 0, -1.0, 1.0)
        unique, inverse = np.unique(choices, axis=0, return_inverse=True)
        table = np.zeros((len(unique), len(observable.terms)))
        singles = [Observable({s: 1.0}) for s in observable.terms]
        for row, pattern in enumerate(unique):
            rho = simulate(
                circuit,
                noise,
                lambda i, g: self._paulis[len(g.qubits)][pattern[i]] if pattern[i] else None,
            )
            table[row] = [expectation(rho, s) for s in singles]
        outcomes = table[inverse.reshape(-1)]
        if single_shot:
            prob = np.clip((1.0 + outcomes) / 2.0, 0.0, 1.0)
            outcomes = np.where(rng.random(outcomes.shape) < prob, 1.0, -1.0)
        weighted = gamma * signs * (outcomes @ np.array(list(observable.terms.values())))
        return PECResult(
            value=float(weighted.mean()),
            std_error=float(weighted.std(ddof=1) / np.sqrt(samples)),
            gamma=gamma,
            distinct_circuits=len(unique),
        )
