"""Derandomised Pauli measurement selection (Huang, Kueng, Preskill 2021)."""

from __future__ import annotations

import numpy as np

from .measurements import basis_rotation, born_probabilities, outcome_bits
from .states import n_qubits_of


def _hits(setting: str, label: str) -> bool:
    return all(c == "I" or c == s for c, s in zip(label, setting))


def hit_counts(settings: list[str], observables: list[str]) -> np.ndarray:
    """Number of settings that measure each observable."""
    return np.array([sum(_hits(s, o) for s in settings) for o in observables])


def derandomized_settings(
    observables: list[str], n_settings: int, eps: float = 0.9
) -> list[str]:
    """Greedily fix every measurement basis by the method of conditional expectations.

    The potential is the expected confidence bound
    ``sum_o exp(-eps^2/2 * hits_o)`` when all not-yet-chosen bases are uniformly
    random; each choice keeps it from increasing.
    """
    if n_settings < 1 or not observables:
        raise ValueError("need observables and a positive number of settings")
    n = len(observables[0])
    code = {"I": -1, "X": 0, "Y": 1, "Z": 2}
    obs = np.array([[code[c] for c in o] for o in observables])
    weight = (obs >= 0).sum(axis=1)
    nu = 1 - np.exp(-(eps**2) / 2)
    hits = np.zeros(len(obs))
    settings = []
    for m in range(n_settings):
        remaining = n_settings - m - 1
        future = remaining * np.log1p(-nu / 3.0**weight)
        alive = np.ones(len(obs), dtype=bool)
        unfixed = weight.copy()
        chosen = []
        for q in range(n):
            costs = []
            for basis in range(3):
                ok = alive & ((obs[:, q] < 0) | (obs[:, q] == basis))
                left = unfixed - (obs[:, q] >= 0)
                log_cost = (
                    -(eps**2) / 2 * hits + future + np.log1p(-nu * ok / 3.0**left)
                )
                costs.append(log_cost)
            # Shift by a common offset to avoid underflow before comparing.
            offset = max(c.max() for c in costs)
            best = int(np.argmin([np.exp(c - offset).sum() for c in costs]))
            alive &= (obs[:, q] < 0) | (obs[:, q] == best)
            unfixed = unfixed - (obs[:, q] >= 0)
            chosen.append(best)
        hits += alive
        settings.append("".join("XYZ"[b] for b in chosen))
    return settings


def estimate_from_settings(
    rho: np.ndarray,
    settings: list[str],
    observables: list[str],
    rng: np.random.Generator,
) -> np.ndarray:
    """One shot per setting; average each observable over the settings that hit it.

    Observables that are never measured are reported as zero.
    """
    n = n_qubits_of(rho)
    cache: dict[str, np.ndarray] = {}
    totals = np.zeros(len(observables))
    counts = np.zeros(len(observables))
    for setting in settings:
        if setting not in cache:
            cache[setting] = born_probabilities(rho, basis_rotation(setting))
        p = cache[setting]
        bits = outcome_bits(rng.choice(len(p), p=p), n)
        for i, label in enumerate(observables):
            if _hits(setting, label):
                parity = sum(int(bits[q]) for q, c in enumerate(label) if c != "I")
                totals[i] += 1 - 2 * (parity % 2)
                counts[i] += 1
    return np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
