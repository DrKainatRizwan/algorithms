"""Inference from access patterns, and statistics for judging obliviousness.

The adversary sees one observable identifier per logical access (a slot for a
direct store, a leaf for Path ORAM) and holds auxiliary knowledge about how
popular or how correlated the logical blocks are.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Sequence

import numpy as np


def zipf_distribution(n: int, exponent: float = 1.0) -> np.ndarray:
    """Probability vector with ``p(i)`` proportional to ``(i + 1) ** -exponent``."""
    weights = np.arange(1, n + 1, dtype=float) ** -exponent
    return weights / weights.sum()


def frequency_attack(observed: Sequence[int],
                     prior: np.ndarray) -> dict[int, int]:
    """Guess ``observable -> address`` by matching popularity ranks."""
    by_count = [obs for obs, _ in Counter(observed).most_common()]
    by_prior = np.argsort(-prior, kind="stable")
    return {obs: int(addr) for obs, addr in zip(by_count, by_prior)}


def _profile(matrix: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Label-free features of each state of a weighted transition matrix."""
    k = min(5, len(weight))
    outgoing = -np.sort(-matrix, axis=1)[:, :k]
    incoming = -np.sort(-(weight[:, None] * matrix).T, axis=1)[:, :k]
    return np.column_stack(
        [8 * weight, np.diag(matrix), outgoing, 8 * incoming])


def _greedy_match(cost: np.ndarray) -> list[int]:
    """Assign each row a distinct column, cheapest pairs first."""
    match = [-1] * cost.shape[0]
    taken: set[int] = set()
    for flat in np.argsort(cost, axis=None, kind="stable"):
        i, j = divmod(int(flat), cost.shape[1])
        if match[i] < 0 and j not in taken:
            match[i] = j
            taken.add(j)
    return match


def markov_attack(observed: Sequence[int], transition: np.ndarray,
                  sweeps: int = 30) -> dict[int, int]:
    """Recover addresses from a known first-order transition matrix.

    Maximises ``sum C[a, b] * log T[pi(a), pi(b)]`` over assignments ``pi``.
    A first guess matches states with similar transition profiles, then greedy
    pairwise swaps refine it, as when breaking a substitution cipher. If there
    are more observables than addresses (as with re-randomised leaves) no
    bijection exists and only the most frequent observables are assigned.
    """
    n = transition.shape[0]
    stationary = np.full(n, 1.0 / n)
    for _ in range(200):
        stationary = stationary @ transition
    ranked = [symbol for symbol, _ in Counter(observed).most_common(n)]
    index = {s: i for i, s in enumerate(ranked)}
    counts = np.zeros((n, n))
    for a, b in zip(observed, observed[1:]):
        if a in index and b in index:
            counts[index[a], index[b]] += 1
    totals = counts.sum(axis=1)
    empirical = counts / np.maximum(totals[:, None], 1)
    seen = _profile(empirical, totals / max(totals.sum(), 1))
    known = _profile(transition, stationary)
    cost = ((seen[:, None, :] - known[None, :, :]) ** 2).sum(axis=2)
    perm = np.array(_greedy_match(cost))
    log_t = np.log(transition + 1e-3)

    def score(p: np.ndarray) -> float:
        return float(np.sum(counts * log_t[np.ix_(p, p)]))

    best = score(perm)
    for _ in range(sweeps):
        improved = False
        for i in range(n):
            for j in range(i + 1, n):
                perm[[i, j]] = perm[[j, i]]
                value = score(perm)
                if value > best + 1e-9:
                    best, improved = value, True
                else:
                    perm[[i, j]] = perm[[j, i]]
        if not improved:
            break
    return {s: int(perm[i]) for s, i in index.items()}


def recovery_accuracy(guess: dict[int, int], observed: Sequence[int],
                      truth: Sequence[int]) -> float:
    """Fraction of individual accesses whose address was guessed correctly."""
    if len(observed) != len(truth) or not truth:
        raise ValueError("observed and truth must be equal-length and non-empty")
    hits = sum(guess.get(o) == t for o, t in zip(observed, truth))
    return hits / len(truth)


def chi_square_uniformity(samples: Sequence[int],
                          categories: int) -> tuple[float, float]:
    """Pearson statistic and approximate p-value against the uniform law.

    The p-value uses the Wilson-Hilferty cube-root normal approximation.
    """
    if categories < 2 or not samples:
        raise ValueError("need at least two categories and one sample")
    counts = np.bincount(np.asarray(samples), minlength=categories)
    expected = len(samples) / categories
    statistic = float(np.sum((counts - expected) ** 2) / expected)
    dof = categories - 1
    v = 2.0 / (9.0 * dof)
    z = ((statistic / dof) ** (1.0 / 3.0) - (1.0 - v)) / math.sqrt(v)
    return statistic, 0.5 * math.erfc(z / math.sqrt(2.0))


def repeat_distinguisher(
    observe: Callable[[Sequence[int], int], Sequence[int]],
    n: int,
    length: int,
    trials: int,
) -> float:
    """Advantage in telling "one hot block" apart from "a sequential scan".

    ``observe(workload, trial)`` runs a fresh scheme and returns its
    observables. The adversary answers "hot block" when fewer than half as many
    distinct values appear as there are accesses. The result lies in [-1, 1];
    zero means the rule learns nothing.
    """
    if length > n:
        raise ValueError("length must not exceed n")
    hot_guesses = scan_guesses = 0
    for trial in range(trials):
        hot = [trial % n] * length
        scan = [(trial + i) % n for i in range(length)]
        hot_guesses += len(set(observe(hot, trial))) < length / 2
        scan_guesses += len(set(observe(scan, trial))) < length / 2
    return (hot_guesses - scan_guesses) / trials
