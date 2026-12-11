"""Constructions and heuristic search for Boolean functions with good properties."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .transforms import parity_table, popcount_table, walsh_spectrum


def from_function(n: int, fn) -> np.ndarray:
    """Tabulate a Python predicate ``fn(x: int) -> int`` over n variables."""
    return np.array([fn(x) & 1 for x in range(1 << n)], dtype=np.uint8)


def inner_product_bent(n: int) -> np.ndarray:
    """Quadratic bent function x1x2 + x3x4 + ... on an even number n of variables."""
    if n % 2:
        raise ValueError("bent functions need even n")
    def fn(x: int) -> int:
        return sum(((x >> (2 * i)) & 1) & ((x >> (2 * i + 1)) & 1) for i in range(n // 2))
    return from_function(n, fn)


def maiorana_mcfarland_bent(n: int, perm: np.ndarray | None = None,
                            g: np.ndarray | None = None,
                            seed: int = 0) -> np.ndarray:
    """Bent function f(x, y) = x . pi(y) + g(y) with pi a permutation of F_2^(n/2)."""
    if n % 2:
        raise ValueError("bent functions need even n")
    k = n // 2
    rng = np.random.default_rng(seed)
    if perm is None:
        perm = rng.permutation(1 << k)
    if g is None:
        g = rng.integers(0, 2, size=1 << k)
    par = parity_table(k)
    tt = np.zeros(1 << n, dtype=np.uint8)
    for y in range(1 << k):
        for x in range(1 << k):
            tt[x | (y << k)] = par[x & int(perm[y])] ^ int(g[y])
    return tt


def maiorana_mcfarland_resilient(r: int, s: int, t: int, seed: int = 0) -> np.ndarray:
    """t-resilient f(x, y) = x . phi(y) + g(y) on n = r + s variables.

    Every phi(y) has Hamming weight >= t + 1, which forces W_f(a) = 0 for all
    a with wt(a) <= t.  Requires enough low-weight-free vectors in F_2^r.
    """
    vecs = [v for v in range(1 << r) if bin(v).count("1") >= t + 1]
    if not vecs:
        raise ValueError("no vector of required weight")
    vecs.sort(key=lambda v: (bin(v).count("1"), v))
    phi = [vecs[y % len(vecs)] for y in range(1 << s)]
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 2, size=1 << s)
    par = parity_table(r)
    tt = np.zeros(1 << (r + s), dtype=np.uint8)
    for y in range(1 << s):
        for x in range(1 << r):
            tt[x | (y << r)] = par[x & phi[y]] ^ int(g[y])
    return tt


def majority(n: int) -> np.ndarray:
    """Majority function: 1 iff more than n/2 inputs are set."""
    return (2 * popcount_table(n) > n).astype(np.uint8)


def random_balanced(n: int, rng: np.random.Generator) -> np.ndarray:
    tt = np.zeros(1 << n, dtype=np.uint8)
    tt[rng.permutation(1 << n)[: 1 << (n - 1)]] = 1
    return tt


def _cost(tt: np.ndarray, target: int, power: int) -> float:
    w = np.abs(walsh_spectrum(tt))
    return float(np.sum(np.abs(w - target).astype(np.float64) ** power))


def hill_climb_balanced(n: int, iterations: int = 400, seed: int = 0,
                        target: int | None = None, power: int = 3,
                        restarts: int = 1) -> np.ndarray:
    """Search for balanced functions of high nonlinearity (Clark-Jacob cost).

    Moves swap a 0 and a 1 (preserving balance).  The cost
    ``sum_a ||W(a)| - X|^R`` is minimised, pushing the spectrum towards flatness;
    uphill moves are accepted with a small annealing-style probability.
    Returns the best function found over all restarts.
    """
    rng = np.random.default_rng(seed)
    if target is None:
        target = 1 << (n // 2)
    best, best_nl = None, -1
    for _ in range(restarts):
        cur = random_balanced(n, rng)
        cur_cost = _cost(cur, target, power)
        for it in range(iterations):
            ones, zeros = np.nonzero(cur)[0], np.nonzero(cur == 0)[0]
            temp = 0.01 * cur_cost * (1 - it / iterations)
            for _ in range(24):  # sample a batch of candidate swaps, take the best
                i, j = rng.choice(ones), rng.choice(zeros)
                cur[i], cur[j] = 0, 1
                c = _cost(cur, target, power)
                cur[i], cur[j] = 1, 0
                if c < cur_cost or (temp > 0 and rng.random() < np.exp(-(c - cur_cost) / temp)):
                    cur[i], cur[j] = 0, 1
                    cur_cost = c
                    break
        nl = (len(cur) - int(np.abs(walsh_spectrum(cur)).max())) // 2
        if nl > best_nl:
            best, best_nl = cur.copy(), nl
    assert best is not None
    return best


def all_affine_distance_ok(tt: np.ndarray) -> bool:
    """Sanity helper: nonlinearity never exceeds the covering radius bound."""
    n = len(tt).bit_length() - 1
    w = int(np.abs(walsh_spectrum(tt)).max())
    return w >= (1 << (n // 2))  # Parseval: max|W| >= 2^(n/2)


def count_functions_with_degree(n: int, d: int) -> int:
    """Number of monomials of degree <= d (dimension of Reed-Muller code RM(d, n))."""
    return sum(len(list(combinations(range(n), k))) for k in range(d + 1))
