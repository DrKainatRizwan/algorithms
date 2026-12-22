"""Maximisation of non-negative submodular functions that need not be monotone."""

from __future__ import annotations

import numpy as np

from .greedy import Result
from .objectives import Objective


def double_greedy(f: Objective, randomized: bool = True, seed: int = 0) -> Result:
    """Unconstrained maximisation by Buchbinder et al.'s double greedy.

    A lower set starts empty, an upper set starts full, and each element is
    either added to the former or removed from the latter.  The deterministic
    rule gives ``1/3``; the randomised rule gives ``1/2`` in expectation, which
    is optimal in the value-oracle model.
    """
    rng = np.random.default_rng(seed)
    start = f.queries
    lower: set[int] = set()
    upper = set(range(f.n))
    low_value, up_value = 0.0, f.value(upper)
    for e in range(f.n):
        with_e = f.value(lower | {e})
        without_e = f.value(upper - {e})
        f.queries += 2
        a, b = with_e - low_value, without_e - up_value
        if randomized:
            pa, pb = max(a, 0.0), max(b, 0.0)
            take = True if pa + pb == 0 else rng.random() < pa / (pa + pb)
        else:
            take = a >= b
        if take:
            lower.add(e)
            low_value = with_e
        else:
            upper.discard(e)
            up_value = without_e
    return Result(sorted(lower), float(low_value), f.queries - start)


def random_greedy(f: Objective, k: int, seed: int = 0) -> Result:
    """Random greedy under ``|S| <= k`` (Buchbinder et al. 2014).

    Each round picks uniformly among the ``k`` largest non-negative gains,
    padded with zero-value dummies.  The expected ratio is ``1/e`` in general
    and stays ``1 - 1/e`` for monotone functions.
    """
    rng = np.random.default_rng(seed)
    start, state = f.queries, f.state()
    for _ in range(k):
        gains = sorted(((state.gain(e), e) for e in range(f.n)
                        if not state.members[e]), reverse=True)
        top = [e for g, e in gains[:k] if g > 0]
        slot = int(rng.integers(k))
        if slot < len(top):
            state.add(top[slot])
    return Result(list(state.selected), float(state.value), f.queries - start)


def local_search(f: Objective, eps: float = 0.01) -> Result:
    """Add/remove local search of Feige, Mirrokni and Vondrak.

    Moves must improve the value by a factor ``1 + eps/n^2``.  The better of
    the local optimum and its complement is a ``1/3 - eps/n`` approximation.
    """
    start = f.queries
    singles = [f.value([e]) for e in range(f.n)]
    f.queries += f.n
    current = {int(np.argmax(singles))}
    value = max(singles)
    factor = 1.0 + eps / f.n**2
    improved = True
    while improved:
        improved = False
        for e in range(f.n):
            candidate = current ^ {e}
            new = f.value(candidate)
            f.queries += 1
            if new > value * factor + 1e-12:
                current, value, improved = candidate, new, True
    complement = set(range(f.n)) - current
    other = f.value(complement)
    f.queries += 1
    if other > value:
        current, value = complement, other
    return Result(sorted(current), float(value), f.queries - start)
