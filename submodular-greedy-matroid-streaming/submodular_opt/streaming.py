"""Single-pass and two-round algorithms for data that does not fit one scan."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .greedy import Result
from .objectives import Objective, State


def sieve_streaming(f: Objective, k: int, stream: Iterable[int] | None = None,
                    eps: float = 0.1) -> tuple[Result, int]:
    """Sieve-Streaming of Badanidiyuru et al. (``1/2 - eps``, one pass).

    The unknown optimum is guessed on a geometric grid.  The sieve for guess
    ``v`` keeps an element if its gain is at least ``(v/2 - f(S)) / (k - |S|)``.
    Only guesses in ``[m, 2km]`` are alive, ``m`` being the largest singleton
    seen so far.

    Returns the best sieve and the peak number of stored element references.
    """
    if eps <= 0:
        raise ValueError("eps must be positive")
    start = f.queries
    empty = f.state()
    sieves: dict[int, State] = {}
    largest = 0.0
    peak = 0
    base = np.log1p(eps)
    best: tuple[float, list[int]] = (0.0, [])
    for e in range(f.n) if stream is None else stream:
        single = empty.gain(e)
        if single > best[0]:
            best = (single, [int(e)])
        largest = max(largest, single)
        if largest <= 0:
            continue
        lo = int(np.ceil(np.log(largest) / base - 1e-9))
        hi = int(np.floor(np.log(2 * k * largest) / base + 1e-9))
        sieves = {i: s for i, s in sieves.items() if i >= lo}
        for i in range(lo, hi + 1):
            state = sieves.get(i)
            if state is None:
                state = sieves[i] = f.state()
            size = len(state.selected)
            if size >= k or state.members[e]:
                continue
            need = ((1 + eps) ** i / 2 - state.value) / (k - size)
            gain = state.gain(e)
            if gain >= need and gain > 0:
                state.add(e)
                if state.value > best[0]:
                    best = (float(state.value), list(state.selected))
        peak = max(peak, sum(len(s.selected) for s in sieves.values()))
    return Result(best[1], float(best[0]), f.queries - start), peak


def _greedy_on(f: Objective, pool: list[int], k: int) -> State:
    state = f.state()
    while len(state.selected) < k:
        gains = [(state.gain(e), -e) for e in pool if not state.members[e]]
        if not gains or max(gains)[0] <= 1e-12:
            break
        state.add(-max(gains)[1])
    return state


def greedi(f: Objective, k: int, machines: int, seed: int = 0) -> Result:
    """Two-round distributed greedy (GreeDi, Mirzasoleiman et al. 2013).

    The ground set is split at random, each machine runs greedy on its share,
    and a final greedy runs on the union of the local solutions.  The better of
    the final set and the best local set is returned.  Machines are simulated
    sequentially.
    """
    if machines < 1:
        raise ValueError("machines must be positive")
    rng = np.random.default_rng(seed)
    start = f.queries
    parts = np.array_split(rng.permutation(f.n), machines)
    local = [_greedy_on(f, [int(e) for e in part], k) for part in parts]
    union = sorted({e for s in local for e in s.selected})
    winner = max([_greedy_on(f, union, k), *local], key=lambda s: s.value)
    return Result(list(winner.selected), float(winner.value), f.queries - start)
