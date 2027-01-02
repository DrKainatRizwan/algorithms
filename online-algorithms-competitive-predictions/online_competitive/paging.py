"""Paging with and without predictions.

The cache holds ``k`` pages; each request to an absent page is a *fault*.  All
policies share one driver and differ only in the eviction decision.  Predictions
are estimates of the next time the requested page will be requested again.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np


def next_arrivals(requests: Sequence[int]) -> list[int]:
    """For each position, the index of the next request of the same page (or n)."""
    n = len(requests)
    nxt = [n] * n
    last: dict[int, int] = {}
    for t in range(n - 1, -1, -1):
        nxt[t] = last.get(requests[t], n)
        last[requests[t]] = t
    return nxt


def noisy_predictions(
    requests: Sequence[int], sigma: float, rng: np.random.Generator
) -> list[float]:
    """True next-arrival times perturbed by multiplicative log-normal noise."""
    out = []
    for t, nxt in enumerate(next_arrivals(requests)):
        gap = (nxt - t) * float(np.exp(sigma * rng.standard_normal()))
        out.append(t + gap)
    return out


class Policy(Protocol):
    """An online eviction policy over a cache of ``k`` pages."""

    cache: set[int]
    faults: int

    def request(self, t: int, page: int) -> bool:
        """Serve one request and report whether it faulted."""


class _Base:
    def __init__(self, k: int) -> None:
        if k < 1:
            raise ValueError("cache size must be positive")
        self.k = k
        self.cache: set[int] = set()
        self.faults = 0

    def request(self, t: int, page: int) -> bool:
        """Serve request ``t`` for ``page``; return ``True`` on a fault."""
        fault = page not in self.cache
        if fault:
            self.faults += 1
            if len(self.cache) >= self.k:
                self.cache.remove(self._victim(t, page))
            self.cache.add(page)
        self._touch(t, page, fault)
        return fault

    def _victim(self, t: int, page: int) -> int:
        raise NotImplementedError

    def _touch(self, t: int, page: int, fault: bool) -> None:
        pass


class LRU(_Base):
    """Evict the least recently used page (k-competitive)."""

    def __init__(self, k: int) -> None:
        super().__init__(k)
        self.used: dict[int, int] = {}

    def _victim(self, t: int, page: int) -> int:
        return min(self.cache, key=self.used.__getitem__)

    def _touch(self, t: int, page: int, fault: bool) -> None:
        self.used[page] = t


class FIFO(LRU):
    """Evict the page that has been resident longest."""

    def _touch(self, t: int, page: int, fault: bool) -> None:
        if fault:
            self.used[page] = t


class Marker(_Base):
    """Randomised marking: evict a uniformly random unmarked page.

    Expected competitive ratio at most ``2 H_k`` (Fiat et al., 1991).
    """

    def __init__(self, k: int, rng: np.random.Generator) -> None:
        super().__init__(k)
        self.rng = rng
        self.marked: set[int] = set()

    def _unmarked(self) -> list[int]:
        pool = sorted(self.cache - self.marked)
        if not pool:  # phase ends
            self._new_phase()
            pool = sorted(self.cache)
        return pool

    def _new_phase(self) -> None:
        self.marked.clear()

    def _victim(self, t: int, page: int) -> int:
        pool = self._unmarked()
        return pool[int(self.rng.integers(len(pool)))]

    def _touch(self, t: int, page: int, fault: bool) -> None:
        self.marked.add(page)


class BlindOracle(_Base):
    """Trust predictions completely: evict the furthest predicted arrival.

    Optimal with perfect predictions, unboundedly bad with wrong ones.
    """

    def __init__(self, k: int, predictions: Sequence[float]) -> None:
        super().__init__(k)
        self.predictions = predictions
        self.estimate: dict[int, float] = {}

    def _victim(self, t: int, page: int) -> int:
        return max(sorted(self.cache), key=self.estimate.__getitem__)

    def _touch(self, t: int, page: int, fault: bool) -> None:
        self.estimate[page] = self.predictions[t]


class PredictiveMarker(Marker):
    """Marking guided by predictions, falling back to chance on long chains.

    Lykouris and Vassilvitskii (2018).  A *clean* page (unused in the previous
    phase) opens an eviction chain; each time an evicted page returns, its chain
    grows.  While a chain is shorter than ``H_k`` the predictor chooses the
    victim, afterwards the choice is random.
    """

    def __init__(
        self, k: int, predictions: Sequence[float], rng: np.random.Generator
    ) -> None:
        super().__init__(k, rng)
        self.predictions = predictions
        self.estimate: dict[int, float] = {}
        self.harmonic = sum(1.0 / i for i in range(1, k + 1))
        self.previous_phase: set[int] = set()
        self.chain_of: dict[int, int] = {}
        self.chains: list[int] = []

    def _new_phase(self) -> None:
        self.previous_phase = set(self.marked)
        self.chain_of.clear()
        self.chains.clear()
        self.marked.clear()

    def _victim(self, t: int, page: int) -> int:
        pool = self._unmarked()
        if page in self.previous_phase and page in self.chain_of:
            chain = self.chain_of.pop(page)
            self.chains[chain] += 1
        else:
            chain = len(self.chains)
            self.chains.append(1)
        if self.chains[chain] <= self.harmonic:
            victim = max(pool, key=self.estimate.__getitem__)
        else:
            victim = pool[int(self.rng.integers(len(pool)))]
        self.chain_of[victim] = chain
        return victim

    def _touch(self, t: int, page: int, fault: bool) -> None:
        self.marked.add(page)
        self.estimate[page] = self.predictions[t]


class FollowTheBetter(_Base):
    """Combine two experts: imitate whichever has faulted less so far.

    The followed expert changes only when it trails by a factor ``1 + gamma``,
    which bounds the number of switches (Blum and Burch, 2000).
    """

    def __init__(self, k: int, first: Policy, second: Policy, gamma: float = 0.1) -> None:
        super().__init__(k)
        self.experts = (first, second)
        self.gamma = gamma
        self.leader = 0

    def request(self, t: int, page: int) -> bool:
        """Advance both shadow experts, then serve the request."""
        for expert in self.experts:
            expert.request(t, page)
        other = 1 - self.leader
        if self.experts[self.leader].faults > (1 + self.gamma) * self.experts[other].faults:
            self.leader = other
        return super().request(t, page)

    def _victim(self, t: int, page: int) -> int:
        # The leader holds k pages including ``page``, so some resident is absent.
        return min(self.cache - self.experts[self.leader].cache)


def run(policy: Policy, requests: Sequence[int]) -> int:
    """Feed a whole request sequence to a policy and return its fault count."""
    for t, page in enumerate(requests):
        policy.request(t, page)
    return policy.faults


def belady(requests: Sequence[int], k: int) -> int:
    """Offline optimal fault count (furthest-in-future eviction)."""
    return run(BlindOracle(k, next_arrivals(requests)), requests)


def zipf_requests(
    n: int, pages: int, exponent: float, rng: np.random.Generator, drift: int = 0
) -> list[int]:
    """Zipf-distributed requests; every ``drift`` steps popularity is reshuffled."""
    probs = np.arange(1, pages + 1, dtype=float) ** -exponent
    probs /= probs.sum()
    labels = rng.permutation(pages)
    out: list[int] = []
    for t in range(n):
        if drift and t and t % drift == 0:
            labels = rng.permutation(pages)
        out.append(int(labels[rng.choice(pages, p=probs)]))
    return out


def cyclic_requests(n: int, k: int) -> list[int]:
    """Cycle over ``k + 1`` pages: the worst case for LRU and FIFO."""
    return [t % (k + 1) for t in range(n)]
