"""Randomness beacons: the last-revealer attack and the delay-function fix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np

from . import numtheory as nt
from .groups import Group
from .proofs import WesolowskiProof, wesolowski_prove, wesolowski_verify

E = TypeVar("E")


@dataclass(frozen=True)
class BeaconRound(Generic[E]):
    """Published record of one beacon round."""

    contributions: tuple[bytes, ...]
    output: E
    proof: WesolowskiProof[E]
    randomness: bytes


def run_round(
    group: Group[E], previous: bytes, contributions: list[bytes], delay: int
) -> BeaconRound[E]:
    """Chain the previous value with all contributions and apply the delay."""
    x = group.hash_to_element(nt.hash_bytes(b"beacon", previous, *contributions))
    y, proof = wesolowski_prove(group, x, delay, kappa=4)
    randomness = nt.hash_bytes(b"beacon-out", group.encode(y))
    return BeaconRound(tuple(contributions), y, proof, randomness)


def verify_chain(
    group: Group[E], genesis: bytes, rounds: list[BeaconRound[E]], delay: int
) -> bool:
    """Check every round without redoing any of the delays."""
    previous = genesis
    for item in rounds:
        x = group.hash_to_element(nt.hash_bytes(b"beacon", previous, *item.contributions))
        if not wesolowski_verify(group, x, item.output, delay, item.proof):
            return False
        if item.randomness != nt.hash_bytes(b"beacon-out", group.encode(item.output)):
            return False
        previous = item.randomness
    return True


def last_revealer_bias(
    trials: int, choices: int, adversary_speedup: float, seed: int = 0
) -> float:
    """Fraction of rounds whose output bit the last participant gets as desired.

    The adversary may pick among ``choices`` contributions, but can only tell
    them apart if it finishes evaluating all of them before the deadline.
    ``adversary_speedup`` is the number of delay evaluations it completes in
    that window: ``inf`` models a plain hash beacon.
    """
    if trials <= 0 or choices < 1 or adversary_speedup < 0:
        raise ValueError("invalid simulation parameters")
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(trials):
        prefix = rng.bytes(16)
        bits = [nt.hash_bytes(prefix, bytes([i]))[0] & 1 for i in range(choices)]
        seen = int(min(choices, adversary_speedup))
        wins += 1 if 1 in bits[:seen] else bits[min(seen, choices - 1)]
    return wins / trials
