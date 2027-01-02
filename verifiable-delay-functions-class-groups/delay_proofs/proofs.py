"""Delay function evaluation with Wesolowski and Pietrzak proofs.

The delay function is ``y = x^(2^T)``.  Both proof systems are made
non-interactive with the Fiat-Shamir heuristic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Sequence, TypeVar

from . import numtheory as nt
from .groups import Group

E = TypeVar("E")

CHALLENGE_BITS = 128


@dataclass(frozen=True)
class WesolowskiProof(Generic[E]):
    """A single group element ``pi = x^(floor(2^T / l))``."""

    pi: E


@dataclass(frozen=True)
class PietrzakProof(Generic[E]):
    """One midpoint element per halving round."""

    midpoints: tuple[E, ...]


def evaluate(
    group: Group[E], x: E, delay: int, interval: int = 0
) -> tuple[E, dict[int, E]]:
    """Compute ``x^(2^delay)``, saving ``x^(2^i)`` for multiples of ``interval``."""
    if delay < 0:
        raise ValueError("delay must be non-negative")
    checkpoints = {0: x}
    y = x
    for i in range(1, delay + 1):
        y = group.square(y)
        if interval and i % interval == 0:
            checkpoints[i] = y
    return y, checkpoints


def wesolowski_challenge(group: Group[E], x: E, y: E, delay: int) -> int:
    """Prime challenge bound to the whole statement."""
    return nt.hash_to_prime(
        b"wesolowski",
        group.describe(),
        group.encode(x),
        group.encode(y),
        nt.int_to_bytes(delay),
        bits=CHALLENGE_BITS,
    )


def quotient_power(group: Group[E], x: E, delay: int, prime: int) -> E:
    """``x^(2^delay // prime)`` by long division, without forming the quotient."""
    pi, remainder = group.identity, 1
    for _ in range(delay):
        bit, remainder = divmod(2 * remainder, prime)
        pi = group.square(pi)
        if bit:
            pi = group.mul(pi, x)
    return pi


def quotient_power_windowed(
    group: Group[E], checkpoints: dict[int, E], delay: int, prime: int, kappa: int, gamma: int
) -> E:
    """Wesolowski's bucketed prover using every ``kappa * gamma``-th power.

    With the quotient written in base ``2^kappa`` the cost is about
    ``delay / kappa + gamma * 2^(kappa + 1)`` group operations.
    """
    step = kappa * gamma
    digits = []
    for i in range((delay + kappa - 1) // kappa):
        tail = delay - kappa * (i + 1)
        if tail >= 0:
            digits.append((pow(2, tail, prime) << kappa) // prime)
        else:
            digits.append((1 << (delay - kappa * i)) // prime)
    pi = group.identity
    for r in range(gamma - 1, -1, -1):
        pi = group.repeated_square(pi, kappa)
        buckets = [group.identity] * (1 << kappa)
        for j, i in enumerate(range(r, len(digits), gamma)):
            d = digits[i]
            if d:
                buckets[d] = group.mul(buckets[d], checkpoints[j * step])
        # Suffix products give prod_d buckets[d]^d with 2^(kappa+1) operations.
        running, total = group.identity, group.identity
        for d in range((1 << kappa) - 1, 0, -1):
            running = group.mul(running, buckets[d])
            total = group.mul(total, running)
        pi = group.mul(pi, total)
    return pi


def wesolowski_prove(
    group: Group[E], x: E, delay: int, kappa: int = 0, gamma: int = 1
) -> tuple[E, WesolowskiProof[E]]:
    """Evaluate and prove.  ``kappa > 0`` selects the checkpointed prover."""
    if kappa < 0 or gamma < 1:
        raise ValueError("kappa must be >= 0 and gamma >= 1")
    y, checkpoints = evaluate(group, x, delay, kappa * gamma)
    prime = wesolowski_challenge(group, x, y, delay)
    if kappa:
        pi = quotient_power_windowed(group, checkpoints, delay, prime, kappa, gamma)
    else:
        pi = quotient_power(group, x, delay, prime)
    return y, WesolowskiProof(pi)


def wesolowski_verify(
    group: Group[E], x: E, y: E, delay: int, proof: WesolowskiProof[E]
) -> bool:
    """Check ``pi^l * x^(2^T mod l) == y`` using ``O(log l)`` operations."""
    if delay < 0 or not all(group.contains(v) for v in (x, y, proof.pi)):
        return False
    prime = wesolowski_challenge(group, x, y, delay)
    lhs = group.mul(group.power(proof.pi, prime), group.power(x, pow(2, delay, prime)))
    return lhs == y


def pietrzak_challenge(group: Group[E], x: E, y: E, delay: int, mid: E) -> int:
    """Round challenge bound to the current claim and midpoint."""
    return nt.hash_to_int(
        b"pietrzak",
        group.describe(),
        group.encode(x),
        group.encode(y),
        nt.int_to_bytes(delay),
        group.encode(mid),
        bits=CHALLENGE_BITS,
    )


def pietrzak_fold(group: Group[E], x: E, y: E, delay: int, mid: E) -> tuple[E, E]:
    """Merge the two half-length claims into one random linear combination."""
    r = pietrzak_challenge(group, x, y, delay, mid)
    return group.mul(group.power(x, r), mid), group.mul(group.power(mid, r), y)


def pietrzak_prove(
    group: Group[E], x: E, delay: int, cached_rounds: int = 0
) -> tuple[E, PietrzakProof[E]]:
    """Evaluate and prove by recursive halving.

    ``cached_rounds`` midpoints are assembled from stored checkpoints rather
    than recomputed.  This needs ``2^cached_rounds`` to divide ``delay``.
    """
    if cached_rounds < 0 or (cached_rounds and (delay <= 0 or delay % (1 << cached_rounds))):
        raise ValueError("delay must be divisible by 2^cached_rounds")
    interval = delay >> cached_rounds if cached_rounds else 0
    y, checkpoints = evaluate(group, x, delay, interval)
    midpoints: list[E] = []
    cx, cy, t = x, y, delay
    # The current base is prod x^(2^offset * e) over these (offset, e) pairs.
    terms = [(0, 1)]
    while t > 1:
        if t % 2:
            cx, t = group.square(cx), t - 1
        half = t // 2
        if len(midpoints) < cached_rounds:
            mid = group.identity
            for offset, e in terms:
                mid = group.mul(mid, group.power(checkpoints[offset + half], e))
            r = pietrzak_challenge(group, cx, cy, t, mid)
            terms = [(o, e * r) for o, e in terms] + [(o + half, e) for o, e in terms]
        else:
            mid = group.repeated_square(cx, half)
        midpoints.append(mid)
        cx, cy = pietrzak_fold(group, cx, cy, t, mid)
        t = half
    return y, PietrzakProof(tuple(midpoints))


def pietrzak_rounds(delay: int) -> int:
    """Number of halving rounds for a given delay."""
    return max(delay.bit_length() - 1, 0)


def pietrzak_verify(
    group: Group[E], x: E, y: E, delay: int, proof: PietrzakProof[E]
) -> bool:
    """Replay the folding and check the final claim with at most one squaring."""
    if delay < 0 or len(proof.midpoints) != pietrzak_rounds(delay):
        return False
    if not all(group.contains(v) for v in (x, y, *proof.midpoints)):
        return False
    t = delay
    for mid in proof.midpoints:
        if t % 2:
            x, t = group.square(x), t - 1
        x, y = pietrzak_fold(group, x, y, t, mid)
        t //= 2
    return group.repeated_square(x, t) == y


def _combine(
    group: Group[E], xs: Sequence[E], ys: Sequence[E], delay: int
) -> tuple[E, E]:
    """Random linear combination of many statements with the same delay."""
    transcript = [group.describe(), nt.int_to_bytes(delay)]
    transcript += [group.encode(v) for v in (*xs, *ys)]
    x_all, y_all = group.identity, group.identity
    for i, (x, y) in enumerate(zip(xs, ys)):
        alpha = nt.hash_to_int(b"aggregate", *transcript, nt.int_to_bytes(i), bits=CHALLENGE_BITS)
        x_all = group.mul(x_all, group.power(x, alpha))
        y_all = group.mul(y_all, group.power(y, alpha))
    return x_all, y_all


def aggregate_prove(
    group: Group[E], xs: Sequence[E], ys: Sequence[E], delay: int
) -> WesolowskiProof[E]:
    """One constant-size proof for all ``y_i = x_i^(2^delay)``."""
    if len(xs) != len(ys) or not xs:
        raise ValueError("need equally many, non-zero inputs and outputs")
    x_all, y_all = _combine(group, xs, ys, delay)
    prime = wesolowski_challenge(group, x_all, y_all, delay)
    return WesolowskiProof(quotient_power(group, x_all, delay, prime))


def aggregate_verify(
    group: Group[E], xs: Sequence[E], ys: Sequence[E], delay: int, proof: WesolowskiProof[E]
) -> bool:
    """Verify an aggregated proof."""
    if len(xs) != len(ys) or not xs:
        return False
    if not all(group.contains(v) for v in (*xs, *ys)):
        return False
    x_all, y_all = _combine(group, xs, ys, delay)
    return wesolowski_verify(group, x_all, y_all, delay, proof)
