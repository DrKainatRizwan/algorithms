"""Secret sharing, distributed key generation and share maintenance.

Participant identifiers are the non-zero evaluation points ``1..n``.  Any
``t`` shares of a degree ``t-1`` polynomial determine the secret ``f(0)``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from .curve import G, INFINITY, N, Point, SYSTEM_RNG, hash_to_scalar, random_scalar


@dataclass(frozen=True)
class KeyPackage:
    """What one participant holds after key generation."""

    identifier: int
    threshold: int
    secret_share: int
    group_key: Point
    verification_shares: Mapping[int, Point]


def evaluate(coefficients: Sequence[int], x: int) -> int:
    """Horner evaluation modulo the group order."""
    acc = 0
    for c in reversed(coefficients):
        acc = (acc * x + c) % N
    return acc


def lagrange_coefficient(identifiers: Iterable[int], i: int, at: int = 0) -> int:
    """Weight of share ``i`` when interpolating ``f(at)`` from ``identifiers``."""
    ids = list(identifiers)
    if len(set(ids)) != len(ids) or i not in ids:
        raise ValueError("identifiers must be distinct and contain i")
    num = den = 1
    for j in ids:
        if j != i:
            num = num * (at - j) % N
            den = den * (i - j) % N
    return num * pow(den, -1, N) % N


def reconstruct(shares: Mapping[int, int]) -> int:
    """Recover ``f(0)`` from at least ``t`` shares."""
    return sum(lagrange_coefficient(shares, i) * s for i, s in shares.items()) % N


def commit(coefficients: Sequence[int]) -> list[Point]:
    """Feldman commitment ``a_k * G`` to every coefficient."""
    return [a * G for a in coefficients]


def commitment_eval(commitments: Sequence[Point], x: int) -> Point:
    """Compute ``f(x) * G`` from a Feldman commitment."""
    acc = INFINITY
    for c in reversed(commitments):
        acc = x * acc + c
    return acc


def _check_parameters(t: int, n: int) -> None:
    if not 1 <= t <= n:
        raise ValueError("need 1 <= t <= n")


def _packages(t: int, shares: Mapping[int, int], group_key: Point) -> dict[int, KeyPackage]:
    public = {i: s * G for i, s in shares.items()}
    return {i: KeyPackage(i, t, s, group_key, public) for i, s in shares.items()}


def trusted_dealer(
    t: int, n: int, rng: random.Random = SYSTEM_RNG, secret: int | None = None
) -> dict[int, KeyPackage]:
    """Split a key held by a single dealer."""
    _check_parameters(t, n)
    coefficients = [secret if secret is not None else random_scalar(rng)]
    coefficients += [random_scalar(rng) for _ in range(t - 1)]
    shares = {i: evaluate(coefficients, i) for i in range(1, n + 1)}
    return _packages(t, shares, coefficients[0] * G)


@dataclass(frozen=True)
class DealerMessage:
    """Round-one broadcast plus the private shares of one DKG dealer."""

    dealer: int
    commitments: list[Point]
    proof: tuple[Point, int]
    shares: dict[int, int]


def _pop_challenge(dealer: int, public: Point, R: Point) -> int:
    return hash_to_scalar("dkg/pop", dealer.to_bytes(4, "big"), public.encode(), R.encode())


def deal(dealer: int, t: int, n: int, rng: random.Random = SYSTEM_RNG) -> DealerMessage:
    """Sample a polynomial, commit to it and prove knowledge of ``a_0``."""
    _check_parameters(t, n)
    coefficients = [random_scalar(rng) for _ in range(t)]
    commitments = commit(coefficients)
    k = random_scalar(rng)
    R = k * G
    z = (k + _pop_challenge(dealer, commitments[0], R) * coefficients[0]) % N
    shares = {j: evaluate(coefficients, j) for j in range(1, n + 1)}
    return DealerMessage(dealer, commitments, (R, z), shares)


def verify_dealer(message: DealerMessage, t: int, n: int) -> bool:
    """Check the degree, proof of possession and every private share.

    In a networked deployment each recipient checks its own share and raises
    a complaint; here all complaints are resolved in one place.
    """
    if len(message.commitments) != t or set(message.shares) != set(range(1, n + 1)):
        return False
    R, z = message.proof
    A0 = message.commitments[0]
    if z * G != R + _pop_challenge(message.dealer, A0, R) * A0:
        return False
    return all(s * G == commitment_eval(message.commitments, j) for j, s in message.shares.items())


def run_dkg(
    t: int,
    n: int,
    rng: random.Random = SYSTEM_RNG,
    messages: Sequence[DealerMessage] | None = None,
) -> tuple[dict[int, KeyPackage], list[int]]:
    """Pedersen DKG with proofs of possession.

    Returns the key packages and the list of disqualified dealers.  No party
    ever learns the group secret.
    """
    _check_parameters(t, n)
    if messages is None:
        messages = [deal(i, t, n, rng) for i in range(1, n + 1)]
    qualified: list[DealerMessage] = []
    disqualified: list[int] = []
    for m in messages:
        if verify_dealer(m, t, n):
            qualified.append(m)
        else:
            disqualified.append(m.dealer)
    if len(qualified) < t:
        raise ValueError("fewer than t qualified dealers")
    shares = {j: sum(m.shares[j] for m in qualified) % N for j in range(1, n + 1)}
    group_key = INFINITY
    for m in qualified:
        group_key = group_key + m.commitments[0]
    return _packages(t, shares, group_key), disqualified


def refresh_shares(
    packages: Mapping[int, KeyPackage], rng: random.Random = SYSTEM_RNG
) -> dict[int, KeyPackage]:
    """Proactively re-randomise all shares without changing the group key.

    Every holder deals a sharing of zero, so shares stolen before the refresh
    cannot be combined with shares stolen after it.
    """
    first = next(iter(packages.values()))
    updated = {i: p.secret_share for i, p in packages.items()}
    for _ in packages:
        poly = [0] + [random_scalar(rng) for _ in range(first.threshold - 1)]
        for i in updated:
            updated[i] = (updated[i] + evaluate(poly, i)) % N
    return _packages(first.threshold, updated, first.group_key)


def repair_share(
    lost: int, helpers: Sequence[KeyPackage], rng: random.Random = SYSTEM_RNG
) -> int:
    """Rebuild the share of ``lost`` without revealing any helper's share.

    Each helper splits its Lagrange-weighted share into random summands, one
    per helper; only the column sums travel to the recovering participant.
    """
    if not helpers or len(helpers) < helpers[0].threshold:
        raise ValueError("need at least t helpers")
    ids = [h.identifier for h in helpers]
    if lost in ids:
        raise ValueError("the lost participant cannot help itself")
    inbox = [0] * len(helpers)
    for h in helpers:
        value = lagrange_coefficient(ids, h.identifier, at=lost) * h.secret_share % N
        parts = [rng.randrange(N) for _ in range(len(helpers) - 1)]
        parts.append((value - sum(parts)) % N)
        inbox = [(a + b) % N for a, b in zip(inbox, parts)]
    return sum(inbox) % N
