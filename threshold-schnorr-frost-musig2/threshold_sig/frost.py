"""FROST: flexible round-optimised Schnorr threshold signatures.

Round one publishes a pair of nonce commitments ``(D_i, E_i)`` and may be
precomputed.  Round two returns a signature share.  The binding factor
``rho_i`` ties each signer's effective nonce ``D_i + rho_i*E_i`` to the message
and to the whole commitment list, which defeats concurrent-session forgeries.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Mapping, Sequence

from .curve import (
    G, INFINITY, N, Point, SYSTEM_RNG, challenge, hash_to_scalar, parity_sign, random_scalar,
)
from .sharing import KeyPackage, lagrange_coefficient


class CheatingSigner(ValueError):
    """Raised with the identifiers of signers whose shares do not verify."""

    def __init__(self, culprits: Sequence[int]) -> None:
        super().__init__(f"invalid signature share from {list(culprits)}")
        self.culprits = list(culprits)


@dataclass(frozen=True)
class NonceCommitment:
    """Public output of round one."""

    identifier: int
    D: Point
    E: Point


@dataclass(frozen=True)
class SigningContext:
    """Values that signers and the coordinator derive identically."""

    message: bytes
    group_key: Point
    commitments: Mapping[int, NonceCommitment]
    binding: Mapping[int, int]
    R: Point
    c: int


def signing_context(
    group_key: Point, message: bytes, commitments: Sequence[NonceCommitment]
) -> SigningContext:
    """Derive binding factors, the group commitment and the challenge."""
    table = {c.identifier: c for c in sorted(commitments, key=lambda c: c.identifier)}
    if len(table) != len(commitments):
        raise ValueError("duplicate signer in commitment list")
    encoded = b"".join(
        i.to_bytes(4, "big") + c.D.encode() + c.E.encode() for i, c in table.items()
    )
    prefix = group_key.encode() + hashlib.sha256(message).digest()
    prefix += hashlib.sha256(encoded).digest()
    binding = {i: hash_to_scalar("frost/rho", prefix, i.to_bytes(4, "big")) for i in table}
    R = INFINITY
    for i, c in table.items():
        R = R + c.D + binding[i] * c.E
    if R.is_infinity:
        raise ValueError("degenerate group commitment")
    return SigningContext(message, group_key, table, binding, R, challenge(R, group_key, message))


class FrostSigner:
    """A participant that never uses a nonce pair twice."""

    def __init__(self, package: KeyPackage, rng: random.Random = SYSTEM_RNG) -> None:
        self.package = package
        self._rng = rng
        self._nonces: dict[bytes, tuple[int, int]] = {}

    @property
    def identifier(self) -> int:
        return self.package.identifier

    def commit(self) -> NonceCommitment:
        """Round one: create and remember a fresh nonce pair."""
        d, e = random_scalar(self._rng), random_scalar(self._rng)
        commitment = NonceCommitment(self.identifier, d * G, e * G)
        self._nonces[commitment.D.encode() + commitment.E.encode()] = (d, e)
        return commitment

    def sign(self, message: bytes, commitments: Sequence[NonceCommitment]) -> int:
        """Round two: consume the matching nonce and return ``z_i``."""
        if len(commitments) < self.package.threshold:
            raise ValueError("fewer than t signers")
        context = signing_context(self.package.group_key, message, commitments)
        mine = context.commitments.get(self.identifier)
        if mine is None:
            raise ValueError("signer is not part of this session")
        nonce = self._nonces.pop(mine.D.encode() + mine.E.encode(), None)
        if nonce is None:
            raise ValueError("unknown or already used nonce")
        d, e = nonce
        g_R, g_Y = parity_sign(context.R), parity_sign(context.group_key)
        lam = lagrange_coefficient(context.commitments, self.identifier)
        rho = context.binding[self.identifier]
        return (g_R * (d + rho * e) + context.c * lam * g_Y * self.package.secret_share) % N


def verify_share(context: SigningContext, identifier: int, z: int, verification: Point) -> bool:
    """Check ``z_i*G`` against the signer's commitment and public share."""
    com = context.commitments[identifier]
    lam = lagrange_coefficient(context.commitments, identifier)
    expected_nonce = parity_sign(context.R) * (com.D + context.binding[identifier] * com.E)
    weight = context.c * lam * parity_sign(context.group_key)
    return z * G == expected_nonce + weight * verification


def aggregate(
    context: SigningContext,
    shares: Mapping[int, int],
    verification_shares: Mapping[int, Point],
) -> bytes:
    """Combine shares into a BIP-340 signature, naming cheaters on failure."""
    if set(shares) != set(context.commitments):
        raise ValueError("shares do not match the signer set")
    s = sum(shares.values()) % N
    if s * G != parity_sign(context.R) * context.R + context.c * (
        parity_sign(context.group_key) * context.group_key
    ):
        culprits = [
            i for i, z in shares.items()
            if not verify_share(context, i, z, verification_shares[i])
        ]
        raise CheatingSigner(culprits)
    return context.R.xonly() + s.to_bytes(32, "big")


def sign_with_quorum(
    packages: Mapping[int, KeyPackage],
    quorum: Sequence[int],
    message: bytes,
    rng: random.Random = SYSTEM_RNG,
) -> bytes:
    """Run both rounds locally for the listed participants."""
    signers = [FrostSigner(packages[i], rng) for i in quorum]
    commitments = [s.commit() for s in signers]
    shares = {s.identifier: s.sign(message, commitments) for s in signers}
    first = packages[quorum[0]]
    context = signing_context(first.group_key, message, commitments)
    return aggregate(context, shares, first.verification_shares)
