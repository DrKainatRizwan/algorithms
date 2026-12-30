"""MuSig2: two-round n-of-n multi-signatures with key aggregation.

Each key is weighted by ``a_i = H(L, X_i)``, where ``L`` is the whole key list,
so no participant can choose a key that cancels the others.  Two nonces per
signer, combined with a hash-derived coefficient ``b``, make the first round
independent of the message.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

from .curve import (
    G, INFINITY, N, Point, SYSTEM_RNG, challenge, hash_to_scalar, parity_sign, random_scalar,
)

Nonce = tuple[Point, Point]


class KeyAggContext:
    """Aggregate key and per-signer coefficients for a set of public keys."""

    def __init__(self, keys: Sequence[Point]) -> None:
        if not keys or any(k.is_infinity for k in keys):
            raise ValueError("invalid key list")
        self.keys = sorted(keys, key=Point.encode)
        listing = b"".join(k.encode() for k in self.keys)
        self._coefficients = {
            k.encode(): hash_to_scalar("musig/coef", listing, k.encode()) for k in self.keys
        }
        total = INFINITY
        for k in self.keys:
            total = total + self.coefficient(k) * k
        self.aggregate_key = total

    def coefficient(self, key: Point) -> int:
        """The weight ``a_i`` of a member key."""
        try:
            return self._coefficients[key.encode()]
        except KeyError:
            raise ValueError("key is not a member of this group") from None


@dataclass(frozen=True)
class Session:
    """Public values of one signing session."""

    b: int
    R: Point
    c: int


def aggregate_nonces(nonces: Sequence[Nonce]) -> Nonce:
    """Component-wise sum; an untrusted aggregator may compute this."""
    first = second = INFINITY
    for r1, r2 in nonces:
        first, second = first + r1, second + r2
    return first, second


def session_values(keyagg: KeyAggContext, aggnonce: Nonce, message: bytes) -> Session:
    """Derive the nonce coefficient, final nonce and challenge."""
    r1, r2 = aggnonce
    b = hash_to_scalar(
        "musig/noncecoef", r1.encode(), r2.encode(), keyagg.aggregate_key.xonly(), message
    )
    R = r1 + b * r2
    if R.is_infinity:
        R = G
    return Session(b, R, challenge(R, keyagg.aggregate_key, message))


class MuSigSigner:
    """One co-signer with a single-use nonce store."""

    def __init__(self, secret: int, rng: random.Random = SYSTEM_RNG) -> None:
        self._secret = secret % N
        self.public = self._secret * G
        self._rng = rng
        self._nonces: dict[bytes, tuple[int, int]] = {}

    def commit(self) -> Nonce:
        """Round one: publish two fresh nonce points."""
        k1, k2 = random_scalar(self._rng), random_scalar(self._rng)
        public = (k1 * G, k2 * G)
        self._nonces[public[0].encode()] = (k1, k2)
        return public

    def sign(
        self, keyagg: KeyAggContext, nonce: Nonce, aggnonce: Nonce, message: bytes
    ) -> int:
        """Round two: partial signature for the announced nonce."""
        secret_nonce = self._nonces.pop(nonce[0].encode(), None)
        if secret_nonce is None:
            raise ValueError("unknown or already used nonce")
        k1, k2 = secret_nonce
        session = session_values(keyagg, aggnonce, message)
        k = parity_sign(session.R) * (k1 + session.b * k2)
        d = parity_sign(keyagg.aggregate_key) * self._secret
        return (k + session.c * keyagg.coefficient(self.public) * d) % N


def verify_partial(
    keyagg: KeyAggContext, session: Session, public: Point, nonce: Nonce, s: int
) -> bool:
    """Identify which co-signer produced a bad partial signature."""
    expected = parity_sign(session.R) * (nonce[0] + session.b * nonce[1])
    weight = session.c * keyagg.coefficient(public) * parity_sign(keyagg.aggregate_key)
    return s * G == expected + weight * public


def combine(session: Session, partials: Sequence[int]) -> bytes:
    """Sum the partial signatures into a BIP-340 signature."""
    return session.R.xonly() + (sum(partials) % N).to_bytes(32, "big")


def sign_all(
    signers: Sequence[MuSigSigner], message: bytes
) -> tuple[bytes, bytes]:
    """Run the protocol locally; returns ``(aggregate_xonly_key, signature)``."""
    keyagg = KeyAggContext([s.public for s in signers])
    nonces = [s.commit() for s in signers]
    aggnonce = aggregate_nonces(nonces)
    partials = [s.sign(keyagg, n, aggnonce, message) for s, n in zip(signers, nonces)]
    signature = combine(session_values(keyagg, aggnonce, message), partials)
    return keyagg.aggregate_key.xonly(), signature
