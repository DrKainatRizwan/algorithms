"""Why the extra machinery exists: attacks on naive Schnorr multi-signing.

``NaiveSigner`` co-signs under a two-party key ``P = X1 + X2`` (or any fixed
aggregate): it sends one nonce ``R1`` and later answers ``s = r + e*x`` for
whatever final nonce and message the peer supplies.
"""

from __future__ import annotations

import random
from typing import Sequence

from .curve import (
    G, INFINITY, N, Point, SYSTEM_RNG, challenge, hash_to_scalar, multi_scalar_mul,
    parity_sign, random_scalar,
)
from .sharing import lagrange_coefficient


class NaiveSigner:
    """Victim of a textbook two-round protocol with concurrent sessions.

    With ``deterministic=True`` the nonce depends only on the key and message,
    a habit that is safe for single signers and fatal for co-signers.
    """

    def __init__(
        self, secret: int, rng: random.Random = SYSTEM_RNG, deterministic: bool = False
    ) -> None:
        self._secret = secret % N
        self.public = self._secret * G
        self._rng = rng
        self._deterministic = deterministic
        self._open: list[int | None] = []

    def open_session(self, message: bytes = b"") -> tuple[int, Point]:
        """Round one: return a session handle and ``R1``."""
        if self._deterministic:
            r = hash_to_scalar("naive/nonce", self._secret.to_bytes(32, "big"), message)
        else:
            r = random_scalar(self._rng)
        self._open.append(r)
        return len(self._open) - 1, r * G

    def respond(self, handle: int, R: Point, joint_key: Point, message: bytes) -> int:
        """Round two: each session answers exactly once."""
        r = self._open[handle]
        if r is None:
            raise ValueError("session already closed")
        self._open[handle] = None
        e = challenge(R, joint_key, message)
        return (parity_sign(R) * r + e * parity_sign(joint_key) * self._secret) % N


def rogue_key(honest: Point, attacker_secret: int) -> Point:
    """Key that turns the plain sum ``honest + rogue`` into the attacker's key."""
    return attacker_secret * G - honest


def recover_from_two_responses(s1: int, e1: int, s2: int, e2: int) -> int:
    """Solve ``s_i = r + e_i*x`` for ``x`` when the nonce ``r`` repeats."""
    if (e1 - e2) % N == 0:
        raise ValueError("challenges must differ")
    return (s1 - s2) * pow(e1 - e2, -1, N) % N


def deterministic_nonce_attack(
    victim: NaiveSigner, joint_key: Point, rng: random.Random = SYSTEM_RNG
) -> int:
    """Extract the victim's key with two sessions over the same message."""
    message = b"routine payment"
    answers: list[tuple[int, int]] = []
    while len(answers) < 2:
        handle, R1 = victim.open_session(message)
        R = R1 + random_scalar(rng) * G
        if not R.has_even_y():
            continue
        e = challenge(R, joint_key, message)
        answers.append((victim.respond(handle, R, joint_key, message), e))
    (s1, e1), (s2, e2) = answers
    x = recover_from_two_responses(s1, e1, s2, e2) * parity_sign(joint_key) % N
    return x


def recover_from_frost_nonce_reuse(
    responses: Sequence[tuple[int, int, int, int]], group_key_sign: int,
    signer_ids: Sequence[int], identifier: int,
) -> int:
    """Recover a FROST share from three responses under one nonce pair.

    Each response is ``(z, g_R, rho, c)`` satisfying
    ``z = g_R*d + g_R*rho*e + c*lambda*g_Y*x``; solve the 3x3 system mod ``N``.
    """
    lam = lagrange_coefficient(signer_ids, identifier)
    rows = [[g, g * rho % N, c * lam * group_key_sign % N, z] for z, g, rho, c in responses]
    for col in range(3):
        pivot = next((r for r in range(col, 3) if rows[r][col] % N), None)
        if pivot is None:
            raise ValueError("responses are linearly dependent")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        inverse = pow(rows[col][col], -1, N)
        rows[col] = [v * inverse % N for v in rows[col]]
        for r in range(3):
            if r != col:
                factor = rows[r][col]
                rows[r] = [(a - factor * b) % N for a, b in zip(rows[r], rows[col])]
    return rows[2][3]


def ros_forgery(
    victim: NaiveSigner,
    peer_secret: int,
    message: bytes,
    rng: random.Random = SYSTEM_RNG,
    sessions: int = 256,
) -> bytes:
    """Forge a joint signature on a message the victim never saw.

    Implements the polynomial-time ROS solver of Benhamouda et al.  With
    ``l`` concurrent sessions, prepare two challenges ``e_i^0, e_i^1`` per
    session and set ``rho_i = 2^i / (e_i^1 - e_i^0)``.  The forged nonce
    ``R* = sum rho_i R1_i`` is fixed *before* choosing which challenge to use,
    so the target challenge can be written in binary across the sessions.
    """
    joint = victim.public + peer_secret * G
    opened: list[tuple[int, Point]] = [victim.open_session() for _ in range(sessions)]
    candidates: list[list[tuple[int, Point, bytes]]] = []
    for i, (_, R1) in enumerate(opened):
        pair: list[tuple[int, Point, bytes]] = []
        cover = f"harmless message {i}".encode()
        R = R1 + random_scalar(rng) * G
        while len(pair) < 2:
            if R.has_even_y():
                pair.append((challenge(R, joint, cover), R, cover))
            R = R + G
        candidates.append(pair)

    rho = [pow(2, i, N) * pow(p[1][0] - p[0][0], -1, N) % N for i, p in enumerate(candidates)]
    R_star = multi_scalar_mul(rho, [R1 for _, R1 in opened])
    offset = 0
    while R_star.is_infinity or not R_star.has_even_y():
        R_star, offset = R_star + G, offset + 1
    e_star = challenge(R_star, joint, message)
    target = (e_star - sum(r * p[0][0] for r, p in zip(rho, candidates))) % N

    s_star = offset
    for i, (handle, _) in enumerate(opened):
        _, R, cover = candidates[i][(target >> i) & 1]
        s_star += rho[i] * victim.respond(handle, R, joint, cover)
    # The peer adds its own share of the forged challenge.
    s_star = (s_star + e_star * parity_sign(joint) * peer_secret) % N
    return R_star.xonly() + s_star.to_bytes(32, "big")


def joint_key(victim_public: Point, peer_secret: int) -> Point:
    """Plain additive two-party key used by the naive protocol."""
    total = victim_public + peer_secret * G
    if total == INFINITY:
        raise ValueError("degenerate joint key")
    return total
