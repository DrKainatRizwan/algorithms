"""ROAST: robust asynchronous signing wrapped around FROST.

The coordinator opens a session as soon as ``t`` signers are idle, and a
signer only becomes idle again after returning a valid share.  A faulty signer
can therefore spoil at most one session, so at most ``n - t + 1`` sessions are
needed whenever ``t`` signers are honest.
"""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from .curve import N
from .frost import (
    FrostSigner, NonceCommitment, SigningContext, aggregate, signing_context, verify_share,
)
from .sharing import KeyPackage


class Behaviour(Enum):
    HONEST = "honest"
    INVALID = "invalid"  # returns a corrupted share
    SILENT = "silent"  # commits, then never answers


@dataclass(frozen=True)
class RoastResult:
    signature: bytes
    sessions: int
    finish_time: float
    signers: tuple[int, ...]
    malicious: frozenset[int]


@dataclass
class _Session:
    context: SigningContext
    shares: dict[int, int]


def run_roast(
    packages: Mapping[int, KeyPackage],
    message: bytes,
    behaviours: Mapping[int, Behaviour] | None = None,
    rng: random.Random | None = None,
) -> RoastResult:
    """Simulate an asynchronous network with exponential message delays.

    Raises ``RuntimeError`` if the network goes quiet without a signature,
    which happens only when fewer than ``t`` signers are honest.
    """
    rng = rng or random.SystemRandom()
    behaviours = behaviours or {}
    first = next(iter(packages.values()))
    signers = {i: FrostSigner(p, rng) for i, p in packages.items()}
    idle: dict[int, NonceCommitment] = {}
    malicious: set[int] = set()
    sessions: list[_Session] = []
    # (arrival time, sequence, signer, session index, share, next commitment)
    queue: list[tuple[float, int, int, int, int, NonceCommitment]] = []
    for seq, (i, signer) in enumerate(signers.items()):
        heapq.heappush(queue, (rng.expovariate(1.0), seq, i, -1, 0, signer.commit()))
    sequence = len(queue)

    while queue:
        now, _, i, index, share, commitment = heapq.heappop(queue)
        if index >= 0:
            session = sessions[index]
            if not verify_share(session.context, i, share, first.verification_shares[i]):
                malicious.add(i)
                continue
            session.shares[i] = share
            if len(session.shares) == first.threshold:
                signature = aggregate(session.context, session.shares, first.verification_shares)
                return RoastResult(
                    signature, len(sessions), now,
                    tuple(sorted(session.shares)), frozenset(malicious),
                )
        idle[i] = commitment
        if len(idle) < first.threshold:
            continue
        chosen = list(idle.values())
        idle.clear()
        context = signing_context(first.group_key, message, chosen)
        sessions.append(_Session(context, {}))
        for com in chosen:
            j = com.identifier
            behaviour = behaviours.get(j, Behaviour.HONEST)
            if behaviour is Behaviour.SILENT:
                continue
            z = signers[j].sign(message, chosen)
            if behaviour is Behaviour.INVALID:
                z = (z + 1) % N
            sequence += 1
            arrival = now + rng.expovariate(1.0)
            heapq.heappush(
                queue, (arrival, sequence, j, len(sessions) - 1, z, signers[j].commit())
            )
    raise RuntimeError("not enough honest signers to finish")
