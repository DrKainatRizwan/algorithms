"""Joint-Feldman distributed key generation with complaint handling."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .groups import SchnorrGroup
from .vss import Feldman, reconstruct


@dataclass
class DKGResult:
    qualified: list[int]
    disqualified: list[int]
    shares: dict[int, int]  # participant -> combined secret share
    public_key: int  # g^x
    public_shares: dict[int, int] = field(default_factory=dict)


def run_dkg(
    group: SchnorrGroup,
    t: int,
    n: int,
    rng: random.Random,
    cheaters: dict[int, int] | None = None,
) -> DKGResult:
    """Every participant deals a Feldman VSS of a random secret.

    ``cheaters`` maps dealer id -> recipient id that receives a corrupted share.
    Dealers whose shares fail verification are disqualified; the key is the sum
    of the qualified dealers' secrets, which no single party ever sees.
    """
    cheaters = cheaters or {}
    fv = Feldman(group, t, n)
    deals = {}
    for d in range(1, n + 1):
        deal = fv.deal(group.rand_scalar(rng), rng)
        if d in cheaters:
            r = cheaters[d]
            i, s = deal.shares[r - 1]
            deal.shares[r - 1] = (i, (s + 1) % group.q)
        deals[d] = deal
    disq = sorted(
        d for d, deal in deals.items() if not all(fv.verify_share(s, deal.commitments) for s in deal.shares)
    )
    qual = [d for d in deals if d not in disq]
    shares = {j: sum(deals[d].shares[j - 1][1] for d in qual) % group.q for j in range(1, n + 1)}
    pk = 1
    for d in qual:
        pk = group.mul(pk, deals[d].commitments[0])
    pub = {}
    for j in range(1, n + 1):
        acc = 1
        for d in qual:
            for k, c in enumerate(deals[d].commitments):
                acc = group.mul(acc, pow(c, pow(j, k, group.q), group.p))
        pub[j] = acc
    return DKGResult(qual, disq, shares, pk, pub)


def recover_secret(group: SchnorrGroup, res: DKGResult, ids: list[int]) -> int:
    return reconstruct([(i, res.shares[i]) for i in ids], group.q)
