"""The sum-check protocol for sums of products of multilinear polynomials."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

from .field import Field, log2_exact
from .transcript import Transcript, VerificationError

#: A term ``(c, (i, j, ...))`` denotes ``c * T_i * T_j * ...``.
Term = tuple[int, tuple[int, ...]]


@dataclass
class SumcheckProof:
    """Round polynomials, each given by its values at ``0, 1, ..., degree``."""

    rounds: list[list[int]]

    def size_in_elements(self) -> int:
        return sum(len(r) for r in self.rounds)


def hypercube_sum(field: Field, tables: Sequence[Sequence[int]],
                  terms: Sequence[Term]) -> int:
    """Directly evaluate the sum that sum-check proves."""
    total = 0
    for x in range(len(tables[0])):
        for coeff, factors in terms:
            value = coeff
            for i in factors:
                value = value * tables[i][x] % field.p
            total += value
    return total % field.p


def round_polynomial(field: Field, tables: Sequence[Sequence[int]],
                     terms: Sequence[Term], degree: int) -> list[int]:
    """Honest prover message: the sum with the leading variable left free."""
    p, half = field.p, len(tables[0]) // 2
    evals = [0] * (degree + 1)
    for x in range(half):
        values = [t[x] for t in tables]
        steps = [t[x + half] - t[x] for t in tables]
        for point in range(degree + 1):
            for coeff, factors in terms:
                product = coeff
                for i in factors:
                    product = product * values[i] % p
                evals[point] += product
            values = [v + s for v, s in zip(values, steps)]
    return [e % p for e in evals]


def sumcheck_prove(
    field: Field, tables: Sequence[Sequence[int]], terms: Sequence[Term],
    transcript: Transcript,
) -> tuple[SumcheckProof, list[int], list[int]]:
    """Run the linear-time table-folding prover.

    Returns the proof, the challenge point and the value of every table at
    that point.  The claimed sum must already be bound to ``transcript``.
    """
    variables = log2_exact(len(tables[0]))
    if any(len(t) != len(tables[0]) for t in tables):
        raise ValueError("all tables must have the same length")
    degree = max(len(factors) for _, factors in terms)
    current = [list(t) for t in tables]
    rounds, point = [], []
    for _ in range(variables):
        message = round_polynomial(field, current, terms, degree)
        transcript.absorb_ints("round", message)
        r = transcript.challenge(field.p)
        current = [field.fold(t, r) for t in current]
        rounds.append(message)
        point.append(r)
    return SumcheckProof(rounds), point, [t[0] % field.p for t in current]


def sumcheck_verify(
    field: Field, claim: int, proof: SumcheckProof, variables: int,
    degree: int, transcript: Transcript,
) -> tuple[list[int], int]:
    """Check the round messages and reduce ``claim`` to one evaluation.

    The caller must still confirm that the summed polynomial takes the
    returned value at the returned point; without that step nothing is proved.
    """
    if len(proof.rounds) != variables:
        raise VerificationError("wrong number of rounds")
    point: list[int] = []
    for message in proof.rounds:
        if len(message) != degree + 1:
            raise VerificationError("round polynomial has the wrong degree")
        if any(not 0 <= v < field.p for v in message):
            raise VerificationError("non-canonical field element")
        if (message[0] + message[1]) % field.p != claim % field.p:
            raise VerificationError("round polynomial does not match the claim")
        transcript.absorb_ints("round", message)
        r = transcript.challenge(field.p)
        claim = field.interpolate_at(message, r)
        point.append(r)
    return point, claim % field.p


def cheating_prove(
    field: Field, tables: Sequence[Sequence[int]], terms: Sequence[Term],
    false_claim: int, transcript: Transcript, rng: random.Random,
) -> SumcheckProof:
    """The optimal attack on a false claim, used to measure soundness error.

    Each round adds an error polynomial with ``degree`` distinct roots that
    absorbs the discrepancy.  If the challenge hits a root the discrepancy
    vanishes and the prover is honest from then on.
    """
    p = field.p
    degree = max(len(factors) for _, factors in terms)
    current = [list(t) for t in tables]
    claim, rounds = false_claim % p, []
    for _ in range(log2_exact(len(tables[0]))):
        honest = round_polynomial(field, current, terms, degree)
        gap = (claim - honest[0] - honest[1]) % p
        message = honest
        if gap:
            while True:
                roots = rng.sample(range(p), degree)
                delta = []
                for x in range(degree + 1):
                    value = 1
                    for root in roots:
                        value = value * (x - root) % p
                    delta.append(value)
                if (delta[0] + delta[1]) % p:
                    break
            scale = gap * field.inv(delta[0] + delta[1]) % p
            message = [(h + scale * d) % p for h, d in zip(honest, delta)]
        transcript.absorb_ints("round", message)
        r = transcript.challenge(p)
        claim = field.interpolate_at(message, r)
        current = [field.fold(t, r) for t in current]
        rounds.append(message)
    return SumcheckProof(rounds)
