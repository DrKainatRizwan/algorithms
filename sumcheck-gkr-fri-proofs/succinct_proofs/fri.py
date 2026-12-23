"""FRI low-degree testing and the polynomial commitment built on it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .field import Field, log2_exact
from .transcript import MerkleTree, Transcript, VerificationError


@dataclass(frozen=True)
class FriParams:
    """Public parameters: prove ``deg < degree_bound`` over a blown-up coset."""

    field: Field
    degree_bound: int
    blowup: int = 8
    queries: int = 30
    final_bound: int = 4

    def __post_init__(self) -> None:
        log2_exact(self.degree_bound)
        log2_exact(self.blowup)
        log2_exact(self.final_bound)
        if self.blowup < 2 or self.queries < 1:
            raise ValueError("need blowup >= 2 and at least one query")
        if self.final_bound > self.degree_bound:
            raise ValueError("final_bound exceeds degree_bound")

    @property
    def domain_size(self) -> int:
        return self.degree_bound * self.blowup

    @property
    def offset(self) -> int:
        return self.field.generator

    @property
    def rounds(self) -> int:
        # At least one commitment, so queries always have something to open.
        return max(1, log2_exact(self.degree_bound // self.final_bound))

    @property
    def remainder_length(self) -> int:
        return self.degree_bound >> self.rounds


@dataclass
class Opening:
    """One Merkle leaf ``(f(x), f(-x))`` with its authentication path."""

    pair: tuple[int, int]
    path: list[bytes]


@dataclass
class FriProof:
    roots: list[bytes]
    final_coeffs: list[int]
    queries: list[list[Opening]]

    def size_in_bytes(self) -> int:
        total = 32 * len(self.roots) + 8 * len(self.final_coeffs)
        for query in self.queries:
            total += sum(16 + 32 * len(o.path) for o in query)
        return total


def fold_layer(field: Field, values: Sequence[int], offset: int,
               beta: int) -> list[int]:
    """Map ``f(x) = e(x^2) + x o(x^2)`` to ``e + beta * o`` on the squared domain."""
    p, half = field.p, len(values) // 2
    w_inv = field.inv(field.root_of_unity(len(values)))
    x_inv, half_inv = field.inv(offset), field.inv(2)
    out = []
    for i in range(half):
        a, b = values[i], values[i + half]
        out.append((a + b + beta * (a - b) * x_inv) * half_inv % p)
        x_inv = x_inv * w_inv % p
    return out


def _pairs(values: Sequence[int]) -> list[tuple[int, int]]:
    half = len(values) // 2
    return list(zip(values[:half], values[half:]))


def _start(params: FriParams, transcript: Transcript) -> None:
    transcript.absorb_ints("fri", [
        params.field.p, params.degree_bound, params.blowup,
        params.queries, params.final_bound])


def fri_prove(
    params: FriParams, values: Sequence[int], transcript: Transcript,
    fold_source: Sequence[int] | None = None,
) -> tuple[FriProof, list[int]]:
    """Prove that ``values`` is close to a low-degree codeword.

    ``fold_source`` models a dishonest prover who commits to ``values`` but
    folds a different (low-degree) word, the strongest attack against sparse
    corruption.  Returns the proof and the queried indices.
    """
    field = params.field
    if len(values) != params.domain_size:
        raise ValueError("codeword has the wrong length")
    _start(params, transcript)
    layers, trees = [], []
    committed = list(values)
    source = list(values if fold_source is None else fold_source)
    offset = params.offset
    for _ in range(params.rounds):
        tree = MerkleTree(_pairs(committed))
        layers.append(committed)
        trees.append(tree)
        transcript.absorb("root", tree.root)
        beta = transcript.challenge(field.p)
        source = fold_layer(field, source, offset, beta)
        committed = source
        offset = offset * offset % field.p
    final = field.intt(committed, offset)[:params.remainder_length]
    transcript.absorb_ints("final", final)
    indices = [transcript.challenge(params.domain_size // 2)
               for _ in range(params.queries)]
    queries = []
    for index in indices:
        openings = []
        for layer, tree in zip(layers, trees):
            half = len(layer) // 2
            index %= half
            openings.append(Opening((layer[index], layer[index + half]),
                                    tree.path(index)))
        queries.append(openings)
    return FriProof([t.root for t in trees], final, queries), indices


def fri_verify(params: FriParams, proof: FriProof,
               transcript: Transcript) -> list[tuple[int, tuple[int, int]]]:
    """Check fold consistency; return the queried first-layer leaves."""
    field, p = params.field, params.field.p
    if (len(proof.roots) != params.rounds
            or len(proof.final_coeffs) != params.remainder_length
            or len(proof.queries) != params.queries):
        raise VerificationError("proof has the wrong shape")
    _start(params, transcript)
    betas = []
    for root in proof.roots:
        transcript.absorb("root", root)
        betas.append(transcript.challenge(p))
    transcript.absorb_ints("final", proof.final_coeffs)
    first_leaves = []
    half_inv = field.inv(2)
    for openings in proof.queries:
        index = transcript.challenge(params.domain_size // 2)
        if len(openings) != params.rounds:
            raise VerificationError("query has the wrong number of openings")
        size, offset, carried, position = params.domain_size, params.offset, None, 0
        first_leaves.append((index, openings[0].pair))
        for root, beta, opening in zip(proof.roots, betas, openings):
            half = size // 2
            leaf = index % half
            if not MerkleTree.verify(root, half, leaf, opening.pair, opening.path):
                raise VerificationError("bad Merkle path")
            a, b = opening.pair
            if carried is not None and opening.pair[position >= half] != carried:
                raise VerificationError("fold is inconsistent between layers")
            x = offset * pow(field.root_of_unity(size), leaf, p) % p
            carried = (a + b + beta * (a - b) * field.inv(x)) * half_inv % p
            position, index = leaf, leaf
            size, offset = half, offset * offset % p
        y = offset * pow(field.root_of_unity(size), position, p) % p
        if field.poly_eval(proof.final_coeffs, y) != carried:
            raise VerificationError("final polynomial does not match")
    return first_leaves


@dataclass
class EvaluationProof:
    """Proof that a committed polynomial takes a stated value."""

    fri: FriProof
    openings: list[Opening]

    def size_in_bytes(self) -> int:
        return self.fri.size_in_bytes() + sum(16 + 32 * len(o.path)
                                              for o in self.openings)


class PolynomialCommitment:
    """Commit to ``f`` with ``deg f < degree_bound`` and open it at any point.

    To show ``f(z) = y`` the prover runs FRI on ``q(x) (1 + g x)`` where
    ``q = (f - y) / (x - z)`` and ``g`` is random; the second factor tightens
    the bound on ``q`` from ``n`` to ``n - 1``.
    """

    def __init__(self, params: FriParams) -> None:
        self.params = params

    def commit(self, coeffs: Sequence[int]) -> tuple[bytes, tuple]:
        """Return the public root and the prover's private state."""
        params = self.params
        if len(coeffs) > params.degree_bound:
            raise ValueError("polynomial exceeds the degree bound")
        values = params.field.ntt(coeffs, params.domain_size, params.offset)
        tree = MerkleTree(_pairs(values))
        return tree.root, (list(coeffs), values, tree)

    def _check_point(self, z: int) -> None:
        params, p = self.params, self.params.field.p
        if pow(z, params.domain_size, p) == pow(params.offset, params.domain_size, p):
            raise ValueError("evaluation point lies in the commitment domain")

    def _quotient_values(self, indices, fvals, z: int, y: int, g: int) -> list[int]:
        params, field, p = self.params, self.params.field, self.params.field.p
        w = field.root_of_unity(params.domain_size)
        xs = [params.offset * pow(w, i, p) % p for i in indices]
        inverses = field.batch_inverse([(x - z) % p for x in xs])
        return [(f - y) * inv % p * (1 + g * x) % p
                for f, inv, x in zip(fvals, inverses, xs)]

    def _transcript(self, root: bytes, z: int, y: int) -> tuple[Transcript, int]:
        transcript = Transcript("fri-opening")
        transcript.absorb("commitment", root)
        transcript.absorb_ints("claim", [z, y])
        return transcript, transcript.challenge(self.params.field.p)

    def open(self, state: tuple, z: int) -> tuple[int, EvaluationProof]:
        """Evaluate the committed polynomial at ``z`` and prove the result."""
        coeffs, values, tree = state
        z %= self.params.field.p
        self._check_point(z)
        y = self.params.field.poly_eval(coeffs, z)
        transcript, g = self._transcript(tree.root, z, y)
        quotient = self._quotient_values(range(len(values)), values, z, y, g)
        fri, indices = fri_prove(self.params, quotient, transcript)
        half = len(values) // 2
        openings = [Opening((values[i], values[i + half]), tree.path(i))
                    for i in indices]
        return y, EvaluationProof(fri, openings)

    def verify(self, root: bytes, z: int, y: int, proof: EvaluationProof) -> None:
        """Accept or raise."""
        p, half = self.params.field.p, self.params.domain_size // 2
        z %= p
        self._check_point(z)
        transcript, g = self._transcript(root, z, y % p)
        leaves = fri_verify(self.params, proof.fri, transcript)
        if len(proof.openings) != len(leaves):
            raise VerificationError("wrong number of openings")
        for (index, pair), opening in zip(leaves, proof.openings):
            if not MerkleTree.verify(root, half, index, opening.pair, opening.path):
                raise VerificationError("opening does not match the commitment")
            expected = self._quotient_values(
                [index, index + half], opening.pair, z, y % p, g)
            if tuple(expected) != tuple(pair):
                raise VerificationError("quotient inconsistent with commitment")
