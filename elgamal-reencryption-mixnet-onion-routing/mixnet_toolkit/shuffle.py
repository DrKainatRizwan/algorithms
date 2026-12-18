"""Re-encryption shuffles with a cut-and-choose (Sako-Kilian style) verifiable proof."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

from .elgamal import Ciphertext, reencrypt
from .groups import Group


def random_permutation(n: int, rng: random.Random) -> list[int]:
    perm = list(range(n))
    rng.shuffle(perm)
    return perm


def invert(perm: Sequence[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


def apply_shuffle(group: Group, h: int, cts: Sequence[Ciphertext], perm: Sequence[int],
                  rands: Sequence[int]) -> list[Ciphertext]:
    """out[i] = ReEnc(cts[perm[i]]; rands[i])."""
    return [reencrypt(group, h, cts[perm[i]], t=rands[i]) for i in range(len(cts))]


@dataclass
class Round:
    middle: list[Ciphertext]
    perm: list[int]   # opens input->middle (bit 0) or middle->output (bit 1)
    rands: list[int]


@dataclass
class ShuffleProof:
    rounds: list[Round]


def _challenge_bits(group: Group, h: int, inp: Sequence[Ciphertext],
                    out: Sequence[Ciphertext], middles: Sequence[Sequence[Ciphertext]]) -> list[int]:
    seed = group.hash_to_exponent(h, tuple(inp), tuple(out), tuple(tuple(m) for m in middles))
    r = random.Random(seed)
    return [r.getrandbits(1) for _ in middles]


def shuffle(group: Group, h: int, cts: Sequence[Ciphertext], rng: random.Random,
            rounds: int = 24, prove: bool = True
            ) -> tuple[list[Ciphertext], ShuffleProof | None]:
    """Shuffle and re-randomise ``cts``; optionally attach a verifiable proof.

    Each round commits to an intermediate shuffle M of the input. The
    Fiat-Shamir challenge bit selects whether to open input->M or M->output.
    A cheating prover survives with probability 2^-rounds.
    """
    n = len(cts)
    pi = random_permutation(n, rng)
    r = [group.random_exponent(rng) for _ in range(n)]
    out = apply_shuffle(group, h, cts, pi, r)
    if not prove:
        return out, None
    secrets, middles = [], []
    for _ in range(rounds):
        sigma = random_permutation(n, rng)
        s = [group.random_exponent(rng) for _ in range(n)]
        middles.append(apply_shuffle(group, h, cts, sigma, s))
        secrets.append((sigma, s))
    bits = _challenge_bits(group, h, cts, out, middles)
    proof_rounds = []
    for bit, mid, (sigma, s) in zip(bits, middles, secrets):
        if bit == 0:
            proof_rounds.append(Round(mid, sigma, s))
        else:
            sinv = invert(sigma)
            tau = [sinv[pi[i]] for i in range(n)]
            t = [(r[i] - s[tau[i]]) % group.q for i in range(n)]
            proof_rounds.append(Round(mid, tau, t))
    return out, ShuffleProof(proof_rounds)


def verify_shuffle(group: Group, h: int, inp: Sequence[Ciphertext],
                   out: Sequence[Ciphertext], proof: ShuffleProof) -> bool:
    """Check every round's opening against its Fiat-Shamir challenge bit."""
    n = len(inp)
    if len(out) != n:
        return False
    middles = [rd.middle for rd in proof.rounds]
    bits = _challenge_bits(group, h, inp, out, middles)
    for bit, rd in zip(bits, proof.rounds):
        if sorted(rd.perm) != list(range(n)) or len(rd.rands) != n or len(rd.middle) != n:
            return False
        source, target = (inp, rd.middle) if bit == 0 else (rd.middle, out)
        if apply_shuffle(group, h, source, rd.perm, rd.rands) != list(target):
            return False
    return True


def mixnet_pipeline(group: Group, h: int, cts: Sequence[Ciphertext], servers: int,
                    rng: random.Random, rounds: int = 16
                    ) -> tuple[list[Ciphertext], list[tuple[list[Ciphertext], list[Ciphertext], ShuffleProof]]]:
    """Run ``servers`` sequential proven shuffles; returns output and the audit transcript."""
    transcript = []
    cur = list(cts)
    for _ in range(servers):
        nxt, proof = shuffle(group, h, cur, rng, rounds=rounds)
        assert proof is not None
        transcript.append((cur, nxt, proof))
        cur = nxt
    return cur, transcript


def verify_transcript(group: Group, h: int, transcript) -> bool:
    return all(verify_shuffle(group, h, i, o, p) for i, o, p in transcript)
