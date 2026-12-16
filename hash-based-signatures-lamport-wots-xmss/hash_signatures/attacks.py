"""Demonstrations of why the one-time and checksum rules matter."""
from __future__ import annotations

from .hashing import bytes_to_bits, message_digest
from .lamport import BITS, LamportKeyPair
from .lamport import verify as lamport_verify
from .wots import Wots, WotsParams, base_w, chain, encode_message


def lamport_known_bits(sigs: list[tuple[bytes, list[bytes]]]) -> dict[tuple[int, int], bytes]:
    """Collect every (bit value, position) secret leaked by observed signatures."""
    known: dict[tuple[int, int], bytes] = {}
    for msg, sig in sigs:
        for i, (b, s) in enumerate(zip(bytes_to_bits(message_digest(msg)), sig)):
            known[(b, i)] = s
    return known


def lamport_forge(known: dict[tuple[int, int], bytes], target: bytes) -> list[bytes] | None:
    """Forge a signature on ``target`` if all required secrets were already leaked."""
    sig = []
    for i, b in enumerate(bytes_to_bits(message_digest(target))):
        if (b, i) not in known:
            return None
        sig.append(known[(b, i)])
    return sig


def lamport_reuse_search(kp: LamportKeyPair, signed: list[bytes], budget: int = 20000,
                         prefix: bytes = b"forged-") -> tuple[bytes, list[bytes]] | None:
    """Search for a new message forgeable from leaked secrets (key reuse attack).

    With ``k`` reused signatures each digest bit is covered with probability
    ``1 - 2**-k``, so the success chance per candidate is ``(1-2**-k)**256`` -
    practical after roughly 8-10 signatures.
    """
    sigs = [(m, kp.sign(m, enforce_one_time=False)) for m in signed]
    known = lamport_known_bits(sigs)
    for n in range(budget):
        cand = prefix + str(n).encode()
        forged = lamport_forge(known, cand)
        if forged is not None and lamport_verify(kp.pk, cand, forged):
            return cand, forged
    return None


def wots_no_checksum_forgery(wots: Wots, message: bytes, params: WotsParams,
                             pub_seed: bytes) -> tuple[list[int], list[bytes]] | None:
    """Without a checksum, anyone can hash a signature chain forward.

    Returns digit vector and signature for a *different* digit vector with every digit
    >= the original; this is valid for a checksum-less scheme.  Returns None if the
    message is already all-maximal digits.
    """
    digits = encode_message(message, params, use_checksum=False)
    sig = wots.sign(message)
    forged_digits = list(digits)
    forged_sig = list(sig)
    for i, d in enumerate(digits):
        if d < params.w - 1:
            forged_digits[i] = d + 1
            forged_sig[i] = chain(sig[i], d, 1, pub_seed, (*wots.addr, i))
            return forged_digits, forged_sig
    return None


def digits_to_message_search(target_digits: list[int], params: WotsParams,
                             limit: int = 200000) -> bytes | None:
    """Brute force a message whose digest digits equal ``target_digits`` (tiny prefixes only)."""
    k = len(target_digits)
    for n in range(limit):
        m = str(n).encode()
        if base_w(message_digest(m), params.w, params.len1)[:k] == target_digits[:k]:
            return m
    return None


def lamport_bits_covered(sigs: int) -> float:
    """Expected fraction of digest-bit secrets exposed after ``sigs`` signatures."""
    return 1.0 - 2.0 ** (-sigs)


def lamport_forgery_probability(sigs: int) -> float:
    """Chance a random message is forgeable after ``sigs`` reused signatures."""
    return lamport_bits_covered(sigs) ** BITS


def wots_verify_digits(public_key: bytes, digits: list[int], signature: list[bytes],
                       pub_seed: bytes, addr: tuple[int, ...], params: WotsParams) -> bool:
    """Verify a signature directly against a digit vector (checksum-less scheme)."""
    from .hashing import sha256
    ends = [chain(s, d, params.w - 1 - d, pub_seed, (*addr, i))
            for i, (s, d) in enumerate(zip(signature, digits))]
    return sha256(*ends) == public_key
