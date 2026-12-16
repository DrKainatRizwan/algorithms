"""Practical attacks on misused block-cipher modes."""
from __future__ import annotations

import os
import random
from typing import Callable, List, Optional, Tuple

from .aes import AES, BLOCK
from .modes import blocks, cbc_encrypt, pkcs7_pad, xor_bytes

ValidFn = Callable[[bytes, bytes], bool]


# ------------------------------------------------ CBC padding oracle (Vaudenay)

def recover_intermediate(valid: ValidFn, block: bytes, rng: Optional[random.Random] = None) -> bytes:
    """Recover D_K(block) using only a padding-validity oracle.

    ``valid(iv, ct)`` must report whether decrypting the single block ``ct``
    with chaining value ``iv`` yields valid PKCS#7 padding.
    Worst case 256 queries per byte; about 128 on average.
    """
    rng = rng or random.Random(0)
    inter = [0] * BLOCK
    for pos in range(BLOCK - 1, -1, -1):
        pad = BLOCK - pos
        forged = bytearray(rng.randrange(256) for _ in range(BLOCK))
        for j in range(pos + 1, BLOCK):
            forged[j] = inter[j] ^ pad
        found = None
        for g in range(256):
            forged[pos] = g
            if not valid(bytes(forged), block):
                continue
            if pos == BLOCK - 1:
                # Rule out accidental ...02 02 style padding by perturbing the
                # neighbouring byte: genuine 0x01 padding is unaffected.
                probe = bytearray(forged)
                probe[pos - 1] ^= 0xFF
                if not valid(bytes(probe), block):
                    continue
            found = g
            break
        if found is None:
            raise RuntimeError("oracle gave no valid padding; not a padding oracle?")
        inter[pos] = found ^ pad
    return bytes(inter)


def padding_oracle_decrypt(valid: ValidFn, iv: bytes, ct: bytes, seed: int = 0) -> bytes:
    """Decrypt a whole CBC ciphertext (padding included) via the oracle."""
    rng = random.Random(seed)
    prev, out = iv, []
    for blk in blocks(ct):
        out.append(xor_bytes(recover_intermediate(valid, blk, rng), prev))
        prev = blk
    return b"".join(out)


def padding_oracle_encrypt(valid: ValidFn, plaintext: bytes, seed: int = 0) -> Tuple[bytes, bytes]:
    """Forge a ciphertext for chosen plaintext without the key.

    Works backwards: pick a random final block, learn its intermediate state,
    and choose the preceding block so it decrypts to the desired plaintext.
    Returns ``(iv, ciphertext)``.
    """
    rng = random.Random(seed)
    pt_blocks = blocks(pkcs7_pad(plaintext))
    cur = bytes(rng.randrange(256) for _ in range(BLOCK))
    chain: List[bytes] = [cur]
    for pblk in reversed(pt_blocks):
        inter = recover_intermediate(valid, cur, rng)
        cur = xor_bytes(inter, pblk)
        chain.append(cur)
    chain.reverse()
    return chain[0], b"".join(chain[1:])


def timing_valid(latency: Callable[[bytes, bytes], float], base: float, extra: float,
                 samples: int = 3) -> ValidFn:
    """Turn a noisy latency measurement into a boolean oracle by thresholding
    the mean of several samples at ``base + extra / 2``."""
    thr = base + extra / 2

    def valid(iv: bytes, ct: bytes) -> bool:
        return sum(latency(iv, ct) for _ in range(samples)) / samples > thr

    return valid


# ------------------------------------------------ ECB byte-at-a-time

def detect_ecb(encrypt: Callable[[bytes], bytes]) -> bool:
    """True when the oracle leaks equal plaintext blocks as equal ciphertext."""
    ct = blocks(encrypt(b"A" * (3 * BLOCK)))
    return len(set(ct)) < len(ct)


def detect_block_size(encrypt: Callable[[bytes], bytes]) -> int:
    base = len(encrypt(b""))
    for n in range(1, 65):
        grown = len(encrypt(b"A" * n))
        if grown > base:
            return grown - base
    raise RuntimeError("block size not found")


def detect_prefix_length(encrypt: Callable[[bytes], bytes], bs: int = BLOCK) -> int:
    """Length of an unknown fixed prefix, from a pair of equal marker blocks."""
    for pad in range(bs):
        ct = blocks(encrypt(b"\x00" * pad + b"\x01" * (2 * bs)))
        for i in range(len(ct) - 1):
            if ct[i] == ct[i + 1]:
                return i * bs - pad
    raise RuntimeError("prefix length not found")


def ecb_byte_at_a_time(encrypt: Callable[[bytes], bytes]) -> bytes:
    """Recover the secret appended by an ECB encryption oracle."""
    bs = detect_block_size(encrypt)
    if not detect_ecb(encrypt):
        raise ValueError("oracle does not look like ECB")
    plen = detect_prefix_length(encrypt, bs)
    fill = (-plen) % bs
    skip = (plen + fill) // bs
    total = len(encrypt(b"A" * fill)) - (plen + fill)
    secret = bytearray()
    for i in range(total):
        pad = b"A" * ((bs - 1 - i) % bs)
        ct = blocks(encrypt(b"\x00" * fill + pad))
        target = ct[skip + i // bs]
        known = (b"A" * bs + bytes(secret))[-(bs - 1):]
        for g in range(256):
            probe = blocks(encrypt(b"\x00" * fill + known + bytes([g])))
            if probe[skip] == target:
                secret.append(g)
                break
        else:
            break  # reached padding
    # strip PKCS#7 padding that leaked in at the end
    if secret and 1 <= secret[-1] <= bs and secret[-secret[-1]:] == bytes([secret[-1]]) * secret[-1]:
        del secret[-secret[-1]:]
    return bytes(secret)


# ------------------------------------------------ CBC bit flipping

def cbc_bitflip_admin(issue: Callable[[bytes], bytes], is_admin: Callable[[bytes], bool],
                      prefix_len: int = 32) -> bytes:
    """Forge a cookie containing ``;admin=true;`` by editing the previous block."""
    target = b";admin=true;"
    filler = b"A" * len(target)
    ct = bytearray(issue(filler))
    start = prefix_len - BLOCK
    for i, (a, b) in enumerate(zip(filler, target)):
        ct[start + i] ^= a ^ b
    forged = bytes(ct)
    assert is_admin(forged)
    return forged


# ------------------------------------------------ CTR nonce reuse

_FREQ = {c: w for c, w in zip(b" etaoinshrdlucmfwypvbgkjqxz", range(27, 0, -1))}


def english_score(data: bytes) -> float:
    """Crude plaintext likelihood: letter-frequency rank plus printable bonus."""
    s = 0.0
    for b in data:
        if 65 <= b <= 90:  # capitals are rarer than lower case in running text
            s += 0.25 * _FREQ.get(b | 0x20, 0)
        elif b in _FREQ:
            s += _FREQ[b]
        elif 32 <= b < 127:
            s += 1
        else:
            s -= 30
    return s


def ctr_reuse_recover_keystream(cts: List[bytes]) -> bytes:
    """Break many ciphertexts encrypted with one CTR keystream.

    Treats each column of ciphertext bytes as a single-byte-XOR cipher and
    picks the keystream byte maximising the English score.
    """
    n = max(len(c) for c in cts)
    ks = bytearray()
    for col in range(n):
        column = bytes(c[col] for c in cts if len(c) > col)
        best = max(range(256), key=lambda k: english_score(bytes(b ^ k for b in column)))
        ks.append(best)
    return bytes(ks)


def ctr_edit_recover(edit: Callable[[bytes, int, bytes], bytes], ct: bytes) -> bytes:
    """Recover the plaintext from a seekable-edit API that reuses the keystream."""
    zeros = edit(ct, 0, bytes(len(ct)))
    return xor_bytes(ct, zeros)


# ------------------------------------------------ CBC-MAC forgery

def cbc_mac(key: bytes, msg: bytes) -> bytes:
    """Raw CBC-MAC with a zero IV on block-aligned messages (insecure for
    variable-length data)."""
    if len(msg) % BLOCK:
        raise ValueError("message must be block aligned")
    c, state = AES(key), bytes(BLOCK)
    for b in blocks(msg):
        state = c.encrypt_block(xor_bytes(state, b))
    return state


def cbc_mac_extension_forgery(m1: bytes, t1: bytes, m2: bytes, t2: bytes) -> Tuple[bytes, bytes]:
    """Given MACs on two messages, forge one on ``m1 || (m2[0] ^ t1) || m2[1:]``."""
    first = xor_bytes(m2[:BLOCK], t1)
    return m1 + first + m2[BLOCK:], t2
