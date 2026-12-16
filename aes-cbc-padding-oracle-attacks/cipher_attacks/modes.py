"""Block cipher modes of operation: ECB, CBC, CTR and GCM, plus PKCS#7."""
from __future__ import annotations

from typing import List, Tuple

from .aes import AES, BLOCK


class PaddingError(ValueError):
    """Raised when PKCS#7 padding is malformed."""


def xor_bytes(a: bytes, b: bytes) -> bytes:
    """XOR two byte strings, truncating to the shorter."""
    return bytes(x ^ y for x, y in zip(a, b))


def pkcs7_pad(data: bytes, block: int = BLOCK) -> bytes:
    n = block - len(data) % block
    return data + bytes([n]) * n


def pkcs7_unpad(data: bytes, block: int = BLOCK) -> bytes:
    if not data or len(data) % block:
        raise PaddingError("bad length")
    n = data[-1]
    if n < 1 or n > block or data[-n:] != bytes([n]) * n:
        raise PaddingError("bad padding")
    return data[:-n]


def blocks(data: bytes, size: int = BLOCK) -> List[bytes]:
    return [data[i:i + size] for i in range(0, len(data), size)]


def ecb_encrypt(key: bytes, pt: bytes) -> bytes:
    c = AES(key)
    return b"".join(c.encrypt_block(b) for b in blocks(pkcs7_pad(pt)))


def ecb_decrypt(key: bytes, ct: bytes) -> bytes:
    c = AES(key)
    return pkcs7_unpad(b"".join(c.decrypt_block(b) for b in blocks(ct)))


def cbc_encrypt(key: bytes, iv: bytes, pt: bytes) -> bytes:
    """CBC encrypt with PKCS#7; returns ciphertext without the IV."""
    c = AES(key)
    prev, out = iv, []
    for b in blocks(pkcs7_pad(pt)):
        prev = c.encrypt_block(xor_bytes(b, prev))
        out.append(prev)
    return b"".join(out)


def cbc_decrypt_raw(key: bytes, iv: bytes, ct: bytes) -> bytes:
    """CBC decrypt without removing padding."""
    c = AES(key)
    prev, out = iv, []
    for b in blocks(ct):
        out.append(xor_bytes(c.decrypt_block(b), prev))
        prev = b
    return b"".join(out)


def cbc_decrypt(key: bytes, iv: bytes, ct: bytes) -> bytes:
    return pkcs7_unpad(cbc_decrypt_raw(key, iv, ct))


def ctr_keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    """Keystream for CTR with an 8-byte nonce and 8-byte big-endian counter."""
    if len(nonce) != 8:
        raise ValueError("nonce must be 8 bytes")
    c = AES(key)
    out = bytearray()
    ctr = 0
    while len(out) < length:
        out += c.encrypt_block(nonce + ctr.to_bytes(8, "big"))
        ctr += 1
    return bytes(out[:length])


def ctr_crypt(key: bytes, nonce: bytes, data: bytes) -> bytes:
    return xor_bytes(data, ctr_keystream(key, nonce, len(data)))


# ---------------------------------------------------------------- GCM

_R = 0xE1 << 120


def gf128_mul(x: int, y: int) -> int:
    """Multiply in GF(2^128) using the GCM bit ordering."""
    z, v = 0, y
    for i in range(128):
        if (x >> (127 - i)) & 1:
            z ^= v
        v = (v >> 1) ^ _R if v & 1 else v >> 1
    return z


def ghash(h: int, aad: bytes, ct: bytes) -> int:
    def pad(b: bytes) -> bytes:
        return b + bytes((-len(b)) % 16)

    data = pad(aad) + pad(ct) + (8 * len(aad)).to_bytes(8, "big") + (8 * len(ct)).to_bytes(8, "big")
    y = 0
    for b in blocks(data):
        y = gf128_mul(y ^ int.from_bytes(b, "big"), h)
    return y


def _gcm_ctr(c: AES, j0: int, data: bytes) -> bytes:
    out = bytearray()
    ctr = j0
    for b in blocks(data):
        ctr = (ctr & ~0xFFFFFFFF) | ((ctr + 1) & 0xFFFFFFFF)
        ks = c.encrypt_block(ctr.to_bytes(16, "big"))
        out += xor_bytes(b, ks)
    return bytes(out)


def gcm_encrypt(key: bytes, nonce: bytes, pt: bytes, aad: bytes = b"") -> Tuple[bytes, bytes]:
    """AES-GCM with a 12-byte nonce. Returns (ciphertext, 16-byte tag)."""
    if len(nonce) != 12:
        raise ValueError("nonce must be 12 bytes")
    c = AES(key)
    h = int.from_bytes(c.encrypt_block(bytes(16)), "big")
    j0 = int.from_bytes(nonce + b"\x00\x00\x00\x01", "big")
    ct = _gcm_ctr(c, j0, pt)
    s = ghash(h, aad, ct)
    tag = s ^ int.from_bytes(c.encrypt_block(j0.to_bytes(16, "big")), "big")
    return ct, tag.to_bytes(16, "big")


def gcm_decrypt(key: bytes, nonce: bytes, ct: bytes, tag: bytes, aad: bytes = b"") -> bytes:
    """Verify the tag and decrypt; raises ValueError on failure."""
    c = AES(key)
    h = int.from_bytes(c.encrypt_block(bytes(16)), "big")
    j0 = int.from_bytes(nonce + b"\x00\x00\x00\x01", "big")
    s = ghash(h, aad, ct)
    expect = (s ^ int.from_bytes(c.encrypt_block(j0.to_bytes(16, "big")), "big")).to_bytes(16, "big")
    diff = 0
    for a, b in zip(expect, tag):
        diff |= a ^ b
    if diff or len(tag) != 16:
        raise ValueError("authentication failed")
    return _gcm_ctr(c, j0, ct)
