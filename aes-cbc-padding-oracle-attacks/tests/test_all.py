import os
import sys
import random

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cipher_attacks import *  # noqa
from cipher_attacks.aes import SBOX, INV_SBOX, gmul
from cipher_attacks.modes import PaddingError, ghash

KEY = bytes(range(16))


def test_sbox_known_values():
    assert SBOX[0] == 0x63 and SBOX[0x53] == 0xED and SBOX[0xFF] == 0x16
    assert all(INV_SBOX[SBOX[i]] == i for i in range(256))


def test_gmul_fips_example():
    assert gmul(0x57, 0x83) == 0xC1


def test_aes128_fips197_vector():
    c = AES(KEY)
    pt = bytes.fromhex("00112233445566778899aabbccddeeff")
    ct = c.encrypt_block(pt)
    assert ct.hex() == "69c4e0d86a7b0430d8cdb78070b4c55a"
    assert c.decrypt_block(ct) == pt


def test_aes192_256_fips197_vectors():
    pt = bytes.fromhex("00112233445566778899aabbccddeeff")
    c192 = AES(bytes(range(24)))
    assert c192.encrypt_block(pt).hex() == "dda97ca4864cdfe06eaf70a0ec0d7191"
    c256 = AES(bytes(range(32)))
    ct = c256.encrypt_block(pt)
    assert ct.hex() == "8ea2b7ca516745bfeafc49904b496089"
    assert c256.decrypt_block(ct) == pt


def test_pkcs7_roundtrip_and_errors():
    for n in range(0, 40):
        d = bytes(range(n))
        assert pkcs7_unpad(pkcs7_pad(d)) == d
    with pytest.raises(PaddingError):
        pkcs7_unpad(b"A" * 15 + b"\x00")
    with pytest.raises(PaddingError):
        pkcs7_unpad(b"A" * 14 + b"\x01\x02")


def test_cbc_sp800_38a_vector():
    key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    iv = bytes(range(16))
    pt = bytes.fromhex("6bc1bee22e409f96e93d7e117393172a")
    ct = cbc_encrypt(key, iv, pt)
    assert ct[:16].hex() == "7649abac8119b246cee98e9b12e9197d"
    assert cbc_decrypt(key, iv, ct) == pt


def test_ctr_roundtrip_and_ecb_roundtrip():
    nonce = b"12345678"
    msg = b"counter mode is symmetric" * 3
    assert ctr_crypt(KEY, nonce, ctr_crypt(KEY, nonce, msg)) == msg
    assert ecb_decrypt(KEY, ecb_encrypt(KEY, msg)) == msg


def test_gcm_nist_vectors():
    # NIST GCM test case 1 and 2 (zero key)
    key, nonce = bytes(16), bytes(12)
    ct, tag = gcm_encrypt(key, nonce, b"")
    assert tag.hex() == "58e2fccefa7e3061367f1d57a4e7455a"
    ct, tag = gcm_encrypt(key, nonce, bytes(16))
    assert ct.hex() == "0388dace60b6a392f328c2b971b2fe78"
    assert tag.hex() == "ab6e47d42cec13bdf53a67b21257bddf"


def test_gcm_roundtrip_and_tamper_detection():
    ct, tag = gcm_encrypt(KEY, b"n" * 12, b"attack at dawn", b"hdr")
    assert gcm_decrypt(KEY, b"n" * 12, ct, tag, b"hdr") == b"attack at dawn"
    bad = bytes([ct[0] ^ 1]) + ct[1:]
    with pytest.raises(ValueError):
        gcm_decrypt(KEY, b"n" * 12, bad, tag, b"hdr")
    with pytest.raises(ValueError):
        gcm_decrypt(KEY, b"n" * 12, ct, tag, b"other")


def test_padding_oracle_decrypts_message():
    o = PaddingOracle(os.urandom(16) if False else bytes(range(100, 116)))
    iv = bytes(range(16))
    msg = b"The secret message that the oracle protects."
    ct = o.encrypt(iv, msg)
    raw = padding_oracle_decrypt(o.valid, iv, ct)
    assert pkcs7_unpad(raw) == msg
    assert o.queries < len(ct) // 16 * 16 * 256 * 2


def test_recover_intermediate_matches_decryption():
    key = bytes(range(7, 23))
    o = PaddingOracle(key)
    blk = bytes(range(50, 66))
    assert recover_intermediate(o.valid, blk) == AES(key).decrypt_block(blk)


def test_padding_oracle_encryption_forgery():
    key = bytes(range(33, 49))
    o = PaddingOracle(key)
    iv, ct = padding_oracle_encrypt(o.valid, b"user=admin;role=root;ok=1")
    assert cbc_decrypt(key, iv, ct) == b"user=admin;role=root;ok=1"


def test_timing_oracle_attack():
    t = TimingPaddingOracle(bytes(range(9, 25)), seed=3)
    valid = timing_valid(t.latency, t.base, t.extra, samples=3)
    iv = bytes(16)
    ct = t.encrypt(iv, b"timing leak")
    assert pkcs7_unpad(padding_oracle_decrypt(valid, iv, ct)) == b"timing leak"


def test_ecb_byte_at_a_time_with_prefix():
    secret = b"Rollin' in my 5.0 with my rag-top down so my hair can blow"
    o = ECBAppender(bytes(range(1, 17)), secret, prefix=b"random-prefix-7")
    assert ecb_byte_at_a_time(o.encrypt) == secret


def test_ecb_byte_at_a_time_without_prefix():
    o = ECBAppender(bytes(range(1, 17)), b"short")
    assert ecb_byte_at_a_time(o.encrypt) == b"short"


def test_cbc_bitflip_gives_admin():
    svc = CookieService(bytes(range(20, 36)), bytes(16))
    assert not svc.is_admin(svc.issue(b"A" * 12))
    assert not svc.is_admin(svc.issue(b";admin=true;"))  # sanitised
    forged = cbc_bitflip_admin(svc.issue, svc.is_admin)
    assert svc.is_admin(forged)


def test_ctr_edit_api_leaks_plaintext():
    s = CTRStore(bytes(range(3, 19)), b"nonce123")
    ct = s.encrypt(b"super secret record contents")
    assert ctr_edit_recover(s.edit, ct) == b"super secret record contents"


def test_ctr_nonce_reuse_statistical_break():
    texts = [
        b"the quick brown fox jumps over the lazy dog and runs away",
        b"it was the best of times it was the worst of times indeed",
        b"call me ishmael some years ago never mind how long precisely",
        b"all happy families are alike each unhappy family is unhappy",
        b"in the beginning god created the heaven and the earth again",
        b"to be or not to be that is the question we must now answer",
        b"it is a truth universally acknowledged that a single man is",
        b"whether tis nobler in the mind to suffer the slings of it",
        b"happiness is only real when shared among the people we love",
        b"the only thing we have to fear is fear itself said the man",
    ]
    s = CTRStore(bytes(range(60, 76)), b"abcdefgh")
    cts = [s.encrypt(t) for t in texts]
    ks = ctr_reuse_recover_keystream(cts)
    frac = sum(x == y for c, t in zip(cts, texts)
               for x, y in zip(bytes(a ^ b for a, b in zip(c, ks)), t)) / sum(map(len, texts))
    assert frac > 0.95


def test_cbc_mac_forgery_verifies():
    key = bytes(range(80, 96))
    m1, m2 = b"transfer 10 USD " * 1, b"to account 12345"
    t1, t2 = cbc_mac(key, m1), cbc_mac(key, m2)
    fm, ft = cbc_mac_extension_forgery(m1, t1, m2, t2)
    assert cbc_mac(key, fm) == ft
    assert fm != m1 + m2


def test_ghash_linearity_in_h_zero():
    assert ghash(0, b"abc", b"def") == 0
