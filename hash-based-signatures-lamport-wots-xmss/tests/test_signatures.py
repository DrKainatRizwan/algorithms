import dataclasses

import pytest

from hash_signatures import (HyperTreeSigner, KeyExhausted, LamportKeyPair, MerkleSigner,
                             MerkleTree, Wots, WotsParams, attacks, hypertree, lamport, merkle,
                             mss, wots)
from hash_signatures.hashing import sha256

SEED = b"\x07" * 32
PUB = b"\x09" * 32


def test_lamport_sign_verify_and_tamper():
    kp = LamportKeyPair.generate(SEED)
    sig = kp.sign(b"hello")
    assert lamport.verify(kp.pk, b"hello", sig)
    assert not lamport.verify(kp.pk, b"hellp", sig)
    bad = list(sig)
    bad[3] = bytes(32)
    assert not lamport.verify(kp.pk, b"hello", bad)
    assert not lamport.verify(kp.pk, b"hello", sig[:-1])


def test_lamport_one_time_enforced_and_sizes():
    kp = LamportKeyPair.generate(SEED)
    kp.sign(b"a")
    with pytest.raises(RuntimeError):
        kp.sign(b"b")
    assert lamport.signature_size() == 8192
    assert lamport.public_key_size() == 16384


def test_lamport_deterministic_keygen():
    assert LamportKeyPair.generate(SEED).public_key_digest() == \
        LamportKeyPair.generate(SEED).public_key_digest()
    assert LamportKeyPair.generate(SEED).public_key_digest() != \
        LamportKeyPair.generate(b"x" * 32).public_key_digest()


def test_lamport_key_reuse_enables_forgery():
    kp = LamportKeyPair.generate(SEED)
    msgs = [f"msg-{i}".encode() for i in range(14)]
    found = attacks.lamport_reuse_search(kp, msgs, budget=50000)
    assert found is not None
    cand, forged = found
    assert cand not in msgs and lamport.verify(kp.pk, cand, forged)


def test_lamport_single_signature_not_forgeable():
    kp = LamportKeyPair.generate(SEED)
    sig = kp.sign(b"only")
    known = attacks.lamport_known_bits([(b"only", sig)])
    assert all(attacks.lamport_forge(known, f"x{i}".encode()) is None for i in range(200))


def test_forgery_probability_monotone():
    p = [attacks.lamport_forgery_probability(k) for k in (1, 4, 8, 16)]
    assert p == sorted(p) and p[0] < 1e-70 and p[-1] > 0.99


@pytest.mark.parametrize("w", [4, 16, 256])
def test_wots_roundtrip_all_w(w):
    params = WotsParams(w)
    k = Wots(SEED, PUB, (1, 2, 3), params)
    pk = k.public_key()
    sig = k.sign(b"message")
    assert wots.verify(pk, sig, b"message", PUB, (1, 2, 3), params)
    assert not wots.verify(pk, sig, b"messagf", PUB, (1, 2, 3), params)
    assert not wots.verify(pk, sig, b"message", PUB, (1, 2, 4), params)
    assert len(sig) == params.length


def test_wots_parameters():
    assert (WotsParams(16).len1, WotsParams(16).len2) == (64, 3)
    assert (WotsParams(4).len1, WotsParams(4).len2) == (128, 5)
    assert (WotsParams(256).len1, WotsParams(256).len2) == (32, 2)
    with pytest.raises(ValueError):
        WotsParams(8)


def test_wots_size_time_tradeoff():
    sizes = [WotsParams(w).signature_size() for w in (4, 16, 256)]
    assert sizes[0] > sizes[1] > sizes[2]


def test_base_w_and_checksum():
    assert wots.base_w(b"\x12\x34", 16, 4) == [1, 2, 3, 4]
    assert wots.base_w(b"\xff", 4, 4) == [3, 3, 3, 3]
    p = WotsParams(16)
    assert wots.checksum_digits([15] * 64, p) == [0, 0, 0]
    assert wots.checksum_digits([0] * 64, p) == [3, 12, 0]  # 960 = 0x3C0


def test_wots_without_checksum_is_forgeable_with_checksum_is_not():
    params = WotsParams(16)
    k = Wots(SEED, PUB, (0,), params, use_checksum=False)
    pk = k.public_key()
    res = attacks.wots_no_checksum_forgery(k, b"pay 10", params, PUB)
    assert res is not None
    digits, sig = res
    assert attacks.wots_verify_digits(pk, digits, sig, PUB, (0,), params)
    # With the checksum, advancing any message chain lowers the checksum, so some
    # checksum digit must decrease, which requires inverting the hash.
    orig = wots.encode_message(b"pay 10", params)
    forged = list(orig[:params.len1])
    i = next(i for i, d in enumerate(forged) if d < 15)
    forged[i] += 1
    forged += wots.checksum_digits(forged, params)
    assert any(f < o for f, o in zip(forged, orig))


def test_merkle_tree_paths():
    leaves = [sha256(bytes([i])) for i in range(8)]
    t = MerkleTree(leaves, PUB)
    assert t.height == 3
    for i, leaf in enumerate(leaves):
        assert merkle.verify_path(leaf, i, t.auth_path(i), t.root, PUB)
    assert not merkle.verify_path(leaves[1], 0, t.auth_path(0), t.root, PUB)
    assert not merkle.verify_path(leaves[0], 1, t.auth_path(0), t.root, PUB)
    with pytest.raises(ValueError):
        MerkleTree(leaves[:3], PUB)
    with pytest.raises(IndexError):
        t.auth_path(8)


def test_mss_many_signatures_and_exhaustion():
    s = MerkleSigner(SEED, height=2, w=16)
    pk = s.public_key
    for i in range(4):
        m = f"m{i}".encode()
        sig = s.sign(m)
        assert sig.index == i and mss.verify(pk, m, sig)
        assert not mss.verify(pk, m + b"!", sig)
    assert s.remaining == 0
    with pytest.raises(KeyExhausted):
        s.sign(b"extra")


def test_mss_rejects_tampering():
    s = MerkleSigner(SEED, height=2, w=16)
    pk = s.public_key
    sig = s.sign(b"x")
    assert not mss.verify(pk, b"x", dataclasses.replace(sig, index=1))
    path = list(sig.auth_path)
    path[0] = bytes(32)
    assert not mss.verify(pk, b"x", dataclasses.replace(sig, auth_path=path))
    assert not mss.verify(pk, b"x", dataclasses.replace(sig, auth_path=path[:1]))
    other = MerkleSigner(b"\x01" * 32, height=2, w=16).public_key
    assert not mss.verify(other, b"x", sig)


def test_mss_deterministic_public_key():
    a = MerkleSigner(SEED, 2).public_key
    b = MerkleSigner(SEED, 2).public_key
    assert a == b and mss.fingerprint(a) == mss.fingerprint(b)


def test_hypertree_sign_verify_across_trees():
    h = HyperTreeSigner(SEED, layers=2, height=2)
    pk = h.public_key
    assert h.capacity == 16
    sigs = [(f"doc{i}".encode(), h.sign(f"doc{i}".encode())) for i in range(10)]
    for m, s in sigs:
        assert hypertree.verify(pk, m, s, 2, 2)
        assert not hypertree.verify(pk, m + b"x", s, 2, 2)
    assert h.trees_built == 1 + 3  # top tree + trees for indexes 0-3, 4-7, 8-11 at layer 0


def test_hypertree_exhaustion_and_tamper():
    h = HyperTreeSigner(SEED, layers=2, height=1)
    pk = h.public_key
    sig = h.sign(b"a")
    swapped = dataclasses.replace(sig, layers=sig.layers[::-1])
    assert not hypertree.verify(pk, b"a", swapped, 2, 1)
    assert not hypertree.verify(pk, b"a", dataclasses.replace(sig, global_index=1), 2, 1)
    for _ in range(3):
        h.sign(b"b")
    with pytest.raises(KeyExhausted):
        h.sign(b"c")


def test_hypertree_three_layers():
    h = HyperTreeSigner(SEED, layers=3, height=1, w=256)
    pk = h.public_key
    for i in (0, 1, 2, 3, 4, 5, 6, 7):
        s = h.sign(bytes([i]))
        assert hypertree.verify(pk, bytes([i]), s, 3, 1)
