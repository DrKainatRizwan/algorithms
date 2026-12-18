import random

import numpy as np
import pytest

from mixnet_toolkit import (Group, MixNode, batch_mix_cascade_entropy, build_onion,
                            combine_public_keys, combine_shares, decrypt, decrypt_element,
                            encrypt, encrypt_element, keygen, mixnet_pipeline, multiply,
                            partial_decrypt, peel, reencrypt, shuffle, simulate_sg_mix,
                            timing_attack, verify_share, verify_shuffle, verify_transcript)
from mixnet_toolkit.groups import generate_safe_prime, is_probable_prime
from mixnet_toolkit.shuffle import invert

G = Group.default()


def test_safe_prime_constants():
    rng = random.Random(1)
    assert is_probable_prime(G.p, rng) and is_probable_prime(G.q, rng)
    assert G.contains(G.g) and pow(G.g, G.q, G.p) == 1


def test_generate_safe_prime_small():
    p = generate_safe_prime(32, random.Random(5))
    assert is_probable_prime(p, random.Random(1)) and is_probable_prime((p - 1) // 2, random.Random(1))


def test_encode_decode_roundtrip():
    for m in (1, 2, 12345, G.q):
        assert G.decode(G.encode(m)) == m


def test_encrypt_decrypt():
    rng = random.Random(2)
    kp = keygen(G, rng)
    for m in (7, 99999, 2**100):
        assert decrypt(kp, encrypt(G, kp.h, m, rng)) == m


def test_reencrypt_preserves_plaintext_changes_ciphertext():
    rng = random.Random(3)
    kp = keygen(G, rng)
    c = encrypt(G, kp.h, 42, rng)
    c2 = reencrypt(G, kp.h, c, rng)
    assert c2 != c and decrypt(kp, c2) == 42


def test_homomorphic_product():
    rng = random.Random(4)
    kp = keygen(G, rng)
    a, b = G.encode(3), G.encode(5)
    c = multiply(G, encrypt_element(G, kp.h, a, rng), encrypt_element(G, kp.h, b, rng))
    assert decrypt_element(kp, c) == G.mul(a, b)


def test_distributed_decryption_with_proofs():
    rng = random.Random(5)
    kps = [keygen(G, rng) for _ in range(4)]
    h = combine_public_keys(G, [k.h for k in kps])
    c = encrypt(G, h, 777, rng)
    shares = [partial_decrypt(k, c, rng) for k in kps]
    assert all(verify_share(G, k.h, c, s) for k, s in zip(kps, shares))
    assert G.decode(combine_shares(G, c, shares)) == 777


def test_bad_share_rejected():
    rng = random.Random(6)
    kp, other = keygen(G, rng), keygen(G, rng)
    c = encrypt(G, kp.h, 5, rng)
    s = partial_decrypt(other, c, rng)
    assert not verify_share(G, kp.h, c, s)


def _batch(n, seed):
    rng = random.Random(seed)
    kp = keygen(G, rng)
    return rng, kp, [encrypt(G, kp.h, i + 1, rng) for i in range(n)]


def test_shuffle_is_permutation_of_plaintexts():
    rng, kp, cts = _batch(8, 7)
    out, proof = shuffle(G, kp.h, cts, rng, rounds=8)
    assert sorted(decrypt(kp, c) for c in out) == list(range(1, 9))
    assert out != cts
    assert verify_shuffle(G, kp.h, cts, out, proof)


def test_shuffle_proof_rejects_tampered_output():
    rng, kp, cts = _batch(6, 8)
    out, proof = shuffle(G, kp.h, cts, rng, rounds=12)
    bad = list(out)
    bad[0] = encrypt(G, kp.h, 99, rng)
    assert not verify_shuffle(G, kp.h, cts, bad, proof)


def test_shuffle_proof_rejects_substituted_input():
    rng, kp, cts = _batch(6, 9)
    out, proof = shuffle(G, kp.h, cts, rng, rounds=12)
    other = list(cts)
    other[2] = encrypt(G, kp.h, 55, rng)
    assert not verify_shuffle(G, kp.h, other, out, proof)


def test_cheating_shuffle_caught():
    """Replace one ciphertext after proving honestly on a different output."""
    rng, kp, cts = _batch(5, 10)
    out, _ = shuffle(G, kp.h, cts, rng, rounds=16)
    cheat = list(out)
    cheat[1] = encrypt(G, kp.h, 1234, rng)
    # prover attempts to attach a proof generated for a different output
    _, proof2 = shuffle(G, kp.h, cts, rng, rounds=16)
    assert not verify_shuffle(G, kp.h, cts, cheat, proof2)


def test_mixnet_pipeline_transcript():
    rng, kp, cts = _batch(6, 11)
    out, tr = mixnet_pipeline(G, kp.h, cts, 3, rng, rounds=8)
    assert verify_transcript(G, kp.h, tr)
    assert sorted(decrypt(kp, c) for c in out) == list(range(1, 7))


def test_invert_permutation():
    p = [2, 0, 3, 1]
    assert [p[i] for i in invert(p)] == [0, 1, 2, 3]


def test_onion_roundtrip_three_hops():
    rng = random.Random(12)
    kps = [keygen(G, rng) for _ in range(3)]
    onion = build_onion(G, [k.h for k in kps], b"hello mixnet", rng, recipient=7)
    for k in kps[:-1]:
        p = peel(G, k.x, onion)
        assert not p.final
        onion = p.inner
    p = peel(G, kps[-1].x, onion)
    assert p.final and p.inner == b"hello mixnet" and p.recipient == 7


def test_onion_tamper_and_wrong_key():
    rng = random.Random(13)
    kps = [keygen(G, rng) for _ in range(2)]
    onion = bytearray(build_onion(G, [k.h for k in kps], b"x" * 20, rng))
    with pytest.raises(ValueError):
        peel(G, kps[1].x, bytes(onion))
    onion[-1] ^= 1
    with pytest.raises(ValueError):
        peel(G, kps[0].x, bytes(onion))


def test_mix_node_batches_shuffles_and_blocks_replay():
    rng = random.Random(14)
    kp = keygen(G, rng)
    node = MixNode(G, kp.x, random.Random(1), threshold=5)
    msgs = [bytes([i]) * 4 for i in range(5)]
    out = None
    for m in msgs:
        out = node.receive(build_onion(G, [kp.h], m, rng))
    assert sorted(out) == sorted(msgs)
    dup = build_onion(G, [kp.h], b"dup!", rng)
    node.receive(dup)
    assert node.receive(dup) is None and node.dropped == 1


def test_timing_attack_weakens_with_delay():
    a, d = simulate_sg_mix(300, 1.0, 0.05, seed=1)
    acc_short, _ = timing_attack(a, d, 0.05)
    a, d = simulate_sg_mix(300, 1.0, 20.0, seed=1)
    acc_long, ent_long = timing_attack(a, d, 20.0)
    assert acc_short > 0.9 and acc_long < acc_short and ent_long > 1.0


def test_cascade_entropy():
    assert batch_mix_cascade_entropy(8, 3, {0, 1, 2}, 0) == 0.0
    h = batch_mix_cascade_entropy(8, 3, {0, 2}, 0, trials=4000)
    assert abs(h - 3.0) < 0.1
