import random

import pytest

from vss_commitments import (
    Feldman, Pedersen, PedersenVSS, RSAAccumulator, SchnorrGroup, VectorPedersen,
    prove_opening_knowledge, recover_secret, reconstruct, run_dkg, verify_opening_knowledge,
)
from vss_commitments.numtheory import egcd, hash_to_prime, is_probable_prime, mod_inverse


@pytest.fixture(scope="module")
def G():
    return SchnorrGroup.generate(64, seed=3)


def test_primality():
    assert [n for n in range(2, 50) if is_probable_prime(n)] == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
    assert not is_probable_prime(561)  # Carmichael
    assert is_probable_prime(2**127 - 1)


def test_egcd_inverse():
    g, x, y = egcd(240, 46)
    assert g == 2 and 240 * x + 46 * y == 2
    assert mod_inverse(7, 40) * 7 % 40 == 1
    with pytest.raises(ValueError):
        mod_inverse(4, 8)


def test_group_valid(G):
    assert G.validate()
    assert G.g != G.h


def test_pedersen_open_and_binding(G):
    P = Pedersen(G)
    rng = random.Random(1)
    c, r = P.commit(42, rng=rng)
    assert P.verify(c, 42, r)
    assert not P.verify(c, 43, r)
    assert not P.verify(c, 42, r + 1)


def test_pedersen_homomorphic(G):
    P = Pedersen(G)
    rng = random.Random(2)
    c1, r1 = P.commit(10, rng=rng)
    c2, r2 = P.commit(25, rng=rng)
    assert P.verify(P.add(c1, c2), 35, r1 + r2)
    assert P.verify(P.scale(c1, 7), 70, 7 * r1)


def test_pedersen_hiding_equivocation(G):
    """With the trapdoor, one commitment opens to any message (perfect hiding)."""
    x = 12345
    group = SchnorrGroup(G.p, G.q, G.g, pow(G.g, x, G.p))
    P = Pedersen(group)
    c, r = P.commit(5, rng=random.Random(3))
    r2 = P.equivocate(5, r, 99, x)
    assert P.verify(c, 99, r2)


def test_vector_pedersen(G):
    V = VectorPedersen(G, 5)
    rng = random.Random(4)
    msgs = [3, 1, 4, 1, 5]
    c, r = V.commit(msgs, rng)
    assert V.verify(c, msgs, r)
    assert not V.verify(c, [3, 1, 4, 1, 6], r)
    with pytest.raises(ValueError):
        V.commit([1] * 6, rng)


def test_opening_proof(G):
    P = Pedersen(G)
    rng = random.Random(5)
    c, r = P.commit(77, rng=rng)
    pf = prove_opening_knowledge(P, c, 77, r, rng)
    assert verify_opening_knowledge(P, c, pf)
    T, zm, zr = pf
    assert not verify_opening_knowledge(P, c, (T, zm + 1, zr))


def test_shamir_threshold(G):
    F = Feldman(G, 3, 6)
    d = F.deal(987654321, random.Random(6))
    assert F.reconstruct(d.shares[2:5]) == 987654321
    assert reconstruct([d.shares[0], d.shares[3], d.shares[5]], G.q) == 987654321
    assert reconstruct(d.shares[:2], G.q) != 987654321
    with pytest.raises(ValueError):
        F.reconstruct(d.shares[:2])


def test_feldman_detects_bad_share(G):
    F = Feldman(G, 3, 5)
    d = F.deal(1234, random.Random(7))
    assert all(F.verify_share(s, d.commitments) for s in d.shares)
    i, s = d.shares[1]
    assert not F.verify_share((i, (s + 1) % G.q), d.commitments)


def test_pedersen_vss(G):
    V = PedersenVSS(G, 4, 7)
    d = V.deal(31337, random.Random(8))
    assert all(V.verify_share(s, d.commitments) for s in d.shares)
    assert V.reconstruct(d.shares[3:]) == 31337
    i, a, b = d.shares[0]
    assert not V.verify_share((i, a, (b + 1) % G.q), d.commitments)
    assert not V.verify_share((i, (a + 1) % G.q, b), d.commitments)


def test_feldman_commitment_leaks_g_to_secret(G):
    """Feldman is only computationally hiding: C_0 = g^secret is public."""
    F = Feldman(G, 2, 3)
    d = F.deal(55, random.Random(9))
    assert d.commitments[0] == pow(G.g, 55, G.p)


def test_dkg_honest(G):
    res = run_dkg(G, 3, 5, random.Random(10))
    assert res.disqualified == [] and len(res.qualified) == 5
    x1 = recover_secret(G, res, [1, 2, 3])
    x2 = recover_secret(G, res, [2, 4, 5])
    assert x1 == x2 and pow(G.g, x1, G.p) == res.public_key
    for j, s in res.shares.items():
        assert pow(G.g, s, G.p) == res.public_shares[j]


def test_dkg_disqualifies_cheater(G):
    res = run_dkg(G, 3, 5, random.Random(11), cheaters={2: 4})
    assert res.disqualified == [2]
    x = recover_secret(G, res, [1, 3, 5])
    assert pow(G.g, x, G.p) == res.public_key


def test_hash_to_prime():
    p = hash_to_prime(b"alice", 64)
    assert is_probable_prime(p) and p.bit_length() == 64
    assert p == hash_to_prime(b"alice", 64)


def _fresh():
    a = RSAAccumulator(256, seed=7)
    for n in [b"a", b"b", b"c", b"d"]:
        a.add(n)
    return a


def test_accumulator_membership():
    a = _fresh()
    w = a.membership_witness(b"b")
    assert a.verify_membership(b"b", w)
    assert not a.verify_membership(b"zzz", w)
    assert not a.verify_membership(b"c", w)


def test_accumulator_non_membership():
    a = _fresh()
    w = a.non_membership_witness(b"nope")
    assert a.verify_non_membership(b"nope", w)
    assert not a.verify_non_membership(b"other", w)
    with pytest.raises(ValueError):
        a.non_membership_witness(b"a")


def test_witness_update_add():
    a = _fresh()
    w = a.membership_witness(b"a")
    a.add(b"e")
    assert not a.verify_membership(b"a", w)
    w2 = a.update_witness_on_add(w, b"e")
    assert a.verify_membership(b"a", w2)


def test_witness_update_delete_and_trapdoor():
    a = _fresh()
    w = a.membership_witness(b"a")
    a.remove(b"c")
    w2 = a.update_witness_on_delete(w, b"a", b"c", a.value)
    assert a.verify_membership(b"a", w2)
    v = a.value
    a.add(b"x")
    a.remove_with_trapdoor(b"x")
    assert a.value == v
    assert not a.verify_membership(b"c", w2)
