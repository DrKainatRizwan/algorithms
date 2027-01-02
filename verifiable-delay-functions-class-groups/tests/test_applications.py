import dataclasses
import random

import pytest

from delay_proofs import (
    ClassGroup,
    RSAGroup,
    create_puzzle,
    pietrzak_verify,
    solve_puzzle,
    wesolowski_verify,
)
from delay_proofs.attacks import (
    forge_low_order,
    forge_weak_fiat_shamir,
    forge_with_order,
    weak_rsa_instance,
    weak_verify,
)
from delay_proofs.beacon import last_revealer_bias, run_round, verify_chain


def test_timelock_round_trip_and_tampering():
    puzzle = create_puzzle(b"sealed bid: 42", 400, 256, random.Random(5))
    assert solve_puzzle(puzzle) == b"sealed bid: 42"
    assert puzzle.ciphertext != b"sealed bid: 42"
    for changed in (
        dataclasses.replace(puzzle, delay=399),
        dataclasses.replace(puzzle, ciphertext=bytes(len(puzzle.ciphertext))),
    ):
        with pytest.raises(ValueError):
            solve_puzzle(changed)


def test_known_order_breaks_soundness(rsa):
    group, phi = rsa
    x = group.hash_to_element(b"x")
    fake = group.hash_to_element(b"not the answer")
    proof = forge_with_order(group, x, fake, 10**9, phi)
    assert proof is not None
    assert wesolowski_verify(group, x, fake, 10**9, proof)


def test_minus_one_attack_needs_missing_quotient(rsa):
    modulus = rsa[0].modulus
    unsafe = RSAGroup(modulus, quotient=False)
    x = unsafe.hash_to_element(b"x")
    forged = forge_low_order(unsafe, x, 256, modulus - 1, 2, attempts=64)
    assert forged is not None
    fake_y, proof = forged
    assert fake_y == modulus - unsafe.repeated_square(x, 256)
    assert pietrzak_verify(unsafe, x, fake_y, 256, proof)
    safe = RSAGroup(modulus)
    assert not pietrzak_verify(safe, safe.canonical(x), fake_y, 256, proof)


def test_planted_low_order_element():
    group, z = weak_rsa_instance(13, 256, random.Random(2))
    assert z != 1 and group.power(z, 13) == 1
    x = group.hash_to_element(b"x")
    forged = forge_low_order(group, x, 200, z, 13, attempts=200)
    assert forged is not None
    assert forged[0] != group.repeated_square(x, 200)
    assert pietrzak_verify(group, x, forged[0], 200, forged[1])


def test_weak_fiat_shamir_is_forgeable(classgroup):
    x = classgroup.hash_to_element(b"x")
    y, proof = forge_weak_fiat_shamir(classgroup, x, 10**12, b"seed")
    assert weak_verify(classgroup, x, y, 10**12, proof)
    assert not wesolowski_verify(classgroup, x, y, 10**12, proof)


def test_beacon_chain_verifies_and_detects_edits(classgroup):
    rounds, previous = [], b"genesis"
    for i in range(3):
        rounds.append(run_round(classgroup, previous, [b"alice%d" % i, b"bob"], 120))
        previous = rounds[-1].randomness
    assert verify_chain(classgroup, b"genesis", rounds, 120)
    edited = dataclasses.replace(rounds[1], contributions=(b"mallory",))
    assert not verify_chain(classgroup, b"genesis", [rounds[0], edited, rounds[2]], 120)
    assert not verify_chain(ClassGroup.from_seed(b"other", 192), b"genesis", rounds, 120)


def test_delay_removes_last_revealer_advantage():
    assert last_revealer_bias(4000, 2, float("inf"), seed=3) == pytest.approx(0.75, abs=0.03)
    assert last_revealer_bias(4000, 8, float("inf"), seed=3) > 0.98
    assert last_revealer_bias(4000, 8, 0, seed=3) == pytest.approx(0.5, abs=0.03)
