import random

import pytest

from delay_proofs import ClassGroup, Form, RSAGroup
from delay_proofs import numtheory as nt


def test_primality_matches_trial_division():
    for n in range(2, 3000):
        assert nt.is_probable_prime(n) == all(n % d for d in range(2, int(n**0.5) + 1))
    assert not nt.is_probable_prime(561 * 1105)


def test_square_roots_for_both_residue_classes():
    for p in (10007, 10009, 40961):
        for a in range(1, 60):
            if nt.jacobi(a, p) == 1:
                assert pow(nt.sqrt_mod_prime(a, p), 2, p) == a


@pytest.mark.parametrize("p,h", [(23, 3), (47, 5), (71, 7), (167, 11)])
def test_known_class_numbers(p, h):
    assert len(ClassGroup(-p).enumerate_forms()) == h


def test_class_group_axioms_exhaustive():
    group = ClassGroup(-1087)
    forms = group.enumerate_forms()
    order = len(forms)
    assert order % 2 == 1
    for a in forms:
        assert group.mul(a, group.identity) == a
        assert group.mul(a, group.inverse(a)) == group.identity
        assert group.power(a, order) == group.identity
        for b in forms:
            assert group.mul(a, b) == group.mul(b, a)
            assert group.mul(a, b) in forms
    rng = random.Random(0)
    for _ in range(200):
        a, b, c = (rng.choice(forms) for _ in range(3))
        assert group.mul(group.mul(a, b), c) == group.mul(a, group.mul(b, c))


def test_large_class_group_consistency(classgroup):
    a = classgroup.hash_to_element(b"a")
    b = classgroup.hash_to_element(b"b")
    assert classgroup.contains(a) and classgroup.contains(b)
    assert classgroup.square(classgroup.mul(a, b)) == classgroup.mul(
        classgroup.square(a), classgroup.square(b)
    )
    assert classgroup.mul(classgroup.power(a, 57), classgroup.power(a, -57)) == classgroup.identity
    assert not classgroup.contains(Form(a.a, a.b, a.c + 1))


def test_rsa_quotient_identifies_negatives(rsa):
    group, _ = rsa
    assert group.canonical(group.modulus - 1) == 1
    assert not group.contains(group.modulus - 1)
    assert RSAGroup(group.modulus, quotient=False).contains(group.modulus - 1)
