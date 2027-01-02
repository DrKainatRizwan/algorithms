import pytest

from delay_proofs import (
    PietrzakProof,
    WesolowskiProof,
    aggregate_prove,
    aggregate_verify,
    evaluate,
    pietrzak_prove,
    pietrzak_verify,
    wesolowski_prove,
    wesolowski_verify,
)
from delay_proofs.proofs import quotient_power, quotient_power_windowed


def groups(rsa, classgroup):
    return [rsa[0], classgroup]


def test_trapdoor_agrees_with_sequential_squaring(rsa):
    group, phi = rsa
    x = group.hash_to_element(b"x")
    y, _ = evaluate(group, x, 500)
    assert y == group.power(x, pow(2, 500, phi))


@pytest.mark.parametrize("delay", [0, 1, 2, 7, 127, 128, 129, 300])
def test_both_proofs_complete(rsa, classgroup, delay):
    for group in groups(rsa, classgroup):
        x = group.hash_to_element(b"x")
        y, wes = wesolowski_prove(group, x, delay)
        assert wesolowski_verify(group, x, y, delay, wes)
        y2, pie = pietrzak_prove(group, x, delay)
        assert y2 == y
        assert pietrzak_verify(group, x, y, delay, pie)


def test_proofs_reject_wrong_statements(rsa, classgroup):
    for group in groups(rsa, classgroup):
        x = group.hash_to_element(b"x")
        y, wes = wesolowski_prove(group, x, 200)
        _, pie = pietrzak_prove(group, x, 200)
        bad = group.square(y)
        assert not wesolowski_verify(group, x, bad, 200, wes)
        assert not wesolowski_verify(group, x, y, 201, wes)
        assert not wesolowski_verify(group, x, y, 200, WesolowskiProof(group.square(wes.pi)))
        assert not pietrzak_verify(group, x, bad, 200, pie)
        assert not pietrzak_verify(group, x, y, 201, pie)
        assert not pietrzak_verify(group, x, y, 200, PietrzakProof(pie.midpoints[:-1]))
        tampered = (group.square(pie.midpoints[0]), *pie.midpoints[1:])
        assert not pietrzak_verify(group, x, y, 200, PietrzakProof(tampered))


@pytest.mark.parametrize("kappa,gamma", [(1, 1), (3, 1), (4, 3), (5, 7)])
@pytest.mark.parametrize("delay", [5, 200, 1001])
def test_windowed_prover_matches_long_division(rsa, kappa, gamma, delay):
    group, _ = rsa
    x = group.hash_to_element(b"x")
    # A small divisor exercises non-zero digits in the final partial window.
    for prime in (3, 1000003, (1 << 127) - 1):
        _, checkpoints = evaluate(group, x, delay, kappa * gamma)
        fast = quotient_power_windowed(group, checkpoints, delay, prime, kappa, gamma)
        assert fast == quotient_power(group, x, delay, prime)
        assert fast == group.power(x, (1 << delay) // prime)


@pytest.mark.parametrize("cached", [1, 3, 5])
def test_cached_pietrzak_prover_is_identical(rsa, classgroup, cached):
    for group in groups(rsa, classgroup):
        x = group.hash_to_element(b"x")
        assert pietrzak_prove(group, x, 256, cached) == pietrzak_prove(group, x, 256)
    with pytest.raises(ValueError):
        pietrzak_prove(group, x, 100, 3)


def test_aggregated_proof(classgroup):
    xs = [classgroup.hash_to_element(bytes([i])) for i in range(4)]
    ys = [evaluate(classgroup, x, 150)[0] for x in xs]
    proof = aggregate_prove(classgroup, xs, ys, 150)
    assert aggregate_verify(classgroup, xs, ys, 150, proof)
    assert not aggregate_verify(classgroup, xs, [ys[1], ys[0], *ys[2:]], 150, proof)
    assert not aggregate_verify(classgroup, [], [], 150, proof)
