from itertools import combinations

import pytest

from threshold_sig import curve, frost, musig2, roast, sharing
from threshold_sig.curve import N
from threshold_sig.roast import Behaviour


def test_every_frost_quorum_yields_a_bip340_signature(rng):
    packages, _ = sharing.run_dkg(3, 5, rng)
    public = packages[1].group_key.xonly()
    for index, quorum in enumerate(combinations(packages, 3)):
        message = f"tx {index}".encode()
        signature = frost.sign_with_quorum(packages, quorum, message, rng)
        assert curve.verify(public, message, signature)


def test_frost_identifies_the_cheater(rng):
    packages = sharing.trusted_dealer(3, 4, rng)
    signers = [frost.FrostSigner(packages[i], rng) for i in (1, 2, 4)]
    coms = [s.commit() for s in signers]
    shares = {s.identifier: s.sign(b"m", coms) for s in signers}
    shares[2] = (shares[2] + 5) % N
    context = frost.signing_context(packages[1].group_key, b"m", coms)
    with pytest.raises(frost.CheatingSigner) as error:
        frost.aggregate(context, shares, packages[1].verification_shares)
    assert error.value.culprits == [2]


def test_frost_refuses_nonce_reuse_and_small_quorums(rng):
    packages = sharing.trusted_dealer(2, 3, rng)
    a, b = (frost.FrostSigner(packages[i], rng) for i in (1, 2))
    coms = [a.commit(), b.commit()]
    a.sign(b"first", coms)
    with pytest.raises(ValueError, match="already used"):
        a.sign(b"second", coms)
    with pytest.raises(ValueError, match="fewer than t"):
        b.sign(b"first", coms[1:])


@pytest.mark.parametrize("fault", [Behaviour.SILENT, Behaviour.INVALID])
def test_roast_terminates_within_bound(rng, fault):
    t, n = 3, 7
    packages = sharing.trusted_dealer(t, n, rng)
    behaviours = {i: fault for i in range(1, n - t + 1)}
    result = roast.run_roast(packages, b"block 7", behaviours, rng)
    assert curve.verify(packages[1].group_key.xonly(), b"block 7", result.signature)
    assert result.sessions <= n - t + 1
    assert set(result.signers) == {5, 6, 7}
    assert result.malicious <= set(behaviours)


def test_roast_fails_without_enough_honest_signers(rng):
    packages = sharing.trusted_dealer(3, 4, rng)
    faults = {1: Behaviour.SILENT, 2: Behaviour.INVALID}
    with pytest.raises(RuntimeError):
        roast.run_roast(packages, b"m", faults, rng)


def test_musig2_signatures_verify_for_various_group_sizes(rng):
    for size in (1, 2, 5):
        signers = [musig2.MuSigSigner(rng.randrange(1, N), rng) for _ in range(size)]
        for trial in range(3):
            message = f"{size}-{trial}".encode()
            public, signature = musig2.sign_all(signers, message)
            assert curve.verify(public, message, signature)


def test_musig2_partial_verification_and_membership(rng):
    signers = [musig2.MuSigSigner(rng.randrange(1, N), rng) for _ in range(3)]
    keyagg = musig2.KeyAggContext([s.public for s in signers])
    nonces = [s.commit() for s in signers]
    aggnonce = musig2.aggregate_nonces(nonces)
    session = musig2.session_values(keyagg, aggnonce, b"m")
    for signer, nonce in zip(signers, nonces):
        partial = signer.sign(keyagg, nonce, aggnonce, b"m")
        assert musig2.verify_partial(keyagg, session, signer.public, nonce, partial)
        assert not musig2.verify_partial(keyagg, session, signer.public, nonce, partial + 1)
    with pytest.raises(ValueError):
        keyagg.coefficient(musig2.MuSigSigner(5, rng).public)
