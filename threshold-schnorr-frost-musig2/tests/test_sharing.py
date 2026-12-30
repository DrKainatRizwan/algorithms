from dataclasses import replace
from itertools import combinations

import pytest

from threshold_sig import sharing
from threshold_sig.curve import G


def test_any_quorum_reconstructs_the_same_secret(rng):
    packages = sharing.trusted_dealer(3, 5, rng, secret=424242)
    for quorum in combinations(packages, 3):
        assert sharing.reconstruct({i: packages[i].secret_share for i in quorum}) == 424242
    assert sharing.reconstruct({i: packages[i].secret_share for i in (1, 2)}) != 424242


def test_dkg_disqualifies_cheating_dealers(rng):
    t, n = 3, 5
    messages = [sharing.deal(i, t, n, rng) for i in range(1, n + 1)]
    bad_shares = dict(messages[1].shares)
    bad_shares[4] += 1
    messages[1] = replace(messages[1], shares=bad_shares)
    R, z = messages[3].proof
    messages[3] = replace(messages[3], proof=(R, z + 1))
    packages, disqualified = sharing.run_dkg(t, n, rng, messages)
    assert disqualified == [2, 4]
    secret = sharing.reconstruct({i: packages[i].secret_share for i in (1, 3, 5)})
    assert secret * G == packages[1].group_key


def test_refresh_keeps_key_but_breaks_old_shares(rng):
    old = sharing.trusted_dealer(3, 4, rng, secret=99)
    new = sharing.refresh_shares(old, rng)
    assert new[1].group_key == old[1].group_key
    assert all(new[i].secret_share != old[i].secret_share for i in old)
    assert sharing.reconstruct({i: new[i].secret_share for i in (2, 3, 4)}) == 99
    mixed = {1: old[1].secret_share, 2: new[2].secret_share, 3: new[3].secret_share}
    assert sharing.reconstruct(mixed) != 99


def test_repair_restores_a_lost_share(rng):
    packages = sharing.trusted_dealer(3, 5, rng)
    helpers = [packages[i] for i in (1, 3, 5)]
    assert sharing.repair_share(4, helpers, rng) == packages[4].secret_share
    with pytest.raises(ValueError):
        sharing.repair_share(4, helpers[:2], rng)
