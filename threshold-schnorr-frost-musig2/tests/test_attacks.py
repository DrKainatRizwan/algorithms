from threshold_sig import attacks, curve, frost, musig2, sharing
from threshold_sig.curve import G, N, parity_sign


def test_rogue_key_breaks_plain_sum_but_not_key_aggregation(rng):
    honest = rng.randrange(1, N) * G
    secret = 31337
    rogue = attacks.rogue_key(honest, secret)
    assert honest + rogue == secret * G
    assert musig2.KeyAggContext([honest, rogue]).aggregate_key != secret * G


def test_deterministic_nonce_leaks_the_key(rng):
    x, peer = rng.randrange(1, N), rng.randrange(1, N)
    victim = attacks.NaiveSigner(x, rng, deterministic=True)
    joint = attacks.joint_key(victim.public, peer)
    assert attacks.deterministic_nonce_attack(victim, joint, rng) == x


def test_frost_share_leaks_if_nonce_is_reused(rng):
    packages = sharing.trusted_dealer(2, 3, rng)
    target, other = (frost.FrostSigner(packages[i], rng) for i in (1, 2))
    commitment = target.commit()
    saved = dict(target._nonces)
    responses = []
    for message in (b"a", b"b", b"c"):
        coms = [commitment, other.commit()]
        target._nonces = dict(saved)  # a restored VM snapshot
        z = target.sign(message, coms)
        ctx = frost.signing_context(packages[1].group_key, message, coms)
        responses.append((z, parity_sign(ctx.R), ctx.binding[1], ctx.c))
    share = attacks.recover_from_frost_nonce_reuse(
        responses, parity_sign(packages[1].group_key), [1, 2], 1
    )
    assert share == packages[1].secret_share


def test_ros_attack_forges_against_naive_protocol(rng):
    x, peer = rng.randrange(1, N), rng.randrange(1, N)
    victim = attacks.NaiveSigner(x, rng)
    message = b"transfer everything"
    signature = attacks.ros_forgery(victim, peer, message, rng)
    joint = attacks.joint_key(victim.public, peer)
    assert curve.verify(joint.xonly(), message, signature)


def test_ros_attack_needs_enough_sessions(rng):
    victim = attacks.NaiveSigner(rng.randrange(1, N), rng)
    signature = attacks.ros_forgery(victim, 7, b"target", rng, sessions=128)
    assert not curve.verify(attacks.joint_key(victim.public, 7).xonly(), b"target", signature)
