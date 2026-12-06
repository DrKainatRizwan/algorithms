from dataclasses import replace

import pytest

from pbft_consensus import (BadVoteReplica, Cluster, EquivocatingPrimary, KeyRing, KVStore,
                            LyingReplica, MutePrimary, PBFTConfig, check_agreement,
                            check_client_results)
from pbft_consensus.messages import (Commit, NewView, NULL_DIGEST, PrePrepare, Request,
                                     ViewChange, chain_digest, digest_of)


def workload(cluster: Cluster, clients: int = 3, ops: int = 12) -> None:
    for i in range(clients):
        cluster.add_client(f"c{i}", [f"incr k{i % 2}" for _ in range(ops)])


def run(seed=1, f=1, until=120.0, clients=3, ops=12, **kw):
    c = Cluster(f=f, seed=seed, **kw)
    workload(c, clients, ops)
    return c, c.run(until)


# ------------------------------------------------------------- basics
def test_kvstore_semantics():
    kv = KVStore()
    assert kv.apply("set a 1") == "OK"
    assert kv.apply("get a") == "1"
    assert kv.apply("incr a") == "2"
    assert kv.apply("append a x") == "2x"
    assert kv.apply("get zz") == "nil"
    assert kv.apply("bogus") == "ERR"


def test_signatures_detect_tampering():
    ring = KeyRing(7)
    req = ring.signer("c").sign(Request("c", 1, "set a 1"))
    assert ring.verify(req)
    assert not ring.verify(replace(req, op="set a 2"))
    assert not ring.verify(replace(req, client="d"))
    assert not ring.verify(Request("c", 1, "set a 1"))
    assert not KeyRing(8).verify(req)


def test_normal_case_all_complete_without_view_change():
    c, r = run()
    assert r.completed == r.expected == 36
    assert r.view_changes == 0 and r.views == [0] * 4
    assert r.safety_ok and check_client_results(c)
    assert all(rep.last_exec == 36 for rep in c.replicas)
    assert len({rep.chain[-1] for rep in c.replicas}) == 1


def test_state_machine_replicas_converge():
    c, _ = run(ops=10)
    assert len({tuple(sorted(rep.app.data.items())) for rep in c.replicas}) == 1
    assert c.replicas[0].app.data == {"k0": "20", "k1": "10"}


def test_deterministic_given_seed():
    a = run(seed=5, byzantine={0: MutePrimary})[1]
    b = run(seed=5, byzantine={0: MutePrimary})[1]
    assert (a.time, a.messages, a.latencies) == (b.time, b.messages, b.latencies)


def test_message_complexity_is_quadratic_in_n():
    per_req = {}
    for f in (1, 2, 3):
        c, r = run(f=f, clients=1, ops=20)
        per_req[f] = r.messages / 20
    assert per_req[2] > 2.2 * per_req[1]
    assert per_req[3] > 1.7 * per_req[2]


# --------------------------------------------------- fault injection
def test_crashed_primary_triggers_view_change():
    c = Cluster(seed=2)
    workload(c)
    c.crash_at(0.15, 0)
    r = c.run(120)
    assert r.completed == r.expected
    assert all(v >= 1 for v in r.views) and r.safety_ok


def test_mute_primary_is_replaced():
    c, r = run(byzantine={0: MutePrimary})
    assert r.completed == r.expected and r.safety_ok
    assert min(r.views) >= 1 and check_client_results(c)


def test_equivocating_primary_cannot_break_agreement():
    c, r = run(byzantine={0: EquivocatingPrimary})
    assert r.completed == r.expected
    assert r.safety_ok and check_agreement(c.honest)
    assert min(r.views) >= 1


def test_lying_replica_outvoted_by_f_plus_one_matching_replies():
    c, r = run(byzantine={2: LyingReplica})
    assert r.completed == r.expected
    assert all(not res.startswith("forged") for cl in c.clients for res in cl.results)
    assert check_client_results(c)


def test_bad_votes_do_not_stall_the_group():
    c, r = run(byzantine={3: BadVoteReplica})
    assert r.completed == r.expected and r.view_changes == 0 and r.safety_ok


def test_two_faults_with_f_equals_two():
    c, r = run(f=2, byzantine={0: MutePrimary, 1: MutePrimary})
    assert r.completed == r.expected and r.safety_ok
    assert min(r.views) >= 2


def test_more_than_f_faults_loses_liveness_but_not_safety():
    c = Cluster(seed=3)
    workload(c, clients=1, ops=5)
    c.crash(2)
    c.crash(3)
    r = c.run(30)
    assert r.completed < r.expected
    assert r.safety_ok


def test_message_loss_preserves_safety_and_liveness():
    c, r = run(seed=4, drop_rate=0.03)
    assert r.completed == r.expected and r.safety_ok and check_client_results(c)


# ------------------------------------------- checkpoints and recovery
def test_checkpoints_garbage_collect_the_log():
    c, _ = run(ops=20)
    for rep in c.replicas:
        assert rep.low >= 50
        assert all(seq > rep.low for _, seq in rep.slots)
        assert len(rep.stable_proof) >= rep.quorum


def test_lagging_replica_catches_up_by_state_transfer():
    cfg = PBFTConfig(checkpoint_interval=5, window=20)
    c = Cluster(seed=6, config=cfg)
    c.net.partition({0, 1, 2, "c0", "c1"}, {3})
    c.add_client("c0", [f"incr a" for _ in range(30)])
    c.add_client("c1", [f"incr b" for _ in range(30)], start=0.01)
    c.loop.schedule(3.0, c.net.heal)
    # keep traffic flowing after healing so checkpoints reach the laggard
    c.add_client("c2", ["incr z"] * 30, start=3.1)
    r = c.run(60)
    assert r.completed == r.expected
    lag = c.replicas[3]
    assert lag.last_exec >= 55 and lag.low >= 55
    assert lag.chain[55] == c.replicas[0].chain[55]
    assert r.safety_ok


def test_duplicate_requests_execute_once():
    c = Cluster(seed=8, client_timeout=0.01)  # aggressive retransmission
    c.add_client("c0", ["incr x"] * 10)
    r = c.run(60)
    assert r.completed == 10
    assert c.clients[0].retransmits > 0
    assert all(rep.app.data["x"] == "10" for rep in c.replicas)


# ------------------------------------------------ message validation
def test_forged_preprepare_from_non_primary_is_ignored():
    c = Cluster(seed=9)
    backup = c.replicas[2]
    req = c.ring.signer("c0").sign(Request("c0", 1, "set a 1"))
    forged = c.ring.signer(1).sign(PrePrepare(0, 1, digest_of(req), req, 1))
    backup.receive(forged)
    assert not backup.slots


def test_preprepare_with_bad_digest_or_client_signature_rejected():
    c = Cluster(seed=9)
    backup = c.replicas[1]
    good = c.ring.signer("c0").sign(Request("c0", 1, "set a 1"))
    pp = c.ring.signer(0).sign(PrePrepare(0, 1, "deadbeef", good, 0))
    backup.receive(pp)
    unsigned = Request("c0", 2, "set a 2")
    pp2 = c.ring.signer(0).sign(PrePrepare(0, 2, digest_of(unsigned), unsigned, 0))
    backup.receive(pp2)
    assert not backup.slots


def test_invalid_new_view_rejected():
    c = Cluster(seed=10)
    backup = c.replicas[2]
    vcs = tuple(c.ring.signer(i).sign(ViewChange(1, 0, (), (), i)) for i in (0, 1))  # only 2 < 2f+1
    nv = c.ring.signer(1).sign(NewView(1, vcs, (), 1))
    backup.receive(nv)
    assert backup.view == 0 and not backup.in_view_change


def test_new_view_with_tampered_preprepare_set_rejected():
    c = Cluster(seed=10)
    backup = c.replicas[2]
    vcs = tuple(c.ring.signer(i).sign(ViewChange(1, 0, (), (), i)) for i in (0, 1, 3))
    bogus = c.ring.signer(1).sign(PrePrepare(1, 1, NULL_DIGEST, None, 1))
    nv = c.ring.signer(1).sign(NewView(1, vcs, (bogus,), 1))  # O should be empty
    backup.receive(nv)
    assert backup.view == 0
    good = c.ring.signer(1).sign(NewView(1, vcs, (), 1))
    backup.receive(good)
    assert backup.view == 1 and not backup.in_view_change


def test_view_change_preserves_prepared_requests():
    """A request prepared at a quorum in view 0 must be re-proposed with the same
    digest in view 1 even if the primary dies before anyone commits it."""
    c = Cluster(seed=11)
    c.add_client("c0", ["set a 1", "set b 2", "incr a"])
    # Drop every Commit message so nothing commits in view 0, then crash the primary.
    real_send = c.net.send

    def filtered(src, dst, msg):
        if isinstance(msg, Commit) and msg.view == 0:
            return
        real_send(src, dst, msg)

    c.net.send = filtered
    c.crash_at(0.3, 0)
    r = c.run(60)
    assert r.completed == 3 and r.safety_ok
    prepared_digests = {rep.executed[0].op for rep in c.honest}
    assert prepared_digests == {"set a 1"}
    assert c.clients[0].results == ["OK", "OK", "2"]


def test_chain_digest_depends_on_history():
    r1 = Request("c", 1, "set a 1")
    r2 = Request("c", 2, "set a 2")
    a = chain_digest(chain_digest("g", r1), r2)
    b = chain_digest(chain_digest("g", r2), r1)
    assert a != b
