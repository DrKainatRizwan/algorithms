"""Deterministic tests for the Paxos simulator."""
import pytest

from paxos_sim import (NOOP, Ledger, Network, ReplicatedLog, SingleDecreeCluster,
                       check_logs)


def single(seed, proposers=3, **kw):
    c = SingleDecreeCluster(5, seed, **kw)
    for i in range(proposers):
        c.nodes[i].propose(f"v{i}")
    return c


def test_single_proposer_decides_own_value():
    c = single(1, proposers=1)
    assert c.run(500)
    assert c.decided_values() == {"v0"}
    assert c.ledger.violations() == []


@pytest.mark.parametrize("seed", range(15))
def test_dueling_proposers_agree(seed):
    c = single(seed, dup=0.1)
    assert c.run(5000)
    assert len(c.decided_values()) == 1
    assert c.ledger.violations() == []


@pytest.mark.parametrize("seed", range(10))
def test_agreement_under_message_loss(seed):
    c = single(seed, drop=0.3)
    assert c.run(8000)
    assert len(c.decided_values()) == 1
    assert c.ledger.violations() == []


def test_single_decree_survives_minority_crash():
    c = SingleDecreeCluster(5, seed=3)
    c.net.crash(3)
    c.net.crash(4)
    c.nodes[0].propose("x")
    assert c.run(2000)
    assert c.decided_values() == {"x"}


def test_no_progress_without_majority():
    c = SingleDecreeCluster(5, seed=3)
    for i in (2, 3, 4):
        c.net.crash(i)
    c.nodes[0].propose("x")
    c.net.run(300)
    assert not c.nodes[0].has_decided
    assert c.ledger.chosen() == {}


def test_later_proposer_adopts_chosen_value():
    c = SingleDecreeCluster(5, seed=2)
    c.nodes[0].propose("first")
    assert c.run(1000)
    c.nodes[1].has_decided = False  # pretend it missed the decision
    c.nodes[1].decided = None
    c.nodes[1].propose("second")
    c.net.run(c.net.now + 500)
    assert c.ledger.chosen()[0] == {"first"}
    assert c.nodes[1].decided == "first"


def test_unsafe_proposer_is_caught_by_checker():
    caught = 0
    for seed in range(40):
        c = SingleDecreeCluster(5, seed, safe=False, backoff=3)
        for i in range(5):
            c.nodes[i].propose(f"v{i}")
        c.run(500)
        caught += bool(c.ledger.violations())
    assert caught > 0
    for seed in range(40):
        c = SingleDecreeCluster(5, seed, safe=True, backoff=3)
        for i in range(5):
            c.nodes[i].propose(f"v{i}")
        c.run(500)
        assert c.ledger.violations() == []


def test_ledger_detects_conflicting_choices():
    led = Ledger(3)
    led.record_accept(0, 0, (1, 0), "a")
    led.record_accept(1, 0, (1, 0), "a")
    led.record_accept(1, 0, (2, 1), "b")
    led.record_accept(2, 0, (2, 1), "b")
    assert any("multiple values" in v for v in led.violations())


def test_network_partition_and_crash_drop_messages():
    from paxos_sim.network import Node

    class Sink(Node):
        def __init__(self, i):
            self.node_id, self.got = i, []

        def on_message(self, src, msg):
            self.got.append(msg)

    net = Network(seed=0)
    nodes = [Sink(i) for i in range(3)]
    for nd in nodes:
        net.register(nd)
    net.partition({0}, {1, 2})
    net.send(0, 1, "a")
    net.send(1, 2, "b")
    net.crash(2)
    net.send(1, 2, "c")
    net.run(20)
    assert nodes[1].got == [] and nodes[2].got == []
    net.heal()
    net.recover(2)
    net.send(0, 1, "d")
    net.run(40)
    assert nodes[1].got == ["d"]


def test_replicated_log_applies_in_order_everywhere():
    L = ReplicatedLog(5, seed=0)
    for i in range(12):
        L.submit(f"c{i}", "k", i, to=i % 5)
    assert L.run_until_applied(1500)
    assert check_logs(L.replicas, L.submitted) == []
    logs = [[c[0] for c in r.applied_log] for r in L.replicas]
    assert all(lg == logs[0] for lg in logs)
    assert sorted(logs[0]) == sorted(f"c{i}" for i in range(12))
    assert all(r.store["k"] == L.replicas[0].store["k"] for r in L.replicas)


@pytest.mark.parametrize("seed", range(6))
def test_replicated_log_with_loss_and_duplication(seed):
    L = ReplicatedLog(5, seed=seed, drop=0.15, dup=0.1)
    for i in range(15):
        L.submit(f"c{i}", f"k{i % 3}", i, to=i % 5)
    assert L.run_until_applied(3000)
    assert check_logs(L.replicas, L.submitted) == []
    assert L.ledger.violations() == []


@pytest.mark.parametrize("seed", range(5))
def test_leader_crash_failover(seed):
    L = ReplicatedLog(5, seed=seed)
    for i in range(8):
        L.submit(f"a{i}", "k", i, to=i % 5)
    assert L.run_until_applied(1500)
    old = L.leader()
    assert old is not None
    L.net.crash(old.node_id)
    survivor = next(r.node_id for r in L.alive())
    for i in range(8):
        L.submit(f"b{i}", "k", 100 + i, to=survivor)
    assert L.run_until_applied(3000)
    new = L.leader()
    assert new is not None and new.node_id != old.node_id
    assert check_logs(L.replicas, L.submitted) == []
    assert L.ledger.violations() == []


def test_recovered_replica_catches_up():
    L = ReplicatedLog(5, seed=4)
    L.net.crash(4)
    for i in range(6):
        L.submit(f"c{i}", "k", i, to=0)
    assert L.run_until_applied(1500)
    assert L.replicas[4].applied == 0
    L.net.recover(4)
    L.run_until_applied(1500)
    L.run_for(200)
    assert L.replicas[4].applied_ids == L.replicas[0].applied_ids


def test_partitioned_minority_cannot_commit():
    L = ReplicatedLog(5, seed=5)
    L.net.partition({0, 1}, {2, 3, 4})
    L.submit("m", "k", 1, to=0)
    L.run_for(400)
    assert "m" not in L.replicas[0].applied_ids
    L.net.heal()
    assert L.run_until_applied(2000)
    assert check_logs(L.replicas, L.submitted) == []


def test_duplicate_submission_applied_once():
    L = ReplicatedLog(3, seed=1)
    for to in (0, 1, 2):
        L.submit("dup", "k", 7, to=to)
        L.submitted.pop()
    L.submitted.append("dup")
    assert L.run_until_applied(1000)
    for r in L.replicas:
        assert [c[0] for c in r.applied_log] == ["dup"]


def test_new_leader_fills_gaps_with_noops():
    L = ReplicatedLog(3, seed=0)
    L.submit("x", "k", 1, to=0)
    assert L.run_until_applied(800)
    leader = L.leader()
    # plant an accepted value in slot 2 on a follower, leaving slot 1 empty
    follower = next(r for r in L.replicas if r is not leader)
    follower.accepted[2] = ((leader.ballot[0], leader.node_id), ("orphan", "k", 9))
    L.net.crash(leader.node_id)
    other = next(r for r in L.alive() if r is not follower)
    L.submit("y", "k", 2, to=other.node_id)
    assert L.run_until_applied(3000)
    new = L.leader()
    assert new.chosen[1] == NOOP
    assert new.chosen[2][0] == "orphan"
