"""Demonstration: dueling proposers, broken Paxos, failover and message cost."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from paxos_sim import ReplicatedLog, SingleDecreeCluster, check_logs  # noqa: E402


def single_decree_section() -> None:
    print("== Single-decree Paxos, 5 nodes, 3 dueling proposers ==")
    for drop in (0.0, 0.2, 0.4):
        times, msgs = [], []
        for seed in range(20):
            c = SingleDecreeCluster(5, seed, drop=drop, dup=0.05)
            for i in range(3):
                c.nodes[i].propose(f"v{i}")
            assert c.run(20000)
            assert not c.ledger.violations() and len(c.decided_values()) == 1
            times.append(c.net.now)
            msgs.append(c.net.total_sent())
        print(f"drop={drop:.1f}  mean time to full decision={sum(times)/20:7.1f} ticks"
              f"  mean messages={sum(msgs)/20:7.1f}  (20 seeds, all safe)")

    print("\n== Safety check: proposer that ignores promised values ==")
    for safe in (True, False):
        bad = 0
        for seed in range(100):
            c = SingleDecreeCluster(5, seed, safe=safe, backoff=3)
            for i in range(5):
                c.nodes[i].propose(f"v{i}")
            c.run(500)
            bad += bool(c.ledger.violations())
        print(f"safe={safe!s:5}  runs with agreement violation: {bad}/100")


def multi_paxos_section() -> None:
    print("\n== Multi-Paxos: 5 replicas, 15% loss, leader crash mid-run ==")
    L = ReplicatedLog(5, seed=3, drop=0.15, dup=0.05)
    for i in range(30):
        L.submit(f"a{i}", f"k{i % 4}", i, to=i % 5)
    L.run_until_applied(3000)
    old = L.leader()
    print(f"phase A applied at t={L.net.now}; leader = replica {old.node_id}, ballot {old.ballot}")
    L.net.crash(old.node_id)
    alive = [r.node_id for r in L.alive()]
    for i in range(30):
        L.submit(f"b{i}", f"k{i % 4}", 100 + i, to=alive[i % 4])
    ok = L.run_until_applied(5000)
    new = L.leader()
    print(f"phase B applied={ok} at t={L.net.now}; new leader = replica {new.node_id}, ballot {new.ballot}")
    print("log problems:", check_logs(L.replicas, L.submitted) or "none",
          "| ledger violations:", L.ledger.violations() or "none")
    print("state on replica", alive[0], dict(sorted(L.replicas[alive[0]].store.items())))

    print("\n== Messages per committed command (no loss, heartbeats excluded) ==")
    cmds = 40
    L = ReplicatedLog(5, seed=1)
    L.submit("warm", "k", 0, to=0)
    L.run_until_applied(500)
    base = L.net.total_sent()
    for i in range(cmds):
        L.submit(f"c{i}", "k", i, to=0)
    L.run_until_applied(2000)
    multi = (L.net.total_sent() - base) / cmds
    total = 0
    for i in range(cmds):
        c = SingleDecreeCluster(5, seed=i)
        c.nodes[0].propose(i)
        c.run(500)
        total += c.net.total_sent()
    print(f"Multi-Paxos (stable leader): {multi:5.1f} msgs/command")
    print(f"Basic Paxos per slot       : {total / cmds:5.1f} msgs/command")


if __name__ == "__main__":
    single_decree_section()
    multi_paxos_section()
