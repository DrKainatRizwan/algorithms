"""PBFT demo: scaling, Byzantine fault scenarios and crash recovery."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pbft_consensus import (BadVoteReplica, Cluster, EquivocatingPrimary, LyingReplica,  # noqa: E402
                            MutePrimary, PBFTConfig, check_client_results)


def build(f=1, seed=1, clients=3, ops=20, **kw):
    c = Cluster(f=f, seed=seed, **kw)
    for i in range(clients):
        c.add_client(f"c{i}", [f"incr k{i % 2}" for _ in range(ops)])
    return c


def row(name, c, r):
    ok = "ok" if r.safety_ok and check_client_results(c) else "VIOLATION"
    print(f"{name:<34}{r.completed:>4}/{r.expected:<4}{r.time:>7.2f}s "
          f"{r.mean_latency * 1000:>8.1f}ms {r.max_latency * 1000:>8.1f}ms "
          f"{r.messages:>7} {max(r.views):>4} {r.view_changes:>4}  {ok}")


print("== Scaling (3 clients x 20 ops, no faults) ==")
print(f"{'n (f)':<8}{'msgs/request':>14}{'mean latency ms':>18}")
for f in (1, 2, 3, 4):
    c = build(f=f)
    r = c.run(60)
    print(f"{3 * f + 1:<3}({f})  {r.messages / r.expected:>14.1f}{r.mean_latency * 1000:>18.1f}")

print("\n== Fault scenarios (n=4 unless noted, 60 requests) ==")
print(f"{'scenario':<34}{'done':>9}{'time':>8} {'mean lat':>10} {'max lat':>10} {'msgs':>7} {'view':>4} {'VCs':>4}  safety")
c = build(); row("fault-free", c, c.run(60))
c = build(byzantine={0: MutePrimary}); row("mute primary", c, c.run(60))
c = build(byzantine={0: EquivocatingPrimary}); row("equivocating primary", c, c.run(60))
c = build(byzantine={2: LyingReplica}); row("lying backup", c, c.run(60))
c = build(byzantine={1: BadVoteReplica}); row("bogus prepare/commit votes", c, c.run(60))
c = build(); c.crash_at(0.2, 0); row("primary crash at t=0.2s", c, c.run(60))
c = build(drop_rate=0.03, seed=4); row("3% message loss", c, c.run(60))
c = build(f=2, byzantine={0: MutePrimary, 1: MutePrimary}); row("f=2, two consecutive mute primaries", c, c.run(60))

print("\n== State transfer after partition ==")
cfg = PBFTConfig(checkpoint_interval=5, window=20)
c = Cluster(seed=6, config=cfg)
c.net.partition({0, 1, 2, "c0", "c1"}, {3})
c.add_client("c0", ["incr a"] * 30)
c.add_client("c1", ["incr b"] * 30, start=0.01)
c.add_client("c2", ["incr z"] * 30, start=3.1)
c.loop.schedule(3.0, c.net.heal)
c.loop.run(2.9)
print(f"replica 3 while isolated : executed {c.replicas[3].last_exec}, others {c.replicas[0].last_exec}")
r = c.run(60)
lag = c.replicas[3]
print(f"after heal + checkpoints : executed {lag.last_exec}, stable checkpoint {lag.low}, "
      f"state matches primary: {lag.chain[55] == c.replicas[0].chain[55]}")

print("\n== Beyond the fault bound (f=1, two crashes) ==")
c = build(clients=1, ops=5)
c.crash(2); c.crash(3)
r = c.run(20)
print(f"completed {r.completed}/{r.expected} (liveness lost), safety preserved: {r.safety_ok}")
