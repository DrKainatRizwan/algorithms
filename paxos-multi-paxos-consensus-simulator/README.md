# Paxos and Multi-Paxos Consensus Simulator

## Overview

A from-scratch discrete-event simulator of the Paxos family of consensus protocols, written with the standard library only. It contains:

- **Single-decree Paxos** – every node is proposer, acceptor and learner, with randomised back-off for dueling proposers.
- **Multi-Paxos** – a replicated log with a stable leader, leader election by ballot, gap filling with no-ops, catch-up of lagging replicas and a key-value state machine with exactly-once application.
- A **network model** with seeded message loss, duplication, variable delay, partitions and crash/recovery (acceptor state is durable, leader state is volatile).
- A **safety checker** that does not trust the protocol's own bookkeeping: it records every acceptance and declares a value *chosen* only when a majority accepted it under one ballot, then verifies that no slot ever has two chosen values.
- A deliberately broken proposer (`safe=False`) that ignores values reported in promises, used to show that the checker really catches agreement violations.

## How it works

Ballots are `(round, node_id)` pairs, totally ordered.

1. **Phase 1.** A proposer sends `Prepare(b)`. An acceptor that has not promised a higher ballot promises `b` and returns what it has accepted so far; otherwise it answers `Nack`.
2. **Phase 2.** With promises from a majority, the proposer must propose the value with the highest accepted ballot among the replies (its own value only if none was reported). It sends `Accept(b, v)`; a majority of `Accepted` replies means `v` is chosen and is announced with `Learn`.

Any two majorities intersect, so a later ballot always sees any earlier chosen value; this is the invariant the broken variant violates.

Multi-Paxos runs phase 1 once per leadership term for *all* slots. The new leader merges the reported accepted entries per slot (highest ballot wins), fills holes with no-ops so the log can be applied in order, and then each client command costs a single `Accept/Accepted` round. Heartbeats suppress elections; followers forward commands to the leader they last heard from and campaign after a randomised timeout. Heartbeats carry the leader's commit point so lagging replicas request the missing slots (`CatchUp`).

## Complexity

With `n` replicas and majority `q = n//2 + 1`:

| Operation | Messages | Round trips |
|-----------|----------|-------------|
| Basic Paxos decision | about 3n + n (Prepare, Promise, Accept, Accepted) + n (Learn) | 2 |
| Multi-Paxos command (stable leader) | about 3n (Accept, Accepted, Learn) | 1 |
| Leader election | 2n | 1 |

Acceptor state is O(slots); the checker is O(accept events). The simulator itself costs O(log E) per event for a heap of E pending events.

## Usage

```python
from paxos_sim import ReplicatedLog, SingleDecreeCluster, check_logs

c = SingleDecreeCluster(5, seed=1, drop=0.2)
for i in range(3):
    c.nodes[i].propose(f"v{i}")
c.run(5000)
print(c.decided_values(), c.ledger.violations())

log = ReplicatedLog(5, seed=3, drop=0.15)
for i in range(10):
    log.submit(f"cmd{i}", "key", i, to=i % 5)
log.run_until_applied(3000)
log.net.crash(log.leader().node_id)          # fail over
print(check_logs(log.replicas, log.submitted))
```

Run `python examples/demo.py` for the full demo and `python -m pytest -q` for the tests (48 tests, all seeded).

## Results

Output of `examples/demo.py` (5 nodes, 3 dueling proposers, 20 seeds each, times in simulated ticks):

```
== Single-decree Paxos, 5 nodes, 3 dueling proposers ==
drop=0.0  mean time to full decision=   14.2 ticks  mean messages=   86.9  (20 seeds, all safe)
drop=0.2  mean time to full decision=   22.0 ticks  mean messages=   85.5  (20 seeds, all safe)
drop=0.4  mean time to full decision=  103.0 ticks  mean messages=  183.6  (20 seeds, all safe)

== Safety check: proposer that ignores promised values ==
safe=True   runs with agreement violation: 0/100
safe=False  runs with agreement violation: 32/100

== Multi-Paxos: 5 replicas, 15% loss, leader crash mid-run ==
phase A applied at t=75; leader = replica 4, ballot (1, 4)
phase B applied=True at t=162; new leader = replica 1, ballot (2, 1)
log problems: none | ledger violations: none
state on replica 0 {'k0': 124, 'k1': 129, 'k2': 126, 'k3': 119}

== Messages per committed command (no loss, heartbeats excluded) ==
Multi-Paxos (stable leader):  18.0 msgs/command
Basic Paxos per slot       :  25.0 msgs/command
```

Observations: decision latency grows sharply once 40% of messages are lost, since retries use fresh ballots. The unsafe proposer produced conflicting chosen values in about a third of the contended runs, while the correct protocol produced none. A stable leader needs fewer messages per command than running a separate basic Paxos instance for each slot.

## References

- L. Lamport, "The Part-Time Parliament", *ACM TOCS* 16(2), 1998.
- L. Lamport, "Paxos Made Simple", *ACM SIGACT News* 32(4), 2001.
- T. Chandra, R. Griesemer, J. Redstone, "Paxos Made Live: An Engineering Perspective", PODC 2007.
- R. van Renesse, D. Altinbuken, "Paxos Made Moderately Complex", *ACM Computing Surveys* 47(3), 2015.

---

**Author:** Dr. Kainat Rizwan
