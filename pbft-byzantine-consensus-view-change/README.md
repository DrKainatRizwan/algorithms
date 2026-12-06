# PBFT Byzantine Consensus Simulator with View Changes and Fault Injection

## Overview

A from-scratch discrete-event simulator of **Practical Byzantine Fault Tolerance** (Castro & Liskov). A group of `n = 3f + 1` replicas keeps a replicated key-value store consistent and live while up to `f` replicas behave arbitrarily. The simulator includes the full protocol: three-phase normal-case ordering, checkpoints with log garbage collection, view changes with verifiable certificates, and state transfer for replicas that fall behind. Faults are injected through Byzantine replica subclasses, crashes, message loss and network partitions, and correctness is verified by explicit invariants (agreement, validity, client-result consistency).

Pure standard-library Python 3.12; everything is deterministic given a seed.

## How it works

* **Normal case.** A client sends a signed request to the primary of the current view `v` (`primary = v mod n`). The primary assigns a sequence number and multicasts `PRE-PREPARE`. Backups multicast `PREPARE`; a replica is *prepared* once it holds the pre-prepare and `2f` matching prepares from distinct backups. It then multicasts `COMMIT`, and is *committed-local* with `2f + 1` matching commits. Requests execute in sequence order. The client accepts a result after `f + 1` matching replies.
* **Checkpoints.** Every `K` requests replicas sign the hash-chain digest of their state. `2f + 1` matching checkpoints make a sequence number *stable*: older log entries are discarded and the low/high water marks slide forward.
* **View change.** A backup that has a pending request which does not execute within a timeout moves to view `v + 1` and multicasts a signed `VIEW-CHANGE` carrying its stable checkpoint proof and a *prepared proof* (pre-prepare + `2f` prepares) for each prepared request. A replica that sees `f + 1` view-change messages for higher views joins the smallest of them. The new primary collects `2f + 1` messages and publishes a `NEW-VIEW` containing them plus the re-proposals `O` (the highest-view prepared request for each sequence number above the best checkpoint, null requests for gaps). Backups recompute `O` themselves and reject the message on any mismatch. Timeouts double on repeated failures.
* **Why it is safe.** Any two quorums of `2f + 1` intersect in at least one correct replica, so a request committed anywhere is prepared in at least `f + 1` correct replicas and appears in every view-change quorum, hence in `O`. An equivocating primary cannot get two different digests prepared for one `(view, seq)`.
* **State transfer.** A replica that learns of a stable checkpoint beyond its own execution point asks `f + 1` certifiers for the executed request log, verifies each client signature and the hash chain against the certified digest, then replays it.
* **Signatures** are simulated by HMAC tags from a `KeyRing`; each node holds only a `Signer` for its own identity, so Byzantine nodes cannot forge other nodes' messages.

Byzantine behaviours provided: `MutePrimary` (drops all requests), `EquivocatingPrimary` (conflicting pre-prepares to two halves), `LyingReplica` (forged client replies), `BadVoteReplica` (bogus prepare/commit digests).

## Complexity

| Quantity | Cost |
|----------|------|
| Messages per request, normal case | O(n²) (pre-prepare O(n), prepare and commit O(n²)) |
| Messages per view change | O(n²) messages, each up to O(n·W) bytes with proofs (W = window) |
| Replica memory | O(W) log slots plus O(n) checkpoint messages, bounded by garbage collection |
| Latency, normal case | 5 message delays (request, pre-prepare, prepare, commit, reply) |
| Simulator | O(E log E) for E events (binary heap) |

## Usage

```python
from pbft_consensus import Cluster, MutePrimary, check_client_results

cluster = Cluster(f=1, seed=1, byzantine={0: MutePrimary})   # primary is faulty
cluster.add_client("alice", ["set x 1", "incr x", "get x"])
result = cluster.run(until=60)
print(result.completed, result.views, result.safety_ok)       # 3 [1, 1, 1] True
print(cluster.clients[0].results)                             # ['OK', '2', '2']
```

Run the tests and the demo with `python -m pytest -q` and `python examples/demo.py`.

## Results

Output of `examples/demo.py` (virtual time; network delay uniform in 5-20 ms, request timeout 0.5 s, 3 clients x 20 operations):

| n (f) | messages / request | mean latency |
|-------|-------------------:|-------------:|
| 4 (1) | 30.2 | 58.1 ms |
| 7 (2) | 96.2 | 61.9 ms |
| 10 (3) | 200.0 | 64.0 ms |
| 13 (4) | 341.6 | 62.6 ms |

Message cost grows quadratically while latency stays flat.

| Scenario (60 requests) | Done | Mean latency | Max latency | Messages | Final view | Safety |
|------------------------|------|-------------:|------------:|---------:|-----------:|--------|
| fault-free | 60/60 | 58.1 ms | 73.2 ms | 1812 | 0 | ok |
| mute primary | 60/60 | 133.6 ms | 1569.8 ms | 1857 | 1 | ok |
| equivocating primary | 60/60 | 134.2 ms | 1581.3 ms | 1986 | 1 | ok |
| lying backup | 60/60 | 60.5 ms | 80.2 ms | 1812 | 0 | ok |
| bogus votes | 60/60 | 65.6 ms | 77.2 ms | 1812 | 0 | ok |
| primary crash at 0.2 s | 60/60 | 141.7 ms | 1595.9 ms | 1518 | 1 | ok |
| 3% message loss | 60/60 | 130.8 ms | 1567.6 ms | 2064 | 1 | ok |
| f=2, two mute primaries | 60/60 | 162.6 ms | 2095.2 ms | 5982 | 2 | ok |

After a partitioned replica rejoins, it catches up from 0 to 90 executed requests through checkpoint state transfer and its state digest matches the primary's. With `f + 1` crashes, liveness is lost (0/5 completed) but safety is retained.

## Simplifications

Requests are ordered one per sequence number (no batching), there is no read-only optimisation, and checkpoints use full executed-log transfer instead of Merkle-tree partial state transfer. A replica that times out alone while the rest of the group makes progress stays in its higher view until it is caught up by a later view change, which counts against the fault budget.

## References

* M. Castro and B. Liskov, "Practical Byzantine Fault Tolerance," OSDI 1999.
* M. Castro and B. Liskov, "Practical Byzantine Fault Tolerance and Proactive Recovery," ACM TOCS 20(4), 2002.
* L. Lamport, R. Shostak and M. Pease, "The Byzantine Generals Problem," ACM TOPLAS 4(3), 1982.
* M. Yin et al., "HotStuff: BFT Consensus with Linearity and Responsiveness," PODC 2019.

---

**Author:** Dr. Kainat Rizwan
