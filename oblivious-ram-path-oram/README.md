# Oblivious RAM: Square-Root ORAM, Path ORAM and Access-Pattern Leakage Attacks

## Overview

Encrypting outsourced data hides *what* is stored, not *which* locations a
client touches. A server that watches those locations can often work out the
queries from public knowledge about popularity or correlation. Oblivious RAM
(ORAM) makes the sequence of server requests (computationally)
indistinguishable for any two logical workloads of the same length.

This package contains:

| Module | Contents |
|--------|----------|
| `storage.py` | Logging untrusted server, randomised authenticated encryption |
| `schemes.py` | Leaky direct store, linear-scan ORAM, Goldreich-Ostrovsky square-root ORAM |
| `path_oram.py` | Path ORAM, recursive position map, Merkle-tree integrity |
| `oblivious_sort.py` | Batcher's odd-even merge network for any input length |
| `attacks.py` | Frequency and Markov inference attacks, uniformity test, distinguisher |

## How it works

**Linear scan.** Every access reads and re-encrypts all `N` blocks. The trace is
identical for every workload.

**Square-root ORAM.** The server holds `N` real and `s = ceil(sqrt N)` dummy
blocks ordered by a keyed pseudo-random tag, plus a shelter of `s` slots. An
access scans the shelter, then binary searches the main area for one tag: the
requested block if it was not in the shelter, otherwise the next unused dummy.
The shelter is then rewritten. After `s` accesses, an oblivious sort groups the
copies of each block, stale copies become fillers, fresh tags are drawn and a
second oblivious sort restores the layout. No tag is ever searched twice in an
epoch.

**Path ORAM.** Blocks sit in a binary tree of buckets with `Z` slots each. A
block mapped to leaf `x` is in the client stash or on the path to `x`. An access
reads that path, assigns the block a new uniform leaf, and writes the path back,
placing stash blocks as deep as the invariant allows. The server only ever sees
independent uniform leaves.

**Recursion.** The position map is packed `chi` entries per block into a smaller
Path ORAM, repeatedly, until it is small enough to keep locally.

**Integrity.** Each tree node stores `H(bucket || left || right)` and the client
keeps only the root, so modified or rolled-back data is rejected.

**Attacks.** The frequency attack matches popularity ranks. The Markov attack
matches states by their transition profiles and then maximises the likelihood of
the observed sequence by pairwise swaps.

## Complexity

Costs are in blocks per logical access, `N` blocks of `B` bytes.

| Scheme | Bandwidth | Server space | Client space |
|--------|-----------|--------------|--------------|
| Direct store | O(1) | N | O(N) placement |
| Linear scan | O(N) | N | O(1) blocks |
| Square-root | O(sqrt N + log N) online, O(sqrt N log^2 N) amortised | N + 2 sqrt N | O(sqrt N) while scanning the shelter |
| Path ORAM | O(Z log N) | about 2ZN to 4ZN | O(N) map + stash |
| Recursive Path ORAM | O(Z log^2 N / log chi) | O(ZN) | O(log N) stash per level |

The reshuffle costs O(N log^2 N) with Batcher's network and is paid once every
`sqrt N` accesses. With `Z >= 4` the Path ORAM stash exceeds `R` blocks with
probability that falls exponentially in `R`.

## Usage

```python
from oblivious_storage import PathORAM, RecursivePositionMap

positions = RecursivePositionMap(1024, fanout=16, threshold=8, seed=1,
                                 bucket_size=4)
oram = PathORAM(1024, block_size=32, position_map=positions, verify=True)

oram.write(42, b"patient record")
assert oram.read(42).rstrip(b"\0") == b"patient record"
print(oram.server.trace[:4])   # everything the server learns
```

```bash
python -m pytest -q
python examples/demo.py
```

## Results

From `examples/demo.py`. Timings depend on the machine.

**Fraction of accesses identified by the server** (N=32, 4000 reads):

| Scheme | Frequency attack (Zipf) | Markov attack |
|--------|------------------------:|--------------:|
| Direct store | 0.788 | 1.000 |
| Path ORAM | 0.031 | 0.029 |

Path ORAM is at chance level (1/32). An adversary that ignores the trace and
always guesses the most popular block would score 0.284 on the Zipf workload.

**Cost per access** (32-byte blocks):

| N | Scheme | Slot operations | KiB | ms |
|--:|--------|----------------:|----:|---:|
| 64 | linear | 128 | 7.5 | 0.51 |
| 64 | square-root | 890 | 66.9 | 3.16 |
| 64 | Path ORAM | 56 | 3.9 | 0.21 |
| 256 | linear | 512 | 30.0 | 1.68 |
| 256 | square-root | 2652 | 199.5 | 9.41 |
| 256 | Path ORAM | 72 | 5.1 | 0.27 |
| 1024 | linear | 2048 | 120.0 | 6.73 |
| 1024 | Path ORAM | 88 | 6.2 | 0.33 |

At these sizes the square-root scheme is *more* expensive than a linear scan:
the `log^2 N` factor of the sorting network dominates the amortised cost. Its
asymptotic advantage appears only for much larger `N`.

**Stash occupancy** after eviction (N=256, 4000 cyclic reads):

| Z | mean | p99 | max |
|--:|-----:|----:|----:|
| 2 | 2.94 | 11 | 14 |
| 3 | 0.19 | 4 | 7 |
| 4 | 0.02 | 1 | 3 |
| 5 | 0.00 | 0 | 1 |

Reading one block 6400 times gives leaf chi-square 54.8 on 63 degrees of freedom
(p = 0.758). With remapping disabled only 2 distinct leaves are ever seen.

## Limitations

This is a study implementation. Randomness is seeded for repeatability, the
cipher is assembled from hash primitives and Python code is not constant time,
so client-side timing channels are not addressed. The number of accesses is
visible to the server by design. Integrity checking covers Path ORAM's data
tree only; the recursive position-map trees are authenticated per block but are
not protected against rollback.

## References

- O. Goldreich and R. Ostrovsky, "Software protection and simulation on oblivious RAMs", *JACM* 43(3), 1996.
- E. Stefanov, M. van Dijk, E. Shi, C. Fletcher, L. Ren, X. Yu and S. Devadas, "Path ORAM: an extremely simple oblivious RAM protocol", *CCS* 2013.
- K. E. Batcher, "Sorting networks and their applications", *AFIPS Spring Joint Computer Conference*, 1968.
- D. E. Knuth, *The Art of Computer Programming*, Vol. 3, Algorithm 5.2.2M.
- M. S. Islam, M. Kuzu and M. Kantarcioglu, "Access pattern disclosure on searchable encryption", *NDSS* 2012.
- R. C. Merkle, "A digital signature based on a conventional encryption function", *CRYPTO* 1987.

---

**Author:** Dr. Kainat Rizwan
