# Surface-Code Decoding: Blossom Matching, Union-Find and Threshold Estimation

## Overview

Quantum error correction turns many noisy qubits into one better qubit, but only
if a classical decoder can infer what went wrong from parity-check outcomes.
This project implements the rotated surface code `[[d², 1, d]]` and three
decoders from scratch (NumPy only):

| Module | Contents |
|--------|----------|
| `lattice.py` | stabilisers and logical operators of the rotated code |
| `graph.py` | decoding graphs for code-capacity and phenomenological noise, sampling, Dijkstra |
| `blossom.py` | Edmonds' maximum-weight matching in general graphs |
| `matching.py` | minimum-weight perfect matching (MWPM) decoder with a boundary |
| `union_find.py` | Union-Find cluster growth and peeling decoder |
| `maximum_likelihood.py` | exact optimal decoder for small codes |
| `experiments.py` | Monte-Carlo estimates, Wilson intervals, finite-size threshold fit |

Only bit-flip (X) errors are simulated; Z errors are equivalent by the symmetry
of the code. Circuit-level noise is not modelled.

## How it works

**Decoding graph.** Each Z check is a detector. A data-qubit flip trips one or
two detectors, so it is an edge (to a virtual boundary vertex when it trips
one). With noisy readout the graph is repeated over `T` rounds, measurement
errors become time-like edges, and a detector is the *change* of a check between
rounds. A decoder only needs to predict whether the faults flipped the logical
operator.

**Matching.** Edge weights are `log((1-p)/p)`. With `b_i` the distance from
event `i` to the boundary and `d_ij` the distance between events, a pairing costs
`Σ b_i − Σ_matched (b_i + b_j − d_ij)`. Minimising it is a maximum-weight
matching on the positive gains. Pairs with no gain are dropped, which splits the
syndrome into small independent clusters before the blossom algorithm runs.

**Union-Find.** Clusters around detection events grow by half an edge per round
until each holds an even number of events or touches the boundary. The grown
edges form an erasure, and peeling a spanning forest from the leaves gives a
correction that reproduces the syndrome. All edges are treated as equal length.

**Maximum likelihood.** The distribution of (syndrome, logical flip) is built by
convolving one fault at a time into a table of size `2^(n_detectors+1)`.

**Threshold fit.** Logical rates near threshold are fitted to
`P = A + Bx + Cx²`, `x = (p − p_th) d^(1/ν)`.

## Complexity

`V` detectors, `E` faults, `k` detection events.

| Component | Time | Space |
|-----------|------|-------|
| Dijkstra cache (all sources) | O(V·E log V) | O(V²) |
| Matching per shot (cached paths) | O(k²) graph build + O(k³) blossom worst case | O(k²) |
| Union-Find per shot | O(E) per growth round, O(√V) rounds worst case | O(V + E) |
| Exact maximum likelihood (build) | O(E·2^V) | O(2^V) |

The Union-Find growth loop rescans cluster vertices each round, so it is simpler
than, and does not attain, the almost-linear bound of the original paper.

## Usage

```python
from surface_code import (
    MatchingDecoder, RotatedSurfaceCode, code_capacity_graph, estimate_logical_error,
)

graph = code_capacity_graph(RotatedSurfaceCode(7), p=0.05)
result = estimate_logical_error(graph, MatchingDecoder(graph), shots=5000, seed=1)
print(result.rate, result.interval)
```

```bash
python -m pytest -q
python examples/demo.py
```

## Results

Exact logical error rates under code-capacity noise (no sampling):

| d | p | max-likelihood | matching | union-find |
|---|------|---------|---------|---------|
| 3 | 0.05 | 0.03686 | 0.03686 | 0.04611 |
| 3 | 0.10 | 0.11969 | 0.11969 | 0.14159 |
| 5 | 0.05 | 0.02453 | 0.02453 | 0.03112 |
| 5 | 0.10 | 0.12390 | 0.12442 | 0.14414 |

Matching is essentially optimal at these sizes; unweighted Union-Find fails
about 16–27 % more often.

Fitted thresholds from the demo (small codes, a few seconds of sampling):

| Noise model | distances | matching | union-find |
|-------------|-----------|----------|------------|
| code capacity | 5, 7, 9 | 9.45 % | 9.37 % |
| phenomenological | 3, 5, 7 | 2.24 % | 2.07 % |

A longer run (10 000 shots per point, d = 9, 13, 17, p from 9 % to 11 %) gives
9.7 % for matching and 9.4 % for Union-Find. The literature values for large
codes are about 10.3 % and 9.9 % (code capacity) and 2.9 % and 2.6 %
(phenomenological). The estimates here sit below them, as expected to some
degree from finite-size effects; treat the small-distance phenomenological fit
in particular as rough.

Mean decoding time per shot at p = 0.08 (one CPU core, machine dependent):

| d | matching | union-find |
|---|----------|------------|
| 5 | 0.014 ms | 0.008 ms |
| 9 | 0.117 ms | 0.023 ms |
| 13 | 0.648 ms | 0.045 ms |

## References

- E. Dennis, A. Kitaev, A. Landahl, J. Preskill, *Topological quantum memory*, J. Math. Phys. 43, 4452 (2002).
- A. G. Fowler, M. Mariantoni, J. M. Martinis, A. N. Cleland, *Surface codes: towards practical large-scale quantum computation*, Phys. Rev. A 86, 032324 (2012).
- J. Edmonds, *Paths, trees, and flowers*, Canad. J. Math. 17, 449 (1965).
- Z. Galil, *Efficient algorithms for finding maximum matching in graphs*, ACM Computing Surveys 18, 23 (1986).
- N. Delfosse, N. H. Nickerson, *Almost-linear time decoding algorithm for topological codes*, Quantum 5, 595 (2021).
- N. Delfosse, G. Zémor, *Linear-time maximum likelihood decoding of surface codes over the quantum erasure channel*, Phys. Rev. Research 2, 033042 (2020).
- C. Wang, J. Harrington, J. Preskill, *Confinement-Higgs transition in a disordered gauge theory and the accuracy threshold for quantum memory*, Ann. Phys. 303, 31 (2003).

---

**Author:** Dr. Kainat Rizwan
