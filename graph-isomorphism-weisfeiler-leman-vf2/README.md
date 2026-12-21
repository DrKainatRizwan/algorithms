# Graph Isomorphism: Weisfeiler-Leman Refinement, VF2 Backtracking and Canonical Labelling

## Overview
A from-scratch toolkit for deciding graph isomorphism three ways, plus automorphism counting and induced-subgraph search. Only the standard library and numpy are used.

- `graph.py` – simple undirected graph container.
- `generators.py` – paths, cycles, Petersen, hypercubes, the Rook 4x4 and Shrikhande strongly regular graphs, seeded G(n,p) and random regular graphs.
- `refinement.py` – 1-WL colour refinement and folklore 2-WL on vertex pairs, using rank-based (relabelling-invariant) colours.
- `vf2.py` – VF2-style state-space search for isomorphism and induced-subgraph matching.
- `canonical.py` – individualisation-refinement canonical form with automorphism pruning; yields generators and |Aut(G)|.

## How it works
**Colour refinement.** Each vertex starts with one colour and is repeatedly recoloured by (own colour, multiset of neighbour colours), with colours replaced by their rank among sorted signatures. The stable colouring is the coarsest equitable partition. Differing colour histograms prove non-isomorphism; equal histograms prove nothing (it fails on regular graphs, e.g. C6 vs two triangles). 2-WL colours pairs `(u,v)` by `(c(u,v), {{(c(u,w), c(w,v))}})` and separates that pair, but still cannot separate the Rook 4x4 and Shrikhande graphs, both SRG(16,6,2,2).

**VF2.** Grow a partial mapping pattern→target, choosing candidates from the terminal sets (neighbours of mapped vertices). A pair is feasible if adjacency to already-mapped vertices agrees in both directions and look-ahead counts (neighbours in the terminal set / untouched vertices) are compatible (equal for isomorphism, `>=` for induced subgraphs).

**Canonical labelling.** Refine to an equitable partition; if not discrete, individualise each vertex of the first smallest non-singleton cell and recurse. Each leaf yields a relabelled sorted edge list; the minimum over leaves is the canonical form, so two graphs are isomorphic iff their canonical forms are equal. Leaves equal to the first leaf give automorphisms; vertices in the same orbit (under automorphisms fixing the current prefix) are pruned, and the orbit sizes along the leftmost path multiply to |Aut(G)| (orbit-stabiliser theorem).

## Complexity
| Method | Time | Space |
|---|---|---|
| 1-WL | O((n+m) log n) per round, ≤ n rounds | O(n) |
| 2-WL | O(n³ log n) per round | O(n²) |
| VF2 | O(n!·n) worst case, near-linear practical on sparse irregular graphs | O(n) |
| Canonical search | exponential worst case; pruned by automorphisms | O(n·depth) |

## Usage
```python
from graph_isomorphism import *
g = random_regular(40, 3, seed=2)
h = g.relabel(random_permutation(40, seed=7))
print(find_isomorphism(g, h) is not None)      # True
print(are_isomorphic(g, h))                    # True
print(automorphism_group_size(petersen_graph()))  # 120
print(wl2_equivalent(rook_graph_4x4(), shrikhande_graph()))  # True (2-WL fooled)
print(are_isomorphic(rook_graph_4x4(), shrikhande_graph()))  # False
```

## Results (`python examples/demo.py`)
| Pair | 1-WL equal | 2-WL equal | Isomorphic |
|---|---|---|---|
| C6 vs 2×C3 | True | False | False |
| Rook4x4 vs Shrikhande | True | True | False |

| Graph | \|Aut\| | Canonical (ms, leaves) | VF2 enumeration (ms) |
|---|---|---|---|
| Petersen | 120 | 0.5, 5 | 5.4 |
| Cube Q3 | 48 | 0.3, 4 | 1.7 |
| K7 | 5040 | 0.7, 7 | 58.1 |
| Shrikhande | 192 | 0.8, 5 | 16.2 |
| Rook 4x4 | 1152 | 1.2, 7 | 71.6 |

Random relabelled regular graphs (ms): n=40, d=3: WL1 0.12, VF2 21.0, canonical 17.8; n=80, d=5: WL1 0.33, VF2 13.6, canonical 66.3. Timings are machine dependent.

## Tests
`python -m pytest -q` runs 20 deterministic tests covering WL failure cases, automorphism group sizes, canonical-form invariance, VF2 validity and induced subgraphs.

## References
- B. Weisfeiler, A. Leman, "The reduction of a graph to canonical form and the algebra which appears therein", 1968.
- L. P. Cordella, P. Foggia, C. Sansone, M. Vento, "A (Sub)Graph Isomorphism Algorithm for Matching Large Graphs", IEEE TPAMI 2004.
- B. D. McKay, A. Piperno, "Practical graph isomorphism II", J. Symbolic Computation 2014.
- L. Babai, "Graph Isomorphism in Quasipolynomial Time", STOC 2016.
- J.-Y. Cai, M. Fürer, N. Immerman, "An optimal lower bound on the number of variables for graph identification", Combinatorica 1992.

---

**Author:** Dr. Kainat Rizwan
