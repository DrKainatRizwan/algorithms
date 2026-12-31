# Parameterised Algorithms: Kernelisation, Colour Coding, Iterative Compression and Treewidth Dynamic Programming

## Overview

Many NP-hard problems are only hard in one particular direction. If a *parameter*
of the instance (solution size, path length, treewidth) is small, they can be
solved exactly in time `f(k) * poly(n)`. This package implements the four main
techniques for doing so, from scratch, on top of the standard library and numpy.

| Module | Contents |
|--------|----------|
| `graph.py` | Graph type, certificates, random, planted-cover, partial k-tree and grid generators |
| `kernels.py` | Buss rule, Nemhauser-Trotter LP reduction, crown decomposition, bounded search tree for Vertex Cover |
| `colour_coding.py` | k-path, minimum weight k-path, unbiased path counting |
| `compression.py` | Odd Cycle Transversal and Feedback Vertex Set |
| `decomposition.py` | Min-fill / min-degree orderings, exact treewidth, nice tree decompositions |
| `treewidth_dp.py` | Weighted Independent Set, weighted Dominating Set, counting q-colourings |

## How it works

**Kernelisation.** A vertex of degree above `k` must be in every cover of size
`k`. The Vertex Cover LP has a half-integral optimum, obtained here from a
maximum matching in the bipartite double cover through König's theorem.
Nemhauser and Trotter showed that the 1-vertices can be taken, the 0-vertices
discarded, and at most `2k` half-integral vertices remain. Crown decompositions
give a second, purely matching-based reduction.

**Bounded search tree.** After exhaustive degree-0, degree-1 and high-degree
rules, branch on a maximum degree vertex `v`: either `v` or all of `N(v)` is in
the cover.

**Colour coding.** Colour vertices uniformly with `k` colours and search only
for paths with distinct colours, using a dynamic programme over colour subsets.
A given path survives with probability `k!/k^k > e^-k`, so about
`e^k ln(1/δ)` colourings give failure probability `δ`. Returned paths are always
genuine; only a negative answer can be wrong.

**Iterative compression.** Vertices are inserted one at a time. When the
solution reaches size `k+1` it is compressed:

* *Odd Cycle Transversal*: guess for each old solution vertex whether it is
  deleted, or placed on the left or right side. The remaining bipartite graph
  then needs a minimum vertex separator between vertices that must keep and
  vertices that must flip their colour, found by max-flow.
* *Feedback Vertex Set*: guess which old vertices are deleted, then solve the
  disjoint version by branching. The measure `k + #components` of the fixed
  forest drops on every branch.

**Treewidth.** An elimination ordering yields a tree decomposition, which is
normalised into leaf, introduce, forget and join nodes. Each problem is then a
short table recurrence over bag states.

## Complexity

`n` vertices, `m` edges, parameter `k`, decomposition width `w`.

| Routine | Time | Space |
|---------|------|-------|
| LP / crown reduction (Kuhn matching) | O(nm) per round | O(n + m) |
| Vertex Cover search tree | O(2^k (n + m)) worst case | O(k (n + m)) |
| k-path, one colouring (dense numpy form) | O(2^k n²) | O(2^k n) |
| k-path, all colourings | O((2e)^k n² log 1/δ) | O(2^k n) |
| Odd Cycle Transversal | O(3^k · k · m · n) | O(n + m) |
| Feedback Vertex Set | O*(5^k) | polynomial |
| Exact treewidth | O*(2^n) | O(2^n) |
| Independent Set on decomposition | O*(2^w) | O(2^w n) |
| Dominating Set on decomposition | O*(4^w) (join) | O(3^w n) |
| q-colouring count | O*(q^(w+1)) | O(q^(w+1) n) |

## Usage

```python
import numpy as np
from param_algorithms import (find_k_path, make_nice, min_weight_dominating_set,
                              odd_cycle_transversal, vertex_cover)
from param_algorithms.graph import grid, partial_k_tree

rng = np.random.default_rng(0)
g = partial_k_tree(100, 3, 0.8, rng)

size, dominators = min_weight_dominating_set(g, decomposition=make_nice(g))
path = find_k_path(g, 6, rng)                  # list of vertices or None
cover = vertex_cover(grid(4, 5), 10)           # set of size <= 10 or None
transversal = odd_cycle_transversal(grid(4, 5), 0)  # empty set: bipartite
```

```bash
python -m pytest -q
python examples/demo.py
```

## Results

Output of `examples/demo.py` (single core, Python 3.12; timings vary by machine).

| Experiment | Result |
|------------|--------|
| Planted cover, n=4000, m=9000, k=40 | kernel solves it outright (0 vertices left) |
| Random core plus 1500 pendants, n=1600, optimum 71 | kernel has 80 vertices |
| Refuting k=70 on the same graph | 2579 search nodes, 0.07 s |
| k-path with k=9, n=120 | found in 0.01 s (trial budget 4915) |
| Odd Cycle Transversal, G(45, 0.07) | optimum 5, 0.12 s |
| Feedback Vertex Set, G(45, 0.07) | optimum 7, 2.1 s |
| Partial 3-tree, n=600: MIS / dominating set | 343 (0.02 s) / 79 (0.06 s) |
| Grid 6x40: dominating set | 58, 0.9 s |

Observations:

* The explicit kernel did not change the search tree size in the refutation
  experiment: the degree rules applied inside the tree already achieve the same
  reduction on that instance. The kernel's value is its worst-case size guarantee.
* Min-fill is only a heuristic. It returned width 7 both on a grid of treewidth 6
  and on a partial 6-tree. On the four 13-vertex random graphs it matched the
  exact optimum.
* Iterative compression is exponential in `k`, and Feedback Vertex Set becomes
  slow quickly on denser or larger graphs.

## References

* M. Cygan, F. Fomin, Ł. Kowalik, D. Lokshtanov, D. Marx, M. Pilipczuk,
  M. Pilipczuk, S. Saurabh. *Parameterized Algorithms*. Springer, 2015.
* G. Nemhauser, L. Trotter. Vertex packings: structural properties and
  algorithms. *Mathematical Programming* 8, 1975.
* J. Buss, J. Goldsmith. Nondeterminism within P. *SIAM J. Computing* 22, 1993.
* N. Alon, R. Yuster, U. Zwick. Color-coding. *J. ACM* 42(4), 1995.
* B. Reed, K. Smith, A. Vetta. Finding odd cycle transversals. *Operations
  Research Letters* 32, 2004.
* J. Chen, F. Fomin, Y. Liu, S. Lu, Y. Villanger. Improved algorithms for
  feedback vertex set problems. *J. Computer and System Sciences* 74, 2008.
* H. Bodlaender, F. Fomin, A. Koster, D. Kratsch, D. Thilikos. On exact
  algorithms for treewidth. *ACM Trans. Algorithms* 9, 2012.
* T. Kloks. *Treewidth: Computations and Approximations*. Springer, 1994.

---

**Author:** Dr. Kainat Rizwan
