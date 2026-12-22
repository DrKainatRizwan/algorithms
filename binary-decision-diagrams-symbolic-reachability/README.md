# Binary Decision Diagrams: Sifting, Zero-Suppressed Path Enumeration and Symbolic Model Checking

## Overview

Decision diagrams represent Boolean functions and set families as shared,
canonical graphs. Many questions that are expensive over explicit truth tables
(equivalence, exact model counting, reachability over large state spaces) become
cheap graph traversals when the diagram stays small. This project implements the
machinery from scratch in pure Python.

| Module | Contents |
|---|---|
| `manager.py` | ROBDD store, ITE, connectives, composition, quantifiers, relational product, exact counting, weighted model counting |
| `reorder.py` | In-place adjacent-level swap and Rudell's sifting |
| `zdd.py` | Zero-suppressed diagrams: union, intersection, difference, join, counting, max-weight member |
| `frontier.py` | Knuth's Simpath: all simple s-t paths as a ZDD |
| `symbolic.py` | Transition systems, image/preimage, reachability, shortest counterexamples, Peterson and dining philosophers |
| `problems.py` | N-queens, adder equivalence, network reliability |

## How it works

**Canonicity.** A node `(v, low, high)` means *if v then high else low*. Two
rules (never create a node with `low == high`; never create a duplicate, using a
unique table) make the diagram for a given function and variable order unique.
Equivalence checking is then a comparison of two integers.

**ITE.** Every binary connective is `ite(f, g, h) = f g + f' h`, computed by
Shannon expansion on the top variable with memoisation.

**Sifting.** Variable order can change the size exponentially. Swapping two
adjacent levels only rewrites nodes of the upper variable that point into the
lower one, and it can do so in place, so external handles remain valid. Sifting
moves each variable through all positions and keeps the best, with reference
counts tracking the live size. Only functions passed as roots survive a
reordering session.

**ZDDs.** The zero-suppression rule removes nodes whose high edge is empty, so
sparse set families are compact. Simpath decides edges one at a time and merges
partial solutions that agree on the *mate* of every frontier vertex.

**Symbolic model checking.** Current and next-state bits are interleaved. The
image of a state set `S` is `(exists x. S(x) & T(x, x'))[x' -> x]`, computed by a
combined AND-EXISTS pass over a disjunctively partitioned relation. Saved BFS
rings are walked backwards to extract a shortest counterexample.

## Complexity

`|f|` is the node count, `n` the number of variables.

| Operation | Time | Space |
|---|---|---|
| Equivalence test | O(1) | - |
| `ite(f, g, h)` | O(\|f\| \|g\| \|h\|) | same |
| Restrict, count, probability | O(\|f\|) | O(\|f\|) |
| Quantification, relational product | worst case exponential in `n` | |
| Adjacent swap | O(nodes on the two levels), plus clearing the cache | |
| Sifting pass | O(n²) swaps | O(diagram) |
| ZDD union / intersection / difference | O(\|a\| \|b\|) | same |
| Simpath | O(m · frontier states), exponential only in frontier width | |

Finding an optimal variable order is NP-hard (Bollig and Wegener, 1996).

## Usage

```python
from decision_diagrams import BDD, sift, simple_paths, grid_graph, dining_philosophers

bdd = BDD(6)
f = bdd.or_(*[bdd.and_(bdd.var(i), bdd.var(i + 3)) for i in range(3)])
print(bdd.count(f))          # 37
print(sift(bdd, [f]))        # 6 nodes

zdd, root = simple_paths(grid_graph(6), (0, 0), (5, 5))
print(zdd.count(root))       # 1262816

system = dining_philosophers(4)
print(system.counterexample(system.deadlocks()))
```

```bash
python -m pytest -q
python examples/demo.py
```

## Results

From `examples/demo.py` (CPython 3.12, single core; timings vary by machine).

| N-queens | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| Solutions | 2 | 10 | 4 | 40 | 92 |
| Nodes | 29 | 167 | 129 | 1099 | 2451 |

| Sifting, k pairs | Nodes before | Nodes after |
|---|---|---|
| 6 | 126 | 12 |
| 9 | 1022 | 18 |
| 12 | 8190 | 24 |

| Grid | Corner-to-corner simple paths | ZDD nodes | Time |
|---|---|---|---|
| 5x5 | 8,512 | 704 | 0.01 s |
| 6x6 | 1,262,816 | 3,152 | 0.04 s |
| 7x7 | 575,780,564 | 13,612 | 0.15 s |
| 8x8 | 789,360,053,252 | 57,442 | 0.65 s |

The path counts agree with OEIS A007764. Dining philosophers reaches 34, 1,154
and 39,202 states for n = 4, 8, 12. Reliability of a 4x4 grid network with edge
availability 0.9 is 0.975046 between opposite corners.

## References

- R. E. Bryant, "Graph-based algorithms for Boolean function manipulation", *IEEE Trans. Computers*, 1986.
- K. S. Brace, R. L. Rudell, R. E. Bryant, "Efficient implementation of a BDD package", *DAC*, 1990.
- R. Rudell, "Dynamic variable ordering for ordered binary decision diagrams", *ICCAD*, 1993.
- S. Minato, "Zero-suppressed BDDs for set manipulation in combinatorial problems", *DAC*, 1993.
- K. L. McMillan, *Symbolic Model Checking*, Kluwer, 1993.
- B. Bollig, I. Wegener, "Improving the variable ordering of OBDDs is NP-complete", *IEEE Trans. Computers*, 1996.
- D. E. Knuth, *The Art of Computer Programming*, Vol. 4A, Section 7.1.4, 2011.
- G. L. Peterson, "Myths about the mutual exclusion problem", *Information Processing Letters*, 1981.

---

**Author:** Dr. Kainat Rizwan
