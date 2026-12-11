# Priority Queue Zoo: Binary, Pairing, Fibonacci and Radix Heaps with Dijkstra Benchmarks

## Overview

`heap_zoo` implements five min-priority queues from scratch behind one interface (`push` returning a handle, `peek`, `pop`, `decrease_key`, `drain`), counts every key comparison, and plugs them into Dijkstra's algorithm, Prim's algorithm, heap sort and k-way merging. The goal is to see where the asymptotic differences between structures show up in practice.

| Structure | push | pop | decrease_key | meld |
|-----------|------|-----|--------------|------|
| d-ary heap (`DAryHeap`, `BinaryHeap`) | O(log_d n) | O(d log_d n) | O(log_d n) | O(n) |
| Pairing heap | O(1) | O(log n) am. | o(log n) am. | O(1) |
| Fibonacci heap | O(1) | O(log n) am. | O(1) am. | O(1) |
| Radix heap (monotone integer keys) | O(log C) am. | O(log C) am. | n/a | n/a |

Space is O(n) for all of them (one node per element; the radix heap adds 65 buckets).

## How it works

* **d-ary heap** – implicit tree in a list; each node stores its index so `decrease_key` and `delete` sift from the handle.
* **Pairing heap** – a heap-ordered multiway tree stored as child/sibling/prev pointers. `pop` uses the two-pass pairing merge (implemented iteratively); `decrease_key` cuts the subtree and links it with the root.
* **Fibonacci heap** – a forest in circular doubly linked lists. `pop` consolidates roots by degree; `decrease_key` cuts the node and performs cascading cuts of marked ancestors, which keeps degrees O(log n).
* **Radix heap** – keys live in buckets indexed by `bit_length(key xor last_popped)`. Popping redistributes the first non-empty bucket relative to its new minimum. Keys must be monotone, so Dijkstra uses *lazy insertion* (duplicates are pushed and stale pops skipped) rather than `decrease_key`.

Two Dijkstra variants are provided: `dijkstra` (decrease_key, at most one entry per vertex) and `dijkstra_lazy` (works with any heap). `dijkstra_heapq` and `bellman_ford` serve as oracles.

## Usage

```python
from heap_zoo import FibonacciHeap, RadixHeap, dijkstra, dijkstra_lazy, random_graph

g = random_graph(1000, 5000, max_w=100, seed=1)
res = dijkstra(g, 0, FibonacciHeap)
print(res.dist[10], res.path_to(10), res.stats.decrease_keys)
print(dijkstra_lazy(g, 0, RadixHeap).dist == res.dist)

h = FibonacciHeap()
a = h.push(10, "a"); h.push(5, "b")
h.decrease_key(a, 1)
print(h.pop())   # (1, 'a')
```

Run `python -m pytest -q` for the tests (64 cases, including structural invariant checks after random mixed workloads) and `python examples/demo.py` for the benchmark.

## Results

Output of `examples/demo.py` (pure Python, one machine; times are indicative, comparison counts are exact):

| Workload | Variant | Time (ms) | Comparisons |
|----------|---------|-----------|-------------|
| Sparse random, n=4000, m=20000 | binary, decrease_key | 34.9 | 81,778 |
| | pairing, decrease_key | 28.9 | 65,507 |
| | Fibonacci, decrease_key | 43.0 | 62,527 |
| | radix, lazy | 16.4 | 27,268 |
| Grid 60x60 | binary, decrease_key | 17.3 | 41,923 |
| | Fibonacci, decrease_key | 23.2 | 32,900 |
| | radix, lazy | 7.3 | 10,326 |
| Stress DAG, n=220 (18,012 decrease_keys) | binary, decrease_key | 12.6 | 33,504 |
| | 4-ary, decrease_key | 10.8 | 25,378 |
| | binary, lazy | 173.7 | 481,974 |
| | pairing, lazy | 52.3 | 102,582 |
| Raw 20,000 pushes + drain | binary | 200.3 | 518,493 |
| | pairing | 128.7 | 351,325 |
| | Fibonacci | 232.6 | 375,468 |
| | radix | 58.6 | 124,810 |

Takeaways: Fibonacci and pairing heaps make the fewest comparisons among the general-purpose heaps, but Fibonacci's pointer overhead makes it slower in wall-clock time than array heaps at these sizes; the radix heap wins clearly on integer weights; on decrease_key-heavy inputs, avoiding duplicates pays off dramatically (binary lazy is ~14x slower than binary with decrease_key on the stress DAG).

## References

* Fredman, M. L., Tarjan, R. E. "Fibonacci heaps and their uses in improved network optimization algorithms." J. ACM 34(3), 1987.
* Fredman, Sedgewick, Sleator, Tarjan. "The pairing heap: a new form of self-adjusting heap." Algorithmica 1, 1986.
* Ahuja, Mehlhorn, Orlin, Tarjan. "Faster algorithms for the shortest path problem." J. ACM 37(2), 1990.
* Johnson, D. B. "Priority queues with update and finding minimum spanning trees." Inf. Process. Lett. 4(3), 1975.
* Cormen, Leiserson, Rivest, Stein. *Introduction to Algorithms*, ch. 6 and 19.

---

**Author:** Dr. Kainat Rizwan
