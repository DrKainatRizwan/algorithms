# Spatial Index Structures: k-d Tree, Ball Tree, R-tree and Quadtree

## Overview
Exact nearest-neighbour, radius and axis-aligned window queries over point sets, implemented with NumPy only. All indexes share one interface (`knn`, `radius`, `range_query`), count distance evaluations and node visits, and break distance ties by index so they agree exactly with a brute-force scan.

## How it works
- **k-d tree** – recursive median split on the widest dimension, bucket leaves, nearest-child-first descent; the far child is visited only if its bounding box is closer than the current k-th best.
- **Ball tree** – nodes are hyperspheres (mean centre, max radius); split by assigning points to the nearer of two far-apart pivots. Pruning bound: `max(0, |q-c| - r)`.
- **R-tree** – bulk loaded with Sort-Tile-Recursive packing; supports dynamic insertion with Guttman's least-enlargement descent and quadratic split. kNN is best-first on box min-distance.
- **Quadtree/orthtree** – midpoint splits into 2^d cells, depth-capped so duplicate points terminate; best-first kNN.

## Complexity
| Index | Build | kNN (low d) | Space |
|---|---|---|---|
| k-d tree | O(n log² n) | O(log n + k) typical, O(n) worst | O(n) |
| Ball tree | O(n log² n) | O(log n + k) typical | O(n) |
| R-tree (STR) | O(n log n) | O(log n + k) typical | O(n) |
| Quadtree | O(n · depth) | O(log n + k) typical | O(n) |

All degrade towards O(n) as dimension grows (curse of dimensionality).

## Usage
```python
import numpy as np
from spatial_index import KDTree, RTree

pts = np.random.default_rng(0).uniform(size=(10000, 2))
tree = KDTree(pts, leaf_size=16)
print(tree.knn(np.array([0.5, 0.5]), 5))      # [(distance, index), ...]
print(tree.radius(np.array([0.5, 0.5]), 0.02))
rt = RTree(pts); rt.insert(np.array([0.1, 0.9]))
print(rt.range_query([0.4, 0.4], [0.5, 0.5]))
```
Run `python -m pytest -q` (44 tests) and `python examples/demo.py`.

## Results
Average per-query numbers from `examples/demo.py` (k=10, all results exact):

| Data | Index | Query ms | Dist evals | Nodes |
|---|---|---|---|---|
| Uniform 2-D, n=20000 | brute | 1.969 | 20000 | 0 |
| | k-d | 0.122 | 47 | 22 |
| | ball | 0.348 | 59 | 39 |
| | quadtree | 0.200 | 35 | 14 |
| | R-tree | 0.204 | 51 | 7 |
| Clustered 3-D, n=20000 | brute | 1.837 | 20000 | 0 |
| | k-d | 0.210 | 92 | 38 |
| | R-tree | 0.394 | 112 | 14 |
| Gaussian 12-D, n=10000 | brute | 0.939 | 10000 | 0 |
| | k-d | 7.947 | 5444 | 1313 |
| | R-tree | 7.742 | 4304 | 499 |

In 2-D the trees examine ~0.2% of the points, a ~16x speed-up; at 12 dimensions pruning collapses and the vectorised linear scan wins, as theory predicts.

## References
- J. L. Bentley, "Multidimensional binary search trees used for associative searching", CACM 1975.
- S. Omohundro, "Five balltree construction algorithms", ICSI TR-89-063, 1989.
- A. Guttman, "R-trees: a dynamic index structure for spatial searching", SIGMOD 1984.
- S. Leutenegger et al., "STR: a simple and efficient algorithm for R-tree packing", ICDE 1997.
- H. Samet, *The Design and Analysis of Spatial Data Structures*, Addison-Wesley, 1990.

---

**Author:** Dr. Kainat Rizwan
