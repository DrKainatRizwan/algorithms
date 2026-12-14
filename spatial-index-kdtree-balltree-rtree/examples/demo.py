"""Compare spatial indexes on uniform and clustered data."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatial_index import BallTree, BruteForce, KDTree, QuadTree, RTree  # noqa: E402


def bench(points, queries, label):
    n, d = points.shape
    print(f"\n{label}: n={n}, d={d}, {len(queries)} queries, k=10")
    print(f"{'index':<8}{'build s':>9}{'query ms':>10}{'dist evals':>12}{'nodes':>8}  exact")
    ref = BruteForce(points)
    truth = [ref.knn(q, 10) for q in queries]
    for name, make in [
        ("brute", BruteForce),
        ("kd", lambda p: KDTree(p, 16)),
        ("ball", lambda p: BallTree(p, 16)),
        ("quad", lambda p: QuadTree(p, 16)),
        ("rtree", lambda p: RTree(p, 16)),
    ]:
        t0 = time.perf_counter()
        idx = make(points)
        build = time.perf_counter() - t0
        evals = nodes = 0
        ok = True
        t0 = time.perf_counter()
        for q, tr in zip(queries, truth):
            res = idx.knn(q, 10)
            evals += idx.stats.dist_evals
            nodes += idx.stats.nodes_visited
            ok &= [i for _, i in res] == [i for _, i in tr]
        qt = (time.perf_counter() - t0) * 1000 / len(queries)
        print(f"{name:<8}{build:>9.3f}{qt:>10.3f}{evals / len(queries):>12.0f}{nodes / len(queries):>8.0f}  {ok}")


def main():
    rng = np.random.default_rng(7)
    bench(rng.uniform(size=(20000, 2)), rng.uniform(size=(50, 2)), "Uniform 2-D")
    centers = rng.uniform(-10, 10, size=(8, 3))
    clustered = centers[rng.integers(0, 8, 20000)] + rng.normal(scale=0.5, size=(20000, 3))
    bench(clustered, clustered[rng.integers(0, 20000, 50)] + 0.1, "Clustered 3-D")
    bench(rng.normal(size=(10000, 12)), rng.normal(size=(30, 12)), "Gaussian 12-D")

    pts = rng.uniform(size=(5000, 2))
    tree = RTree(pts, 12)
    for p in rng.uniform(size=(2000, 2)):
        tree.insert(p)
    print(f"\nR-tree after 2000 dynamic inserts: n={tree.n}, height={tree.height()}, valid={tree.check_invariants()}")
    print("Window query count:", len(tree.range_query([0.4, 0.4], [0.5, 0.5])))


if __name__ == "__main__":
    main()
