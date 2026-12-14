import numpy as np
import pytest

from spatial_index import BallTree, BruteForce, KDTree, KnnHeap, QuadTree, RTree

FACTORIES = {
    "kd": lambda p: KDTree(p, leaf_size=8),
    "ball": lambda p: BallTree(p, leaf_size=8),
    "quad": lambda p: QuadTree(p, capacity=8),
    "rtree": lambda p: RTree(p, max_entries=8),
    "rtree_dyn": lambda p: RTree(p, max_entries=8, bulk=False),
}


def data(n=500, d=2, seed=0):
    return np.random.default_rng(seed).normal(size=(n, d))


@pytest.mark.parametrize("name", FACTORIES)
@pytest.mark.parametrize("d", [2, 3, 5])
def test_knn_matches_bruteforce(name, d):
    pts = data(400, d, seed=d)
    idx, ref = FACTORIES[name](pts), BruteForce(pts)
    rng = np.random.default_rng(1)
    for q in rng.normal(size=(15, d)):
        got, want = idx.knn(q, 7), ref.knn(q, 7)
        assert [i for _, i in got] == [i for _, i in want]
        assert np.allclose([x for x, _ in got], [x for x, _ in want])


@pytest.mark.parametrize("name", FACTORIES)
def test_radius_matches_bruteforce(name):
    pts = data(400, 3, seed=5)
    idx, ref = FACTORIES[name](pts), BruteForce(pts)
    for q in np.random.default_rng(2).normal(size=(10, 3)):
        assert idx.radius(q, 0.8) == ref.radius(q, 0.8)


@pytest.mark.parametrize("name", FACTORIES)
def test_range_matches_bruteforce(name):
    pts = data(400, 2, seed=6)
    idx, ref = FACTORIES[name](pts), BruteForce(pts)
    rng = np.random.default_rng(3)
    for _ in range(10):
        a, b = rng.normal(size=2), rng.normal(size=2)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        assert idx.range_query(lo, hi) == ref.range_query(lo, hi)


@pytest.mark.parametrize("name", FACTORIES)
def test_duplicates_and_ties(name):
    pts = np.vstack([np.zeros((50, 2)), np.ones((50, 2)), data(50, 2, 9)])
    idx, ref = FACTORIES[name](pts), BruteForce(pts)
    q = np.array([0.0, 0.0])
    assert idx.knn(q, 10) == ref.knn(q, 10)
    assert idx.radius(q, 0.0) == ref.radius(q, 0.0)


@pytest.mark.parametrize("name", FACTORIES)
def test_k_larger_than_n(name):
    pts = data(10, 2)
    res = FACTORIES[name](pts).knn(np.zeros(2), 50)
    assert len(res) == 10
    assert [d for d, _ in res] == sorted(d for d, _ in res)


def test_empty_range_and_far_query():
    pts = data(100, 2)
    for f in FACTORIES.values():
        idx = f(pts)
        assert idx.range_query([50, 50], [60, 60]) == []
        assert idx.radius(np.array([100.0, 100.0]), 1.0) == []


def test_single_point():
    pts = np.array([[1.0, 2.0]])
    for f in FACTORIES.values():
        assert f(pts).knn(np.zeros(2), 1)[0][1] == 0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        KDTree(np.empty((0, 2)))
    with pytest.raises(ValueError):
        KDTree(data(10), leaf_size=0)
    with pytest.raises(ValueError):
        RTree(data(10), max_entries=2)
    with pytest.raises(ValueError):
        KDTree(data(10, 2)).knn(np.zeros(3), 1)


def test_pruning_beats_linear_scan_in_low_dim():
    pts = data(5000, 2, seed=11)
    q = np.zeros(2)
    for name in ("kd", "ball", "quad", "rtree"):
        idx = FACTORIES[name](pts)
        idx.knn(q, 5)
        assert idx.stats.dist_evals < 1000, name


def test_rtree_bulk_invariants():
    t = RTree(data(1000, 3, 4), max_entries=10)
    assert t.check_invariants()
    assert t.height() >= 2


def test_rtree_dynamic_insert_keeps_invariants_and_answers():
    pts = data(200, 2, 8)
    t = RTree(pts, max_entries=6)
    rng = np.random.default_rng(12)
    for p in rng.normal(size=(150, 2)):
        t.insert(p)
    assert t.n == 350
    assert t.check_invariants()
    ref = BruteForce(t.points)
    q = np.array([0.1, -0.2])
    assert t.knn(q, 9) == ref.knn(q, 9)


def test_kdtree_depth_logarithmic():
    t = KDTree(data(4096, 2), leaf_size=4)
    assert t.depth() <= 14


def test_knn_heap_tie_breaks_by_index():
    h = KnnHeap(2)
    for d2, i in [(1.0, 5), (1.0, 2), (1.0, 9), (0.25, 7)]:
        h.push(d2, i)
    assert h.result() == [(0.5, 7), (1.0, 2)]


def test_quadtree_handles_collapsed_points_depth_capped():
    pts = np.zeros((200, 2))
    t = QuadTree(pts, capacity=4, max_depth=6)
    assert t.depth() <= 7
    assert len(t.radius(np.zeros(2), 0.1)) == 200
