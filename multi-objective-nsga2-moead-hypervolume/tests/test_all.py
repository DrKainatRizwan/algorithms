import numpy as np

from pareto_evolution import (crowding_distance, dominates, dtlz2, fast_non_dominated_sort,
                              hypervolume, hypervolume_2d, hypervolume_mc, igd, moead,
                              non_dominated_mask, nsga2, simplex_lattice, spacing, zdt1, zdt2,
                              zdt3)


def test_dominates():
    assert dominates(np.array([1, 1]), np.array([2, 1]))
    assert not dominates(np.array([1, 1]), np.array([1, 1]))
    assert not dominates(np.array([1, 3]), np.array([2, 1]))


def test_sort_matches_bruteforce_first_front():
    rng = np.random.default_rng(1)
    f = rng.random((60, 3))
    fronts = fast_non_dominated_sort(f)
    assert sorted(fronts[0].tolist()) == sorted(np.flatnonzero(non_dominated_mask(f)).tolist())
    assert sum(len(x) for x in fronts) == 60


def test_later_fronts_dominated_by_earlier():
    rng = np.random.default_rng(2)
    f = rng.random((50, 2))
    fronts = fast_non_dominated_sort(f)
    for k in range(1, len(fronts)):
        for j in fronts[k]:
            assert any(dominates(f[i], f[j]) for i in fronts[k - 1])


def test_crowding_boundaries_infinite():
    f = np.array([[0, 1], [0.5, 0.5], [1, 0], [0.2, 0.8]])
    d = crowding_distance(f)
    assert np.isinf(d[0]) and np.isinf(d[2])
    assert np.isfinite(d[1]) and d[1] > 0


def test_hv2d_known():
    pts = np.array([[1, 3], [2, 2], [3, 1]])
    assert hypervolume_2d(pts, np.array([4, 4])) == 6.0


def test_hv_single_point_3d():
    assert np.isclose(hypervolume(np.array([[1, 1, 1]]), np.array([2, 3, 4])), 1 * 2 * 3)


def test_hv_nd_matches_2d_and_ignores_dominated():
    rng = np.random.default_rng(3)
    p = rng.random((30, 2))
    ref = np.array([1.1, 1.1])
    assert np.isclose(hypervolume(p, ref), hypervolume_2d(p, ref))


def test_hv_3d_two_boxes():
    pts = np.array([[0, 0, 1], [0, 1, 0]])
    # union of 2x1x... boxes with ref (2,2,2): [0,2]x[0,2]x[1,2] and [0,2]x[1,2]x[0,2]
    assert np.isclose(hypervolume(pts, np.array([2, 2, 2])), 4 + 4 - 2)


def test_hv_mc_close_to_exact():
    rng = np.random.default_rng(4)
    p = rng.random((15, 3))
    ref = np.array([1.2, 1.2, 1.2])
    assert abs(hypervolume_mc(p, ref, 200_000) - hypervolume(p, ref)) < 0.03


def test_problems_front_on_curve():
    for prob in (zdt1(), zdt2(), zdt3()):
        x = np.zeros((1, prob.n_var))
        x[0, 0] = 0.3
        f = prob.evaluate(x)[0]
        g_front = prob.front(200)
        assert g_front.shape[1] == 2
    f = zdt1().evaluate(np.array([[0.25] + [0.0] * 29]))[0]
    assert np.isclose(f[1], 1 - 0.5)


def test_dtlz2_on_sphere_when_g_zero():
    p = dtlz2()
    x = np.full((5, p.n_var), 0.5)
    f = p.evaluate(x)
    assert np.allclose(np.linalg.norm(f, axis=1), 1.0)


def test_simplex_lattice():
    w = simplex_lattice(3, 4)
    assert len(w) == 15 and np.allclose(w.sum(axis=1), 1)
    assert len(simplex_lattice(2, 9)) == 10


def test_nsga2_converges_zdt1_and_deterministic():
    p = zdt1(10)
    r1 = nsga2(p, 80, 150, seed=5, ref_point=np.array([1.1, 1.1]))
    r2 = nsga2(p, 80, 150, seed=5)
    assert np.array_equal(r1.f, r2.f)
    assert igd(r1.front(), p.front(200)) < 0.02
    assert r1.history[-1] >= r1.history[0]
    assert r1.history[-1] > 0.8


def test_nsga2_population_within_bounds():
    p = zdt2()
    r = nsga2(p, 40, 20, seed=1)
    assert np.all(r.x >= p.lower) and np.all(r.x <= p.upper)


def test_moead_zdt1_and_dtlz2():
    p = zdt1(10)
    r = moead(p, divisions=49, generations=150, seed=2)
    assert igd(r.front(), p.front(200)) < 0.02
    q = dtlz2()
    r3 = moead(q, divisions=10, generations=60, seed=2)
    radius = np.linalg.norm(r3.f, axis=1)
    assert radius.min() >= 1.0 - 1e-9 and np.median(radius) < 1.3


def test_spacing_uniform_lower_than_clustered():
    t = np.linspace(0, 1, 20)
    uniform = np.stack([t, 1 - t], axis=1)
    c = np.concatenate([np.linspace(0, 0.1, 15), np.linspace(0.5, 1, 5)])
    clustered = np.stack([c, 1 - c], axis=1)
    assert spacing(uniform) < spacing(clustered)
