import itertools

import numpy as np
import pytest

from large_scale_decomposition import (bounded_knapsack, conflict_knapsack, solve_lp,
                                       solve_mip)


def test_lp_known_solution_and_duals():
    res = solve_lp([-3, -5], np.array([[1, 0], [0, 2], [3, 2]]), [4, 12, 18], "<=")
    assert res.status == "optimal"
    assert res.objective == pytest.approx(-36)
    assert res.x == pytest.approx([2, 6])
    assert res.duals == pytest.approx([0, -1.5, -1])


def test_lp_strong_duality_on_random_problems():
    rng = np.random.default_rng(1)
    for _ in range(40):
        m, n = rng.integers(2, 8, size=2)
        a = rng.integers(0, 6, size=(m, n)).astype(float) + np.eye(m, n)
        a[a.sum(axis=1) == 0, 0] = 1
        b = rng.integers(-3, 10, size=m).astype(float)
        c = rng.integers(1, 10, size=n).astype(float)
        res = solve_lp(c, a, b, ">=")
        assert res.status == "optimal"
        assert np.all(a @ res.x >= b - 1e-7)
        assert np.all(res.duals >= -1e-9)
        assert np.all(c - res.duals @ a >= -1e-7)
        assert res.duals @ b == pytest.approx(res.objective, abs=1e-7)


def test_lp_farkas_certificate_and_unbounded_ray():
    a = np.array([[1.0, 1.0], [1.0, 1.0]])
    b = np.array([1.0, 3.0])
    res = solve_lp([1, 1], a, b, ["<=", ">="])
    assert res.status == "infeasible"
    y = res.farkas
    assert np.all(y @ a <= 1e-9) and y @ b > 0
    assert y[0] <= 1e-9 and y[1] >= -1e-9
    unb = solve_lp([-1, 0], np.array([[1.0, -1.0]]), [1.0], "<=")
    assert unb.status == "unbounded"
    assert unb.ray[0] > 0 and unb.ray[0] - unb.ray[1] <= 1e-9


def test_mip_matches_enumeration():
    rng = np.random.default_rng(2)
    for _ in range(10):
        a = rng.integers(1, 10, size=(2, 7)).astype(float)
        c = -rng.integers(1, 20, size=7).astype(float)
        b = a.sum(axis=1) * 0.5
        res = solve_mip(c, np.vstack([a, np.eye(7)]), np.concatenate([b, np.ones(7)]),
                        ["<="] * 9, range(7))
        best = min(c @ x for x in map(np.array, itertools.product([0, 1], repeat=7))
                   if np.all(a @ x <= b))
        assert res.objective == pytest.approx(best)


def test_bounded_knapsack_matches_enumeration():
    rng = np.random.default_rng(3)
    for _ in range(30):
        v = rng.uniform(-1, 5, 4)
        w = [int(k) for k in rng.integers(1, 8, 4)]
        ub = [int(k) for k in rng.integers(0, 6, 4)]
        value, x = bounded_knapsack(v, w, 20, ub)
        best = max(v @ np.array(z) for z in itertools.product(*[range(u + 1) for u in ub])
                   if np.dot(w, z) <= 20)
        assert value == pytest.approx(best)
        assert v @ x == pytest.approx(value)
        assert np.dot(w, x) <= 20 and np.all(x <= ub)


def test_conflict_knapsack_matches_enumeration():
    rng = np.random.default_rng(4)
    for _ in range(30):
        n = 8
        v = rng.random(n)
        w = [int(k) for k in rng.integers(1, 10, n)]
        edges = [e for e in itertools.combinations(range(n), 2) if rng.random() < 0.25]
        conflicts = [{b for a, b in edges if a == i} | {a for a, b in edges if b == i}
                     for i in range(n)]
        value, items = conflict_knapsack(v, w, 20, conflicts)
        best = max(
            sum(v[i] for i in s)
            for r in range(n + 1) for s in itertools.combinations(range(n), r)
            if sum(w[i] for i in s) <= 20 and not any(a in s and b in s for a, b in edges))
        assert value == pytest.approx(best)
        assert not any(conflicts[i] & set(items) for i in items)
