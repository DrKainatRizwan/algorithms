import random

import pytest

from approx_suite import *
from approx_suite.analysis import graham_worst_case, lpt_worst_case, random_items


def test_packings_valid():
    rng = random.Random(1)
    for _ in range(20):
        items = random_items(25, rng)
        for f in (next_fit, first_fit, best_fit, first_fit_decreasing, best_fit_decreasing):
            assert validate_packing(items, f(items))


def test_next_fit_ratio_two():
    rng = random.Random(2)
    for _ in range(20):
        items = random_items(30, rng)
        assert len(next_fit(items)) <= 2 * lower_bound_l1(items)


def test_ffd_bound_vs_optimum():
    rng = random.Random(3)
    for _ in range(25):
        items = random_items(11, rng)
        opt = optimal_bins(items)
        assert len(first_fit_decreasing(items)) <= 11 / 9 * opt + 6 / 9 + 1e-9
        assert len(first_fit(items)) <= 1.7 * opt + 1


def test_lower_bounds_sound():
    rng = random.Random(4)
    for _ in range(25):
        items = random_items(10, rng)
        opt = optimal_bins(items)
        assert lower_bound_l1(items) <= lower_bound_l2(items) <= opt


def test_first_fit_tree_matches_naive():
    rng = random.Random(5)
    items = random_items(60, rng)
    naive: list[list[int]] = []
    for i, s in enumerate(items):
        for b in naive:
            if sum(items[j] for j in b) + s <= 1 + 1e-9:
                b.append(i)
                break
        else:
            naive.append([i])
    assert first_fit(items) == naive


def test_bin_edge_cases():
    assert optimal_bins([]) == 0
    assert optimal_bins([0.5, 0.5]) == 1
    assert optimal_bins([0.6, 0.6, 0.6]) == 3
    with pytest.raises(ValueError):
        first_fit([1.5])


def test_known_ffd_instance():
    # classic: 6 x 0.5+eps-ish structure, OPT = 2 triples
    items = [0.4, 0.4, 0.2, 0.4, 0.4, 0.2]
    assert optimal_bins(items) == 2
    assert len(first_fit_decreasing(items)) == 2


def test_graham_list_scheduling_tight():
    for m in (2, 3, 4):
        jobs = graham_worst_case(m)
        got = makespan(jobs, list_scheduling(jobs, m))
        assert got == 2 * m - 1
        assert optimal_makespan(jobs, m) == m if m <= 3 else True


def test_lpt_tight_and_bound():
    for m in (2, 3):
        jobs = lpt_worst_case(m)
        got = makespan(jobs, lpt(jobs, m))
        opt = optimal_makespan(jobs, m)
        assert opt == 3 * m and got == 4 * m - 1
        assert got <= (4 / 3 - 1 / (3 * m)) * opt + 1e-9


def test_scheduling_ratios_random():
    rng = random.Random(6)
    for _ in range(25):
        m = rng.randint(2, 4)
        jobs = [float(rng.randint(1, 20)) for _ in range(10)]
        opt = optimal_makespan(jobs, m)
        assert scheduling_lower_bound(jobs, m) <= opt + 1e-9
        assert makespan(jobs, list_scheduling(jobs, m)) <= (2 - 1 / m) * opt + 1e-9
        assert makespan(jobs, lpt(jobs, m)) <= (4 / 3 - 1 / (3 * m)) * opt + 1e-9
        mf = multifit(jobs, m)
        assert sorted(j for a in mf for j in a) == list(range(10))
        assert makespan(jobs, mf) <= 1.22 * opt + 1e-9


def test_knapsack_exact_vs_brute():
    rng = random.Random(7)
    for _ in range(20):
        n = 8
        v = [rng.randint(1, 30) for _ in range(n)]
        w = [rng.randint(1, 15) for _ in range(n)]
        cap = 25
        best = max(sum(v[i] for i in range(n) if m >> i & 1)
                   for m in range(1 << n) if sum(w[i] for i in range(n) if m >> i & 1) <= cap)
        val, ch = knapsack_exact(v, w, cap)
        assert val == best and sum(w[i] for i in ch) <= cap


def test_knapsack_greedy_half():
    rng = random.Random(8)
    for _ in range(30):
        v = [rng.randint(1, 50) for _ in range(10)]
        w = [rng.randint(1, 20) for _ in range(10)]
        opt, _ = knapsack_exact(v, w, 30)
        g, ch = knapsack_greedy(v, w, 30)
        assert g >= opt / 2 and sum(w[i] for i in ch) <= 30


@pytest.mark.parametrize("eps", [0.5, 0.2, 0.1])
def test_knapsack_fptas(eps):
    rng = random.Random(9)
    for _ in range(15):
        v = [rng.randint(10, 500) for _ in range(10)]
        w = [rng.randint(1, 20) for _ in range(10)]
        opt, _ = knapsack_exact(v, w, 40)
        val, ch = knapsack_fptas(v, w, 40, eps)
        assert val >= (1 - eps) * opt - 1e-9
        assert sum(w[i] for i in ch) <= 40 and val == sum(v[i] for i in ch)


def test_vertex_cover_two_approx():
    rng = random.Random(10)
    for _ in range(25):
        n = 10
        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.25]
        c = vertex_cover_matching(edges)
        assert is_vertex_cover(edges, c)
        assert len(c) <= 2 * len(vertex_cover_exact(n, edges))


def test_set_cover_harmonic():
    rng = random.Random(11)
    for _ in range(20):
        u = list(range(12))
        sets = [rng.sample(u, rng.randint(2, 6)) for _ in range(10)] + [[i] for i in u]
        sets = sets[:16]
        covered = set().union(*map(set, sets))
        uni = sorted(covered)
        ch = set_cover_greedy(uni, sets)
        assert set().union(*(set(sets[i]) for i in ch)) >= set(uni)
        assert len(ch) <= harmonic(max(len(s) for s in sets)) * set_cover_exact(uni, sets) + 1e-9


def test_set_cover_infeasible():
    with pytest.raises(ValueError):
        set_cover_greedy([1, 2, 3], [[1], [2]])


def test_ratio_study_deterministic():
    a = ratio_study(n_items=9, trials=8, seed=3)
    b = ratio_study(n_items=9, trials=8, seed=3)
    assert {k: v.mean for k, v in a.items()} == {k: v.mean for k, v in b.items()}
    assert all(r.worst >= 1 - 1e-9 for r in a.values())
