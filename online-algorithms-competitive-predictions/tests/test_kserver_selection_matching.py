import math
from itertools import permutations

import numpy as np
import pytest

from online_competitive import kserver as ks
from online_competitive import matching as mt
from online_competitive import selection as sl


def _brute_force_kserver(dist, start, requests):
    best: dict[tuple, float] = {tuple(start): 0.0}
    for r in requests:
        new: dict[tuple, float] = {}
        for servers, cost in best.items():
            # lazy schedules suffice: move exactly one server, or none if covered
            movers = [servers.index(r)] if r in servers else range(len(servers))
            for i in movers:
                nxt = servers[:i] + (r,) + servers[i + 1 :]
                value = cost + dist[servers[i], r]
                new[nxt] = min(value, new.get(nxt, value))
        best = new
    return min(best.values())


def test_work_function_optimum_matches_brute_force():
    rng = np.random.default_rng(5)
    for _ in range(8):
        dist = ks.euclidean_metric(rng.random((6, 2)))
        requests = rng.integers(0, 6, 8).tolist()
        expected = _brute_force_kserver(dist, [0, 1, 2], requests)
        assert ks.offline_optimum(dist, [0, 1, 2], requests) == pytest.approx(expected)


def test_server_algorithms_respect_competitive_bounds():
    rng = np.random.default_rng(6)
    for _ in range(10):
        coords = np.sort(rng.random(8)) * 10
        dist = ks.line_metric(coords)
        start, k = [0, 3, 7], 3
        requests = rng.integers(0, 8, 60).tolist()
        opt = ks.offline_optimum(dist, start, requests)
        pairs = dist[np.ix_(start, start)].sum() / 2
        dc = ks.double_coverage(coords, start, requests)
        wfa = ks.work_function_algorithm(dist, start, requests)
        assert opt - 1e-9 <= dc <= k * opt + pairs + 1e-9
        assert opt - 1e-9 <= wfa <= (2 * k - 1) * opt + 2 * k * dist.max()


def test_greedy_is_not_competitive():
    coords = [0.0, 1.0, 10.0]
    dist = ks.line_metric(coords)
    requests = [1, 0] * 100
    opt = ks.offline_optimum(dist, [0, 2], requests)
    assert ks.greedy(dist, [0, 2], requests) > 10 * opt
    assert ks.double_coverage(coords, [0, 2], requests) <= 2 * opt + 10


def test_secretary_formula_matches_enumeration():
    n = 7
    for r in range(n):
        wins = 0
        for perm in permutations(range(n)):
            pick = sl.secretary_pick(perm, r)
            wins += pick is not None and perm[pick] == n - 1
        assert wins / math.factorial(n) == pytest.approx(sl.secretary_success(n, r))
    assert abs(sl.best_cutoff(1000) - 1000 / math.e) <= 1


def test_multiple_choice_improves_with_k():
    rng = np.random.default_rng(7)

    def ratio(k):
        total = 0.0
        for _ in range(200):
            values = rng.permutation(400).astype(float).tolist()
            chosen = sl.multiple_choice(values, k, rng)
            assert len(chosen) == len(set(chosen)) <= k
            total += sum(values[i] for i in chosen) / sum(range(400 - k, 400))
        return total / 200

    assert ratio(1) < ratio(32) <= 1.0


def test_prophet_inequality_and_tight_instance():
    rng = np.random.default_rng(8)
    for _ in range(100):
        dists = []
        for _ in range(int(rng.integers(2, 7))):
            dists.append((rng.random(3) * rng.integers(1, 20), rng.dirichlet(np.ones(3))))
        prophet = sl.expected_max(dists)
        rule = sl.threshold_value(dists, prophet / 2)
        online = sl.optimal_stopping_value(dists)
        assert prophet / 2 - 1e-9 <= rule <= online + 1e-9 <= prophet + 2e-9
    hard = sl.hard_prophet_instance(0.01)
    ratio = sl.optimal_stopping_value(hard) / sl.expected_max(hard)
    assert ratio == pytest.approx(1 / 1.99)


def test_one_way_trading_guarantee():
    low, high = 1.0, 16.0
    r = sl.trading_ratio(low, high)
    assert r == pytest.approx(math.log((high - 1) / (r - 1)))
    assert r < math.sqrt(high / low)
    rng = np.random.default_rng(9)
    sequences = [rng.uniform(low, high, 20).tolist() for _ in range(100)]
    sequences += [np.linspace(low, top, 2000).tolist() for top in (2.0, 5.0, 16.0)]
    for prices in sequences:
        assert max(prices) / sl.one_way_trading(prices, low, high) <= r + 1e-6
        assert max(prices) / sl.reservation_search(prices, low, high) <= 4 + 1e-9


def test_matching_bounds_and_hard_instances():
    rng = np.random.default_rng(10)
    n = 100
    trap = mt.greedy_trap(n)
    assert mt.maximum_matching(trap, n) == n
    assert mt.greedy_matching(trap, range(n)) == n // 2
    graph = mt.upper_triangular(n, rng)
    assert mt.maximum_matching(graph, n) == n
    avg = np.mean([mt.ranking(graph, n, rng) for _ in range(100)])
    assert (1 - 1 / math.e) * n - 2 < avg < 0.7 * n
    assert mt.water_filling(graph, n) == pytest.approx((1 - 1 / math.e) * n, abs=1.5)


def test_water_filling_conserves_supply():
    assert mt.water_filling([[0, 1, 2]], 3) == pytest.approx(1.0)
    assert mt.water_filling([[0], [0, 1], [0, 1]], 2) == pytest.approx(2.0)
    assert mt.water_filling([[0], [0]], 1) == pytest.approx(1.0)


def test_msvv_beats_greedy_on_adwords():
    queries, budgets = mt.adwords_triangular(10, 100)
    total = sum(budgets)
    greedy = mt.adwords(queries, budgets, "greedy")
    msvv = mt.adwords(queries, budgets, "msvv")
    assert total / 2 - 1e-9 <= greedy < msvv <= total
    assert msvv / total == pytest.approx(1 - 1 / math.e, abs=0.03)
    with pytest.raises(ValueError):
        mt.adwords(queries, budgets, "other")
