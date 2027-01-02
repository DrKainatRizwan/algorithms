import math

import numpy as np
import pytest

from online_competitive import paging as pg
from online_competitive import ski_rental as ski


def test_break_even_and_randomized_ratios_are_exact():
    for b in (1, 2, 10, 57):
        assert ski.worst_ratio(ski.break_even(b), b) == pytest.approx(2 - 1 / b)
        assert ski.worst_ratio(ski.randomized(b), b, 5 * b) == pytest.approx(
            1 / (1 - (1 - 1 / b) ** b))


@pytest.mark.parametrize("lam", [0.2, 0.5, 0.8])
def test_deterministic_prediction_guarantees(lam):
    b = 20
    for x in range(1, 100):
        for y in range(0, 120, 3):
            cost = ski.expected_cost(ski.predictive_deterministic(b, y, lam), x, b)
            opt = ski.offline_cost(x, b)
            assert cost <= (1 + 1 / lam) * opt + 1e-9
            assert cost <= (1 + lam) * opt + abs(x - y) / (1 - lam) + 1e-9


@pytest.mark.parametrize("lam", [0.3, 0.6, 1.0])
def test_randomized_prediction_guarantees(lam):
    b = 30
    robust = 1 / (1 - math.exp(-(lam - 1 / b)))
    consistent = lam / (1 - math.exp(-lam))
    for x in range(1, 140):
        for y in range(0, 150, 5):
            cost = ski.expected_cost(ski.predictive_randomized(b, y, lam), x, b)
            opt = ski.offline_cost(x, b)
            assert cost <= robust * opt + 1e-9
            assert cost <= consistent * (opt + abs(x - y)) + 1e-9


def test_belady_matches_exhaustive_search():
    rng = np.random.default_rng(1)
    for _ in range(15):
        seq, k = [int(v) for v in rng.integers(0, 5, 14)], 3
        states = {frozenset(): 0}
        for page in seq:
            new: dict[frozenset, int] = {}
            for cache, cost in states.items():
                if page in cache:
                    options = [(cache, cost)]
                elif len(cache) < k:
                    options = [(cache | {page}, cost + 1)]
                else:
                    options = [((cache - {v}) | {page}, cost + 1) for v in cache]
                for c, v in options:
                    new[c] = min(v, new.get(c, v))
            states = new
        assert pg.belady(seq, k) == min(states.values())


def test_perfect_predictions_are_optimal_and_all_policies_respect_opt():
    rng = np.random.default_rng(2)
    seq, k = pg.zipf_requests(1500, 40, 0.9, rng, drift=300), 8
    opt = pg.belady(seq, k)
    perfect = pg.next_arrivals(seq)
    assert pg.run(pg.BlindOracle(k, perfect), seq) == opt
    policies = [pg.LRU(k), pg.FIFO(k), pg.Marker(k, rng),
                pg.PredictiveMarker(k, perfect, rng),
                pg.FollowTheBetter(k, pg.LRU(k), pg.BlindOracle(k, perfect))]
    for policy in policies:
        faults = pg.run(policy, seq)
        assert opt <= faults <= k * opt + k
        assert len(policy.cache) == k


def test_randomisation_beats_lru_on_cycle():
    k = 10
    seq = pg.cyclic_requests(2000, k)
    assert pg.run(pg.LRU(k), seq) == len(seq)
    marker = pg.run(pg.Marker(k, np.random.default_rng(3)), seq)
    harmonic = sum(1 / i for i in range(1, k + 1))
    assert marker <= 2 * harmonic * pg.belady(seq, k)
    assert marker < 0.5 * len(seq)


def test_robust_policies_survive_adversarial_predictions():
    k = 6
    rng = np.random.default_rng(4)
    seq = pg.zipf_requests(3000, 20, 0.8, rng)
    inverted = [-float(v) for v in pg.next_arrivals(seq)]
    blind = pg.run(pg.BlindOracle(k, inverted), seq)
    lru = pg.run(pg.LRU(k), seq)
    combined = pg.run(pg.FollowTheBetter(k, pg.LRU(k), pg.BlindOracle(k, inverted)), seq)
    guided = pg.run(pg.PredictiveMarker(k, inverted, rng), seq)
    assert combined < 1.15 * lru < blind
    assert guided < blind
