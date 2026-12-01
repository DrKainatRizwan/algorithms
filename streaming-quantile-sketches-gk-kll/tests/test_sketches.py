import numpy as np
import pytest

from quantile_sketches import (ExactQuantiles, GKSketch, KLLSketch, TDigest, ReservoirR,
                               ReservoirL, WeightedReservoir, make_stream,
                               evaluate_rank_error, rank_of, quantile_of)


def test_exact_quantiles_and_rank():
    ex = ExactQuantiles()
    ex.extend([5, 1, 3, 2, 4])
    assert ex.n == 5
    assert ex.quantile(0.5) == 3
    assert ex.quantile(0.0) == 1 and ex.quantile(1.0) == 5
    assert ex.rank(3) == 3
    assert rank_of([1, 2, 2, 3], 2) == 3
    assert quantile_of([1, 2, 3, 4], 0.25) == 1
    with pytest.raises(ValueError):
        quantile_of([], 0.5)


@pytest.mark.parametrize("kind", ["uniform", "sorted", "reversed", "zipf", "lognormal"])
def test_gk_rank_error_within_eps(kind):
    eps = 0.01
    data = make_stream(kind, 20000, seed=1)
    gk = GKSketch(eps)
    gk.extend(data)
    assert evaluate_rank_error(gk.quantile, data) <= eps + 1e-9


def test_gk_invariant_and_space():
    gk = GKSketch(0.01)
    gk.extend(make_stream("uniform", 50000, seed=2))
    assert gk.check_invariant()
    assert gk.size < 2000  # far below n
    assert gk.min() <= gk.max()


def test_gk_rank_estimate_error():
    eps = 0.02
    data = make_stream("normal", 10000, seed=3)
    gk = GKSketch(eps)
    gk.extend(data)
    srt = np.sort(data)
    for x in np.linspace(-2.5, 2.5, 21):
        assert abs(gk.rank(x) - rank_of(srt, x)) <= eps * len(data) + 1


def test_gk_rejects_bad_args():
    with pytest.raises(ValueError):
        GKSketch(0.0)
    with pytest.raises(ValueError):
        GKSketch(0.1).quantile(0.5)


@pytest.mark.parametrize("kind", ["uniform", "normal", "sorted", "bimodal"])
def test_kll_rank_error(kind):
    data = make_stream(kind, 30000, seed=4)
    s = KLLSketch(k=200, seed=7)
    s.extend(data)
    assert evaluate_rank_error(s.quantile, data) < 0.03


def test_kll_space_and_weight_conservation():
    s = KLLSketch(k=100, seed=0)
    s.extend(make_stream("uniform", 100000, seed=5))
    assert s.size < 600
    # retained weight approximates n (compaction of odd buffers keeps parity)
    assert abs(s.total_weight() - s.n) <= s.n * 0.01


def test_kll_deterministic_given_seed():
    data = make_stream("normal", 5000, seed=6)
    a, b = KLLSketch(64, seed=3), KLLSketch(64, seed=3)
    a.extend(data)
    b.extend(data)
    assert [a.quantile(q) for q in (0.1, 0.5, 0.9)] == [b.quantile(q) for q in (0.1, 0.5, 0.9)]


def test_kll_merge_matches_union():
    d1 = make_stream("uniform", 15000, seed=8)
    d2 = make_stream("normal", 15000, seed=9) + 3.0
    a, b = KLLSketch(200, seed=1), KLLSketch(200, seed=2)
    a.extend(d1)
    b.extend(d2)
    a.merge(b)
    both = np.concatenate([d1, d2])
    assert a.n == 30000
    assert evaluate_rank_error(a.quantile, both) < 0.04
    with pytest.raises(ValueError):
        a.merge(KLLSketch(64))


def test_tdigest_accuracy_and_tail_bias():
    data = make_stream("lognormal", 50000, seed=10)
    td = TDigest(100)
    td.extend(data)
    srt = np.sort(data)
    assert td.size < 400
    mid_err = abs(rank_of(srt, td.quantile(0.5)) / len(srt) - 0.5)
    tail_err = abs(rank_of(srt, td.quantile(0.999)) / len(srt) - 0.999)
    assert mid_err < 0.01
    assert tail_err < 0.001
    assert tail_err <= mid_err + 1e-3


def test_tdigest_cdf_monotone_and_quantile_inverse():
    td = TDigest(100)
    td.extend(make_stream("normal", 20000, seed=11))
    xs = np.linspace(-3, 3, 50)
    cs = [td.cdf(x) for x in xs]
    assert all(b >= a - 1e-12 for a, b in zip(cs, cs[1:]))
    for q in (0.05, 0.5, 0.95):
        assert abs(td.cdf(td.quantile(q)) - q) < 0.01


def test_tdigest_merge_and_extremes():
    a, b = TDigest(100), TDigest(100)
    a.extend(make_stream("uniform", 10000, seed=12))
    b.extend(make_stream("uniform", 10000, seed=13) + 1.0)
    a.merge(b)
    assert a.n == 20000
    assert a.quantile(0.0) == pytest.approx(min(a._min, 0.0), abs=1e-3)
    assert 0.9 < a.quantile(0.5) < 1.1
    assert a.quantile(1.0) <= 2.0


def test_reservoir_sizes_and_small_stream():
    for cls in (ReservoirR, ReservoirL):
        r = cls(10, seed=0)
        r.extend(range(5))
        assert sorted(r.sample) == [0, 1, 2, 3, 4]
        r.extend(range(5, 1000))
        assert len(r.sample) == 10 and len(set(r.sample)) == 10


@pytest.mark.parametrize("cls", [ReservoirR, ReservoirL])
def test_reservoir_uniform_inclusion(cls):
    n, k, trials = 20, 5, 4000
    counts = np.zeros(n)
    for t in range(trials):
        r = cls(k, seed=t)
        r.extend(range(n))
        for x in r.sample:
            counts[x] += 1
    expected = trials * k / n
    assert np.all(np.abs(counts - expected) < 5 * np.sqrt(expected))


def test_algorithm_l_uses_fewer_random_draws():
    n, k = 100000, 10
    rl = ReservoirL(k, seed=0)
    rl.extend(range(n))
    assert rl.rng_calls < 0.01 * n


def test_weighted_reservoir_prefers_heavy_items():
    heavy_hits = 0
    for t in range(300):
        w = WeightedReservoir(1, seed=t)
        for i in range(10):
            w.update(i, 20.0 if i == 0 else 1.0)
        heavy_hits += w.sample[0] == 0
    # P(item 0) = 20/29 ~ 0.69
    assert 0.6 < heavy_hits / 300 < 0.78
    with pytest.raises(ValueError):
        WeightedReservoir(2).update("x", 0)


def test_make_stream_deterministic_and_validation():
    assert np.array_equal(make_stream("zipf", 100, 1), make_stream("zipf", 100, 1))
    with pytest.raises(ValueError):
        make_stream("nope", 10)
