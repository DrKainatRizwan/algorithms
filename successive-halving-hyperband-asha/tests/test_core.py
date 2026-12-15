import math

import numpy as np
import pytest

from hyperband_tuning import (
    CurveBenchmark, LogisticTask, SearchSpace, Uniform, LogUniform, IntUniform, Choice,
    asha, bracket_schedule, hyperband, hyperband_brackets, random_search,
    successive_halving, sync_sha_makespan,
)


def test_space_sampling_in_range_and_deterministic():
    sp = SearchSpace({"a": Uniform(0, 1), "b": LogUniform(1e-3, 1), "c": IntUniform(2, 4), "d": Choice(["x", "y"])})
    s1 = [sp.sample(np.random.default_rng(3)) for _ in range(2)]
    assert s1[0] == s1[1]
    for _ in range(50):
        c = sp.sample(np.random.default_rng(_))
        assert 0 <= c["a"] <= 1 and 1e-3 <= c["b"] <= 1 and c["c"] in (2, 3, 4) and c["d"] in "xy"
        assert np.all((sp.encode(c) >= -1e-12) & (sp.encode(c) <= 1 + 1e-12))


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        Uniform(1, 1)
    with pytest.raises(ValueError):
        LogUniform(0, 1)
    with pytest.raises(ValueError):
        Choice([])


def test_bracket_schedule_values():
    assert bracket_schedule(27, 1, 27, 3) == [(27, 1), (9, 3), (3, 9), (1, 27)]
    assert bracket_schedule(9, 3, 27, 3) == [(9, 3), (3, 9), (1, 27)]
    with pytest.raises(ValueError):
        bracket_schedule(9, 1, 27, 1)


def test_hyperband_bracket_table_matches_paper():
    # Li et al. (2017), Table: R=81, eta=3 -> (n, r) of 81/1, 34/3, 15/9, 8/27, 5/81
    got = [(n, round(r)) for _, n, r in hyperband_brackets(1, 81, 3)]
    assert got == [(81, 1), (34, 3), (15, 9), (8, 27), (5, 81)]


def test_curve_benchmark_deterministic_and_decreasing_in_budget():
    obj = CurveBenchmark(noise=0.0)
    cfg = {"lr": 0.02, "reg": 0.3, "depth": 5}
    assert obj(cfg, 9) == obj(cfg, 9)
    assert obj(cfg, 1) > obj(cfg, 9) > obj(cfg, 81) > obj.optimum()


def test_sha_survivor_counts_and_cost_accounting():
    obj = CurveBenchmark(max_budget=27)
    res = successive_halving(obj, 27, 1, 3, np.random.default_rng(0))
    per_rung = [sum(1 for e in res.evaluations if e.rung == r) for r in range(4)]
    assert per_rung == [27, 9, 3, 1]
    # with resume, a surviving trial's total cost equals its final budget
    best = res.best()
    assert sum(e.cost for e in res.evaluations if e.trial_id == best.trial_id) == pytest.approx(27)
    no_resume = successive_halving(obj, 27, 1, 3, np.random.default_rng(0), resume=False)
    assert no_resume.total_cost > res.total_cost


def test_sha_promotes_the_best_by_loss():
    obj = CurveBenchmark(max_budget=9, noise=0.0)
    res = successive_halving(obj, 9, 1, 3, np.random.default_rng(1))
    r0 = sorted((e.loss, e.trial_id) for e in res.evaluations if e.rung == 0)
    promoted = {e.trial_id for e in res.evaluations if e.rung == 1}
    assert promoted == {t for _, t in r0[:3]}


def test_hyperband_covers_all_brackets_and_reaches_max_budget():
    obj = CurveBenchmark(max_budget=27)
    res = hyperband(obj, 1, 3, np.random.default_rng(0))
    assert {e.bracket for e in res.evaluations} == {0, 1, 2, 3}
    assert res.best().budget == 27
    assert res.n_trials == sum(n for _, n, _ in hyperband_brackets(1, 27, 3))


def test_hyperband_cheaper_than_equal_trial_random_search():
    obj = CurveBenchmark(max_budget=81)
    hb = hyperband(obj, 1, 3, np.random.default_rng(0))
    rs = random_search(obj, hb.n_trials, np.random.default_rng(0))
    assert hb.total_cost < rs.total_cost / 3


def test_asha_runs_and_respects_job_limit():
    obj = CurveBenchmark(max_budget=27)
    res, st = asha(obj, 4, 1, 3, np.random.default_rng(0), max_jobs=100)
    assert st.jobs == 100 == len(res.evaluations)
    assert st.makespan > 0 and 0 < st.utilisation <= 1 + 1e-9
    assert st.promotions > 0


def test_asha_single_worker_promotion_rule():
    obj = CurveBenchmark(max_budget=9, noise=0.0)
    res, _ = asha(obj, 1, 1, 3, np.random.default_rng(2), max_jobs=40)
    seen: dict[int, float] = {}
    checked = 0
    for e in res.evaluations:  # one worker -> completion order == launch order
        if e.rung == 0:
            seen[e.trial_id] = e.loss
        elif e.rung == 1:
            ranked = sorted(seen.values())
            # trial was in the top 1/eta of rung 0 at (or just before) promotion time
            assert seen[e.trial_id] <= ranked[max(0, len(ranked) // 3 - 1)]
            checked += 1
    assert checked > 0


def test_asha_high_utilisation_vs_sync_sha_makespan():
    obj = CurveBenchmark(max_budget=81)
    res, st = asha(obj, 8, 1, 3, np.random.default_rng(0), max_jobs=300)
    assert st.steady_utilisation > 0.99
    assert st.utilisation < st.steady_utilisation + 1e-9
    assert sync_sha_makespan(81, 1, 81, 3, 8) > 0


def test_sync_makespan_single_worker_equals_total_cost():
    ms = sync_sha_makespan(27, 1, 27, 3, 1)
    obj = CurveBenchmark(max_budget=27)
    res = successive_halving(obj, 27, 1, 3, np.random.default_rng(0))
    assert ms == pytest.approx(res.total_cost)


def test_logistic_task_resume_equals_scratch():
    cfg = {"lr": 0.05, "l2": 1e-4, "momentum": 0.5, "batch": 32}
    a = LogisticTask(seed=1)
    la = a(cfg, 3) and a(cfg, 6)
    b = LogisticTask(seed=1)
    lb = b(cfg, 6)
    assert la == pytest.approx(lb)
    assert a.epochs_trained == 6  # checkpoint was reused, not retrained


def test_logistic_task_learns_and_search_beats_untrained():
    task = LogisticTask(max_budget=9, seed=0)
    base = math.log(2)
    res = hyperband(task, 1, 3, np.random.default_rng(0))
    assert res.best().loss < 0.75 * base


def test_incumbent_trace_monotone():
    obj = CurveBenchmark(max_budget=27)
    res = hyperband(obj, 1, 3, np.random.default_rng(4))
    losses = [l for _, l in res.incumbent_trace()]
    assert losses == sorted(losses, reverse=True) and len(losses) >= 1
