import itertools

import numpy as np
import pytest

from large_scale_decomposition import (TwoStageProblem, benders, branch_and_price,
                                       cutting_stock_lp, dantzig_wolfe,
                                       facility_location_instance, first_fit_decreasing,
                                       lagrangian_bound, random_instance,
                                       round_cutting_plan, solve_lp, subgradient)

WIDTHS, DEMAND, ROLL = [45, 36, 31, 14], [97, 610, 395, 211], 100


def all_patterns(widths, roll):
    ranges = [range(roll // w + 1) for w in widths]
    return np.array([p for p in itertools.product(*ranges)
                     if any(p) and np.dot(p, widths) <= roll]).T


def test_column_generation_equals_full_enumeration():
    full = all_patterns(WIDTHS, ROLL).astype(float)
    exact = solve_lp(np.ones(full.shape[1]), full, DEMAND, ">=").objective
    res = cutting_stock_lp(WIDTHS, DEMAND, ROLL)
    assert res.lp_value == pytest.approx(exact)
    assert res.lower_bound <= exact + 1e-7
    assert np.all(full.T @ res.duals <= 1 + 1e-7)


def test_smoothing_preserves_optimum_and_bounds_are_valid():
    plain = cutting_stock_lp(WIDTHS, DEMAND, ROLL)
    smooth = cutting_stock_lp(WIDTHS, DEMAND, ROLL, smoothing=0.7)
    assert smooth.lp_value == pytest.approx(plain.lp_value)
    assert all(low <= plain.lp_value + 1e-7 for _, low in smooth.history)
    with pytest.raises(ValueError):
        cutting_stock_lp(WIDTHS, DEMAND, ROLL, smoothing=1.0)


def test_rounded_plan_covers_demand():
    res = cutting_stock_lp(WIDTHS, DEMAND, ROLL)
    plan = round_cutting_plan(res, WIDTHS, DEMAND, ROLL)
    assert np.all(sum(plan) >= DEMAND)
    assert all(p @ WIDTHS <= ROLL for p in plan)
    assert np.ceil(res.lp_value - 1e-6) <= len(plan) <= res.lp_value + len(WIDTHS)


def brute_bins(sizes, cap):
    best = len(sizes)

    def place(i, loads):
        nonlocal best
        if len(loads) >= best:
            return
        if i == len(sizes):
            best = len(loads)
            return
        for k in range(len(loads)):
            if loads[k] + sizes[i] <= cap:
                loads[k] += sizes[i]
                place(i + 1, loads)
                loads[k] -= sizes[i]
        place(i + 1, loads + [sizes[i]])

    place(0, [])
    return best


def test_branch_and_price_is_optimal():
    rng = np.random.default_rng(5)
    for _ in range(25):
        sizes = [int(s) for s in rng.integers(20, 70, size=10)]
        res = branch_and_price(sizes, 100)
        assert len(res.bins) == brute_bins(sizes, 100)
        assert sorted(i for b in res.bins for i in b) == list(range(10))
        assert all(sum(sizes[i] for i in b) <= 100 for b in res.bins)


def test_branch_and_price_beats_first_fit_decreasing():
    sizes, cap = [5, 4, 4, 3, 2, 2], 10
    assert len(first_fit_decreasing(sizes, cap)) == 3
    assert len(branch_and_price(sizes, cap).bins) == 2


@pytest.mark.parametrize("multi_cut,pareto,warm", [
    (True, False, False), (False, False, False), (True, True, False), (True, False, True)])
def test_benders_variants_match_extensive_form(multi_cut, pareto, warm):
    prob = facility_location_instance(4, 5, 3, seed=7)
    exact, _ = prob.extensive_form()
    res = benders(prob, multi_cut=multi_cut, pareto=pareto, warm_start=warm)
    assert res.objective == pytest.approx(exact, rel=1e-6)
    assert prob.evaluate(res.y) == pytest.approx(res.objective)
    assert res.lower_bound <= exact + 1e-5


def test_benders_cuts_are_valid_everywhere():
    prob = facility_location_instance(4, 5, 2, seed=3)
    res = benders(prob, pareto=True)
    assert res.feasibility_cuts > 0
    for bits in itertools.product([0.0, 1.0], repeat=4):
        y = np.array(bits)
        values = [prob.recourse(y, s) for s in range(2)]
        for cut in res.cuts:
            lhs = cut.const + cut.slope @ y
            if cut.group < 0:
                if all(np.isfinite(values)):
                    assert lhs <= 1e-6
            elif np.isfinite(values[cut.group]):
                assert lhs <= prob.prob[cut.group] * values[cut.group] + 1e-5


def test_benders_rejects_negative_recourse_cost():
    with pytest.raises(ValueError):
        TwoStageProblem(np.ones(1), -np.ones(1), np.ones((1, 1)), [np.ones(1)],
                        [np.ones((1, 1))], np.ones(1))


def test_dantzig_wolfe_and_subgradient_bounds_are_consistent():
    for seed in range(4):
        inst = random_instance(3, 10, seed=seed)
        opt, lp = inst.exact(), inst.lp_bound()
        dw = dantzig_wolfe(inst)
        sg = subgradient(inst, iterations=400)
        assert lp - 1e-6 <= dw.lower_bound <= opt + 1e-6
        assert sg.lower_bound <= dw.lower_bound + 1e-6
        assert sg.lower_bound >= dw.lower_bound - 0.02 * abs(opt)
        assert lagrangian_bound(inst, dw.multipliers)[0] == pytest.approx(
            dw.lower_bound, abs=1e-5)


def test_lagrangian_heuristic_returns_feasible_assignment():
    inst = random_instance(4, 20, seed=11)
    res = subgradient(inst)
    assert res.assignment is not None
    assert inst.value(res.assignment) == res.upper_bound
    assert res.lower_bound <= res.upper_bound
