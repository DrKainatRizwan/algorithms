import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from min_cost_flow import (MinCostFlowProblem, assignment_from_flow,
                           assignment_problem, brute_force_assignment,
                           brute_force_flow, cycle_canceling, is_optimal,
                           min_cost_max_flow, network_simplex,
                           random_cyclic_problem, random_dag_problem, ssp,
                           transportation_problem)
from min_cost_flow.residual import (Residual, find_negative_cycle,
                                    min_mean_cycle)


def small() -> MinCostFlowProblem:
    p = MinCostFlowProblem(4)
    p.add_arc(0, 1, 4, 2)
    p.add_arc(0, 2, 2, 2)
    p.add_arc(1, 2, 2, 1)
    p.add_arc(1, 3, 3, 3)
    p.add_arc(2, 3, 5, 1)
    p.set_supply(0, 4)
    p.set_supply(3, -4)
    return p


SOLVERS = [ssp.solve, cycle_canceling.solve,
           lambda p: cycle_canceling.solve(p, "min_mean"),
           network_simplex.solve,
           lambda p: network_simplex.solve(p, "first")]


@pytest.mark.parametrize("solver", SOLVERS)
def test_known_instance(solver):
    r = solver(small())
    assert r.feasible and r.cost == 14
    assert small().check_flow(r.flow)


def test_infeasible_detected():
    p = MinCostFlowProblem(2)
    p.add_arc(0, 1, 1, 1)
    p.set_supply(0, 3)
    p.set_supply(1, -3)
    for solver in SOLVERS:
        assert not solver(p).feasible


def test_unbalanced_rejected():
    p = MinCostFlowProblem(2)
    p.set_supply(0, 1)
    with pytest.raises(ValueError):
        network_simplex.solve(p)


def test_self_loop_rejected():
    with pytest.raises(ValueError):
        MinCostFlowProblem(2).add_arc(1, 1, 1, 1)


@pytest.mark.parametrize("seed", range(8))
def test_tiny_against_brute_force(seed):
    p = random_dag_problem(seed, n=5, density=0.5, max_cap=2)
    p.arcs = p.arcs[:7]
    # Rebalance supplies for the truncated arc set using a zero flow, then
    # route a simple demand so the instance stays small but non-trivial.
    p.supply = [0] * p.n
    p.set_supply(0, 2)
    p.set_supply(p.n - 1, -2)
    expect = brute_force_flow(p)
    for solver in SOLVERS:
        r = solver(p)
        if expect is None:
            assert not r.feasible
        else:
            assert r.feasible and r.cost == expect


@pytest.mark.parametrize("seed", range(10))
def test_all_solvers_agree_on_dags_with_negative_costs(seed):
    p = random_dag_problem(seed)
    results = [s(p) for s in SOLVERS]
    assert all(r.feasible for r in results)
    assert len({r.cost for r in results}) == 1
    for r in results:
        assert is_optimal(p, r.flow)


@pytest.mark.parametrize("seed", range(10))
def test_cyclic_graphs_agree(seed):
    p = random_cyclic_problem(seed)
    results = [s(p) for s in SOLVERS]
    assert len({r.cost for r in results}) == 1
    assert all(is_optimal(p, r.flow) for r in results)


def test_certificate_rejects_suboptimal_flow():
    p = small()
    flow = [4, 0, 0, 3, 0]  # infeasible: node 3 receives 3
    assert not is_optimal(p, flow)
    flow = [2, 2, 0, 2, 2]  # feasible but worse than 14
    assert p.check_flow(flow) and p.cost_of(flow) > 14
    assert not is_optimal(p, flow)


@pytest.mark.parametrize("seed", range(6))
def test_assignment_matches_permutation_search(seed):
    rng = random.Random(seed)
    n = 6
    cost = [[rng.randint(-9, 30) for _ in range(n)] for _ in range(n)]
    best = brute_force_assignment(cost)
    p = assignment_problem(cost)
    r = network_simplex.solve(p)
    assert r.cost == best
    job = assignment_from_flow(r.flow, n)
    assert sorted(job) == list(range(n))
    assert sum(cost[i][j] for i, j in enumerate(job)) == best
    assert cycle_canceling.solve(p).cost == best


def test_transportation_problem():
    p = transportation_problem([20, 30], [10, 25, 15],
                               [[8, 6, 10], [9, 12, 13]])
    costs = {s(p).cost for s in SOLVERS}
    assert len(costs) == 1
    r = ssp.solve(p)
    assert p.check_flow(r.flow)
    # exhaustive check over integral shipments of the first source
    best = min(
        8 * a + 6 * b + 10 * (20 - a - b) + 9 * (10 - a) + 12 * (25 - b)
        + 13 * (15 - (20 - a - b))
        for a in range(11) for b in range(26) if 0 <= 20 - a - b <= 15
    )
    assert r.cost == best


def test_negative_cycle_rejected_by_ssp_but_solved_by_others():
    p = MinCostFlowProblem(4)
    p.add_arc(0, 3, 1, 10)
    p.add_arc(1, 2, 2, -3)
    p.add_arc(2, 1, 2, 1)
    p.set_supply(0, 1)
    p.set_supply(3, -1)
    with pytest.raises(ValueError):
        ssp.solve(p)
    a = network_simplex.solve(p)
    b = cycle_canceling.solve(p)
    assert a.cost == b.cost == 10 - 4  # cycle 1->2->1 is worth -2 per unit, 2 units
    assert is_optimal(p, a.flow)


def test_negative_cycle_detection_and_min_mean():
    r = Residual(4)
    r.add_edge(0, 1, 1, 1)
    r.add_edge(1, 2, 1, -4)
    r.add_edge(2, 0, 1, 1)
    r.add_edge(2, 3, 1, 5)
    cyc = find_negative_cycle(r)
    assert cyc is not None and sum(r.cost[e] for e in cyc) == -2
    lam, cycle = min_mean_cycle(r)
    assert lam == pytest.approx(-2 / 3)
    assert sum(r.cost[e] for e in cycle) == -2 and len(cycle) == 3


def test_no_cycle_in_dag_residual():
    r = Residual(3)
    r.add_edge(0, 1, 1, -5)
    r.add_edge(1, 2, 1, -5)
    assert find_negative_cycle(r) is None
    assert min_mean_cycle(r) is None


def test_min_cost_max_flow_value_and_cost():
    arcs = [(0, 1, 3, 1), (0, 2, 2, 2), (1, 3, 2, 3), (2, 3, 3, 1), (1, 2, 1, 1)]
    value, cost, flow = min_cost_max_flow(4, arcs, 0, 3)
    assert value == 5
    q = MinCostFlowProblem(4)
    for u, v, c, w in arcs:
        q.add_arc(u, v, c, w)
    q.set_supply(0, 5)
    q.set_supply(3, -5)
    assert cost == brute_force_flow(q)
    assert sum(flow[i] for i in (2, 3)) == 5


def test_deterministic_generators():
    a, b = random_dag_problem(3), random_dag_problem(3)
    assert [x.cost for x in a.arcs] == [x.cost for x in b.arcs]
    assert a.supply == b.supply and sum(a.supply) == 0


def test_dantzig_not_slower_than_first_in_pivots_on_average():
    d = f = 0
    for seed in range(10):
        p = random_cyclic_problem(seed, n=20, m=80)
        d += network_simplex.solve(p).iterations
        f += network_simplex.solve(p, "first").iterations
    assert d <= 2 * f


def test_degenerate_zero_supply_instance():
    p = MinCostFlowProblem(3)
    p.add_arc(0, 1, 2, 1)
    p.add_arc(1, 2, 2, 1)
    r = network_simplex.solve(p)
    assert r.feasible and r.cost == 0 and r.flow == [0, 0]
