from itertools import combinations, product

import numpy as np
import pytest

from constrained_mdp import (CMDP, best_deterministic, budget_frontier, deterministic_policy,
                             evaluate, flow_matrix, garnet, hazard_grid, occupancy,
                             policy_from_occupancy, randomised_states, solve_lp,
                             solve_standard_form, uniform_policy)


def test_simplex_matches_vertex_enumeration() -> None:
    rng = np.random.default_rng(1)
    for _ in range(25):
        A = np.vstack([np.ones(6), rng.normal(size=(2, 6))])
        b = A @ rng.dirichlet(np.ones(6))  # guarantees feasibility
        c = rng.normal(size=6)
        best = np.inf
        for basis in combinations(range(6), 3):
            x = np.linalg.solve(A[:, basis], b)
            if np.all(x >= -1e-9):
                best = min(best, float(c[list(basis)] @ x))
        result = solve_standard_form(c, A, b)
        assert result.status == "optimal"
        assert result.objective == pytest.approx(best, abs=1e-7)
        assert np.all(A.T @ result.duals <= c + 1e-7)
        assert b @ result.duals == pytest.approx(result.objective, abs=1e-7)


def test_simplex_detects_infeasible_and_unbounded() -> None:
    A = np.array([[1.0, 1.0]])
    assert solve_standard_form(np.ones(2), A, np.array([-1.0])).status == "infeasible"
    free = solve_standard_form(np.array([-1.0, 0.0]), np.array([[1.0, -1.0]]), np.zeros(1))
    assert free.status == "unbounded"


def test_occupancy_satisfies_flow_and_recovers_policy() -> None:
    mdp = garnet(8, 3, 3, seed=2)
    policy = np.random.default_rng(0).dirichlet(np.ones(3), size=8)
    measure = occupancy(mdp, policy)
    E, rhs = flow_matrix(mdp)
    assert measure.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(E @ measure.ravel(), rhs, atol=1e-12)
    np.testing.assert_allclose(policy_from_occupancy(measure), policy, atol=1e-10)


@pytest.mark.parametrize("seed", range(5))
def test_lp_matches_mixtures_of_deterministic_policies(seed: int) -> None:
    mdp = garnet(4, 2, 2, seed=seed)
    points = []
    for actions in product(range(2), repeat=4):
        reward, costs = evaluate(mdp, deterministic_policy(np.array(actions), 2))
        points.append((reward, costs[0]))
    d = mdp.budgets[0]
    best = max(r for r, c in points if c <= d + 1e-12)
    # With one constraint the optimum mixes at most two deterministic occupancies.
    for (r1, c1), (r2, c2) in product(points, repeat=2):
        if c1 < d < c2:
            w = (d - c1) / (c2 - c1)
            best = max(best, (1 - w) * r1 + w * r2)
    solution = solve_lp(mdp)
    assert solution.reward == pytest.approx(best, abs=1e-8)


def test_lp_strong_duality_and_complementary_slackness() -> None:
    mdp = garnet(15, 4, 4, n_constraints=3, seed=7)
    sol = solve_lp(mdp)
    dual = (1 - mdp.gamma) * mdp.start @ sol.values + sol.multipliers @ mdp.budgets
    assert dual == pytest.approx(sol.reward, abs=1e-8)
    np.testing.assert_allclose(sol.multipliers * (mdp.budgets - sol.cost_values), 0, atol=1e-8)
    reward, costs = evaluate(mdp, sol.policy)
    assert reward == pytest.approx(sol.reward, abs=1e-8)
    assert np.all(costs <= mdp.budgets + 1e-8)


def test_optimal_policy_randomises_in_at_most_k_states() -> None:
    for seed in range(6):
        mdp = garnet(12, 4, 3, n_constraints=2, seed=seed)
        sol = solve_lp(mdp)
        assert randomised_states(sol.policy, sol.occupancy) <= 2


def test_shadow_price_is_budget_sensitivity() -> None:
    mdp = hazard_grid()
    sol = solve_lp(mdp)
    h = 1e-5
    bumped = solve_lp(mdp.with_budgets(mdp.budgets + h))
    assert sol.multipliers[0] > 0
    assert (bumped.reward - sol.reward) / h == pytest.approx(sol.multipliers[0], rel=1e-3)


def test_frontier_is_concave_and_monotone() -> None:
    curve = budget_frontier(hazard_grid(), np.linspace(0.0, 0.08, 9))
    rewards = np.array([reward for _, reward, _ in curve])
    rewards = rewards[~np.isnan(rewards)]
    assert len(rewards) >= 5
    assert np.all(np.diff(rewards) >= -1e-9)
    assert np.all(np.diff(rewards, 2) <= 1e-8)


def test_randomisation_beats_best_deterministic_policy() -> None:
    gains = []
    for seed in range(5):
        mdp = garnet(5, 2, 2, seed=seed)
        _, value = best_deterministic(mdp)
        gains.append(solve_lp(mdp).reward - value)
    assert min(gains) >= -1e-9
    assert max(gains) > 1e-4


def test_infeasible_budget_is_reported() -> None:
    sol = solve_lp(garnet(6, 2, 2, seed=0).with_budgets([-0.1]))
    assert not sol.feasible and np.isnan(sol.reward)


def test_invalid_model_is_rejected() -> None:
    mdp = garnet(4, 2, 2)
    with pytest.raises(ValueError):
        CMDP(mdp.transitions * 0.5, mdp.reward, mdp.costs, mdp.budgets, mdp.start, 0.9)
    assert uniform_policy(mdp).sum() == pytest.approx(4.0)
