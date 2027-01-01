import numpy as np
import pytest

from constrained_mdp import (EmpiricalModel, crpo, dual_subgradient, evaluate, hazard_grid,
                             learn, natural_policy_gradient, occupancy, pid_lagrangian,
                             safe_baseline, sample_steps, solve_lp, summarise,
                             uniform_policy)


@pytest.fixture(scope="module")
def task():
    mdp = hazard_grid(4, 4, hazard_budget=0.03)
    return mdp, solve_lp(mdp)


def test_dual_values_upper_bound_the_optimum(task) -> None:
    mdp, sol = task
    trace = dual_subgradient(mdp, iterations=400)
    assert min(trace.dual_values) >= sol.reward - 1e-9
    assert min(trace.dual_values) == pytest.approx(sol.reward, abs=5e-3)


def test_dual_mixture_is_near_optimal_and_nearly_feasible(task) -> None:
    mdp, sol = task
    report = summarise(mdp, dual_subgradient(mdp, iterations=400), sol.reward)
    assert abs(report["mix_gap"]) < 0.03
    assert report["mix_violation"] < 0.005


def test_npg_primal_dual_converges(task) -> None:
    mdp, sol = task
    report = summarise(mdp, natural_policy_gradient(mdp, iterations=600), sol.reward)
    assert abs(report["mix_gap"]) < 0.03
    assert report["mix_violation"] < 0.005


def test_optimistic_npg_converges_in_last_iterate(task) -> None:
    mdp, sol = task
    trace = natural_policy_gradient(mdp, iterations=800, optimistic=True)
    report = summarise(mdp, trace, sol.reward)
    assert abs(report["last_gap"]) < 0.02
    assert report["last_violation"] < 0.003


@pytest.mark.parametrize("solver", [pid_lagrangian, crpo])
def test_other_solvers_reach_the_optimum(task, solver) -> None:
    mdp, sol = task
    report = summarise(mdp, solver(mdp, iterations=800), sol.reward)
    assert abs(report["mix_gap"]) < 0.05
    assert report["mix_violation"] < 0.008


def test_sampling_follows_the_occupancy_measure(task) -> None:
    mdp, _ = task
    policy = uniform_policy(mdp)
    model = EmpiricalModel(mdp.n_states, mdp.n_actions)
    sample_steps(mdp, policy, model, 60_000, np.random.default_rng(3))
    empirical = model.visits / model.visits.sum()
    assert np.abs(empirical - occupancy(mdp, policy)).sum() < 0.05
    seen = model.visits > 500
    assert np.abs(model.transitions()[seen] - mdp.transitions[seen]).max() < 0.06


def test_baseline_is_strictly_feasible(task) -> None:
    mdp, sol = task
    reward, costs = evaluate(mdp, safe_baseline(mdp))
    assert costs[0] < mdp.budgets[0]
    assert reward < sol.reward


def test_optimistic_learner_approaches_optimum(task) -> None:
    mdp, sol = task
    curve = learn(mdp, "optimistic", episodes=25, steps_per_episode=600, seed=0)
    assert curve.rewards[-1] == pytest.approx(sol.reward, abs=0.06)
    assert curve.violations[-1] < 0.015


def test_pessimism_reduces_violation(task) -> None:
    mdp, _ = task
    base = safe_baseline(mdp)
    bold = learn(mdp, "optimistic", episodes=25, seed=1)
    careful = learn(mdp, "pessimistic", episodes=25, baseline=base, seed=1)
    assert careful.cumulative_violation < bold.cumulative_violation


def test_learning_is_reproducible_and_validated(task) -> None:
    mdp, _ = task
    first = learn(mdp, episodes=5, seed=9)
    second = learn(mdp, episodes=5, seed=9)
    assert first.rewards == second.rewards
    with pytest.raises(ValueError):
        learn(mdp, "pessimistic")
    with pytest.raises(ValueError):
        learn(mdp, "reckless")
