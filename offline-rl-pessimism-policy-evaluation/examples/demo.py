"""Offline learning and off-policy evaluation on three small environments."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import offline_rl as orl  # noqa: E402

SEEDS = 20


def learners(gamma: float, r_range: tuple[float, float]):
    return {
        "Behaviour cloning": orl.behaviour_cloning,
        "Certainty equivalence": lambda d: orl.certainty_equivalence(d, gamma),
        "VI-LCB (Bernstein)": lambda d: orl.pessimistic_value_iteration(d, gamma, r_range, scale=0.1),
        "SPIBB (n_min=10)": lambda d: orl.spibb(d, gamma, n_min=10),
        "BCQ (tau=0.3)": lambda d: orl.bcq(d, gamma, threshold=0.3),
        "CQL (alpha=0.2)": lambda d: orl.conservative_q_learning(d, gamma, r_range, alpha=0.2),
    }


def normalised_score(mdp: orl.TabularMDP, policy: np.ndarray) -> float:
    """0 = uniform random policy, 100 = optimal policy."""
    low = mdp.value(np.full((mdp.n_states, mdp.n_actions), 1 / mdp.n_actions))
    high = mdp.value(mdp.optimal_policy())
    return 100 * (mdp.value(policy) - low) / (high - low)


def compare_learners() -> None:
    arms = orl.noisy_arm_chain()
    cliff = orl.cliff_grid()
    random_mdp = orl.garnet(30, 4, seed=3)
    scenarios = [
        ("noisy arms", arms, orl.epsilon_greedy(np.eye(8)[np.zeros(6, int)], 0.2), 40, 30, (-2.0, 2.0)),
        ("cliff grid", cliff, orl.epsilon_greedy(cliff.optimal_policy(), 0.5), 40, 40, (-1.0, 1.0)),
        ("GARNET-30", random_mdp, orl.epsilon_greedy(random_mdp.optimal_policy(), 0.6), 40, 25, (0.0, 1.0)),
    ]
    print(f"Normalised return (random=0, optimal=100), mean / worst of {SEEDS} datasets")
    print(f"{'method':<24}" + "".join(f"{s[0]:>18}" for s in scenarios))
    table: dict[str, list[str]] = {}
    for _, mdp, behaviour, episodes, horizon, r_range in scenarios:
        data = [
            orl.collect(mdp, behaviour, episodes, horizon, np.random.default_rng(seed))
            for seed in range(SEEDS)
        ]
        for name, learn in learners(mdp.gamma, r_range).items():
            scores = [normalised_score(mdp, learn(d).policy) for d in data]
            table.setdefault(name, []).append(f"{np.mean(scores):8.1f} /{min(scores):7.1f}")
    for name, cells in table.items():
        print(f"{name:<24}" + "".join(f"{c:>18}" for c in cells))


def compare_estimators() -> None:
    mdp = orl.garnet(12, 3, seed=5)
    behaviour = np.full((12, 3), 1 / 3)
    target = orl.epsilon_greedy(mdp.optimal_policy(), 0.3)
    horizon = 10
    truth = mdp.value(target, horizon)
    g = mdp.gamma
    estimators = {
        "IS": lambda d: orl.importance_sampling(d, target, g),
        "Weighted IS": lambda d: orl.importance_sampling(d, target, g, weighted=True),
        "Per-decision IS": lambda d: orl.per_decision_importance_sampling(d, target, g),
        "Weighted PDIS": lambda d: orl.per_decision_importance_sampling(d, target, g, weighted=True),
        "FQE / direct": lambda d: orl.fitted_q_evaluation(d, target, g),
        "Doubly robust": lambda d: orl.doubly_robust(d, target, g),
        "Weighted DR": lambda d: orl.doubly_robust(d, target, g, weighted=True),
        "Marginalised IS": lambda d: orl.marginalized_importance_sampling(d, target, g),
    }
    sizes = (50, 200, 1000)
    print(f"\nOff-policy evaluation RMSE, horizon {horizon}, true value {truth:.3f}, 50 datasets")
    print(f"{'estimator':<24}" + "".join(f"{'n=' + str(n):>10}" for n in sizes))
    logs = {
        n: [orl.collect(mdp, behaviour, n, horizon, np.random.default_rng(s)) for s in range(50)]
        for n in sizes
    }
    for name, estimate in estimators.items():
        cells = [np.sqrt(np.mean([(estimate(d) - truth) ** 2 for d in logs[n]])) for n in sizes]
        print(f"{name:<24}" + "".join(f"{c:10.3f}" for c in cells))

    data = logs[1000][0]
    low, high = orl.bootstrap_interval(
        data, lambda d: orl.doubly_robust(d, target, g), np.random.default_rng(1), 100
    )
    bound = orl.high_confidence_lower_bound(data, target, g, r_min=0.0)
    print(f"\n90% bootstrap interval (DR, n=1000): [{low:.3f}, {high:.3f}]")
    print(f"95% high-confidence lower bound:     {bound:.3f}")


def certificate() -> None:
    mdp = orl.garnet(5, 2, branching=2, gamma=0.5, seed=0)
    uniform = np.full((5, 2), 0.5)
    print("\nCertified lower bound from Weissman-penalised value iteration")
    print(f"{'transitions':>12}{'certified':>12}{'true value':>12}")
    for episodes in (100, 1000, 10000):
        data = orl.collect(mdp, uniform, episodes, 10, np.random.default_rng(0))
        result = orl.pessimistic_value_iteration(data, mdp.gamma, (0.0, 1.0), kind="weissman")
        certified = mdp.initial @ result.q.max(axis=1)
        print(f"{episodes * 10:>12}{certified:12.3f}{mdp.value(result.policy):12.3f}")


if __name__ == "__main__":
    start = time.perf_counter()
    compare_learners()
    compare_estimators()
    certificate()
    print(f"\nTotal time: {time.perf_counter() - start:.1f} s")
