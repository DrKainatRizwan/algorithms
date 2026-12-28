"""Recover a hidden terrain reward from demonstrations and reuse it."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import inverse_reward_learning as irl  # noqa: E402

TRUE_W = np.array([0.0, -0.7, -0.3, 0.65])
TRUE_W = TRUE_W / np.linalg.norm(TRUE_W)
BETA = 6.0


def cosine(w: np.ndarray) -> float:
    return float(w @ TRUE_W / np.linalg.norm(w))


def main() -> None:
    clock = time.perf_counter()
    train = irl.terrain_gridworld(seed=1)
    tests = [irl.terrain_gridworld(seed=s) for s in range(20, 30)]
    q, _ = irl.q_values(train, train.reward(TRUE_W))
    expert = irl.boltzmann_policy(q, BETA)
    print("8x8 terrain world, horizon 16, hidden weights", TRUE_W.round(2))

    def transfer(w: np.ndarray) -> float:
        """Mean normalised return on unseen maps when planning with w."""
        scores = []
        for mdp in tests:
            qt, _ = irl.q_values(mdp, mdp.reward(w))
            scores.append(irl.normalised_return(
                mdp, irl.greedy_policy(qt), mdp.reward(TRUE_W)))
        return float(np.mean(scores))

    print("\n[1] Sample efficiency (score: 0 = random, 1 = optimal)")
    print("demos | BC train | MaxEnt train | MaxEnt new maps | cos(w)")
    true_r = train.reward(TRUE_W)
    for n in (2, 10, 50, 250):
        demos = irl.sample_trajectories(train, expert, n, seed=2)
        mu = irl.empirical_feature_expectations(train, demos)
        fit = irl.maxent_irl(train, mu, l2=1e-2)
        bc = irl.behaviour_cloning(train, demos)
        print(f"{n:5d} | {irl.normalised_return(train, bc, true_r):8.3f} | "
              f"{irl.normalised_return(train, fit.policy, true_r):12.3f} | "
              f"{transfer(fit.weights):15.3f} | {cosine(fit.weights):6.3f}")

    demos = irl.sample_trajectories(train, expert, 50, seed=2)
    mu = irl.empirical_feature_expectations(train, demos)

    print("\n[2] Causal vs trajectory entropy, slip probability 0.4")
    noisy = irl.terrain_gridworld(seed=1, slip=0.4)
    qn, _ = irl.q_values(noisy, noisy.reward(TRUE_W))
    noisy_mu = irl.feature_expectations(noisy, irl.boltzmann_policy(qn, BETA))
    for variant in ("causal", "trajectory"):
        fit = irl.maxent_irl(noisy, noisy_mu, variant=variant)
        real = irl.feature_expectations(noisy, fit.policy)
        print(f"  {variant:10s}: feature gap when executed "
              f"{np.linalg.norm(real - noisy_mu):.3f}, cos(w) {cosine(fit.weights):.3f}")

    print("\n[3] Apprenticeship learning from a mediocre expert (beta = 1)")
    weak = irl.feature_expectations(train, irl.boltzmann_policy(q, 1.0))
    proj = irl.projection_method(train, weak, iterations=100, epsilon=0.02)
    game = irl.mwal(train, weak, signs=np.sign([-1, -1, -1, 1]), iterations=100)
    print(f"  expert return      {TRUE_W @ weak:6.3f}")
    print(f"  projection method  {proj.value(TRUE_W):6.3f}  "
          f"(feature gap {np.linalg.norm(proj.feature_expectations - weak):.3f}, "
          f"{len(proj.policies)} policies)")
    print(f"  MWAL, known signs  {game.value(TRUE_W):6.3f}")
    print(f"  optimal            {irl.optimal_value(train, true_r):6.3f}")

    print("\n[4] Bayesian IRL, 50 demonstrations")
    post = irl.bayesian_irl(train, demos, beta=BETA, n_samples=1500,
                            burn_in=500, step=0.15, seed=3)
    low, high = post.credible_interval(0.9)
    for k in range(train.n_features):
        print(f"  w[{k}] true {TRUE_W[k]:+.2f}  mean {post.mean[k]:+.2f}  "
              f"90% [{low[k]:+.2f}, {high[k]:+.2f}]")
    print(f"  acceptance {post.acceptance_rate:.2f}, cos {cosine(post.mean):.3f}, "
          f"new maps {transfer(post.mean):.3f}")

    print("\n[5] Preference queries, random-policy trajectories (mean of 20 runs)")
    uniform = np.full((train.horizon, train.n_states, train.n_actions), 0.2)
    pool = irl.sample_trajectories(train, uniform, 300, seed=4)
    feats = np.array([irl.trajectory_features(train, t) for t in pool])
    returns = feats @ TRUE_W
    print("  queries | random cos | active cos")
    for budget in (10, 20, 40):
        means = []
        for active in (False, True):
            values = []
            for run in range(20):
                rng = np.random.default_rng(100 + run)

                def oracle(i: int, j: int) -> int:
                    p = 1 / (1 + np.exp(-2.0 * (returns[i] - returns[j])))
                    return int(rng.random() < p)

                values.append(cosine(irl.learn_from_preferences(
                    feats, oracle, budget, active=active, seed=run)))
            means.append(np.mean(values))
        print(f"  {budget:7d} | {means[0]:10.3f} | {means[1]:10.3f}")

    print("\n[6] EPIC distance to the true reward (shaping and scale invariant)")
    truth = irl.as_transition_reward(true_r, train.n_actions)
    potential = np.random.default_rng(5).normal(size=train.n_states)
    candidates = {
        "true reward, shaped": irl.shape_reward(3 * truth, potential, 0.95),
        "Bayesian estimate": irl.as_transition_reward(train.reward(post.mean), 5),
        "random weights": irl.as_transition_reward(
            train.reward(np.random.default_rng(6).normal(size=4)), 5),
    }
    for name, reward in candidates.items():
        print(f"  {name:20s} {irl.epic_distance(truth, reward):.3f}")
    print(f"\nTotal time {time.perf_counter() - clock:.1f}s")


if __name__ == "__main__":
    main()
