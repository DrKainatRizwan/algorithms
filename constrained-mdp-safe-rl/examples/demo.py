"""Safe navigation past a hazard strip: exact, iterative and learned solutions."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from constrained_mdp import (budget_frontier, crpo, dual_subgradient, garnet, hazard_grid,
                             learn, natural_policy_gradient, pid_lagrangian,
                             policy_iteration, randomised_states, safe_baseline, solve_lp,
                             summarise)
from constrained_mdp import deterministic_policy, evaluate


def main() -> None:
    mdp = hazard_grid()
    optimum = solve_lp(mdp)
    actions, _ = policy_iteration(mdp, mdp.reward)
    reward, cost = evaluate(mdp, deterministic_policy(actions, mdp.n_actions))
    print("== Exact planning (5x6 hazard grid, hazard budget 0.02) ==")
    print(f"unconstrained : reward {reward:.4f}  hazard {cost[0]:.4f}")
    print(f"constrained LP: reward {optimum.reward:.4f}  hazard {optimum.cost_values[0]:.4f}"
          f"  price {optimum.multipliers[0]:.3f}  mixing states "
          f"{randomised_states(optimum.policy, optimum.occupancy)}")

    print("\n== Reward / safety frontier ==")
    for budget, value, price in budget_frontier(mdp, np.array([0.0, 0.01, 0.02, 0.04, 0.08])):
        label = "infeasible" if np.isnan(value) else f"reward {value:.4f}  price {price:.3f}"
        print(f"budget {budget:.2f}: {label}")

    print("\n== Iterative solvers, 600 iterations ==")
    print(f"{'method':<16}{'mix gap':>9}{'mix viol':>10}{'last gap':>10}{'last viol':>11}"
          f"{'osc':>8}{'time':>7}")
    solvers = {
        "dual subgrad": lambda: dual_subgradient(mdp, 600),
        "NPG-PD": lambda: natural_policy_gradient(mdp, 600),
        "optimistic NPG": lambda: natural_policy_gradient(mdp, 600, optimistic=True),
        "PID Lagrangian": lambda: pid_lagrangian(mdp, 600),
        "CRPO": lambda: crpo(mdp, 600),
    }
    for name, run in solvers.items():
        tic = time.perf_counter()
        trace = run()
        seconds = time.perf_counter() - tic
        r = summarise(mdp, trace, optimum.reward)
        print(f"{name:<16}{r['mix_gap']:>9.4f}{r['mix_violation']:>10.4f}"
              f"{r['last_gap']:>10.4f}{r['last_violation']:>11.4f}"
              f"{trace.oscillation():>8.4f}{seconds:>6.2f}s")

    print("\n== Unknown dynamics: 30 episodes of 500 steps, 3 seeds ==")
    small = hazard_grid(4, 4, hazard_budget=0.03)
    best = solve_lp(small).reward
    base = safe_baseline(small)
    print(f"optimum {best:.4f}; baseline reward {evaluate(small, base)[0]:.4f}")
    for mode in ("optimistic", "pessimistic"):
        runs = [learn(small, mode, episodes=30, baseline=base, seed=s) for s in range(3)]
        print(f"{mode:<12} final reward {np.mean([c.rewards[-1] for c in runs]):.4f}"
              f"  regret {np.mean([c.regret(best) for c in runs]):.3f}"
              f"  cum. violation {np.mean([c.cumulative_violation for c in runs]):.4f}"
              f"  fallbacks {np.mean([c.fallbacks for c in runs]):.1f}")

    print("\n== LP scaling on Garnet instances (2 constraints) ==")
    for states in (25, 50, 100, 200):
        instance = garnet(states, 4, 5, n_constraints=2, seed=0)
        tic = time.perf_counter()
        sol = solve_lp(instance)
        print(f"S={states:<4} variables={4 * states:<5} reward={sol.reward:.4f}"
              f"  time={time.perf_counter() - tic:.3f}s")


if __name__ == "__main__":
    main()
