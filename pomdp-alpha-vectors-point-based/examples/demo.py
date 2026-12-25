"""Solve a handful of benchmark POMDPs and compare the solvers."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from pomdp_planning import (POMCP, FiniteStateController, evaluate_policy, hallway, hsvi,
                            incremental_pruning, machine_maintenance, pbvi, perseus,
                            qmdp_vectors, random_pomdp, rock_sample,
                            tiger)


def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - start


def main() -> None:
    print("== Exact value iteration (incremental pruning) ==")
    for model in (tiger(gamma=0.75), random_pomdp(3, 3, 2, gamma=0.8, seed=11)):
        res, secs = timed(incremental_pruning, model, epsilon=0.01, check_every=5, tol=1e-6)
        print(f"{model.name:12s} gamma={model.gamma:.2f} V(b0)={res.alphas.value(model.b0):8.4f} "
              f"vectors={len(res.alphas):3d} backups={res.iterations:3d} "
              f"bound={res.error_bound:.4f} time={secs:.2f}s")

    print("\n== Point-based solvers: value at b0 ==")
    for model in (tiger(), machine_maintenance(), hallway(), rock_sample()):
        print(f"{model.name} (|S|={model.n_states}, |A|={model.n_actions}, |O|={model.n_obs})")
        for label, solver, kwargs in (
                ("PBVI", pbvi, dict(expansions=8, backups=40)),
                ("Perseus", perseus, dict(n_beliefs=200, sweeps=150))):
            (alphas, _), secs = timed(solver, model, **kwargs)
            exact_fsc = FiniteStateController(model, alphas).value(model.b0)
            print(f"  {label:8s} V={alphas.value(model.b0):8.3f} controller={exact_fsc:8.3f} "
                  f"vectors={len(alphas):4d} time={secs:.2f}s")
        res, secs = timed(hsvi, model, epsilon=0.1,
                          max_trials=8 if model.name == "rocksample" else 40)
        print(f"  HSVI     [{res.lower_value:8.3f}, {res.upper_value:8.3f}] gap={res.gap:.3f} "
              f"trials={res.trials} time={secs:.2f}s")

    print("\n== Simulated return: hallway, 500 episodes ==")
    model = hallway()
    good = hsvi(model, epsilon=0.1).alphas
    for label, rule in (("QMDP", qmdp_vectors(model).action), ("HSVI", good.action)):
        ev = evaluate_policy(model, rule, episodes=500, seed=1)
        print(f"  {label:6s} {ev.mean:7.3f} +/- {1.96 * ev.stderr:.3f} "
              f"(mean length {ev.mean_length:.1f})")

    print("\n== Online planning: tiger, 10 episodes of 15 steps ==")
    model = tiger()
    for sims in (50, 200):
        agent = POMCP(model, simulations=sims, exploration=40.0, depth=8,
                      particles=200, seed=0, rollout_action=0)
        ev, secs = timed(evaluate_policy, model, agent, episodes=10, horizon=15, seed=3)
        print(f"  POMCP {sims:5d} sims: {ev.mean:7.2f} +/- {1.96 * ev.stderr:5.2f} "
              f"time={secs:.1f}s")
    ref = evaluate_policy(model, pbvi(model)[0].action, episodes=10, horizon=15, seed=3)
    print(f"  PBVI policy, same episodes: {ref.mean:7.2f} +/- {1.96 * ref.stderr:5.2f}")

    print("\n== Tiger policy as a function of P(tiger-left) ==")
    alphas = hsvi(model, epsilon=0.05, max_trials=500).alphas
    for p in (0.02, 0.1, 0.5, 0.9, 0.98):
        b = np.array([p, 1 - p])
        print(f"  p={p:4.2f}  V={alphas.value(b):7.3f}  {model.action_names[alphas.action(b)]}")


if __name__ == "__main__":
    main()
