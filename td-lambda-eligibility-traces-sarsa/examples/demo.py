"""Demo: lambda sweep on the random walk, cliff control, mountain car."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from eligibility_traces import (CliffWalking, Episode, RandomWalk,
                                offline_lambda_return, online_lambda_return,
                                td_lambda, true_online_td_lambda)
from eligibility_traces.experiments import (best_over_alpha, cliff_learning,
                                            mountain_car_steps)

t0 = time.time()
print("== 1. Forward view == backward view (offline, accumulating) ==")
rng = np.random.default_rng(0)
ep = Episode(rng.normal(size=(8, 5)), rng.normal(size=8))
w0 = rng.normal(size=5)
f = offline_lambda_return(ep, w0, 0.05, 0.95, 0.8)
b = td_lambda(ep, w0, 0.05, 0.95, 0.8, offline=True)
print(f"max |forward - backward| = {np.abs(f - b).max():.2e}")
o = online_lambda_return(ep, w0, 0.1, 0.9, 0.8)
t = true_online_td_lambda(ep, w0, 0.1, 0.9, 0.8)
print(f"max |online lambda-return - true online TD| = {np.abs(o - t).max():.2e}")

print("\n== 2. 19-state random walk: best RMS error after 10 episodes ==")
alphas = [0.1, 0.2, 0.3, 0.5, 0.8]
np.seterr(all="ignore")  # large step sizes are expected to diverge
print(f"{'lambda':>6} {'accum':>8} {'replace':>8} {'true-online':>12}")
for lam in (0.0, 0.4, 0.8, 0.9, 1.0):
    row = [best_over_alpha(m, lam, alphas, episodes=10, runs=8, seed=0)[1]
           for m in ("accumulating", "replacing", "true_online")]
    print(f"{lam:6.1f} {row[0]:8.4f} {row[1]:8.4f} {row[2]:12.4f}")

print("\n== 3. Cliff walking: mean online return over 100 episodes ==")
for method in ("sarsa", "watkins", "true_online"):
    for lam in (0.0, 0.9):
        print(f"{method:12s} lambda={lam:.1f}  "
              f"{cliff_learning(method, lam, episodes=100, runs=5):8.1f}")

print("\n== 4. Mountain car (tile coding), steps per episode ==")
for lam in (0.0, 0.9):
    s = mountain_car_steps("true_online", lam, episodes=20, seed=1)
    print(f"lambda={lam:.1f}: first={s[0]:4d}  mean={np.mean(s):7.1f}  "
          f"last5={np.mean(s[-5:]):6.1f}")
print(f"\nelapsed {time.time() - t0:.1f}s")
