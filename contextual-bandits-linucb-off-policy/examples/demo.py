"""Demo: online regret of LinUCB / Thompson / epsilon-greedy and off-policy evaluation."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from contextual_bandits import *

K, D, T = 6, 8, 3000
make_env = lambda s: LinearBanditEnv(K, D, 0.1, seed=s)
seeds = [0, 1, 2]
print(f"== Online learning: {K} arms, dim {D}, T={T}, mean over {len(seeds)} seeds ==")
algos = {
    "Random": lambda e: RandomPolicy(K),
    "eps-greedy(0.05)": lambda e: EpsilonGreedyLinear(K, D, 0.05),
    "LinUCB(a=0.5)": lambda e: LinUCB(K, D, 0.5),
    "LinTS(s=0.1)": lambda e: LinearThompson(K, D, 0.1),
}
for name, mk in algos.items():
    c = run_many(make_env, mk, T, seeds)
    print(f"{name:18s} regret@T/3={c[T//3-1]:8.2f}  regret@T={c[-1]:8.2f}")

print("\n== Off-policy evaluation ==")
env = make_env(7)
logger = SoftmaxPolicy(np.random.default_rng(1).standard_normal((K, D)), 1.0)
target = SoftmaxPolicy(env.theta * 2, 0.5)
truth = true_value(env, target, env.sample_contexts(50000))
print(f"true target value = {truth:.4f}; logging value = "
      f"{true_value(env, logger, env.sample_contexts(50000)):.4f}")
print(f"{'n':>6s} {'IPS':>8s} {'SNIPS':>8s} {'DM':>8s} {'DR':>8s}  (abs error, mean of 10 reps)")
for n in (200, 1000, 5000, 20000):
    errs = {k: [] for k in ("ips", "snips", "dm", "dr")}
    for s in range(10):
        d = collect_logged_data(env, logger, n, np.random.default_rng(100 + s))
        P = target.probs(d.X); m = fit_reward_model(d, K)
        errs["ips"].append(abs(ips(d, P) - truth)); errs["snips"].append(abs(snips(d, P) - truth))
        errs["dm"].append(abs(direct_method(d, P, m) - truth)); errs["dr"].append(abs(doubly_robust(d, P, m) - truth))
    print(f"{n:6d} " + " ".join(f"{np.mean(v):8.4f}" for v in errs.values()))
d = collect_logged_data(env, logger, 5000, np.random.default_rng(0))
P = target.probs(d.X)
print(f"\nESS at n=5000: {effective_sample_size(d, P):.0f}")
lo, hi = bootstrap_ci(d, snips, P, np.random.default_rng(0), n_boot=100)
print(f"SNIPS 95% bootstrap CI: [{lo:.4f}, {hi:.4f}] (truth {truth:.4f})")
