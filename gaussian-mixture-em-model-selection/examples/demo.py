"""Demo: EM for Gaussian mixtures, covariance structure, model selection and anomalies."""

import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mixture_em import (GaussianMixture, adjusted_rand_index, bic, make_anisotropic,
                        make_two_moons_noise, select_components)

t0 = time.time()
centers = np.array([[0.0, 0.0], [5.0, 5.0], [-5.0, 5.0], [0.0, -6.0]])
X, y = make_anisotropic(1200, centers, np.random.default_rng(0))

print("== Covariance structure (true K=4, anisotropic data) ==")
for ct in ("full", "diag", "spherical", "tied"):
    g = GaussianMixture(4, ct, n_init=3, seed=0).fit(X)
    print(f"{ct:10s} iters={g.n_iter_:3d} loglik={g.lower_bound_:8.4f} "
          f"BIC={bic(g, X):9.1f} ARI={adjusted_rand_index(g.predict(X), y):.3f}")

print("\n== Initialisation: k-means++ vs random (single restart, 10 seeds) ==")
for init in ("kmeans", "random"):
    its, lls = [], []
    for s in range(10):
        g = GaussianMixture(4, init=init, seed=s).fit(X)
        its.append(g.n_iter_); lls.append(g.lower_bound_)
    print(f"{init:7s} mean iters={np.mean(its):6.1f} best ll={max(lls):.4f} worst ll={min(lls):.4f}")

print("\n== Model selection by BIC over K=1..7 and covariance type ==")
res = select_components(X, range(1, 8), ("full", "diag"), n_init=2)
for k in range(1, 8):
    print(f"K={k}  full={res.scores[(k,'full')]:9.1f}  diag={res.scores[(k,'diag')]:9.1f}")
print(f"selected: K={res.best_k}, covariance={res.best_type}")

print("\n== Anomaly detection ==")
g = res.best_model
thr = g.anomaly_threshold(X, 0.01)
outliers = np.random.default_rng(1).uniform(-14, 14, size=(100, 2))
flag_in = (g.score_samples(X) < thr).mean()
flag_out = (g.score_samples(outliers) < thr).mean()
print(f"flagged inliers={flag_in:.3f}  flagged uniform outliers={flag_out:.3f}")

print("\n== Non-Gaussian data (two moons): mixtures need extra components ==")
M, ym = make_two_moons_noise(600, np.random.default_rng(2))
for k in (2, 6):
    g = GaussianMixture(k, n_init=3, seed=0).fit(M)
    print(f"K={k} ARI vs moons={adjusted_rand_index(g.predict(M), ym):.3f} BIC={bic(g, M):.1f}")
print(f"\nelapsed {time.time()-t0:.1f}s")
