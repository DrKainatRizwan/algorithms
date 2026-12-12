"""Demo: completion of a ratings matrix and robust PCA on a toy video."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from low_rank_recovery import *
from low_rank_recovery.video import synthetic_video

rng = np.random.default_rng(0)
print("== Matrix completion (100x100, rank 3) ==")
M = low_rank_matrix(100, 100, 3, rng)
print(f"incoherence mu = {incoherence(M, 3):.2f}")
for frac in (0.3, 0.5, 0.7):
    mask = random_mask(M.shape, frac, rng)
    t = time.time(); a = svt_complete(M, mask, max_iter=1000, tol=1e-5)
    ta = time.time() - t
    t = time.time(); b = als_complete(M, mask, 3, reg=1e-6, max_iter=100)
    tb = time.time() - t
    c = soft_impute(M, mask, lam=0.3, max_iter=500)
    print(f"obs={frac:.0%}  SVT err={relative_error(a.X, M):.2e} ({ta:.2f}s, {a.iterations} it)  "
          f"ALS err={relative_error(b.X, M):.2e} ({tb:.2f}s)  SoftImpute err={relative_error(c.X, M):.2e}")

print("\n== Ratings (200 users x 100 items, 30% observed, noise 0.2) ==")
full, obs, mask = synthetic_ratings(200, 100, 3, 0.3, 0.2, rng)
mean = obs[mask].mean()
print(f"mean baseline test RMSE = {rmse(np.full(full.shape, mean), full, ~mask):.3f}")
for lam in (1.0, 3.0, 6.0):
    r = soft_impute(obs - mean * mask, mask, lam, max_iter=300)
    print(f"SoftImpute lam={lam}: test RMSE = {rmse(r.X + mean, full, ~mask):.3f}, rank={r.rank}")

print("\n== Robust PCA (150x150, rank 5, corruption sweep) ==")
L0 = low_rank_matrix(150, 150, 5, rng)
for frac in (0.02, 0.05, 0.1, 0.3):
    S0 = sparse_corruption(L0.shape, frac, 5.0, rng)
    t = time.time(); o = pcp_alm(L0 + S0); dt = time.time() - t
    print(f"corrupted={frac:.0%}  L err={relative_error(o.L, L0):.2e}  rank={o.rank}  iters={o.iterations}  {dt:.2f}s")

print("\n== Video background separation (12x16, 20 frames) ==")
D, F = synthetic_video(12, 16, 20)
o, fg = background_foreground(D)
print(f"background rank={o.rank}, foreground IoU={np.sum(fg & F) / np.sum(fg | F):.3f}")
