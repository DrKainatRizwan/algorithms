"""Demo: coverage and efficiency of the conformal methods on synthetic problems."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from conformal_pred import *


def regression_study(trials=30):
    names = ["split", "split-normalised", "CQR", "jackknife+", "CV+ (10)"]
    cov = {k: [] for k in names}; wid = {k: [] for k in names}; worst = {k: [] for k in names}
    feat = lambda Z: np.hstack([Z, np.abs(Z[:, :1])])
    for t in range(trials):
        rng = np.random.default_rng(t)
        X, y, _ = data.hetero_regression(200, 4, rng)
        Xt, yt, sd = data.hetero_regression(1000, 4, rng)
        out = {
            "split": SplitConformalRegressor(alpha=0.1).fit(X, y, rng).predict_interval(Xt),
            "split-normalised": SplitConformalRegressor(alpha=0.1, normalized=True).fit(X, y, rng).predict_interval(Xt),
            "CQR": CQR(0.1, features=feat).fit(X, y, rng).predict_interval(Xt),
            "jackknife+": JackknifePlus(alpha=0.1).fit(X, y).predict_interval(Xt),
            "CV+ (10)": CVPlus(alpha=0.1).fit(X, y, rng).predict_interval(Xt),
        }
        for k, (lo, hi) in out.items():
            cov[k].append(coverage(yt, lo, hi)); wid[k].append(mean_width(lo, hi))
            worst[k].append(worst_slice_coverage((yt >= lo) & (yt <= hi), sd))
    print("Regression, n=200, target coverage 0.90 (30 trials)")
    print(f"{'method':18s}{'coverage':>10s}{'width':>9s}{'worst-slice':>13s}")
    for k in names:
        print(f"{k:18s}{np.mean(cov[k]):10.3f}{np.mean(wid[k]):9.2f}{np.mean(worst[k]):13.3f}")


def classification_study(trials=15):
    print("\nClassification, 5 classes, target coverage 0.90 (15 trials)")
    print(f"{'method':18s}{'coverage':>10s}{'set size':>10s}")
    for name, score, mond in [("LAC", "lac", False), ("APS", "aps", False), ("LAC Mondrian", "lac", True)]:
        c_, s_ = [], []
        for t in range(trials):
            rng = np.random.default_rng(50 + t)
            Xa, ya = data.gaussian_blobs(2500, 5, 3, np.random.default_rng(50 + t), sep=1.1)
            c = SplitConformalClassifier(lambda: SoftmaxRegression(5), 0.1, score, mond).fit(Xa[:700], ya[:700], rng)
            S = c.predict_set(Xa[700:], rng)
            c_.append(set_coverage(ya[700:], S)); s_.append(mean_set_size(S))
        print(f"{name:18s}{np.mean(c_):10.3f}{np.mean(s_):10.2f}")


def shift_study():
    rng = np.random.default_rng(3)
    X, y = data.shifting_stream(3000, 5, rng, shift_at=1000)
    model = Ridge(1.0).fit(X[:500], y[:500])
    print("\nDistribution shift at t=1000 (post-shift coverage over 2000 steps, target 0.90)")
    for g in (0.0, 0.005, 0.02):
        ac = AdaptiveConformal(model.predict, 0.1, g, window=200)
        ac.warm_start(X[500:700], y[500:700])
        res = [ac.step(X[t], y[t]) for t in range(1000, 3000)]
        cov = np.mean([r[2] for r in res])
        print(f"  gamma={g:<6}  coverage={cov:.3f}  final alpha_t={ac.alpha_t:+.3f}")


def full_vs_split():
    rng = np.random.default_rng(9)
    X, y, _ = data.hetero_regression(60, 2, rng)
    Xt, yt, _ = data.hetero_regression(300, 2, rng)
    lo, hi = full_conformal_ridge(X, y, Xt, 0.1, grid_size=300)
    print(f"\nFull conformal (n=60): coverage={coverage(yt, lo, hi):.3f} width={mean_width(lo, hi):.2f}")


if __name__ == "__main__":
    t0 = time.time()
    regression_study(); classification_study(); shift_study(); full_vs_split()
    print(f"\nelapsed {time.time() - t0:.1f}s")
