"""Demo: boosting accuracy, attacks, certificates and adversarial training."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from robust_boosting import *
from robust_boosting.robust import clean_accuracy

t0 = time.time()
X, y = make_friedman(500, seed=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, seed=0)
r = GradientBoosting("regression", n_estimators=100, subsample=0.8, seed=0).fit(Xtr, ytr)
print(f"Friedman#1 test MSE: {np.mean((r.predict(Xte)-yte)**2):.3f} (variance {np.var(yte):.3f})")
print("top features:", np.argsort(-r.feature_importance(10))[:5].tolist())

X, y = make_blobs(600, seed=1)
Xtr, Xte, ytr, yte = train_test_split(X, y, seed=1)
ab = AdaBoostClassifier(40, max_depth=2).fit(Xtr, ytr)
print(f"AdaBoost 3-class blobs accuracy: {np.mean(ab.predict(Xte)==yte):.3f}")

X, y = make_moons(600, noise=0.15, seed=2)
Xtr, Xte, ytr, yte = train_test_split(X, y, seed=2)
factory = lambda: GradientBoosting(n_estimators=40, max_depth=3)
std = factory().fit(Xtr, ytr)
rob = adversarial_training(factory, Xtr, ytr, 0.15, rounds=2)
print("\nmoons, test set      clean  | eps: robust-acc (attack) / certified")
for name, m in (("standard", std), ("adv-trained", rob)):
    row = f"{name:12s} {clean_accuracy(m, Xte, yte):.3f} |"
    for eps in (0.05, 0.1, 0.15, 0.2):
        row += f" {eps}: {robust_accuracy(m, Xte, yte, eps):.2f}/{certified_accuracy(m, Xte, yte, eps):.2f}"
    print(row)
print(f"\nelapsed {time.time()-t0:.1f}s")
