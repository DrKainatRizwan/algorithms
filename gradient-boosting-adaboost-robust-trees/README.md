# Gradient Boosting, AdaBoost and Robustness Analysis for Tree Ensembles

## Overview

A from-scratch (numpy only) implementation of second-order gradient boosting (XGBoost-style Newton boosting) and multi-class AdaBoost (SAMME), built on one shared exact-greedy regression tree. On top of the models sits a small robustness toolkit for L-infinity evasion attacks: a threshold-cell greedy attack, a sound per-tree certificate, and iterated adversarial training.

Modules (`robust_boosting/`): `tree.py` (tree), `losses.py` (squared/logistic gradients and hessians), `gbm.py` (boosting), `adaboost.py` (SAMME), `robust.py` (attack, certificate, adversarial training), `data.py` (seeded synthetic datasets).

## How it works

**Tree.** Given per-sample gradients `g_i` and hessians `h_i`, a leaf has value `-G/(H+λ)` and a split is scored by
`½(G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ)) − γ`. Candidate splits are found by sorting each feature and scanning cumulative sums. With vector gradients `-w·onehot(y)`, `h = w`, `λ = 0` the same gain equals the weighted Gini decrease, so AdaBoost reuses the tree.

**Boosting.** Each round fits a tree to the Newton step of the loss at the current scores, shrinks it by the learning rate, with optional row/column subsampling, early stopping and gain-based feature importance.

**AdaBoost (SAMME).** Reweights samples by `exp(α·miss)` with `α = ln((1−ε)/ε) + ln(K−1)`. The Freund–Schapire bound on training error is verified in the tests.

**Robustness.** A tree ensemble is piecewise constant in each coordinate, so an attacker only needs one point per threshold cell. `greedy_attack` sweeps coordinates and keeps the best cell inside the ball. When every tree uses a single feature (stumps) the score is additive over features and the attack is exact. `certified_margin_lower_bound` lets each tree pick its worst reachable leaf independently, a sound bound that is tight for additive models. `adversarial_training` refits on training data augmented with the attacks.

## Complexity

- Tree fit: `O(d · n log n)` per level (sorting dominates); memory `O(n·K + nodes)`.
- Boosting: `T` trees, so `O(T · d · n log n · depth)`; prediction `O(T · depth)` per sample.
- Attack: `O(rounds · d · C · T · depth)` per sample with `C` candidate cells per feature.
- Certificate: `O(T · leaves)` per sample, visiting only reachable branches.

## Usage

```python
from robust_boosting import *

X, y = make_moons(600, noise=0.15, seed=2)
Xtr, Xte, ytr, yte = train_test_split(X, y, seed=2)
model = GradientBoosting(n_estimators=40, max_depth=3).fit(Xtr, ytr)
print(robust_accuracy(model, Xte, yte, eps=0.1))     # attack-based upper bound
print(certified_accuracy(model, Xte, yte, eps=0.1))  # provable lower bound
```

## Results

From `python examples/demo.py` (about 5 s):

| Task | Result |
|------|--------|
| Friedman #1 regression, 100 rounds | test MSE 1.792 (target variance 24.553) |
| 3-class blobs, AdaBoost depth 2 | accuracy 1.000 |

Two moons (noise 0.15), accuracy under attack / certified accuracy:

| Model | Clean | ε=0.05 | ε=0.10 | ε=0.15 | ε=0.20 |
|-------|-------|--------|--------|--------|--------|
| standard | 0.961 | 0.96 / 0.96 | 0.94 / 0.94 | 0.91 / 0.91 | 0.81 / 0.81 |
| adv-trained | 0.978 | 0.96 / 0.96 | 0.94 / 0.94 | 0.89 / 0.89 | 0.81 / 0.81 |

On this small low-dimensional problem the certificate coincides with the attack, so the reported robustness is exact. Augmentation improved clean accuracy but gave no consistent robustness gain at these radii. It did help in the test configuration.

Run the tests with `python -m pytest -q` (17 tests).

## References

- Freund, Y. and Schapire, R. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *JCSS* 55(1).
- Zhu, J., Zou, H., Rosset, S., Hastie, T. (2009). Multi-class AdaBoost. *Statistics and Its Interface* 2.
- Friedman, J. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics* 29(5).
- Chen, T. and Guestrin, C. (2016). XGBoost: a scalable tree boosting system. *KDD*.
- Chen, H., Zhang, H., Boning, D., Hsieh, C.-J. (2019). Robust decision trees against adversarial examples. *ICML*.
- Kantchelian, A., Tygar, J. D., Joseph, A. (2016). Evasion and hardening of tree ensemble classifiers. *ICML*.

---

**Author:** Dr. Kainat Rizwan
