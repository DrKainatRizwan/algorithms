# Machine Unlearning: Exact, Certified and Audited Data Removal

## Overview

A trained model carries traces of its training data. When a record has to be
deleted, removing it from the database is not enough: its influence on the
parameters must go too. Retraining from scratch solves this but is expensive.
This project implements the main alternatives in NumPy and then tests whether
the deleted points can still be detected.

| Module | Contents |
|--------|----------|
| `objective.py` | L2-regularised logistic regression (damped Newton), gradient-ascent baseline |
| `certified.py` | (ε, δ)-certified removal with a residual budget and automatic retraining |
| `exact.py` | Woodbury downdates for ridge regression; SISA sharded and sliced training |
| `influence.py` | Influence functions, Newton deletion step, conjugate-gradient solver |
| `audit.py` | Likelihood-ratio membership inference (LiRA), AUC, TPR at fixed FPR |
| `data.py` | Synthetic data in the unit ball, label-flipped canaries |

## How it works

**Certified removal.** Train on `Σ [ℓ(w; xᵢ, yᵢ) + λ/2 ‖w‖²] + b·w` with
`b ~ N(0, σ²I)`. To delete a set `G`, set `Δ = Σ_G (∇ℓᵢ(w) + λw)`, form the
Hessian `H` on the retained data and update `w ← w + H⁻¹Δ`. The gradient left
on the retained objective has norm at most `¼ ‖X‖₂ ‖H⁻¹Δ‖ ‖X H⁻¹Δ‖`. These
bounds add up over requests. While the total stays below `σε / √(2 ln(1.5/δ))`
the certificate holds. When it would be exceeded, the model is retrained with
fresh noise. The bound assumes `‖x‖ ≤ 1`, which the class enforces.

**SISA.** Data are split into `S` shards, each with its own model, and each
shard into `R` slices learned incrementally with a checkpoint after every stage.
A deletion rolls back one shard to the checkpoint before the affected slice.
Batch order depends only on the seed, shard, stage and surviving points, so the
result is bit-for-bit what training without the point would give (for the same
placement of the other points). With equal epochs per stage, slicing saves a
factor of about `3R/(2R+1)` for a single request; sharding saves about `S`.

**Ridge downdate.** `(A − UᵀU)⁻¹ = A⁻¹ + A⁻¹Uᵀ(I − UA⁻¹Uᵀ)⁻¹UA⁻¹` removes `k`
rows without revisiting the other data.

**Influence functions.** `w₋G − w ≈ H⁻¹Δ`. Using the full-data Hessian gives the
classical first-order estimate; using the retained-data Hessian gives a Newton
step, which is more accurate for large groups.

**Audit.** For each canary, shadow models trained with and without it define two
Gaussians over the margin `y w·x`. Their likelihood ratio on the released model
scores membership. After good unlearning, forgotten canaries should be
indistinguishable from canaries that were never used (AUC 0.5).

## Complexity

`n` samples, `d` features, `k` deleted points, `E` epochs per stage.

| Operation | Time | Extra space |
|-----------|------|-------------|
| Newton training (`T` iterations) | `O(T(nd² + d³))` | `O(d²)` |
| Certified removal | `O(nd² + d³)` (no iterations) | `O(d²)` |
| Ridge downdate | `O(kd² + k³)`, independent of `n` | `O(d²)` |
| SISA training | `O(E n d (R+1)/2)` | `O(SRd)` checkpoints |
| SISA single deletion (expected) | `O(E n d (R+1)(2R+1) / (6RS))` | none |
| Matrix-free deletion step | `O(nd)` per CG iteration | `O(n + d)` |
| LiRA with `M` shadows | `M` trainings | `O(Mm)` for `m` targets |

## Usage

```python
import numpy as np
from machine_unlearning import CertifiedRemover, SISAEnsemble, make_classification

data = make_classification(2000, 20, np.random.default_rng(0))

remover = CertifiedRemover(data, lam=1e-3, sigma=1.0, eps=1.0, delta=1e-4)
report = remover.remove([4, 8, 15])
print(report.residual_bound, report.retrained, remover.budget)

ensemble = SISAEnsemble(shards=4, slices=4).fit(data)
print(ensemble.unlearn([16, 23, 42]))
```

Run the tests and the demo:

```bash
python -m pytest -q
python examples/demo.py
```

## Results

Output of `examples/demo.py` (about 4 s; timings depend on the machine).

**Certified removal**, 100 sequential requests, n=4000, d=20, ε=1, δ=1e-4:

| σ | accuracy | retrains | ms per request |
|---|----------|----------|----------------|
| 0.1 | 0.850 | 12 | 3.54 |
| 1.0 | 0.851 | 1 | 2.33 |
| 10.0 | 0.839 | 0 | 2.25 |

More noise buys a larger budget at some cost in accuracy.

**Deletion estimates**, relative error of the parameter change (highest-loss points removed from n=2000):

| k | influence | Newton |
|---|-----------|--------|
| 1 | 0.0077 | 0.0044 |
| 20 | 0.0532 | 0.0360 |
| 200 | 0.2343 | 0.1637 |
| 600 | 0.3320 | 0.2021 |

**SISA**, n=6000, mean over 50 single-point requests:

| shards | slices | test accuracy | gradient evaluations | speed-up |
|--------|--------|---------------|----------------------|----------|
| 1 | 1 | 0.845 | 53770 | 1.0× |
| 1 | 8 | 0.844 | 36360 | 1.5× |
| 4 | 1 | 0.844 | 13438 | 4.0× |
| 4 | 8 | 0.843 | 9130 | 5.9× |
| 16 | 8 | 0.844 | 2355 | 22.8× |

**Audit**, 80 mislabelled canaries, 64 shadow models, mean over 20 random forget/unseen splits:

| method | AUC | TPR at 10% FPR | test accuracy | distance to retrained |
|--------|-----|----------------|---------------|-----------------------|
| no unlearning | 0.828 | 0.525 | 0.791 | 5.453 |
| gradient ascent | 0.385 | 0.074 | 0.805 | 18.179 |
| Newton update | 0.502 | 0.108 | 0.814 | 0.895 |
| retrain from scratch | 0.490 | 0.099 | 0.813 | 0.000 |

Gradient ascent can look private if one only checks that members are not ranked
high. Its AUC is *below* 0.5, so forgotten points are still distinguishable
(they are now unusually badly fitted), and the weights are far from the
retrained ones. The Newton row is the noiseless update.

A single 40-against-40 split is noisy: in one such split even the retrained
model scored about 0.31. Audits of this size should be averaged over splits.

## Limitations

- The certificate covers strongly convex linear models, not deep networks.
- It assumes training reaches the optimum (here to gradient norm `1e-10`) and
  ignores floating-point effects.
- Guarantees are for deletion requests chosen independently of the model's
  randomness; adaptive requests need extra care (Gupta et al., 2021).
- SISA's equal accuracy across shard counts reflects an easy, data-rich task.

## References

- Y. Cao, J. Yang. *Towards Making Systems Forget with Machine Unlearning.* IEEE S&P, 2015.
- L. Bourtoule et al. *Machine Unlearning.* IEEE S&P, 2021.
- C. Guo, T. Goldstein, A. Hannun, L. van der Maaten. *Certified Data Removal from Machine Learning Models.* ICML, 2020.
- R. D. Cook, S. Weisberg. *Residuals and Influence in Regression.* Chapman and Hall, 1982.
- P. W. Koh, P. Liang. *Understanding Black-box Predictions via Influence Functions.* ICML, 2017.
- P. W. Koh et al. *On the Accuracy of Influence Functions for Measuring Group Effects.* NeurIPS, 2019.
- N. Carlini et al. *Membership Inference Attacks From First Principles.* IEEE S&P, 2022.
- V. Gupta et al. *Adaptive Machine Unlearning.* NeurIPS, 2021.

---

**Author:** Dr. Kainat Rizwan
