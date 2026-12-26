# Query-Efficient Black-Box Adversarial Attacks and Stateful Defences

## Overview

An attacker who cannot see a model's weights or gradients can still fool it by
querying it, or by attacking a copy trained from its answers. This project
implements the main families of such attacks from scratch in NumPy, along with
two defences that act at query time.

| Module | Contents |
|--------|----------|
| `blackbox_attacks/models.py` | synthetic image classes, ReLU MLP with manual backprop and Adam |
| `blackbox_attacks/oracle.py` | query counting and budgets, score and label access |
| `blackbox_attacks/score.py` | NES, SimBA (pixel and DCT bases), Square Attack |
| `blackbox_attacks/decision.py` | Boundary Attack, HopSkipJump |
| `blackbox_attacks/transfer.py` | Jacobian-augmented substitute training, MI-FGSM ensemble |
| `blackbox_attacks/defences.py` | random input noise, k-nearest-neighbour stateful detection |
| `blackbox_attacks/evaluate.py` | success rate, query and distortion statistics |

## How the algorithms work

All attacks are untargeted. Score-based methods minimise the margin
`f(x) = log p_y - max_{k != y} log p_k`; the input is misclassified once `f < 0`.

- **NES** samples antithetic Gaussian directions `u_i`, estimates
  `g = sum_i (f(x + s u_i) - f(x - s u_i)) u_i / (2 s n)`, and takes a momentum
  sign step projected onto the L-infinity ball.
- **SimBA** walks through an orthonormal basis in random order and keeps `+step`
  or `-step` along each direction if it lowers the margin. The DCT variant
  restricts the search to low frequencies.
- **Square Attack** starts from vertical stripes of amplitude `eps`, then
  repaints random squares to `x ± eps`, keeping improvements only. The square
  area shrinks on a fixed schedule.
- **Boundary Attack** starts from a misclassified point and random-walks along
  the boundary: an orthogonal step on the sphere around `x`, then a contraction
  towards `x`, with step sizes tuned from acceptance rates.
- **HopSkipJump** estimates the boundary normal from the labels of points on a
  small sphere (with a mean baseline), moves along it with a geometric step
  search, and bisects back to the boundary.
- **Transfer** labels a seed set with the victim, fits a substitute, adds points
  `x ± lambda * sign(grad J)`, repeats, and runs momentum FGSM on the substitute.
- **Random noise defence** adds Gaussian noise to every query, corrupting the
  small differences that attacks compare.
- **Stateful detection** stores recent queries and flags one whose mean distance
  to its `k` nearest predecessors falls below a quantile of benign distances.

## Complexity

`d` = input dimension, `F` = cost of one forward pass, `Q` = queries,
`n` = probes per gradient estimate, `W` = detector window.

| Method | Time | Extra space |
|--------|------|-------------|
| NES | `O(Q (F + d))` | `O(n d)` |
| SimBA | `O(Q (F + d))` | `O(d^2)` for the basis |
| Square | `O(Q (F + d))` | `O(d)` |
| Boundary | `O(Q (F + d))` | `O(d)` |
| HopSkipJump | `O(Q (F + d))` | `O(n d)` |
| Substitute training | `O(epochs · N · F)` | `O(N d)` |
| Stateful detector | `O(W d)` per query | `O(W d)` |

Calibrating the detector on `m` benign samples takes `O(m^2 (d + log m))` time
and `O(m^2)` memory.

## Usage

```python
from blackbox_attacks import MLP, Oracle, make_dataset, select_correct, square_attack

x, y = make_dataset(4000, seed=1)
model = MLP((144, 96, 64, 5)).fit(x, y, epochs=12)
xt, yt = make_dataset(200, seed=2)
cx, cy = select_correct(model, xt, yt, 1)

oracle = Oracle(model, budget=3000)
result = square_attack(oracle, cx[0], int(cy[0]), eps=0.1)
print(result.success, result.queries, result.linf)
```

Run the tests with `python -m pytest -q` and the benchmark with
`python examples/demo.py`.

## Results

Victim: a 144-96-64-5 MLP on 12×12 synthetic images, clean test accuracy 1.000.
Budget 3000 queries, `eps = 0.1`, 30 images. Query and L2 figures are taken over
successful runs.

| Attack | Success | Median queries | Mean queries | Median L2 |
|--------|--------:|---------------:|-------------:|----------:|
| NES (L∞) | 73% | 211 | 310 | 0.908 |
| Square (L∞) | 93% | 30 | 37 | 1.197 |
| SimBA pixel | 100% | 44 | 46 | 1.608 |
| SimBA DCT | 100% | 48 | 47 | 1.613 |

SimBA has no L∞ constraint, so its success rate is not directly comparable with
the two bounded attacks.

Decision-based attacks (10 images, success means L2 ≤ 1.2) keep refining until
the budget runs out, so their query counts reflect the budget:

| Attack | Success | Median queries | Median L2 |
|--------|--------:|---------------:|----------:|
| Boundary | 100% | 2688 | 0.749 |
| HopSkipJump | 100% | 2847 | 0.716 |

Transfer: a substitute built from 1600 label queries fools the victim on 90% of
images, against 93% for white-box MI-FGSM.

| Query noise σ | Clean accuracy | NES success | Square success |
|--------------:|---------------:|------------:|---------------:|
| 0.00 | 1.000 | 73% | 93% |
| 0.02 | 1.000 | 20% | 67% |
| 0.05 | 1.000 | 7% | 20% |

The stateful detector raised no flags on 1000 benign queries, and first flagged
NES, Square and HopSkipJump at query 11 (one image each).

### Caveats

- The task is small and cleanly separable. Query counts are much lower than on
  natural-image benchmarks and only the relative behaviour is informative.
- Neither defence was tested against an adaptive attacker. Averaging repeated
  queries weakens input noise, and spreading queries across accounts or
  transforming them can evade similarity-based detection.
- The detector only records detections; it does not block the attacker.

## References

- A. Ilyas, L. Engstrom, A. Athalye, J. Lin. *Black-box Adversarial Attacks with Limited Queries and Information.* ICML 2018.
- C. Guo, J. Gardner, Y. You, A. G. Wilson, K. Weinberger. *Simple Black-box Adversarial Attacks.* ICML 2019.
- M. Andriushchenko, F. Croce, N. Flammarion, M. Hein. *Square Attack: a Query-Efficient Black-box Adversarial Attack via Random Search.* ECCV 2020.
- W. Brendel, J. Rauber, M. Bethge. *Decision-Based Adversarial Attacks: Reliable Attacks Against Black-Box Machine Learning Models.* ICLR 2018.
- J. Chen, M. I. Jordan, M. J. Wainwright. *HopSkipJumpAttack: A Query-Efficient Decision-Based Attack.* IEEE S&P 2020.
- N. Papernot, P. McDaniel, I. Goodfellow, S. Jha, Z. B. Celik, A. Swami. *Practical Black-Box Attacks against Machine Learning.* AsiaCCS 2017.
- Y. Dong et al. *Boosting Adversarial Attacks with Momentum.* CVPR 2018.
- S. Chen, N. Carlini, D. Wagner. *Stateful Detection of Black-Box Adversarial Attacks.* 2019.
- Z. Qin, Y. Fan, H. Zha, B. Wu. *Random Noise Defense Against Query-Based Black-Box Attacks.* NeurIPS 2021.

---

**Author:** Dr. Kainat Rizwan
