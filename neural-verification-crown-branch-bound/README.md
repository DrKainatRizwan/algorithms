# Neural Network Verification: CROWN, α/β-CROWN and Branch-and-Bound for ReLU Networks

A from-scratch NumPy toolkit that answers one question with a proof: *does a ReLU
network satisfy `c·f(x) + d ≥ 0` for **every** input in a box?* Adversarial
attacks can only show that a property fails. Verification can also show that it holds.

## Overview

| Module | Contents |
|--------|----------|
| `network.py` | ReLU MLPs, linear output specifications, PGD falsification |
| `bounds.py` | Interval bound propagation (IBP), CROWN, α-CROWN and β-CROWN |
| `simplex.py` | Dense two-phase primal simplex |
| `exact.py` | Triangle LP relaxation and exact minimisation by activation enumeration |
| `bab.py` | Complete branch-and-bound over ReLU phases or input coordinates |
| `training.py` | Natural, PGD and IBP-certified training with hand-written gradients |

## How it works

**Interval bounds** push a box through each layer using centre/radius arithmetic.
This is very cheap but ignores correlations between neurons.

**CROWN** walks backwards from the output and replaces every unstable ReLU
(`l < 0 < u`) with a linear bound: `a ≤ u(z − l)/(u − l)` from above and
`a ≥ αz`, `α ∈ [0, 1]`, from below. The sign of the incoming coefficient decides
which side applies. The result is a linear function of the input, minimised over
the box in closed form.

**α-CROWN** maximises the bound over the lower slopes by projected Adam ascent.
The gradient follows from Danskin's theorem: a forward pass of the relaxed network
from the minimising corner. Every iterate is sound, so stopping early is safe. For
fixed intermediate bounds the best slopes reach the value of the triangle LP.

**β-CROWN** handles branching. Fixing a neuron to a phase `s ∈ {+1, −1}` adds the
constraint `s·z ≥ 0`, which enters the backward pass as `−β·s·z` with `β ≥ 0`.
By weak duality the bound stays valid for any multiplier.

**Branch-and-bound** expands the subproblem with the weakest bound first. A branch
closes when its bound is non-negative or its constraints are infeasible, and the
search stops as soon as a concrete counterexample appears. Once every unstable
neuron in a branch is fixed, the network is affine there and one LP decides it
exactly, which makes the procedure complete (up to floating-point tolerance and the
node budget). The `babsr` heuristic splits the neuron whose upper relaxation
contributes most slack to the bound.

**Certified training** minimises cross-entropy on the IBP worst-case margins, ramping
the radius up during training. The last layer is merged with the margin matrix.

## Complexity

Let `L` be the depth, `n` the layer width, `d` the input dimension and `U` the
number of unstable neurons.

| Procedure | Time | Space |
|-----------|------|-------|
| IBP | `O(L n²)` | `O(n)` |
| CROWN for all intermediate bounds | `O(L² n³)` | `O(L n²)` |
| α/β-CROWN, `T` iterations, one objective | `O(T L n²)` | `O(L n)` |
| One subproblem in ReLU branch-and-bound | `O(L² n³ + T L n²)` | `O(L n)` stored per open node |
| Branch-and-bound, worst case | `2^U` subproblems | proportional to the open nodes |
| Simplex | exponential worst case, `O(rows × columns)` per pivot | `O(rows × columns)` |

Exact verification of ReLU networks is NP-complete (Katz et al., 2017), so the
exponential worst case is expected.

## Usage

```python
import numpy as np
from relu_verifier import Network, make_moons, train, verify_robustness

x, y = make_moons(400)
net = Network.random((2, 24, 24, 2), seed=0)
train(net, x, y, method="ibp", epsilon=0.08)

result = verify_robustness(net, x[0], int(y[0]), epsilon=0.08)
print(result.status, result.lower_bound, result.nodes, result.counterexample)
```

`status` is `"verified"`, `"falsified"` (with a concrete input) or `"unknown"`
(node budget exhausted).

```bash
python -m pytest -q
python examples/demo.py
```

Requires Python 3.12 and NumPy.

## Results

Output of `examples/demo.py`. Timings depend on the machine.

**Bound tightness** on one output margin of a random 4-16-16-2 network:

| Method | Lower bound | Time |
|--------|------------:|-----:|
| IBP intermediate bounds + CROWN | −1.8255 | 0.4 ms |
| CROWN | −1.4496 | 0.3 ms |
| α-CROWN, 60 iterations | −1.4041 | 13 ms |
| Triangle LP | −1.4036 | 3.5 ms |
| Exact minimum (3451 LPs) | −0.5902 | 7.2 s |
| PGD (upper bound on the minimum) | −0.5833 | 6 ms |

α-CROWN essentially matches the LP, and both remain far from the true minimum.
That gap is the single-neuron relaxation barrier, and only branching closes it.
PGD came close to the minimum but did not reach it.

**Branching strategies** on the same network with the specification shifted so that
its true minimum is +0.01:

| Strategy | Outcome | Subproblems | Time |
|----------|---------|------------:|-----:|
| ReLU split, BaBSR score | verified | 71 | 0.11 s |
| ReLU split, widest gap | verified | 1167 | 1.7 s |
| ReLU split, random | unknown (budget) | 1999 | 3.5 s |
| Input bisection | verified | 157 | 0.03 s |

With only four inputs, bisecting the input box is the fastest route. It scales
poorly with input dimension.

**Training method against verifiability** (36-24-24-3 glyph classifiers, ℓ∞ radius
0.22). Clean accuracy and IBP certification use 200 test points; the last four
columns use the first 20 of them.

| Training | Clean | IBP certified | CROWN verified | BaB verified | BaB falsified | BaB unknown |
|----------|------:|--------------:|---------------:|-------------:|--------------:|------------:|
| Natural | 1.000 | 0.000 | 2/20 | 11/20 | 9 | 0 |
| PGD | 1.000 | 0.000 | 11/20 | 20/20 | 0 | 0 |
| IBP | 1.000 | 0.790 | 17/20 | 19/20 | 1 | 0 |

The PGD-trained network is robust on all 20 points, yet IBP certifies none of the
test set, so proving it needs a stronger verifier. The IBP-trained network is easy
to certify even with interval arithmetic. The glyph task is deliberately small and
these figures should not be extrapolated to image benchmarks.

## Limitations

- Fully connected ReLU networks and linear specifications over boxes only.
- Bounds use ordinary double precision without directed rounding, so properties
  within about `1e-7` of the decision boundary should not be trusted.
- α and β are optimised for the final objective only; intermediate bounds use the
  heuristic CROWN slopes.

## References

- G. Katz, C. Barrett, D. Dill, K. Julian, M. Kochenderfer. *Reluplex: An Efficient SMT Solver for Verifying Deep Neural Networks.* CAV, 2017.
- R. Ehlers. *Formal Verification of Piece-Wise Linear Feed-Forward Neural Networks.* ATVA, 2017.
- H. Zhang, T.-W. Weng, P.-Y. Chen, C.-J. Hsieh, L. Daniel. *Efficient Neural Network Robustness Certification with General Activation Functions.* NeurIPS, 2018.
- G. Singh, T. Gehr, M. Püschel, M. Vechev. *An Abstract Domain for Certifying Neural Networks.* POPL, 2019.
- S. Gowal et al. *On the Effectiveness of Interval Bound Propagation for Training Verifiably Robust Models.* arXiv:1810.12715, 2018.
- H. Salman, G. Yang, H. Zhang, C.-J. Hsieh, P. Zhang. *A Convex Relaxation Barrier to Tight Robustness Verification of Neural Networks.* NeurIPS, 2019.
- R. Bunel, J. Lu, I. Turkaslan, P. Torr, P. Kohli, M. P. Kumar. *Branch and Bound for Piecewise Linear Neural Network Verification.* JMLR, 2020.
- K. Xu et al. *Fast and Complete: Enabling Complete Neural Network Verification with Rapid and Massively Parallel Incomplete Verifiers.* ICLR, 2021.
- S. Wang et al. *Beta-CROWN: Efficient Bound Propagation with Per-neuron Split Constraints.* NeurIPS, 2021.

---

**Author:** Dr. Kainat Rizwan
