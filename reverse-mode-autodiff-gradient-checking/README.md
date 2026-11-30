# Reverse-Mode Automatic Differentiation Engine with Gradient Checking

A compact, from-scratch reverse-mode autodiff library on top of numpy, with a forward-mode (dual number) oracle, finite-difference gradient checking, Hessian-vector products, Jacobians and a small neural-network/optimiser layer.

## Overview

- `autodiff_engine/tensor.py` – `Tensor` with broadcasting-aware arithmetic, matmul, reductions, indexing, reshaping and an iterative (non-recursive) topological backward pass.
- `autodiff_engine/functional.py` – stable `logsumexp`, `softmax`, cross-entropy, MSE, BCE-with-logits, GELU.
- `autodiff_engine/forward.py` – dual numbers for forward-mode JVPs, used as an independent check.
- `autodiff_engine/gradcheck.py` – central-difference gradients, `gradcheck`, Hessian-vector products, dense Hessians, Jacobians.
- `autodiff_engine/nn.py` – `Linear`, `Sequential`, `mlp`, SGD with momentum, Adam.

## How it works

Each operation stores its parents and a closure mapping the output cotangent to parent cotangents (the vector-Jacobian product). `backward()` orders the graph with an iterative DFS, seeds the output with 1 and propagates cotangents in reverse order, summing contributions when a node is reused. Broadcasting is undone by summing over expanded axes (`unbroadcast`). Forward mode propagates `(value, derivative)` pairs, giving one directional derivative per sweep. Second-order information comes from differencing reverse-mode gradients: `Hv ≈ (∇f(x+εv) − ∇f(x−εv)) / 2ε`.

## Complexity

- Reverse mode: gradient of a scalar costs O(1) × the forward pass (a small constant factor), memory O(size of the graph).
- Forward mode: O(n) sweeps for an n-dimensional gradient.
- Numerical gradient: 2n function evaluations.
- Hessian-vector product: 2 backward passes; dense Hessian: 2n backward passes.

## Usage

```python
import numpy as np
from autodiff_engine import Tensor, gradcheck, cross_entropy, mlp, Adam

x = Tensor(3.0, requires_grad=True)
(x * x * x + 2 * x).backward()
print(x.grad)  # 29.0

ok, errs = gradcheck(lambda a, b: (a @ b).tanh().sum(),
                     [np.random.randn(4, 3), np.random.randn(3, 2)])

net = mlp([2, 16, 2], np.random.default_rng(0))
opt = Adam(net.parameters(), lr=0.02)
```

## Results (`python examples/demo.py`)

Gradient check against central differences (max relative error):

| Function | Error |
|---|---|
| tanh(A@B).sum() | 1.5e-10 |
| softmax cross-entropy | 7.9e-10 |
| broadcast mix | 1.5e-10 |

Gradient of an n-input scalar function, reverse vs forward mode:

| n | reverse | forward |
|---|---|---|
| 10 | 0.11 ms | 1.00 ms |
| 100 | 0.15 ms | 63.3 ms |
| 400 | 0.14 ms | 892 ms |

The Hessian of the Rosenbrock function at (1,1) is recovered as `[[802, -400], [-400, 200]]`. A 2-32-32-2 MLP trained with Adam on a noisy two-spiral dataset reaches 100% training accuracy within 200 epochs (about 0.4 s).

## Tests

`python -m pytest -q` runs 26 deterministic tests covering gradient checks of every operation, broadcasting, matmul shape variants, tie handling in `max`, stability of softmax, forward/reverse agreement, Hessians, Jacobians, a 5000-node deep graph and XOR training.

## References

- Griewank & Walther, *Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation*, SIAM, 2008.
- Baydin, Pearlmutter, Radul & Siskind, "Automatic Differentiation in Machine Learning: a Survey", JMLR 18, 2018.
- Rumelhart, Hinton & Williams, "Learning representations by back-propagating errors", Nature 323, 1986.
- Pearlmutter, "Fast Exact Multiplication by the Hessian", Neural Computation 6(1), 1994.

---

**Author:** Dr. Kainat Rizwan
