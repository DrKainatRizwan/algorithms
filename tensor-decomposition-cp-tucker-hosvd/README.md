# Tensor Decompositions: CP-ALS, Tucker (HOSVD/HOOI), Tensor Power Method and Completion

## Overview
From-scratch NumPy implementations of the main multilinear factorisations:

- **CP / PARAFAC** via alternating least squares with restarts and factor-match scoring.
- **Tucker** via truncated HOSVD, sequentially truncated HOSVD and HOOI, with the HOSVD error bound.
- **Tensor power method** with deflation for orthogonally decomposable symmetric tensors.
- **CP tensor completion** (EM imputation) and **rank selection** using the CORCONDIA core-consistency diagnostic.

Modules (`tensor_decomp/`): `tensor_ops` (unfold, mode product, Khatri-Rao), `cp`, `tucker`, `power`, `completion`, `synthetic`.

## How it works
- **CP-ALS.** For each mode n, solve `A_n = X_(n) (KR of other factors) (Hadamard of Grams)^+`, then normalise columns into weights. The fit is tracked with `||X||² + ||M||² − 2<X,M>`, so the model is never materialised.
- **HOSVD.** Factor `U_n` = leading left singular vectors of `X_(n)`; core = `X ×ₙ U_nᵀ`. Error satisfies `||X − X̂||² ≤ Σ_n Σ_{i>r_n} σ_i²`.
- **ST-HOSVD.** Same, but the tensor is projected after each mode, shrinking later SVDs.
- **HOOI.** For each mode project onto the other current subspaces and take the leading singular vectors; monotonically improves the fit (`||X−X̂||² = ||X||² − ||G||²`).
- **Power method.** Iterate `v ← T(I,v,v)/||·||`, keep the best of several restarts, deflate `T ← T − λ v⊗³`.
- **Completion.** Fill missing entries from the current CP model, refit, repeat.

## Complexity
For an N-way tensor of size I^N, rank R: CP-ALS costs O(N·R·I^N) per sweep (MTTKRP dominated), O(N·I·R) memory for factors. HOSVD costs O(N·I^(N+1)) (SVD of each unfolding); ST-HOSVD reduces this to roughly O(I^(N+1)) with a shrinking core; HOOI sweeps cost O(N·I^N·r^(N-1)). Power method: O(I³) per iteration.

## Usage
```python
from tensor_decomp import random_cp_tensor, add_noise, cp_als_restarts, hooi

t, w, f = random_cp_tensor((30, 30, 30), 4, seed=1)
res = cp_als_restarts(add_noise(t, 20, seed=2), rank=4)
print(res.errors[-1])
core_res = hooi(t, (4, 4, 4))
```
Run `python examples/demo.py` for the full demo and `python -m pytest -q` for the tests.

## Results (from `examples/demo.py`, total runtime 0.4 s)
| Experiment | Result |
|---|---|
| CP-ALS rank 4, 30³, SNR 40/20/10 dB | rel. error 0.0099 / 0.0990 / 0.3006; factor match score 0.9999 / 0.9991 / 0.9970 |
| Tucker 40³, ranks 5, SNR 8 dB | HOSVD 0.36749, ST-HOSVD 0.36747, HOOI 0.36745 (3.5 ms for ST-HOSVD vs 9.4 ms HOSVD); 88.3x compression |
| Power method, dim 10, 5 components | eigenvalues recovered to 4 decimals |
| CP completion 16³ rank 3, 60/40/25% observed | error on missing entries 0.0029 / 0.0046 / 0.0616 |
| Rank scan (true rank 3) | CORCONDIA ≈ 100 for ranks 1–3, collapses to −2·10¹⁰ at rank 4 |

## References
- Kolda, T. G., Bader, B. W. (2009). Tensor Decompositions and Applications. *SIAM Review* 51(3).
- De Lathauwer, De Moor, Vandewalle (2000). A Multilinear Singular Value Decomposition; On the Best Rank-1 and Rank-(R1,…,RN) Approximation. *SIAM J. Matrix Anal. Appl.*
- Vannieuwenhoven et al. (2012). A New Truncation Strategy for the Higher-Order SVD. *SIAM J. Sci. Comput.*
- Anandkumar et al. (2014). Tensor Decompositions for Learning Latent Variable Models. *JMLR* 15.
- Bro, R., Kiers, H. (2003). A New Efficient Method for Determining the Number of Components in PARAFAC Models. *J. Chemometrics* 17.

---

**Author:** Dr. Kainat Rizwan
