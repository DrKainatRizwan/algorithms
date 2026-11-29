# DP-SGD with Per-Sample Clipping and Renyi Privacy Accounting

## Overview
A from-scratch NumPy implementation of differentially private stochastic gradient descent (DP-SGD). It covers vectorised per-sample gradients for a logistic model and a one-hidden-layer network, Poisson subsampling, L2 clipping (fixed and quantile-adaptive), Gaussian noise, and a Renyi-DP accountant for the subsampled Gaussian mechanism. A loss-threshold membership-inference attack is included to audit the resulting models empirically.

## How it works
1. **Sampling.** Each step includes every example independently with probability `q` (Poisson sampling, which is what the accountant assumes).
2. **Clipping.** Per-sample gradients are rescaled to L2 norm at most `C`, so one record changes the gradient sum by at most `C`.
3. **Noise.** `N(0, sigma^2 C^2 I)` is added to the sum, and the result is divided by the expected batch size `q n`.
4. **Accounting.** For integer order `alpha` one step has RDP

   `eps(alpha) = 1/(alpha-1) * log sum_k C(alpha,k) (1-q)^(alpha-k) q^k exp((k^2-k)/(2 sigma^2))`.

   RDP adds over steps. It is converted to (eps, delta)-DP with `eps = rdp + log((a-1)/a) - (log delta + log a)/(a-1)`, minimised over orders. `noise_for_target_eps` bisects on `sigma` to hit a target budget.
5. **Adaptive clipping.** The clip norm follows a noisy quantile of the gradient norms by a geometric update. The privacy cost of the quantile query is *not* charged to the accountant in this implementation.

## Complexity
- Accounting: `O(|orders| * alpha_max)` per call, constant in the number of steps.
- Training: `O(T * q n * P)` time with `O(q n * P)` memory for per-sample gradients (`P` = parameters). The MLP stores an `(batch, d, h)` tensor.

## Usage
```python
from dp_sgd import *
x, y = make_rings(4000, seed=7)
xt, yt, xe, ye = train_test_split(x, y, seed=7)
sigma = noise_for_target_eps(2.0, q=0.1, steps=600, delta=1e-5)
trainer = DPSGDTrainer(MLPModel(2, 16), DPSGDConfig(lr=1.0, clip=1.0, noise_multiplier=sigma,
                                                    sample_rate=0.1, steps=600))
result = trainer.fit(xt, yt)
print(result.eps, trainer.accuracy(xe, ye))
```

## Results (`python examples/demo.py`, about 2 s)
Accounting at `q = 0.01`, `delta = 1e-5`:

| sigma | steps | RDP eps | strong composition eps |
|------:|------:|--------:|-----------------------:|
| 0.8 | 200 | 2.547 | 10082 |
| 1.1 | 1000 | 1.725 | 4037 |
| 2.0 | 1000 | 0.686 | 71.8 |

The strong-composition baseline uses the classical Gaussian-mechanism bound, which is only valid for per-step eps < 1. It is shown to illustrate how loose per-step composition is, not as a competitive method. An MNIST-style setting (`q = 256/60000`, `sigma = 1.1`, 60 epochs) gives eps = 2.597.

Rings dataset, MLP, 600 steps. The task is easy, so accuracy barely moves across budgets:

| target eps | sigma | test accuracy |
|-----------:|------:|--------------:|
| 0.5 | 18.87 | 0.996 |
| 2.0 | 5.38 | 1.000 |
| 10.0 | 1.51 | 1.000 |
| non-private | - | 1.000 |

Membership inference on an over-parameterised model trained on 80 points in 60 dimensions:

| model | theoretical eps | attack AUC | empirical eps lower bound |
|-------|----------------:|-----------:|--------------------------:|
| non-private | inf | 0.856 | 1.05 |
| DP, sigma = 1.5 | 10.57 | 0.768 | 0.62 |

The empirical lower bound stays below the theoretical eps, as it must. Tests (`python -m pytest -q`) check the accountant against closed forms and numerical integration of the Renyi divergence, and check the gradients against finite differences.

## References
- Abadi et al., *Deep Learning with Differential Privacy*, CCS 2016.
- Mironov, *Renyi Differential Privacy*, CSF 2017.
- Mironov, Talwar, Zhang, *Renyi Differential Privacy of the Sampled Gaussian Mechanism*, 2019.
- Balle et al., *Hypothesis Testing Interpretations and Renyi Differential Privacy*, AISTATS 2020.
- Andrew et al., *Differentially Private Learning with Adaptive Clipping*, NeurIPS 2021.
- Yeom et al., *Privacy Risk in Machine Learning*, CSF 2018; Jagielski et al., *Auditing Differentially Private Machine Learning*, NeurIPS 2020.

---

**Author:** Dr. Kainat Rizwan
