"""Bayesian IRL with Metropolis-Hastings (Ramachandran and Amir, 2007).

The demonstrator is modelled as Boltzmann rational with inverse temperature
``beta``.  The reward weights have a uniform prior on the unit sphere, which
removes the scale ambiguity that ``beta`` would otherwise share with ``w``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .demonstrations import Trajectory, action_counts
from .mdp import Array, TabularMDP, logsumexp, q_values


@dataclass
class Posterior:
    """Samples from the reward posterior (one weight vector per row)."""

    samples: Array
    log_likelihoods: Array
    acceptance_rate: float

    @property
    def mean(self) -> Array:
        """Posterior mean direction, renormalised to unit length."""
        m = self.samples.mean(axis=0)
        return m / np.linalg.norm(m)

    def credible_interval(self, level: float = 0.9) -> tuple[Array, Array]:
        """Equal-tailed marginal intervals for each weight."""
        tail = (1.0 - level) / 2.0
        return (
            np.quantile(self.samples, tail, axis=0),
            np.quantile(self.samples, 1.0 - tail, axis=0),
        )


def log_likelihood(
    mdp: TabularMDP, weights: Array, counts: Array, beta: float
) -> float:
    """Log probability of the demonstrated actions under Boltzmann behaviour."""
    q, _ = q_values(mdp, mdp.reward(weights))
    z = beta * q
    return float(np.sum(counts * (z - logsumexp(z)[..., None])))


def bayesian_irl(
    mdp: TabularMDP,
    demos: list[Trajectory],
    beta: float = 4.0,
    n_samples: int = 1000,
    burn_in: int = 300,
    step: float = 0.2,
    seed: int = 0,
) -> Posterior:
    """Random-walk Metropolis-Hastings on the unit sphere.

    Proposals add isotropic Gaussian noise and project back to the sphere.
    The proposal density depends only on the angle between the two points, so
    it is symmetric and the acceptance ratio is the likelihood ratio.
    """
    if n_samples < 1 or burn_in < 0 or step <= 0:
        raise ValueError("invalid sampler settings")
    rng = np.random.default_rng(seed)
    counts = action_counts(mdp, demos)
    w = rng.normal(size=mdp.n_features)
    w /= np.linalg.norm(w)
    current = log_likelihood(mdp, w, counts, beta)
    samples = np.empty((n_samples, mdp.n_features))
    trace = np.empty(n_samples)
    accepted = 0
    for i in range(burn_in + n_samples):
        proposal = w + step * rng.normal(size=w.shape)
        proposal /= np.linalg.norm(proposal)
        candidate = log_likelihood(mdp, proposal, counts, beta)
        if np.log(rng.random()) < candidate - current:
            w, current = proposal, candidate
            accepted += 1
        if i >= burn_in:
            samples[i - burn_in] = w
            trace[i - burn_in] = current
    return Posterior(samples, trace, accepted / (burn_in + n_samples))
