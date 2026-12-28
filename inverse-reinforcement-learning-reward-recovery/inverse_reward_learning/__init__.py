"""Inverse reinforcement learning on finite-horizon tabular MDPs."""

from .apprenticeship import MixedPolicy, best_response, mwal, projection_method
from .bayesian import Posterior, bayesian_irl, log_likelihood
from .demonstrations import (
    Trajectory,
    action_counts,
    behaviour_cloning,
    empirical_feature_expectations,
    sample_trajectories,
    terrain_gridworld,
    trajectory_features,
)
from .evaluation import (
    as_transition_reward,
    canonicalise,
    epic_distance,
    normalised_return,
    optimal_value,
    regret,
    shape_reward,
)
from .maxent import IRLResult, dual_objective, maxent_irl, soft_backward
from .mdp import (
    TabularMDP,
    boltzmann_policy,
    feature_expectations,
    greedy_policy,
    occupancy,
    policy_value,
    q_values,
)
from .preferences import fit_bradley_terry, information_scores, learn_from_preferences

__all__ = [name for name in dir() if not name.startswith("_")]
