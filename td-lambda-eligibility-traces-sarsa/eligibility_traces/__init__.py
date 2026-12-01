"""Eligibility traces from scratch: TD(lambda), true online TD(lambda),
SARSA(lambda) and Watkins's Q(lambda) with linear function approximation."""
from .control import TraceAgent, greedy_path
from .envs import CliffWalking, Episode, MountainCar, RandomWalk
from .features import TileCoder, one_hot
from .prediction import (lambda_returns, n_step_td, offline_lambda_return,
                         online_lambda_return, rms_error, td_lambda,
                         true_online_td_lambda)

__all__ = [
    "TraceAgent", "greedy_path", "CliffWalking", "Episode", "MountainCar",
    "RandomWalk", "TileCoder", "one_hot", "lambda_returns", "n_step_td",
    "offline_lambda_return", "online_lambda_return", "rms_error", "td_lambda",
    "true_online_td_lambda",
]
