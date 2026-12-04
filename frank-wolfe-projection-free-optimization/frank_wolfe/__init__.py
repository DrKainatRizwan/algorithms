"""Projection-free convex optimisation: Frank-Wolfe and its active-set variants."""
from .domains import (AtomDomain, Simplex, L1Ball, L2Ball, Box, NuclearBall,
                      top_singular_pair)
from .objectives import Quadratic, LeastSquares, Logistic, MatrixCompletion
from .solvers import FWResult, frank_wolfe, away_step_fw, pairwise_fw
from .projections import project_simplex, project_l1_ball, projected_gradient

__all__ = [
    "AtomDomain", "Simplex", "L1Ball", "L2Ball", "Box", "NuclearBall",
    "top_singular_pair", "Quadratic", "LeastSquares", "Logistic",
    "MatrixCompletion", "FWResult", "frank_wolfe", "away_step_fw",
    "pairwise_fw", "project_simplex", "project_l1_ball", "projected_gradient",
]
