"""Approximation algorithms with empirical ratio verification.

Bin packing, makespan scheduling, knapsack (FPTAS), vertex cover and set cover,
each paired with an exact solver so approximation ratios can be measured.
"""

from .binpacking import (best_fit, best_fit_decreasing, first_fit,
                         first_fit_decreasing, next_fit, optimal_bins,
                         lower_bound_l1, lower_bound_l2, validate_packing)
from .scheduling import (list_scheduling, lpt, multifit, optimal_makespan,
                         makespan, scheduling_lower_bound)
from .knapsack import knapsack_exact, knapsack_greedy, knapsack_fptas
from .covering import (vertex_cover_matching, vertex_cover_exact,
                       set_cover_greedy, set_cover_exact, is_vertex_cover)
from .analysis import ratio_study, harmonic

__all__ = [n for n in dir() if not n.startswith("_")]
