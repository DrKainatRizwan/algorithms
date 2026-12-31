"""Parameterised (fixed-parameter tractable) graph algorithms built from scratch.

The package covers the main techniques of parameterised algorithm design:
kernelisation, bounded search trees, colour coding, iterative compression and
dynamic programming over tree decompositions.
"""

from .colour_coding import count_paths_estimate, find_k_path, min_weight_k_path
from .compression import feedback_vertex_set, odd_cycle_transversal
from .decomposition import (NiceDecomposition, exact_treewidth, heuristic_order,
                            make_nice, tree_decomposition)
from .graph import Graph
from .kernels import (crown_reduction, kernelise, lp_reduction,
                      minimum_vertex_cover, vertex_cover)
from .treewidth_dp import (count_colourings, max_weight_independent_set,
                           min_weight_dominating_set)

__all__ = [
    "Graph", "NiceDecomposition", "count_colourings", "count_paths_estimate",
    "crown_reduction", "exact_treewidth", "feedback_vertex_set", "find_k_path",
    "heuristic_order", "kernelise", "lp_reduction", "make_nice",
    "max_weight_independent_set", "min_weight_dominating_set",
    "min_weight_k_path", "minimum_vertex_cover", "odd_cycle_transversal",
    "tree_decomposition", "vertex_cover",
]
