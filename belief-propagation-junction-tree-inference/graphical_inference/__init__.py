"""Exact and approximate inference on discrete graphical models.

Modules
-------
factors            discrete potential tables and their algebra
model              models, generators and a brute-force oracle
elimination        variable elimination and elimination orderings
belief_propagation sum/max-product BP (exact on trees, loopy otherwise)
junction_tree      clique-tree calibration with Shafer-Shenoy messages
sampling           Gibbs sampling baseline
"""
from .belief_propagation import BeliefPropagation, exact_marginals_on_tree, is_tree
from .elimination import (elimination_order, map_elimination, partition_function,
                          treewidth_upper_bound, variable_elimination)
from .factors import Factor, indicator, multiply_all
from .junction_tree import JunctionTree
from .model import (DiscreteModel, chain, ising_grid, random_factor_model, random_tree,
                    sprinkler_network)
from .sampling import gibbs_marginals

__all__ = [
    "BeliefPropagation", "exact_marginals_on_tree", "is_tree", "elimination_order",
    "map_elimination", "partition_function", "treewidth_upper_bound",
    "variable_elimination", "Factor", "indicator", "multiply_all", "JunctionTree",
    "DiscreteModel", "chain", "ising_grid", "random_factor_model", "random_tree",
    "sprinkler_network", "gibbs_marginals",
]
