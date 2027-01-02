"""Online algorithms, competitive analysis and learning-augmented decision rules.

Every online rule in this package is paired with an exact offline optimum (or a
certified bound on it), so that empirical competitive ratios are measured rather
than estimated against a proxy.
"""

from . import kserver, matching, paging, selection, ski_rental

__all__ = ["kserver", "matching", "paging", "selection", "ski_rental"]
