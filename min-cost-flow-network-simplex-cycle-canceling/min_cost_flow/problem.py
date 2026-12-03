"""Problem and result containers for the minimum-cost flow problem.

A problem is a directed multigraph with integer arc capacities, integer arc
costs and integer node supplies.  Positive supply means the node produces flow,
negative supply means the node consumes it; supplies must sum to zero.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Arc:
    """A directed arc ``tail -> head`` with a capacity and a per-unit cost."""

    tail: int
    head: int
    cap: int | None
    cost: int


class MinCostFlowProblem:
    """Integer minimum-cost flow instance.

    Arcs added with ``cap=None`` are uncapacitated.  Since no feasible flow can
    ever carry more than the total supply on a single arc, an uncapacitated arc
    is treated as having capacity equal to the total supply.
    """

    def __init__(self, n: int) -> None:
        if n <= 0:
            raise ValueError("number of nodes must be positive")
        self.n = n
        self.arcs: list[Arc] = []
        self.supply: list[int] = [0] * n

    def add_arc(self, tail: int, head: int, cap: int | None, cost: int) -> int:
        """Add an arc and return its index."""
        if not (0 <= tail < self.n and 0 <= head < self.n):
            raise ValueError("arc endpoint out of range")
        if tail == head:
            raise ValueError("self loops are not supported")
        if cap is not None and cap < 0:
            raise ValueError("capacity must be non-negative")
        self.arcs.append(Arc(tail, head, cap, int(cost)))
        return len(self.arcs) - 1

    def set_supply(self, node: int, value: int) -> None:
        """Set the supply (positive) or demand (negative) of ``node``."""
        self.supply[node] = int(value)

    @property
    def total_supply(self) -> int:
        """Sum of the positive supplies, i.e. the amount of flow to route."""
        return sum(b for b in self.supply if b > 0)

    def capacity(self, arc: int) -> int:
        """Effective integer capacity of an arc."""
        c = self.arcs[arc].cap
        return self.total_supply if c is None else c

    def validate(self) -> None:
        """Raise ``ValueError`` if the supplies do not balance."""
        if sum(self.supply) != 0:
            raise ValueError("supplies must sum to zero")

    def cost_of(self, flow: list[int]) -> int:
        """Total cost of a flow vector indexed by arc."""
        return sum(f * a.cost for f, a in zip(flow, self.arcs))

    def check_flow(self, flow: list[int]) -> bool:
        """Return True iff ``flow`` respects capacities and conservation."""
        if len(flow) != len(self.arcs):
            return False
        balance = list(self.supply)
        for i, (f, a) in enumerate(zip(flow, self.arcs)):
            if f < 0 or f > self.capacity(i):
                return False
            balance[a.tail] -= f
            balance[a.head] += f
        return all(x == 0 for x in balance)


@dataclass
class FlowResult:
    """Outcome of a solver run."""

    algorithm: str
    feasible: bool
    cost: int = 0
    flow: list[int] = field(default_factory=list)
    iterations: int = 0
    extra: dict[str, int] = field(default_factory=dict)
