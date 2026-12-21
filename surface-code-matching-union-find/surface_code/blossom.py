"""Maximum-weight matching in general graphs (Edmonds' blossom algorithm).

This is the dense primal-dual ``O(n^3)`` method with integer weights.  Vertices
are numbered from 1 internally; indices above ``n`` denote contracted blossoms.
Outer (even) vertices carry label 0, inner (odd) vertices label 1 and
unreached vertices label -1.
"""

from __future__ import annotations

from collections import deque


class _Blossom:
    def __init__(self, n: int, weights: dict[tuple[int, int], int]) -> None:
        size = 2 * n + 1
        self.n = self.n_x = n
        # g[a][b] is the original edge (u, v, w) realising the (a, b) link.
        self.g = [[(a, b, 0) for b in range(size)] for a in range(size)]
        for (i, j), w in weights.items():
            u, v = i + 1, j + 1
            self.g[u][v] = (u, v, w)
            self.g[v][u] = (v, u, w)
        self.lab = [0] * size
        self.mate = [0] * size
        self.slack = [0] * size
        self.top = list(range(n + 1)) + [0] * n
        self.parent = [0] * size
        self.label = [-1] * size
        self.visited = [0] * size
        self.stamp = 0
        self.flower: list[list[int]] = [[] for _ in range(size)]
        self.flower_from = [[0] * (n + 1) for _ in range(size)]
        self.queue: deque[int] = deque()
        w_max = max(weights.values(), default=0)
        for u in range(1, n + 1):
            self.flower_from[u][u] = u
            self.lab[u] = w_max

    def delta(self, e: tuple[int, int, int]) -> int:
        """Reduced cost (slack) of an original edge."""
        u, v, _ = e
        return self.lab[u] + self.lab[v] - 2 * self.g[u][v][2]

    def update_slack(self, u: int, x: int) -> None:
        if not self.slack[x] or self.delta(self.g[u][x]) < self.delta(self.g[self.slack[x]][x]):
            self.slack[x] = u

    def set_slack(self, x: int) -> None:
        self.slack[x] = 0
        for u in range(1, self.n + 1):
            if self.g[u][x][2] > 0 and self.top[u] != x and self.label[self.top[u]] == 0:
                self.update_slack(u, x)

    def push(self, x: int) -> None:
        if x <= self.n:
            self.queue.append(x)
        else:
            for child in self.flower[x]:
                self.push(child)

    def set_top(self, x: int, b: int) -> None:
        self.top[x] = b
        if x > self.n:
            for child in self.flower[x]:
                self.set_top(child, b)

    def even_position(self, b: int, xr: int) -> int:
        """Position of ``xr`` in blossom ``b``, reorienting so that it is even."""
        cycle = self.flower[b]
        pr = cycle.index(xr)
        if pr % 2 == 1:
            cycle[1:] = cycle[:0:-1]
            return len(cycle) - pr
        return pr

    def set_match(self, u: int, v: int) -> None:
        self.mate[u] = self.g[u][v][1]
        if u <= self.n:
            return
        xr = self.flower_from[u][self.g[u][v][0]]
        pr = self.even_position(u, xr)
        for i in range(pr):
            self.set_match(self.flower[u][i], self.flower[u][i ^ 1])
        self.set_match(xr, v)
        self.flower[u] = self.flower[u][pr:] + self.flower[u][:pr]

    def augment(self, u: int, v: int) -> None:
        while True:
            nxt = self.top[self.mate[u]]
            self.set_match(u, v)
            if not nxt:
                return
            self.set_match(nxt, self.top[self.parent[nxt]])
            u, v = self.top[self.parent[nxt]], nxt

    def common_ancestor(self, u: int, v: int) -> int:
        """Lowest common outer vertex of two alternating trees, or 0."""
        self.stamp += 1
        while u or v:
            if u:
                if self.visited[u] == self.stamp:
                    return u
                self.visited[u] = self.stamp
                u = self.top[self.mate[u]]
                if u:
                    u = self.top[self.parent[u]]
            u, v = v, u
        return 0

    def add_blossom(self, u: int, lca: int, v: int) -> None:
        b = self.n + 1
        while b <= self.n_x and self.top[b]:
            b += 1
        self.n_x = max(self.n_x, b)
        self.lab[b] = 0
        self.label[b] = 0
        self.mate[b] = self.mate[lca]
        self.flower[b] = [lca]
        for start in (u, v):
            x = start
            while x != lca:
                y = self.top[self.mate[x]]
                self.flower[b] += [x, y]
                self.push(y)
                x = self.top[self.parent[y]]
            if start == u:
                self.flower[b][1:] = self.flower[b][:0:-1]
        self.set_top(b, b)
        for x in range(1, self.n_x + 1):
            self.g[b][x] = (b, x, 0)
            self.g[x][b] = (x, b, 0)
        self.flower_from[b] = [0] * (self.n + 1)
        for child in self.flower[b]:
            for x in range(1, self.n_x + 1):
                if self.g[b][x][2] == 0 or (
                    self.g[child][x][2] > 0
                    and self.delta(self.g[child][x]) < self.delta(self.g[b][x])
                ):
                    self.g[b][x] = self.g[child][x]
                    self.g[x][b] = self.g[x][child]
            for x in range(1, self.n + 1):
                if self.flower_from[child][x]:
                    self.flower_from[b][x] = child
        self.set_slack(b)

    def expand_blossom(self, b: int) -> None:
        for child in self.flower[b]:
            self.set_top(child, child)
        xr = self.flower_from[b][self.g[b][self.parent[b]][0]]
        pr = self.even_position(b, xr)
        cycle = self.flower[b]
        for i in range(0, pr, 2):
            inner, outer = cycle[i], cycle[i + 1]
            self.parent[inner] = self.g[outer][inner][0]
            self.label[inner], self.label[outer] = 1, 0
            self.slack[inner] = 0
            self.set_slack(outer)
            self.push(outer)
        self.label[xr] = 1
        self.parent[xr] = self.parent[b]
        for x in cycle[pr + 1 :]:
            self.label[x] = -1
            self.set_slack(x)
        self.top[b] = 0

    def found_tight_edge(self, e: tuple[int, int, int]) -> bool:
        """Grow, shrink or augment along a tight edge; True if augmented."""
        u, v = self.top[e[0]], self.top[e[1]]
        if self.label[v] == -1:
            self.parent[v] = e[0]
            self.label[v] = 1
            nxt = self.top[self.mate[v]]
            self.slack[v] = self.slack[nxt] = 0
            self.label[nxt] = 0
            self.push(nxt)
        elif self.label[v] == 0:
            lca = self.common_ancestor(u, v)
            if not lca:
                self.augment(u, v)
                self.augment(v, u)
                return True
            self.add_blossom(u, lca, v)
        return False

    def stage(self) -> bool:
        """Search for one augmenting path, adjusting duals as needed."""
        for x in range(len(self.label)):
            self.label[x] = -1
            self.slack[x] = 0
        self.queue.clear()
        for x in range(1, self.n_x + 1):
            if self.top[x] == x and not self.mate[x]:
                self.parent[x] = 0
                self.label[x] = 0
                self.push(x)
        if not self.queue:
            return False
        while True:
            while self.queue:
                u = self.queue.popleft()
                if self.label[self.top[u]] == 1:
                    continue
                for v in range(1, self.n + 1):
                    if self.g[u][v][2] > 0 and self.top[u] != self.top[v]:
                        if self.delta(self.g[u][v]) == 0:
                            if self.found_tight_edge(self.g[u][v]):
                                return True
                        else:
                            self.update_slack(u, self.top[v])
            if not self._adjust_duals():
                return False
            for x in range(1, self.n_x + 1):
                s = self.slack[x]
                if self.top[x] == x and s and self.top[s] != x and self.delta(self.g[s][x]) == 0:
                    if self.found_tight_edge(self.g[s][x]):
                        return True
            for b in range(self.n + 1, self.n_x + 1):
                if self.top[b] == b and self.label[b] == 1 and self.lab[b] == 0:
                    self.expand_blossom(b)

    def _adjust_duals(self) -> bool:
        step = None
        for b in range(self.n + 1, self.n_x + 1):
            if self.top[b] == b and self.label[b] == 1:
                step = self.lab[b] // 2 if step is None else min(step, self.lab[b] // 2)
        for x in range(1, self.n_x + 1):
            if self.top[x] == x and self.slack[x] and self.label[x] != 1:
                gap = self.delta(self.g[self.slack[x]][x])
                if self.label[x] == 0:
                    gap //= 2
                step = gap if step is None else min(step, gap)
        # A free vertex dual reaching zero certifies optimality.
        lowest = min(self.lab[u] for u in range(1, self.n + 1) if self.label[self.top[u]] == 0)
        if step is None or lowest <= step:
            return False
        for u in range(1, self.n + 1):
            state = self.label[self.top[u]]
            if state == 0:
                self.lab[u] -= step
            elif state == 1:
                self.lab[u] += step
        for b in range(self.n + 1, self.n_x + 1):
            if self.top[b] == b:
                if self.label[b] == 0:
                    self.lab[b] += 2 * step
                elif self.label[b] == 1:
                    self.lab[b] -= 2 * step
        return True


def max_weight_matching(n: int, weights: dict[tuple[int, int], int]) -> list[tuple[int, int]]:
    """Maximum-weight (not necessarily perfect) matching.

    Args:
        n: number of vertices, labelled ``0 .. n-1``.
        weights: positive integer weight for each undirected edge ``(i, j)``.

    Returns:
        Matched pairs ``(i, j)`` with ``i < j``.
    """
    for (i, j), w in weights.items():
        if i == j or not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"invalid edge {(i, j)}")
        if not isinstance(w, int) or w <= 0:
            raise ValueError("weights must be positive integers")
    if not weights:
        return []
    solver = _Blossom(n, weights)
    while solver.stage():
        pass
    return [(u - 1, solver.mate[u] - 1) for u in range(1, n + 1) if solver.mate[u] > u]
