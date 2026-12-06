"""Minimum-cost maximum-flow (successive shortest augmenting paths, Bellman-Ford), float costs.

Used by M5 (A2's MCMF heuristic). Generic graph code, no physics. Edges have integer capacity and real cost;
negative-cost cycles cannot occur in the bipartite graphs built by M5 (all costs on forward edges are >= 0 after
residual updates are tracked by Bellman-Ford). Complexity O(F · V · E) with F = number of tasks: small per slot.
"""
from __future__ import annotations

INF = float("inf")


class MinCostFlow:
    def __init__(self, n_nodes):
        self.n = n_nodes
        self.g = [[] for _ in range(n_nodes)]      # adjacency: list of edge indices
        self.to, self.cap, self.cost = [], [], []
        self._orig = {}                            # edge index -> original capacity

    def add_edge(self, u, v, cap, cost):
        """Add u -> v; returns the edge index (its flow is read with flow(e))."""
        e = len(self.to)
        self.to += [v, u]
        self.cap += [cap, 0]
        self.cost += [float(cost), -float(cost)]
        self.g[u].append(e)
        self.g[v].append(e + 1)
        self._orig[e] = cap
        return e

    def flow(self, e):
        return self._orig[e] - self.cap[e]

    def run(self, s, t, eps=1e-12):
        """Push as much flow as possible from s to t at minimum total cost. Returns (flow, cost)."""
        total_f, total_c = 0, 0.0
        while True:
            dist = [INF] * self.n
            prev = [-1] * self.n
            dist[s] = 0.0
            for _ in range(self.n - 1):                 # Bellman-Ford
                changed = False
                for u in range(self.n):
                    if dist[u] == INF:
                        continue
                    for e in self.g[u]:
                        if self.cap[e] > 0 and dist[u] + self.cost[e] < dist[self.to[e]] - eps:
                            dist[self.to[e]] = dist[u] + self.cost[e]
                            prev[self.to[e]] = e
                            changed = True
                if not changed:
                    break
            if dist[t] == INF:
                return total_f, total_c
            f, v = INF, t                                # bottleneck
            while v != s:
                e = prev[v]
                f = min(f, self.cap[e])
                v = self.to[e ^ 1]
            v = t
            while v != s:
                e = prev[v]
                self.cap[e] -= f
                self.cap[e ^ 1] += f
                v = self.to[e ^ 1]
            total_f += f
            total_c += f * dist[t]
