"""Single-credit assignment of submitted traces to finite reference capacity."""

import math
from collections import deque

EPS = 1e-12


def maximum(caps, columns, witness=None):
    """Dinic flow with a cut certificate. Columns map tuple of row indices to capacity."""
    if not caps or not columns:
        return 0.0
    if witness is None and all(len(k) == 1 for k in columns):
        return math.fsum(min(caps[k[0]], c) for k, c in columns.items())
    n = len(caps)
    sink = n + len(columns) + 1
    adj = [[] for _ in range(sink + 1)]

    def edge(a, b, c):
        adj[a].append([b, c, len(adj[b])])
        adj[b].append([a, 0.0, len(adj[a]) - 1])

    inf = 1.0 + math.fsum(caps)
    for k, c in enumerate(caps, 1):
        edge(0, k, c)
    for j, (inds, val) in enumerate(columns.items(), n + 1):
        edge(j, sink, val)
        for i in inds:
            edge(i + 1, j, inf)
    total = 0.0
    while True:
        levels = [-1] * (sink + 1)
        levels[0] = 0
        todo = deque([0])
        while todo:
            a = todo.popleft()
            for b, c, _ in adj[a]:
                if c > EPS and levels[b] < 0:
                    levels[b] = levels[a] + 1
                    todo.append(b)
        if levels[sink] < 0:
            # For source-side rows S, all adjacent columns must be on the source side.
            S = {i for i in range(n) if levels[i + 1] >= 0}
            cut = math.fsum(x for i, x in enumerate(caps) if i not in S)
            cut += math.fsum(x for e, x in columns.items() if not S.isdisjoint(e))
            assert abs(cut - total) < 1.0e-7
            if witness is not None:
                witness.update(S)
            return total
        it = [0] * (sink + 1)

        def push(a, ahead):
            if a == sink:
                return ahead
            while it[a] < len(adj[a]):
                arc = adj[a][it[a]]
                b, c, k = arc
                if c > EPS and levels[b] == levels[a] + 1:
                    amount = push(b, min(ahead, c))
                    if amount > EPS:
                        arc[1] -= amount
                        adj[b][k][1] += amount
                        return amount
                it[a] += 1
            return 0.0

        while True:
            inc = push(0, inf)
            if inc <= EPS:
                break
            total += inc
