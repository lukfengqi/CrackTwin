"""Evaluate ordered polyline proposals with a fixed, already prepared 2-D reference.
Usage: python tools/score_queue.py demo_data/toy_queue.json --prefixes
No source-specific model, private photographs, or human time conversion.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from itertools import product

if __package__:
    from .flow import maximum
else:
    from flow import maximum


def check(cond, text):
    if not cond:
        raise ValueError(text)


def number(x, tag):
    check(type(x) in (int, float) and math.isfinite(x), tag + " must be finite")
    return float(x)


def point(p):
    check(isinstance(p, list) and len(p) == 2, "expected [x,y]")
    return (number(p[0], "x"), number(p[1], "y"))


def samples(v):
    a = v["points"]
    check(isinstance(a, list) and len(a) >= 2, "a polyline needs at least two points")
    a = [point(p) for p in a]
    for u, w in zip(a, a[1:]):
        length = math.dist(u, w)
        check(length > 1.0e-9, "degenerate edge")
        n = max(1, math.ceil(length / 0.5))
        for i in range(n):
            f = (i + 0.5) / n
            yield u[0] + f * (w[0] - u[0]), u[1] + f * (w[1] - u[1]), length / n


def space(v):
    a = v["window"]
    check(type(a) == int and 0 <= a < 4, "window must be 0..3")
    return a


class Photo:
    def __init__(self, ref, radius):
        self.r = number(radius, "radius")
        check(self.r > 1.0e-7, "radius too small")
        self.W = []
        self.grid = defaultdict(list)
        edges = set()
        for v in ref:
            w = space(v)
            for u, t in zip(v["points"], v["points"][1:]):
                key = (w, tuple(sorted((point(u), point(t)))))
                check(key not in edges, "repeated reference edge in one window")
                edges.add(key)
            for x, y, z in samples(v):
                self.grid[self.box(w, x, y)].append((x, y, len(self.W)))
                self.W.append(z)
        self.D = math.fsum(self.W)
        check(self.D > 0, "positive reference length required per photograph")
        self.H = []
        self.L = []
        self.ids = []
        self.seen = set()
        self.col = defaultdict(list)
        self.cost = 0.0
        self.risk = 0.0

    def box(self, w, x, y):
        return w, math.floor(x / self.r), math.floor(y / self.r)

    def add(self, v):
        w = space(v)
        key = v["group"]
        check(
            type(key) in (str, int) and key not in self.seen, "invalid or repeated exclusion group"
        )
        self.seen.add(key)
        risk = number(v["risk"], "risk")
        check(risk >= 0 and self.risk + risk <= 100.0 + 1.0e-7, "predicted risk outside limits")
        self.risk += risk
        a = []
        h = []
        links = set()
        for x, y, l in samples(v):
            a.append(l)
            _, u, t = self.box(w, x, y)
            hit = False
            for dx, dy in product((-1, 0, 1), repeat=2):
                for xx, yy, j in self.grid.get((w, u + dx, t + dy), ()):
                    if (x - xx) ** 2 + (y - yy) ** 2 < (self.r - 1.0e-7) ** 2:
                        links.add(j)
                        hit = True
            if hit:
                h.append(l)
        for j in sorted(links):
            self.col[j].append(len(self.H))
        self.L.append(math.fsum(a))
        self.H.append(math.fsum(h))
        self.ids.append(v["id"])
        return self.L[-1]

    def measure(self):
        C = defaultdict(float)
        for i, idx in self.col.items():
            C[tuple(idx)] += self.W[i]
        h = self.H
        g = [0.0] * len(h)
        for ids, weight in C.items():
            for i in ids:
                g[i] += weight
        b = [min(x, y) for x, y in zip(h, g)]
        S = set()
        T = maximum(b, C, S)
        D = self.D
        L = math.fsum(self.L)
        H = math.fsum(h)
        G = math.fsum(C.values())
        Y = math.fsum(g)
        J = math.fsum(b)
        target = math.fsum(b[i] for i in S)
        mass = math.fsum(v for k, v in C.items() if not S.isdisjoint(k))
        assert abs(J - T - target + mass) < 1.0e-7 and -1.0e-7 <= J - T <= Y - G + 1.0e-7

        def F(a, z):
            return 2 * a * z / (a * D + z * L) if a * D + z * L > 0 else 0.0

        return dict(
            D=D,
            L=L,
            H=H,
            G=G,
            Y=Y,
            J=J,
            T=T,
            O=F(H, G),
            M=2 * min(H, G) / (D + L),
            alone=F(J, G),
            shared=F(T, G),
            U=2 * T / (D + L),
            competition=max(0.0, J - T),
            recall=G / D,
            cost=self.cost,
            risk=self.risk,
            cut=dict(actions=[self.ids[i] for i in sorted(S)], supply=target, capacity=mass),
        )


def evaluate(inp, name, cap=30.0, radius=2.0, prefixes=False):
    """Score the longest affordable prefix of one named queue.

    cap is a charge per photograph, pooled over the batch. Scores are fractions.
    The complete ordered queue is validated even when returning an early stop.
    """
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled.")
    price = number(cap, "allowance")
    check(0 <= price <= 30, "use an allowance in [0,30] per photo")
    pages = {k: Photo(r, radius) for k, r in inp["references"].items()}
    n = len(pages)
    check(n > 0, "empty workload")
    route = inp["queues"][name]
    check(isinstance(route, list), "expected an ordered list of proposals")
    spent = 0.0
    prior = None
    seen = set()
    snap = {k: q.measure() for k, q in pages.items()}
    trace = []

    def means():
        return {
            t: math.fsum(q[t] for q in snap.values()) / n
            for t in (
                "O",
                "M",
                "alone",
                "shared",
                "U",
                "recall",
                "L",
                "T",
                "competition",
                "cost",
                "risk",
            )
        }

    def commit(t):
        return dict(accepted=t, spent=spent, mean=means(), photographs=snap.copy())

    result = commit(0)
    if prefixes:
        trace.append(dict(accepted=0, spent=0, mean=result["mean"]))
    for t, a in enumerate(route, 1):
        i = a["photo"]
        key = a["id"]
        check(type(key) in (str, int) and key not in seen, "duplicate action ID")
        check(i in pages, "unknown photograph")
        seen.add(key)
        w = space(a)
        p = point(a["center"])
        z = pages[i]
        l = z.add(a)
        c = 1 + l / 20 + min(0.5, 2.5 / max(1.0, l))
        if prior is not None:
            j, v, prev = prior
            c += 0.7 if (j, v) != (i, w) else 0.25 * min(1.0, math.dist(p, prev) / 224)
        z.cost += c
        spent += c
        check(
            z.cost <= 60.0 + 1.0e-7 and spent <= 30 * n + 1.0e-7,
            "queue exceeds terminal charge ceiling",
        )
        prior = i, w, p
        if spent > price * n + 1.0e-9:
            continue
        snap[i] = z.measure()
        result = commit(t)
        if prefixes:
            trace.append(dict(accepted=t, action=key, spent=spent, mean=result["mean"]))
    if prefixes:
        result["trace"] = trace
    result.update(offered=price * n, radius=radius, queue=name, images=n)
    return result


def unique_pairs(pairs):
    a = {}
    for k, v in pairs:
        check(k not in a, "repeated JSON key: " + k)
        a[k] = v
    return a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--allowance", type=float, default=30.0, help="Budget per photograph (0..30)"
    )
    parser.add_argument("--radius", type=float, default=2.0)
    parser.add_argument("--prefixes", action="store_true", help="Include every affordable prefix")
    args = parser.parse_args()
    src = json.loads(args.source.read_text("utf-8-sig"), object_pairs_hook=unique_pairs)
    check(bool(src["queues"]), "at least one queue is required")
    print(
        json.dumps(
            {
                k: evaluate(src, k, args.allowance, args.radius, args.prefixes)
                for k in src["queues"]
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
