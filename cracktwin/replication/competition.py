"""Separate the contribution of competition among segments from mismatch within each one.
See competition_plan.md. The planner sees none of this retrospective information.
"""

from pathlib import Path
import sys
import math
import csv
import hashlib
import gzip
import json
import io
import shutil
from collections import defaultdict
import numpy as np

here = Path(__file__).resolve().parent
station = "--station" in sys.argv
spatial = here.parent / "sensitivity_1" if station else here
if station:
    assert (
        here.name == "competition_2"
        and spatial.is_dir()
        and shutil.disk_usage(here).free > 140 * 2**30
    )
plan = here / ("PLAN.md" if station else "competition_plan.md")
assert (
    hashlib.sha256(plan.read_bytes()).hexdigest()
    == "af30c8c773d08bc0065ac5a332c92bb5b3e9385dea1a05d2dcc286b4cb3b92d2"
)
sys.path.insert(0, str(here))
from replay import maximum, save

assert __debug__
dest = here / "results"
dest.mkdir(exist_ok=True)
data = spatial / "data"
if station:
    assert not (dest / "competition_summary.csv").exists()
fields = "O local shared U recall_first recall_local local_loss competition_loss recall_loss reverse_local reverse_competition reverse_recall average_local average_competition average_recall".split()
units = "D L H G T Y B local_px competition_px recall_px conflict multi_hit".split()


def effects(D, L, H, G, T, Y, B):
    def f(h, g):
        return 200 * h * g / (h * D + L * g) if h * D + L * g > 0.0 else 0.0

    O, A, C, U, R, Q = f(H, G), f(B, G), f(T, G), f(T, T), f(H, T), f(B, T)
    local = A - C
    v = [O - A, local, C - U]
    w = [R - Q, Q - U, O - R]
    assert min(*v, *w) > -1.0e-6 and abs(U - 200 * T / (D + L)) < 1.0e-6
    assert abs(sum(v) - O + U) < 1e-7 and abs(sum(w) - O + U) < 1e-7
    assert -1e-7 <= B - T <= Y - G + 1e-7 and -1e-7 <= H - B and -1e-7 <= G - T
    return np.array(
        [
            O,
            A,
            C,
            U,
            R,
            Q,
            *v,
            *w,
            *[(x + y) * 0.5 for x, y in zip(v, w)],
            D,
            L,
            H,
            G,
            T,
            Y,
            B,
            H - B,
            B - T,
            G - T,
            int(B > T + 1.0e-7),
            int(Y > G + 1.0e-7),
        ],
        dtype="f8",
    )


def cap(h, columns):
    g = [0.0] * len(h)
    for rowset, w in columns.items():
        for k in rowset:
            g[k] += w
    b = [min(t, q) for t, q in zip(h, g)]
    W = set()
    T = maximum(b, columns, W)
    need = math.fsum(b[i] for i in W)
    available = math.fsum(val for indices, val in columns.items() if not W.isdisjoint(indices))
    B = math.fsum(b)
    assert abs(need - available - (B - T)) < 1.0e-7
    assert abs(T - maximum(h, columns)) < 1.0e-7
    return B, T, W, need, available, b


def check():
    rand = np.random.default_rng(179421)
    for n in range(1, 10):
        for _ in range(20):
            h = list(rand.random(n) * 8)
            c = defaultdict(float)
            for t in range(11):
                ix = tuple(np.flatnonzero(rand.random(n) > 0.67))
                if ix:
                    c[ix] += 8 * rand.random()
            B, T, W, g, r, b = cap(h, c)
            assert all(x <= y for x, y in zip(b, h))
            best = 0.0
            for i in range(1 << n):
                s = {k for k in range(n) if i & (1 << k)}
                best = max(
                    best,
                    sum(b[k] for k in s)
                    - sum(a for tags, a in c.items() if not s.isdisjoint(tags)),
                )
            assert abs(best - (B - T)) < 1.0e-7
    b, t, *_ = cap([9.0, 1.0], {(0,): 3.0, (1,): 7.0})
    assert b == t == 4.0
    b, t, *_ = cap([9.0, 7.0], {(0, 1): 10.0})
    assert b == 16.0 and t == 10.0
    print("180 exhaustive deficiency checks passed.", flush=True)


def pool(page, key):
    number, D, _, rows, edges = page
    lookup = {q: i for i, q in enumerate(key)}
    col = defaultdict(float)
    for val, indices in edges:
        a = tuple(lookup[k] for k in indices if k in lookup)
        if a:
            col[a] += val
    L = math.fsum(rows[v][2] for v in key)
    h = [rows[v][4] for v in key]
    H = math.fsum(h)
    G = math.fsum(col.values())
    Y = math.fsum(len(I) * v for I, v in col.items())
    B, T, W, need, avail, _ = cap(h, col)
    a = effects(D, L, H, G, T, Y, B)
    return a, (" ".join(map(str, sorted(key[k] for k in W))), need, avail)


def fees(pgs, route):
    t = [0.0]
    prior = None
    for i, k, dx in route:
        _, slot, l, *_ = pgs[i][3][k]
        move = 0.0 if prior is None else 0.70 if prior != (i, slot) else 0.25 * min(1.0, dx / 224.0)
        t.append(t[-1] + (1.0 + l / 20.0 + min(0.5, 2.5 / max(1.0, l)) + move))
        prior = (i, slot)
    return np.asarray(t)


def pick(pgs, route, lim):
    f = fees(pgs, route)
    chosen = [[] for _ in pgs]
    for (i, j, d), u in zip(route, f[1:]):
        if u > lim + 1.0e-9:
            break
        chosen[i].append(j)
    return [tuple(sorted(z)) for z in chosen]


def aggregate(rows):
    return np.average([r[1] for r in rows], axis=0, weights=[r[0] for r in rows])


def pair(items, planner, bench, scenario, tag, kind):
    M = np.array([x[1] for x in items])
    n = sum(q[0] for q in items)
    av = aggregate(items)
    z = dict(
        source=tag,
        arm=planner,
        opponent=bench,
        graph=kind,
        timing=scenario,
        photos=n,
        batches=len(items),
    )
    z.update(zip(fields + units, av))
    for idx, name in enumerate(fields[:6]):
        z["loss_win_" + name] = int(np.count_nonzero((M[:, 0] < -1.0e-7) & (M[:, idx] > 1.0e-7)))
        z["win_loss_" + name] = int(np.count_nonzero((M[:, 0] > 1.0e-7) & (M[:, idx] < -1.0e-7)))
        z["wins_" + name] = int(np.count_nonzero(M[:, idx] > 1.0e-7))
    for idx, name in [(1, "hold_recall"), (5, "recall_first")]:
        z["direct_reverse_" + name] = int(
            np.count_nonzero((M[:, idx] < -1e-7) & (M[:, idx + 1 if idx == 1 else 3] > 1.0e-7))
        )
    return z


def main():
    check()
    fn = data / "contact_graphs.json.gz"
    assert (
        hashlib.sha256(fn.read_bytes()).hexdigest()
        == "a65c57f47758a81efdefe39c4d763b5495a283d5698a572514ee696487d2ebc1"
    )
    with gzip.open(fn, "rt", encoding="utf-8") as stream:
        records = json.load(stream)["records"]
    if station:
        loc = dest / "isolated.npz"
        pointdir = spatial / "results"
    else:
        loc = data / "isolated.npz"
        pointdir = data
    with np.load(loc, allow_pickle=False) as z:
        offset, solo = z["offset"], z["caps"]
    assert len(solo) == 53914 and offset.shape == (1438,)
    with gzip.open(pointdir / "point_scores.csv.gz", "rt", encoding="utf-8") as fp:
        point = {
            (int(t["image"]), t["method"]): [float(t[a]) for a in ("Tpoint", "O", "V")]
            for t in csv.DictReader(fp)
            if t["radius"] == "2"
        }
    assert len(point) == 25866
    plans = ["FieldsOnly51", "R51C"]
    rules = sorted(x.split("/")[1] for x in records[0]["paths"] if x.startswith("sharedA/"))
    assert len(rules) == 16
    names = plans + rules
    part = lambda nm: nm + "/plan" if nm in plans else "sharedA/" + nm
    board = {}
    prices = {}
    log = io.StringIO()
    w = csv.writer(log, lineterminator="\n")
    w.writerow(
        [
            "source",
            "batch",
            "image",
            "method",
            "witnessRows",
            "witnessSupply",
            "witnessCapacity",
            "T_point",
            "B_point",
            *fields,
            *units,
        ]
    )
    groups = defaultdict(list)
    for doc in records:
        source, b, pages, paths = [doc[u] for u in ("source", "batch", "pages", "paths")]
        groups[source].append(doc)
        n = len(pages)
        cache = [{} for _ in pages]
        for nm in names:
            path = paths[part(nm)]
            prices[source, b, nm] = fees(pages, path)[-1]
            keys = pick(pages, path, n * 30.0)
            pc = []
            sc = []
            for ix, (page, key) in enumerate(zip(pages, keys)):
                num = page[0]
                if key not in cache[ix]:
                    cache[ix][key] = pool(page, key)
                v, wit = cache[ix][key]
                D, L, H, G, T, Y, B = v[len(fields) : len(fields) + 7]
                Pt, O, V = point[num, nm]
                Bt = math.fsum(solo[offset[num - 1] + i] for i in key)
                a = effects(D, L, H, G, Pt, Y, Bt)
                assert (
                    abs(a[0] - 100 * O) < 1e-6
                    and abs(a[3] - 100 * V) < 1e-6
                    and Bt <= B + 1e-7
                    and Pt <= T + 1e-7
                )
                assert abs(v[0] - a[0]) < 1.0e-8
                pc.append(a)
                sc.append(v)
                w.writerow([source, b, num, nm, *wit, Pt, Bt, *v])
            board[source, b, nm, "segment"] = np.mean(sc, axis=0)
            board[source, b, nm, "point"] = np.mean(pc, axis=0)
    methods = []
    summary = []
    best = []
    batches = []
    for source, docs in groups.items():

        def mean(nm, t):
            return aggregate([(len(d["pages"]), board[source, d["batch"], nm, t]) for d in docs])

        base = max(rules, key=lambda nm: mean(nm, "segment")[0])
        for kind in ["segment", "point"]:
            for nm in names:
                z = dict(source=source, graph=kind, method=nm)
                z.update(zip(fields + units, mean(nm, kind)))
                methods.append(z)
            for planner in plans:
                m = mean(planner, kind)
                for ix, measure in enumerate(fields[:6]):
                    pickrule = max(rules, key=lambda nm: mean(nm, kind)[ix])
                    v = mean(pickrule, kind)[ix]
                    best.append(
                        dict(
                            source=source,
                            graph=kind,
                            arm=planner,
                            metric=measure,
                            planner=m[ix],
                            best_rule=pickrule,
                            best=v,
                            margin=m[ix] - v,
                        )
                    )
                for timing in ["full", "earlier"] if kind == "segment" else ["full"]:
                    choices = []
                    for doc in docs:
                        b, pgs, paths = [doc[u] for u in ("batch", "pages", "paths")]
                        if timing == "full":
                            d = board[source, b, planner, kind] - board[source, b, base, kind]
                        else:
                            lim = min(prices[source, b, planner], prices[source, b, base])

                            def clip(nm):
                                keys = pick(pgs, paths[part(nm)], lim)
                                return np.mean(
                                    [pool(page, key)[0] for page, key in zip(pgs, keys)], axis=0
                                )

                            d = clip(planner) - clip(base)
                        choices.append((len(pgs), d))
                        info = dict(
                            source=source,
                            batch=b,
                            n=len(pgs),
                            arm=planner,
                            opponent=base,
                            timing=timing,
                            graph=kind,
                        )
                        info.update(zip(fields + units, d))
                        batches.append(info)
                    summary.append(pair(choices, planner, base, timing, source, kind))
        print("Scored", source, len(docs), flush=True)
    assert len(summary) == 36 and len(best) == 144 and len(batches) == 738 and len(methods) == 216
    save("competition_summary.csv", summary)
    save("competition_best.csv", best)
    save("competition_batches.csv", batches)
    save("competition_methods.csv", methods)
    data0 = gzip.compress(log.getvalue().encode(), compresslevel=6, mtime=0)
    (dest / "competition_photos.csv.gz").write_bytes(data0)
    for t in summary:
        if t["arm"] == "FieldsOnly51" and t["source"] in ("masonry", "bfdd"):
            print(
                t["source"],
                t["timing"],
                t["graph"],
                [round(t[q], 5) for q in fields[:6]],
                t["loss_win_local"],
                t["loss_win_shared"],
                t["direct_reverse_hold_recall"],
                t["direct_reverse_recall_first"],
            )
    for pth in sorted(dest.glob("competition_*")):
        print(pth.name, hashlib.sha256(pth.read_bytes()).hexdigest(), pth.stat().st_size)


if __name__ == "__main__":
    main()
