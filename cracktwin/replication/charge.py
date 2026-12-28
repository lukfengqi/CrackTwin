"""Sensitivity of the paired early stop to price proxies, with all lists fixed."""

from pathlib import Path
from collections import defaultdict
import sys
import math
import hashlib
import csv
import json
import gzip
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
from replay import save, replay, upto

out = root / "results"
station = "--server" in sys.argv
data = root.parent / "sensitivity_1/data" if station else root / "data"
price = root.parents[1] / "reports" if station else data
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
assert (
    __debug__
    and sha(root / "charge_plan.md")
    == "11c15244c0f27a40a8836418e6537eca638d7f33ecab020777954795468789f3"
)
if station:
    assert not (out / "charge_summary.csv").exists()
assert (
    sha(data / "contact_graphs.json.gz")
    == "a65c57f47758a81efdefe39c4d763b5495a283d5698a572514ee696487d2ebc1"
)
assert (
    sha(price / "price/ledger.npz")
    == "0112bbeee46d3ab68194a987e6b8e579309f58dd0b462af2de45b0994aff4b27"
)
with (out / "competition_best.csv").open("r", encoding="utf-8-sig", newline="") as fp:
    winners = {
        (r["source"], r["arm"], r["metric"]): r["best_rule"]
        for r in csv.DictReader(fp)
        if r["graph"] == "segment" and r["metric"] in ("O", "U")
    }
assert len(winners) == 24
with np.load(price / "price/ledger.npz", allow_pickle=False) as z:
    sizes, tags, batches, plans, names, v = [
        z[k] for k in ("n", "source", "batch", "arms", "alternatives", "sums")
    ]
rules = [str(v0).split("Cal_")[-1] for v0 in names[1:]]
index = {(str(s), int(b)): k for k, (s, b) in enumerate(zip(tags, batches))}


def meters(trace):
    x, t, _ = trace
    l = np.diff(t[:, 7])
    core = 1.0 + l / 20.0 + np.minimum(0.5, 2.5 / np.maximum(1.0, l))
    transition = np.diff(x) - core
    assert np.all(l > 0) and np.all(transition >= -1e-7) and np.all(transition <= 0.7000001)
    cum = lambda a: np.r_[0.0, a.cumsum()]
    return dict(
        registered=x,
        no_transition=cum(core),
        double_transition=cum(core + 2.0 * transition),
        actions=np.arange(len(x), dtype=float),
        length=cum(l),
    )


def compare(a, b, clock, n):
    f = a[0][clock]
    g = b[0][clock]
    cap = min(f[-1], g[-1])
    assert cap > 0
    q = np.unique(np.r_[f[f < cap], g[g < cap], cap])
    fraction = np.diff(q) / cap
    A = upto((f, a[1]), q)
    B = upto((g, b[1]), q)
    i = np.searchsorted(f, cap + 1e-9, "right") - 1
    j = np.searchsorted(g, cap + 1e-9, "right") - 1
    diff = (A - B) * 100 / n
    assert (
        abs(fraction.sum() - 1.0) < 1.0e-9
        and abs(A[-1, 12] - i) < 1.0e-7
        and abs(B[-1, 12] - j) < 1.0e-7
    )
    x, y = diff[:, :2].T
    rev = (x < -1.0e-8) & (y > 1.0e-8)
    inv = (x > 1.0e-8) & (y < -1.0e-8)
    return (
        dict(
            early_limit=cap / n,
            first_fee=f[i] / n,
            second_fee=g[j] / n,
            abs_gap=abs(f[i] - g[j]) / n,
            O=x[-1],
            U=y[-1],
            first_L=A[-1, 7] / n,
            second_L=B[-1, 7] / n,
            first_T=A[-1, 10] / n,
            second_T=B[-1, 10] / n,
            first_actions=i / n,
            second_actions=j / n,
            area_lose_win=100 * fraction[rev[:-1]].sum(),
            area_win_lose=100 * fraction[inv[:-1]].sum(),
            first_ended=int(f[-1] < g[-1] - 1.0e-8),
            lose_win=int(rev[-1]),
            win_lose=int(inv[-1]),
        ),
        A[-1],
        B[-1],
    )


with gzip.open(data / "contact_graphs.json.gz", "rt", encoding="utf8") as f:
    docs = json.load(f)["records"]
rows = []
parts = defaultdict(list)
maxerr = 0
for d in docs:
    s, b, pages, paths = [d[k] for k in ("source", "batch", "pages", "paths")]
    k = index[s, b]
    n = len(pages)
    tab = {}
    cache = [{} for _ in pages]

    def trajectory(key):
        if key not in tab:
            z = replay(pages, paths[key], cache)
            tab[key] = (meters(z), z[1])
        return tab[key]

    for p in ("FieldsOnly51", "R51C"):
        for m in ("O", "U"):
            op = winners[s, p, m]
            a = trajectory(p + "/plan")
            q = trajectory("sharedA/" + op)
            for clock in a[0]:
                res, A, B = compare(a, q, clock, n)
                rows.append(
                    dict(
                        source=s, batch=b, photos=n, arm=p, control=op, leader=m, clock=clock, **res
                    )
                )
                parts[s, p, op, m, clock].append((n, res))
                if clock == "registered":
                    exp = v[k, 0, plans.tolist().index(p), rules.index(op) + 1, :, 1, :]
                    test = np.stack([A, B])[:, [0, 1, 2, 3, 4, 5]]
                    maxerr = max(maxerr, float(abs(test - exp).max()))
                    assert maxerr < 1.0e-7
output = []
for (s, p, op, m, clock), lines in parts.items():
    n = sum(k for k, _ in lines)
    info = dict(source=s, arm=p, control=op, leader=m, clock=clock, photos=n, batches=len(lines))
    for k in lines[0][1]:
        if k in ("lose_win", "win_lose", "first_ended"):
            info[k] = sum(r[k] for _, r in lines)
        else:
            info[k] = math.fsum(size * r[k] for size, r in lines) / n
    output.append(info)
    if s == "masonry" and p == "FieldsOnly51" and m == "O":
        print(
            clock,
            info["lose_win"],
            info["win_lose"],
            [
                round(info[k], 5)
                for k in (
                    "O",
                    "U",
                    "area_lose_win",
                    "first_actions",
                    "second_actions",
                    "first_T",
                    "second_T",
                )
            ],
        )
assert len(output) == 120 and len(rows) == 2460
print("maximum absolute deviation from original ledger", maxerr)
for name, tab in [("charge_summary.csv", output), ("charge_batches.csv", rows)]:
    save(name, tab)
    print(name, sha(out / name))
