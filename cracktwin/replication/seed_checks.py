"""Repeat the sharing decomposition for all three locked model seeds.
No refitting or changes to the queues. Prospective design is not implied.
"""

from pathlib import Path
import numpy as np
import sys
import hashlib
import math
import json
import gzip

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from competition import fees, pick, pool, fields, units, pair
from replay import save

result = here / "results"
result.mkdir(exist_ok=True)
remote = "--server" in sys.argv
inputs = result if remote else here / "data"
dfile = (here.parents[1] / "reports" if remote else inputs) / "price/ledger.npz"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert (
    __debug__ and sha(dfile) == "0112bbeee46d3ab68194a987e6b8e579309f58dd0b462af2de45b0994aff4b27"
)
assert (
    sha(here / "seed_plan.md") == "c79d6822360f7fbe6e618dc4decaa3b37751a815435f9efb7e69cd94940b9e69"
)
if remote:
    assert not (result / "seed_summary.csv").exists()
fn = inputs / "seed_graphs.json.gz"
assert sha(fn) == "5c5cf1c4b7a103abc8de8414b96e437b74117ede31861bc597befed3bdbe1221"
with gzip.open(fn, "rt", encoding="utf8") as fd:
    G = json.load(fd)
assert G["root"] == "66773601ea19194e9db02ea9c0aec58f4c42a194ab283d62ea6da690023ce404"
cases = {(r["source"], r["batch"]): r for r in G["records"]}
with np.load(dfile, allow_pickle=False) as raw:
    n, s, b, pl, ctrl, ledger = [
        raw[k] for k in ("n", "source", "batch", "arms", "alternatives", "sums")
    ]
plans = pl[:2].tolist()
rules = [str(a).split("Cal_")[-1] for a in ctrl[1:]]
rng = [46031, 46037, 46049]
names = plans + rules
assert len(cases) == 123 and plans == ["R51C", "FieldsOnly51"] and len(rules) == 16
book = {}
pool_rows = []
aggregate = []
best = []
details = []
err = 0.0
nshots = 0
guard = 0
for k, (src, batch) in enumerate(zip(s, b)):
    doc = cases[str(src), int(batch)]
    pages = doc["pages"]
    N = len(pages)
    assert N == n[k]
    cache = [{} for _ in pages]
    for run, seed in enumerate(rng):
        for j, nm in enumerate(names):
            path = doc["paths"][str(run) + "/" + nm]
            fee = fees(pages, path)[-1]
            chosen = pick(pages, path, 30 * N)
            assert sum(map(len, chosen)) == len(path)
            x = []
            total_ext = total_risk = 0.0
            for i, key in enumerate(chosen):
                if key not in cache[i]:
                    cache[i][key] = pool(pages[i], key)[0]
                x.append(cache[i][key])
                a = [pages[i][3][item] for item in key]
                total_ext += math.fsum(r[5] for r in a)
                total_risk += math.fsum(r[3] for r in a)
            nshots += N
            a = np.stack(x)
            D = a[:, len(fields)]
            values = [
                a[:, 0].sum() * 0.01,
                a[:, 3].sum() * 0.01,
                fee,
                total_ext,
                (a[:, len(fields) + 3] / D).sum(),
                total_risk,
            ]
            ref = (
                ledger[k, run + 1, j, 0, 0, 0, :]
                if j < 2
                else ledger[k, run + 1, 0, j - 1, 1, 0, :]
            )
            err = max(err, float(np.max(np.abs(np.array(values) - ref))))
            assert err < 1.0e-7, (src, batch, run, nm, err, values, ref)
            book[k, seed, nm] = a.mean(0)
            guard += 1
            item = dict(seed=seed, source=src, batch=batch, method=nm, n=N)
            item.update(zip(fields + units, a.mean(0)))
            pool_rows.append(item)
assert nshots == 77598 and guard == 6642
for src in dict.fromkeys(s):
    kk = np.flatnonzero(s == src)
    # Same numerical arrays for both diagnostic planners' calibrated competitors.
    base = rules[np.argmax(ledger[kk, 0, 0, 1:, 1, 0, 0].sum(axis=0))]
    for seed in rng:
        Z = {nm: np.average([book[k, seed, nm] for k in kk], axis=0, weights=n[kk]) for nm in names}
        ordinary = max(rules, key=lambda nm: Z[nm][0])
        for arm in plans:
            for which, rule in [("own", ordinary), ("ensemble", base)]:
                t = [(int(n[k]), book[k, seed, arm] - book[k, seed, rule]) for k in kk]
                rec = pair(t, arm, rule, which, str(src), "segment")
                rec["seed"] = seed
                aggregate.append(rec)
            for h, label in enumerate(fields[:6]):
                rule = max(rules, key=lambda nm: Z[nm][h])
                best.append(
                    dict(
                        source=src,
                        arm=arm,
                        seed=seed,
                        metric=label,
                        control=rule,
                        plan=Z[arm][h],
                        comparator=Z[rule][h],
                        margin=Z[arm][h] - Z[rule][h],
                    )
                )
assert len(aggregate) == 72 and len(best) == 216 and len(pool_rows) == 6642
save("seed_summary.csv", aggregate)
save("seed_best.csv", best)
save("seed_methods.csv", pool_rows)
print("Verified", guard, "paths", nshots, "scores. Max deviation", err, flush=True)
for t in aggregate:
    if t["source"] == "masonry" and t["arm"] == "FieldsOnly51":
        print(
            t["seed"],
            t["timing"],
            t["opponent"],
            [round(float(t[m]), 3) for m in fields[:4]],
            t["loss_win_U"],
            t["direct_reverse_hold_recall"],
            t["direct_reverse_recall_first"],
        )
for name in ["seed_summary.csv", "seed_best.csv", "seed_methods.csv"]:
    print(name, sha(result / name))
