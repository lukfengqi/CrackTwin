"""Retrospective comparison of every pair of ordinary policies; no planner.
See pairs_plan.md. Raw margins are first minus second in percentage points.
"""

from pathlib import Path
import sys
import csv
import gzip
import itertools
import hashlib
import json
from collections import defaultdict
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
from competition import pool, fees, fields, units
from replay import save

remote = "--server" in sys.argv
out = root / "results"
data = root / "data"
here = out if remote else data
graphs = root.parent / "sensitivity_1/data" if remote else data
price = root.parents[1] / "reports" if remote else data
sha = lambda q: hashlib.sha256(q.read_bytes()).hexdigest()
assert (
    __debug__
    and sha(root / "pairs_plan.md")
    == "cdd37bc58511e809495325e7958084edfd060d4849cb34449d7222454d3c09e3"
)
if remote:
    assert not (out / "rules_pairs.csv").exists()
assert (
    sha(here / "seed_graphs.json.gz")
    == "5c5cf1c4b7a103abc8de8414b96e437b74117ede31861bc597befed3bdbe1221"
)
assert (
    sha(graphs / "contact_graphs.json.gz")
    == "a65c57f47758a81efdefe39c4d763b5495a283d5698a572514ee696487d2ebc1"
)
with np.load(price / "price/ledger.npz", allow_pickle=False) as v:
    sizes, tags, batches, labels, ledger = [
        v[k] for k in ("n", "source", "batch", "alternatives", "sums")
    ]
rules = [str(a).split("Cal_")[-1] for a in labels[1:]]
taglist = list(dict.fromkeys(map(str, tags)))
pairs = list(itertools.combinations(sorted(rules), 2))
assert len(pairs) == 120
# No separate significance tests across the 120 interdependent comparisons.
seeds = ["ensemble", "46031", "46037", "46049"]
keys = fields[:4] + ["L", "T", "competition_px", "G"]
indices = [(fields + units).index(k) for k in keys]


def read(p):
    with gzip.open(p, "rt", encoding="utf8") as f:
        return {(x["source"], x["batch"]): x for x in json.load(f)["records"]}


def sign(x, eps=1.0e-7):
    return 1 if x > eps else -1 if x < -eps else 0


def assess(x):
    a, b, c, d = x[:4]
    return dict(
        reverse=int(sign(a) * sign(d) < 0),
        tie=int(sign(a) * sign(d) == 0),
        share_flip=int(sign(b) * sign(c) < 0),
        before_match=int(sign(a) == sign(b) != 0),
        large_flip=int(sign(a) * sign(d) < 0 and min(abs(a), abs(d)) >= 1.0),
    )


def vector(x):
    return dict(zip(keys + ["charge"], x))


def features(pgs, seq, n, cache):
    per = [[] for _ in pgs]
    for i, j, _ in seq[:n]:
        per[i].append(j)
    s = np.zeros(len(keys))
    for i, items in enumerate(per):
        if not items:
            continue
        o = tuple(sorted(items))
        if o not in cache[i]:
            cache[i][o] = pool(pgs[i], o)[0][indices]
        s += cache[i][o]
    return s


def results_for(d, f, kind, part, seed, a, b):
    r = dict(source=d, graph=kind, stop=part, seed=seed, first=a, second=b)
    r.update(vector(f))
    r.update(assess(f))
    return r


rows = []
trim = []
summaries = []
seen = set()
# Compare full-cap totals to a second source, separately from the per-action calculation.
with (out / "competition_methods.csv").open("r", encoding="utf-8-sig", newline="") as fp:
    methods = {
        (r["source"], r["graph"], r["method"]): np.array([float(r[k]) for k in keys])
        for r in csv.DictReader(fp)
    }
assert len(methods) == 216


def summary(source, group, stage, seed, items):
    assert len(items) == 120
    R = sum(q["reverse"] for q in items)
    C = sum(q["share_flip"] for q in items)
    common = sum(q["reverse"] * q["share_flip"] for q in items)
    same = sum(q["before_match"] * q["reverse"] * q["share_flip"] for q in items)
    return dict(
        source=source,
        graph=group,
        stop=stage,
        seed=seed,
        pairs=len(items),
        reverse=R,
        share_flip=C,
        intersection=common,
        consistent_step=same,
        large_flip=sum(q["large_flip"] for q in items),
        ties=sum(q["tie"] for q in items),
    )


maxerr = 0.0
num = 0
for run, seed in enumerate(seeds):
    if run == 0:
        docs = read(graphs / "contact_graphs.json.gz")
    elif run == 1:
        docs = read(here / "seed_graphs.json.gz")
    assert len(docs) == 123
    for tag in taglist:
        kk = np.flatnonzero(tags == tag)
        size = int(sum(sizes[kk]))
        tot = defaultdict(lambda: np.zeros(len(keys) + 1))
        nested = defaultdict(int)
        prefix = defaultdict(int)
        sets = defaultdict(int)
        for k in kk:
            doc = docs[tag, int(batches[k])]
            pgs = doc["pages"]
            N = len(pgs)
            assert N == sizes[k]
            paths = {
                nm: doc["paths"][("sharedA/" if run == 0 else str(run - 1) + "/") + nm]
                for nm in rules
            }
            spent = {r: fees(pgs, v) for r, v in paths.items()}
            cache = [{} for _ in pgs]
            capcache = {}

            def score(r, cap):
                f = spent[r]
                n = int(np.searchsorted(f, cap + 1.0e-9, side="right")) - 1
                assert n >= 0
                if (r, n) not in capcache:
                    capcache[r, n] = np.r_[features(pgs, paths[r], n, cache), f[n]]
                return capcache[r, n]

            for j, r in enumerate(rules):
                s = score(r, 30 * N)
                assert len(paths[r]) + 1 == len(spent[r]) and abs(spent[r][-1] - s[-1]) < 1.0e-7
                ref = ledger[k, run, 0, j + 1, 1, 0, :]
                err = max(abs(s[0] - 100 * ref[0]), abs(s[3] - 100 * ref[1]), abs(s[-1] - ref[2]))
                maxerr = max(maxerr, float(err))
                assert err < 1.0e-6, (tag, r, seed, k, err)
                tot["full", r] += s
                num += 1
                if r.startswith("Stopped"):
                    raw = r[len("Stopped") :]
                    S = [(i, t) for i, t, _ in paths[r]]
                    B = [(i, t) for i, t, _ in paths[raw]]
                    nested[raw] += int(set(S) <= set(B))
                    prefix[raw] += int(S == B[: len(S)])
                    sets[raw] += int(set(S) == set(B))
            for a, b in pairs:
                lim = min(spent[a][-1], spent[b][-1])
                tot["earlier", a, b] += score(a, lim) - score(b, lim)
        if not run:
            for r in rules:
                assert (
                    np.max(np.abs(tot["full", r][:-1] / size - methods[tag, "segment", r])) < 1.0e-6
                )
        for graph, stage in [("segment", "full"), ("segment", "earlier")] + (
            [("point", "full")] if run == 0 else []
        ):
            bucket = []
            for a, b in pairs:
                v = (
                    (tot["full", a] - tot["full", b]) / size
                    if stage == "full"
                    else tot["earlier", a, b] / size
                )
                if graph == "point":
                    v = np.r_[methods[tag, graph, a] - methods[tag, graph, b], v[-1]]
                t = results_for(tag, v, graph, stage, seed, a, b)
                rows.append(t)
                bucket.append(t)
                if a.startswith("Stopped") ^ b.startswith("Stopped"):
                    raw, stop = (a, b) if b.startswith("Stopped") else (b, a)
                    if stop == "Stopped" + raw:
                        q = results_for(tag, v if a == stop else -v, graph, stage, seed, stop, raw)
                        q.update(
                            batches=len(kk),
                            subset=nested[raw],
                            same_set=sets[raw],
                            literal_prefix=prefix[raw],
                        )
                        trim.append(q)
            summaries.append(summary(tag, graph, stage, seed, bucket))
    print("Checked", seed, num, "paths", flush=True)
assert num == 7872 and len(rows) == 6480 and len(trim) == 432 and len(summaries) == 54
index = {(r["source"], r["graph"], r["stop"], r["seed"], r["first"], r["second"]): r for r in rows}
persistent = []
for tag in taglist:
    for stage in ["full", "earlier"]:
        for a, b in pairs:
            x = [index[tag, "segment", stage, t, a, b] for t in seeds]
            y = dict(source=tag, stop=stage, first=a, second=b)
            for measure, field in [("reverse", "O"), ("share_flip", "local"), ("large_flip", "O")]:
                d = [r[measure] * sign(r[field]) for r in x]
                y[measure + "_ensemble"] = d[0]
                y[measure + "_seeds"] = int(len(set(d[1:])) == 1 and d[1] != 0)
                y[measure + "_all"] = int(len(set(d)) == 1 and d[0] != 0)
            persistent.append(y)
        x = [r for r in persistent if r["source"] == tag and r["stop"] == stage]
        z = next(
            r
            for r in summaries
            if r["source"] == tag
            and r["stop"] == stage
            and r["graph"] == "segment"
            and r["seed"] == "ensemble"
        )
        print(
            tag,
            stage,
            "O-U",
            z["reverse"],
            "1pp",
            z["large_flip"],
            "share",
            z["share_flip"],
            "step",
            z["consistent_step"],
            "seeds&ensemble",
            sum(r["reverse_all"] for r in x),
        )
print("Maximum difference in batch scores or charge", maxerr)
for name, z in [
    ("rules_pairs", rows),
    ("rules_summary", summaries),
    ("rules_persistence", persistent),
    ("rules_trim", trim),
]:
    p = out / (name + ".csv")
    save(p.name, z)
    print(p.name, sha(p))
