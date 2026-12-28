"""Independent replay for all archived ensemble queues.
Requires only NumPy and the included action graphs. No image reader or model code.
Graph rows pool the matched mass of one segment. Reference columns with the
same set of incident segments have been merged without losing any cut constraint.
"""

import csv
import gzip
import json
import math
import os
import hashlib
from collections import defaultdict
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULT = HERE / "results"
EPS = 1e-12
if not __debug__:
    raise RuntimeError("Do not run with -O")
from flow import maximum


def check_solver():
    assert maximum([10, 10], {(0, 1): 10}) == 10
    assert maximum([8], {(0,): 8}) == 8
    assert maximum([9, 1], {(0,): 3, (1,): 7}) == 4
    assert maximum([3, 5], {(0, 1): 4, (0,): 3, (1,): 1}) == 8
    rng = np.random.default_rng(7417)
    for size in range(1, 9):
        for _ in range(15):
            h = rng.random(size) * 9
            cc = defaultdict(float)
            for j in range(15):
                subset = tuple(np.flatnonzero(rng.random(size) > 0.55))
                if subset:
                    cc[subset] += rng.random() * 6
            check = math.inf
            for s in range(1 << size):
                S = {i for i in range(size) if s & (1 << i)}
                u = sum(x for i, x in enumerate(h) if i not in S) + sum(
                    x for k, x in cc.items() if not S.isdisjoint(k)
                )
                check = min(u, check)
            assert abs(maximum(list(h), cc) - check) < 1e-7


def read_rows(s):
    with (DATA / s).open("r", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def save(name, a):
    with (RESULT / name).open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, list(a[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(a)


def photo(page, key):
    _, D, _, rows, groups = page
    pos = {v: i for i, v in enumerate(key)}
    columns = defaultdict(float)
    for mass, all_indices in groups:
        part = tuple(pos[i] for i in all_indices if i in pos)
        if part:
            columns[part] += mass
    F = [rows[i] for i in key]
    L = math.fsum(x[2] for x in F)
    H = math.fsum(x[4] for x in F)
    T = maximum([x[4] for x in F], columns)
    G = math.fsum(columns.values())
    Y = math.fsum(len(k) * v for k, v in columns.items())
    out = math.fsum(x[5] for x in F)
    risk = math.fsum(x[3] for x in F)
    den = H * D + G * L
    O = 2 * H * G / den if den > 0 else 0.0
    U = 2 * T / (D + L)
    assert D > 0 and G <= D + 1e-7 and H <= L + 1e-7 and T <= min(H, G) + 1e-7 and U <= O + 1e-7
    return np.array([O, U, 0.0, out, G / D, risk, D, L, H, G, T, Y, len(F)])


# Row layout: O,U,fee,reference-exterior length,union recall,risk,D,L,H,G,T,Y,number.
def replay(pages, path, cache):
    n = len(pages)
    spent = np.zeros(n)
    seen = [set() for _ in pages]
    chosen = [set() for _ in pages]
    a = np.zeros((n, 13))
    a[:, 6] = [p[1] for p in pages]
    z = np.zeros((len(path) + 1, 13))
    z[0] = a.sum(0)
    fees = [0.0]
    prev = None
    for t, (i, j, dx) in enumerate(path, 1):
        assert 0 <= i < n and 0 <= j < len(pages[i][3]) and dx >= 0
        group, view, L, risk, _, _ = pages[i][3][j]
        assert group not in seen[i] and 0 <= view < 4 and L > 0
        seen[i].add(group)
        chosen[i].add(j)
        fee = 1 + L / 20 + min(0.5, 2.5 / max(1.0, L))
        if prev is not None:
            fee += 0.7 if prev != (i, view) else 0.25 * min(1.0, dx / 224)
        if prev != (i, view):
            assert dx == 0
        prev = (i, view)
        spent[i] += fee
        fees.append(fees[-1] + fee)
        key = tuple(sorted(chosen[i]))
        if key not in cache[i]:
            cache[i][key] = photo(pages[i], key)
        nxt = cache[i][key].copy()
        nxt[2] = spent[i]
        z[t] = z[t - 1] - a[i] + nxt
        a[i] = nxt
        assert nxt[2] <= 60 + 1e-7 and nxt[5] <= 100 + 1e-7 and fees[-1] <= n * 30 + 1e-7
    assert abs(z[-1, 2] - fees[-1]) < 1e-7
    return np.asarray(fees), z, a


def upto(result, x):
    return result[1][np.searchsorted(result[0], x + 1.0e-9, "right") - 1]


def main():
    RESULT.mkdir(exist_ok=True)
    check_solver()
    with np.load(DATA / "price/ledger.npz", allow_pickle=False) as npz:
        src, bid, n, arms, ctrl, ledger = [
            npz[k] for k in ("source", "batch", "n", "arms", "alternatives", "sums")
        ]
    ctrl = [k.replace("WithField_Cal_", "") for k in ctrl[1:]]
    with np.load(DATA / "step/scores.npz", allow_pickle=False) as step:
        locked = step["sum"][:, 0]
    P = ["R51C", "FieldsOnly51"]
    lookup = {
        (int(r["image"]), r["method"]): [
            float(r[x])
            for x in "original_f1 unique_f1 ref_length submitted hits covered primal coverage_sum charge risk actions".split()
        ]
        for r in read_rows("photographs.csv")
    }
    leaders = {
        (r["source"], r["arm"]): r["opponent"].replace("WithField_Cal_", "")
        for r in read_rows("R52_Paired.csv")
        if r["metric"] == "original_f1"
    }
    datafile = DATA / "contact_graphs.json.gz"
    with gzip.open(datafile, "rt", encoding="utf-8") as fp:
        doc = json.load(fp)
    cases = {(x["source"], x["batch"]): x for x in doc["records"]}
    assert len(cases) == 123
    domains = list(dict.fromkeys(str(x) for x in src))
    maxerr = 0.0

    def eq(u, v):
        nonlocal maxerr
        d = float(np.max(np.abs(u - v)))
        maxerr = max(d, maxerr)
        assert d < 1e-6, (s, b, key, d)

    result = []
    files = []
    tested = 0
    states = 0
    total_cand = 0
    total_sel = 0
    score_rows = []
    gaps = []
    for k, (s, b) in enumerate(zip(src, bid)):
        v = cases[s, int(b)]
        pages = v["pages"]
        paths = v["paths"]
        assert len(paths) == 42 and len(pages) == n[k]
        total_cand += sum(u[2] for u in pages)
        total_sel += sum(len(u[3]) for u in pages)
        cache = [{} for _ in pages]
        runs = {}
        for key, p in paths.items():
            runs[key] = replay(pages, p, cache)
        states += sum(map(len, cache))
        for j, arm in enumerate(arms):
            plan = runs[arm + "/plan"]
            step = runs[arm + "/step"]
            for t, tr in enumerate((plan, step)):
                eq(upto(tr, np.arange(31) * len(pages))[:, :2], locked[k, j, t])
            controls = "sharedB/" if arm == "B" else "sharedA/"
            for l, rr in enumerate([step] + [runs[controls + x] for x in ctrl]):
                limit = min(plan[0][-1], rr[0][-1])
                for pos, rn in enumerate((plan, rr)):
                    eq(rn[1][-1, :6], ledger[k, 0, j, l, pos, 0, :])
                    eq(upto(rn, limit)[:6], ledger[k, 0, j, l, pos, 1, :])
                    tested += 1
        for tag in P + ctrl:
            key = tag + "/plan" if tag in P else "sharedA/" + tag
            data = runs[key][2]
            expected = np.array([lookup[int(q[0]), tag] for q in pages])
            eq(data[:, [0, 1, 6, 7, 8, 9, 10, 11, 2, 5, 12]], expected)
            score_rows.append(
                dict(
                    source=s,
                    batch=b,
                    n=len(pages),
                    method=tag,
                    exterior_px_sum=data[:, 3].sum(),
                    nonhit_px_sum=(data[:, 7] - data[:, 8]).sum(),
                    uncovered_px_sum=(data[:, 6] - data[:, 9]).sum(),
                    no_action=(data[:, 12] == 0).sum(),
                )
            )
        for arm in P:
            leader = leaders[s, arm]
            plan = runs[arm + "/plan"]
            rule = runs["sharedA/" + leader]
            for cap in range(1, 31):
                a, c = upto(plan, len(pages) * cap), upto(rule, len(pages) * cap)
                result.append(
                    dict(
                        source=s,
                        batch=int(b),
                        n=len(pages),
                        arm=arm,
                        opponent=leader,
                        cap=cap,
                        O_pp=(a[0] - c[0]) * 100 / len(pages),
                        U_pp=(a[1] - c[1]) * 100 / len(pages),
                        allocated_px=(a[10] - c[10]) / len(pages),
                        charge=(a[2] - c[2]) / len(pages),
                        repeats_px=(a[11] - a[9] - c[11] + c[9]) / len(pages),
                    )
                )
        for t in (1, 5, 10, 15, 20, 25, 30):
            byarm = defaultdict(list)
            for tag in P + ctrl:
                key = tag + "/plan" if tag in P else "sharedA/" + tag
                row = upto(runs[key], len(pages) * t)
                for h in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11):
                    byarm[tag].append(float(row[h]))
            files.append((s, len(pages), t, byarm))
    assert tested == 123 * 5 * 17 * 2
    save("reference_exterior.csv", score_rows)
    for s in domains:
        for cap in (1, 5, 10, 15, 20, 25, 30):
            block = [f for f in files if f[0] == s and f[2] == cap]
            for name in P + ctrl:
                v = np.sum([row[3][name] for row in block], axis=0) / sum(row[1] for row in block)
                gaps.append(
                    dict(
                        source=s,
                        method=name,
                        cap=cap,
                        O=100 * v[0],
                        U=100 * v[1],
                        charge=v[2],
                        exterior_px=v[3],
                        recall_pct=v[4] * 100,
                        pred_risk=v[5],
                        L=v[6],
                        H=v[7],
                        G=v[8],
                        T=v[9],
                        Y=v[10],
                    )
                )
    save("replayed_budgets.csv", gaps)
    condensed = []
    for s in domains:
        for arm in P:
            for cap in range(1, 31):
                part = [x for x in result if (x["source"], x["arm"], x["cap"]) == (s, arm, cap)]
                average = lambda z: sum(v[z] * v["n"] for v in part) / sum(v["n"] for v in part)
                condensed.append(
                    dict(
                        source=s,
                        arm=arm,
                        opponent=part[0]["opponent"],
                        cap=cap,
                        batches=len(part),
                        lose_win=sum(v["O_pp"] < -1e-8 and v["U_pp"] > 1e-8 for v in part),
                        win_lose=sum(v["O_pp"] > 1e-8 and v["U_pp"] < -1e-8 for v in part),
                        O_pp=average("O_pp"),
                        U_pp=average("U_pp"),
                        mean_fee_gap=average("charge"),
                        assigned_px_gap=average("allocated_px"),
                        repeats_px_gap=average("repeats_px"),
                    )
                )
    save("reversals_at_cap.csv", condensed)
    verdict = dict(
        graph_sha256=hashlib.sha256(datafile.read_bytes()).hexdigest(),
        locked_input_digest=doc["root"],
        random_flow_cut_checks=120,
        trace_count=123 * 42,
        full_and_truncated_pairs=tested // 2,
        candidates_total=total_cand,
        distinct_used_segments=total_sel,
        nonempty_image_subsets=states,
        max_absolute_error=maxerr,
    )
    (RESULT / "replay.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf8")
    print(json.dumps(verdict))


if __name__ == "__main__":
    main()
