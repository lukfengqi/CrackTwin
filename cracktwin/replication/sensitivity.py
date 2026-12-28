"""Aggregate the fixed point-local experiment and verify the published comparison.
Uses the supplied numerical ledger. --fresh also checks a new run of point_evaluation.py.
"""

import csv
import gzip
import hashlib
import json
import sys
import numpy as np
from replay import DATA, RESULT, save, read_rows

plans = ["R51C", "FieldsOnly51"]
orig = {
    (int(x["image"]), x["method"]): [
        float(x[q])
        for q in [
            "ref_length",
            "submitted",
            "hits",
            "covered",
            "primal",
            "original_f1",
            "unique_f1",
        ]
    ]
    for x in read_rows("photographs.csv")
}
lookup = {int(x["image"]): (x["source"], int(x["batch"])) for x in read_rows("roles.csv")}
control = sorted(set(k[1] for k in orig) - set(plans))
methods = plans + control
assert len(control) == 16
scored = json.loads((DATA / "point_checks.json").read_bytes())
n = 0
for g, meta in scored.items():
    f = DATA / ("point_" + g + ".xz")
    if f.exists():
        assert hashlib.sha256(f.read_bytes()).hexdigest() == meta["sha256"]
    assert meta["max_abs_cut_error"] < 1.0e-7
    n += meta["images"]
assert n == 1437


def ledger(p):
    data = np.full((1437, len(methods), 3, 7), np.nan)
    with gzip.open(p, "rt", encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            i, k, u = int(r["image"]), r["method"], int(r["radius"])
            assert 1 <= u <= 3 and (r["source"], int(r["batch"])) == lookup[i]
            v = data[i - 1, methods.index(k), u - 1]
            assert np.isnan(v).all()
            v[:] = [float(r[q]) for q in "D L H G Tpoint O V".split()]
    assert np.isfinite(data).all()
    return data


v = ledger(DATA / "point_scores.csv.gz")


def ck(a, b):
    np.testing.assert_allclose(a, b, atol=1.0e-6, rtol=0.0)


if "--fresh" in sys.argv:
    ck(v, ledger(RESULT / "point_scores.csv.gz"))
D, L, H, G, T, O, V = v.transpose(3, 0, 1, 2)
m = np.array([[orig[i, k] for k in methods] for i in range(1, 1438)])
ck(v[:, :, 1, :4], m[:, :, :4])
ck(O[:, :, 1], m[:, :, 5])
assert (T[:, :, 1] <= m[:, :, 4] + 1.0e-6).all()
assert (np.diff(V, axis=-1) >= -1.0e-7).all() and (np.diff(O, axis=-1) >= -1.0e-7).all()
assert (
    (T <= np.minimum(H, G) + 1.0e-7).all() and (H <= L + 1.0e-7).all() and (G <= D + 1.0e-7).all()
)
ck(V, 2 * T / (D + L))
ck(O, 2 * H * G / np.where(H * D + G * L == 0.0, 1.0, H * D + G * L))
assert (V <= O + 1.0e-7).all()
tally = []
pairs = []
detail = []
chosen = {
    (r["source"], r["arm"], r["metric"]): r["opponent"].replace("WithField_Cal_", "")
    for r in read_rows("R52_Paired.csv")
}
groups = list(dict.fromkeys(a[0] for a in lookup.values()))
for tag in groups:
    idx = np.array([i - 1 for i, (g, b) in lookup.items() if tag == g])
    bids = np.array([lookup[i + 1][1] for i in idx])
    count = np.bincount(bids)
    assert (count > 0).all()
    mean = np.mean(v[idx], axis=0)
    for radius in (1, 2, 3):
        r = radius - 1
        for j, k in enumerate(methods):
            row = mean[j, r]
            tally.append(
                dict(
                    source=tag,
                    radius=radius,
                    method=k,
                    n=len(idx),
                    O=row[5] * 100,
                    V=row[6] * 100,
                    point_allocated_px=row[4],
                    L=row[1],
                    H=row[2],
                    G=row[3],
                    D=row[0],
                )
            )
        bestO, bestV = [2 + int(mean[2:, r, l].argmax()) for l in (5, 6)]
        for j, k in enumerate(plans):
            bo, bu = [methods.index(chosen[tag, k, l]) for l in ("original_f1", "unique_f1")]
            fixed = 100 * (v[idx, j, r, 5:7] - v[idx, bo, r, 5:7])
            gap = 100 * (mean[j, r] - mean[bo, r])
            ck(fixed.mean(0), gap[5:7])
            batches = np.column_stack([np.bincount(bids, weights=col) / count for col in fixed.T])
            for b, (a, bb) in enumerate(batches):
                detail.append(
                    dict(
                        source=tag,
                        arm=k,
                        radius=radius,
                        control=methods[bo],
                        batch=b,
                        n=count[b],
                        O_pp=a,
                        V_pp=bb,
                    )
                )
            pairs.append(
                dict(
                    source=tag,
                    arm=k,
                    radius=radius,
                    n=len(idx),
                    batches=len(count),
                    fixed_O_leader=methods[bo],
                    O_fixed_pp=gap[5],
                    V_fixed_pp=gap[6],
                    lose_win=int(((batches[:, 0] < -1.0e-8) & (batches[:, 1] > 1.0e-8)).sum()),
                    win_lose=int(((batches[:, 0] > 1.0e-8) & (batches[:, 1] < -1.0e-8)).sum()),
                    fixed_U_leader=methods[bu],
                    V_vs_U_leader_pp=100 * (mean[j, r, 6] - mean[bu, r, 6]),
                    O_leader=methods[bestO],
                    V_leader=methods[bestV],
                    O_best_pp=100 * (mean[j, r, 5] - mean[bestO, r, 5]),
                    V_best_pp=100 * (mean[j, r, 6] - mean[bestV, r, 6]),
                    planner_point=mean[j, r, 6] * 100,
                    leader_point=mean[bo, r, 6] * 100,
                    U_minus_V_planner_pp=100 * (np.mean(m[idx, j, 6]) - mean[j, r, 6])
                    if r == 1
                    else "",
                    U_minus_V_Oleader_pp=100 * (np.mean(m[idx, bo, 6]) - mean[bo, r, 6])
                    if r == 1
                    else "",
                )
            )
save("point_summary.csv", pairs)
save("point_methods.csv", tally)
save("point_batches.csv", detail)
for row in pairs:
    if row["arm"] == plans[1] and (row["radius"] == 2 or row["source"] in ["masonry", "bfdd"]):
        print(
            *(
                round(float(row[k]), 4) if k.endswith("_pp") else row[k]
                for k in "source radius O_fixed_pp V_fixed_pp lose_win win_lose O_leader V_leader O_best_pp V_best_pp".split()
            )
        )
print(
    "Verified point-graph scores for %d combinations, including every original two-pixel H, G, O and V <= U."
    % (1437 * len(methods) * 3)
)
