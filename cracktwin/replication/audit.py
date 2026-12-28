"""Reproduce the paper from archived image and batch ledgers. No model fitting.

Run python -B audit.py from any directory. Requires Python >=3.11 and NumPy.
The random number generator and ordering follow the locked comparisons.
"""

from pathlib import Path
import csv
import os
import json
import hashlib
from collections import Counter

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O so the audits are active.")
home = Path(__file__).resolve().parent
d = home / "data"
out = home / "results"
out.mkdir(exist_ok=True)
S = ["dev", "pagg", "masonry", "bfdd", "hrcds", "mm1000"]
SZ = [390, 97, 493, 95, 178, 184]
NB = [33, 9, 42, 8, 15, 16]
ARMS = ["R51C", "FieldsOnly51", "A", "B", "C"]
M = ["original_f1", "unique_f1"]
SHORT = ["O", "U"]
SEEDS = [-1, 46031, 46037, 46049]


def rows(rel):
    with (d / rel).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csvout(filename, arr):
    if not arr:
        raise ValueError(filename)
    with (out / filename).open("w", encoding="utf-8", newline="") as f:
        c = csv.DictWriter(f, fieldnames=list(arr[0]), lineterminator="\n")
        c.writeheader()
        c.writerows(arr)


def same(a, b, tol=1e-7):
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    np.testing.assert_allclose(x, y, rtol=0, atol=tol)


def lookup(path, keys):
    z = rows(path)
    a = {tuple(r[k] for k in keys.split()): r for r in z}
    assert len(a) == len(z)
    return a


def clean(x):
    return str(x).replace("WithField_Cal_", "")


def safe(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def filecheck():
    f = home / "INPUT_SHA256.txt"
    if f.exists():
        for l in f.read_text(encoding="utf-8").splitlines():
            h, k = l.split("  ", 1)
            q = (home / k).resolve()
            assert q.is_relative_to(home) and hashlib.sha256(q.read_bytes()).hexdigest() == h, k


filecheck()
with np.load(d / "price/ledger.npz", allow_pickle=False) as bundle:
    n, src, bid, arms, ctrl, q = [
        bundle[i] for i in ("n", "source", "batch", "arms", "alternatives", "sums")
    ]
CTRL = [clean(k) for k in ctrl[1:]]
P = ARMS[:2]
assert q.shape == (123, 4, 5, 17, 2, 2, 6) and arms.tolist() == ARMS


def aligned(z):
    for key, t in zip(("n", "source", "batch"), (n, src, bid)):
        assert np.array_equal(z[key], t)


with np.load(d / "step/scores.npz", allow_pickle=False) as b:
    aligned(b)
    assert (
        b["methods"].tolist() == ["plan", "step"]
        and b["versions"].tolist() == ARMS
        and b["seeds"].tolist() == SEEDS
    )
    paths = b["sum"]
assert paths.shape == (123, 4, 5, 2, 31, 2)
same(q[:, :, :, 0, :, 0, :2], paths[:, :, :, :, 30, :])
with np.load(d / "replication/C/batches.npz", allow_pickle=False) as b:
    aligned(b)
    names = b["methods"].tolist()
    scores = b["sum"]
    assert b["seeds"].tolist() == SEEDS
    for j, arm in enumerate(ARMS):
        if arm != "FieldsOnly51":
            ix = [i for i, v in enumerate(names) if v.startswith(arm + "/") and "_Cal_" not in v]
            assert len(ix) == 1
            same(paths[:, :, j, 0, 30, :], scores[:, :, ix[0], :])
        ref = "R51C" if arm == "FieldsOnly51" else arm
        ix = [names.index(ref + "/" + c) for c in ctrl[1:]]
        same(q[:, :, j, 1:, 1, 0, :2], scores[:, :, ix])
assert np.isfinite(q).all() and np.isfinite(paths).all()
assert np.all(q[..., 1, 2] <= q[..., 0, 2] + 1e-7)
same(q[..., 1, 2].max(axis=-1), q[..., 0, 2].min(axis=-1))
ix = {s: np.flatnonzero(src == s) for s in S}
for s, N, K in zip(S, SZ, NB):
    assert n[ix[s]].sum() == N and len(ix[s]) == K and bid[ix[s]].tolist() == list(range(K))
assert n.sum() == sum(SZ) == 1437 and len(n) == 123
paired = lookup("R52_Paired.csv", "arm source metric")
price = lookup("price/paired.csv", "arm comparison source metric")
step = lookup("step/paired.csv", "arm timing source metric")
ranktab = lookup("R52_Ranking.csv", "arm source leader_for")
roles = rows("roles.csv")
assert len(roles) == 1437 and len(set(r["image"] for r in roles)) == 1437
assert sum(int(r["parent_key_checked"]) for r in roles) == 980
mapping = {(s, int(b)): j for j, (s, b) in enumerate(zip(src, bid))}
batch = {int(r["image"]): mapping[r["source"], int(r["batch"])] for r in roles}
assert Counter(batch.values()) == Counter(dict(enumerate(n)))
# O and U are photo-level ratios. M is a diagnostic upper bound on U.
order = P + CTRL
hits = rows("photographs.csv")
X = np.full((1437, len(order), 11), np.nan)
columns = "original_f1 unique_f1 ref_length submitted hits covered primal coverage_sum charge risk actions".split()
for row in hits:
    i = int(row["image"]) - 1
    j = order.index(row["method"])
    assert np.isnan(X[i, j, 0])
    X[i, j] = [float(row[k]) for k in columns]
assert len(hits) == 1437 * 18 and np.isfinite(X).all() and X.min() >= -1e-7
O, U, D, L, H, G, T, Y, C, R, A = X.transpose(2, 0, 1)
assert np.all(D > 0) and C.max() <= 60 + 1e-6 and R.max() <= 100 + 1e-6
same(D - D[:, 0:1], np.zeros_like(D))
assert (
    (H <= L + 1e-7).all()
    and (G <= np.minimum(D, Y) + 1e-7).all()
    and (T <= np.minimum(H, G) + 1e-7).all()
)
scale = 2 / (D + L)
Q = H * D + G * L
same(O, safe(2 * H * G, Q))
same(U, scale * T)
B = scale * np.minimum(H, G)
Term1 = scale * safe(L * G * np.maximum(H - G, 0), Q)
Term2 = scale * safe(D * H * np.maximum(G - H, 0), Q)
Term3 = scale * (np.minimum(H, G) - T)
Full = Term1 + Term2 + Term3
same(O - U, Full)
assert np.all(Full >= -1e-7) and np.all(O <= 1 + 1e-7)
photoBatch = np.array([batch[i + 1] for i in range(1437)])
photoSrc = src[photoBatch]


def by_batch(x):
    ans = np.zeros((len(n),) + x.shape[1:])
    np.add.at(ans, photoBatch, x)
    return ans


Btot = by_batch(np.stack([O, U, C], axis=-1))
same(Btot[:, :2], q[:, 0, :2, 0, 0, 0, :3])
same(Btot[:, 2:], q[:, 0, 0, 1:, 1, 0, :3])
assert np.max(Btot[:, :, 2] - 30 * n[:, None]) < 1e-6


# Verify historical selection and case-specific margins using the paired resampling rules.
def drawweights(w):
    k = len(w)
    W = np.random.default_rng(200036).multinomial(k, np.full(k, 1 / k), size=10000)
    W = np.vstack((np.ones(k), W, 1.0 - np.eye(k)))
    return W / (W @ w)[:, None]


def check_distribution(diff, w, family, locked, keys):
    # diff is batch x run x possible comparator. Minimum means the strongest rival.
    v = (w @ diff[:, 0, :]).min(axis=1) * 100
    runs = (w[0] @ diff.reshape(len(w[0]), -1)).reshape(4, -1).min(1) * 100
    lo, hi, ll, hh = np.quantile(v[1:10001], [0.025, 0.975, 0.025 / family, 1 - 0.025 / family])
    worst = v[10001:].min()
    same(v[0], runs[0])
    same([v[0], lo, hi, ll, hh, worst, *runs[1:]], [locked[k] for k in keys.split()])
    assert int(min(ll, worst, min(runs)) > 0) == int(
        locked.get("strict", locked.get("stable", "-1"))
    )


reprice = []
fixed = []
plans = []
for s in S:
    i = ix[s]
    W = drawweights(n[i])
    for j, a in enumerate(ARMS):
        for m, name in enumerate(M):
            row = paired[a, s, name]
            # Same nominal cap. Each policy stops on its own.
            pair = q[i, :, j, 1:, :, 0, m]
            diff = pair[..., 0] - pair[..., 1]
            other = pair[:, 0, :, 1].sum(0).argmax()
            # Preserve the archived tie-break. One pair of rules has the same mean on PAGG.
            chosen = CTRL.index(clean(row["opponent"]))
            same(pair[:, 0, other, 1].sum(), pair[:, 0, chosen, 1].sum())
            other = chosen
            check_distribution(
                diff,
                W,
                12,
                row,
                "delta_pp low95 high95 lower upper drop_min seed_46031 seed_46037 seed_46049",
            )
            same(
                pair[:, 0, other].sum(0) * 100 / n[i].sum(), [row["main_pct"], row["opponent_pct"]]
            )
            # Keep the conventional leader fixed first. Then separately use the U leader.
            for index, key in enumerate(M):
                picked = clean(paired[a, s, key]["opponent"])
                t = CTRL.index(picked) + 1
                for level, lab in enumerate(["terminal", "smaller_spend"]):
                    z = q[i, 0, j, t, :, level]
                    r = z.sum(0) / n[i].sum()
                    if m == 0:
                        ds = z[:, 0, :2] - z[:, 1, :2]
                        delta = r[0] - r[1]
                        fixed.append(
                            dict(
                                arm=a,
                                source=s,
                                leader=SHORT[index],
                                opponent=picked,
                                cap=lab,
                                batches=len(i),
                                images=n[i].sum(),
                                O=100 * delta[0],
                                U=100 * delta[1],
                                charge=r[0, 2],
                                other_charge=r[1, 2],
                                mean_abs_spend_gap=abs(z[:, 0, 2] - z[:, 1, 2]).sum() / n[i].sum(),
                                recall_pp=100 * delta[4],
                                unmatched_px=delta[3],
                                lose_win=((ds[:, 0] < -1e-10) & (ds[:, 1] > 1e-10)).sum(),
                                win_lose=((ds[:, 0] > 1e-10) & (ds[:, 1] < -1e-10)).sum(),
                                win_O=(ds[:, 0] > 1e-10).sum(),
                                win_U=(ds[:, 1] > 1e-10).sum(),
                            )
                        )
                        if level == 0:
                            ref = ranktab[a, s, key]
                            same(delta[:2] * 100, [ref["delta_O_pct"], ref["delta_U_pct"]])
                            same(fixed[-1]["lose_win"], ref["batch_loss_to_win"])
            for comp, rng in [("ordinary", slice(1, 17)), ("step", slice(0, 1))]:
                rr = price[a, comp, s, name]
                pair = q[i, :, j, rng, :, 1, m]
                check_distribution(
                    pair[..., 0] - pair[..., 1],
                    W,
                    120,
                    rr,
                    "delta lo hi adj_lo adj_hi drop_min seed46031 seed46037 seed46049",
                )
                idx = (pair[:, 0, :, 0] - pair[:, 0, :, 1]).sum(0).argmin()
                same(pair[:, 0, idx, :].sum(0) * 100 / n[i].sum(), [rr["score"], rr["control"]])
            for tag in ["limit", "average"]:
                vals = paths[i, :, j, :, :, m]
                vals = vals[:, :, :, 30] if tag == "limit" else vals[:, :, :, 1:].mean(-1)
                rr = step[a, tag, s, name]
                check_distribution(
                    (vals[:, :, 0] - vals[:, :, 1])[..., None],
                    W,
                    120,
                    rr,
                    "delta low high adjusted_lo adjusted_hi drop_min seed46031 seed46037 seed46049",
                )
        for cap in range(31):
            v = paths[i, 0, j, :, cap, :].sum(0) / n[i].sum() * 100
            plans.append(
                dict(source=s, arm=a, cap=cap, O=v[0, 0], U=v[0, 1], O_step=v[1, 0], U_step=v[1, 1])
            )
csvout("same_pairs.csv", fixed)
csvout("planning_paths.csv", plans)
# Check the seven-configuration uniform sensitivity using the original bootstrap stream.
extra = ["FieldsAndCues51", "FieldsAndMeta51"]
cues = np.full((123, 2, 2), np.nan)
for r in rows("extra.csv"):
    cues[mapping[r["source"], int(r["batch"])], extra.index(r["arm"])] = [
        float(r[k]) for k in ["O_sum", "U_sum"]
    ]
assert np.isfinite(cues).all()
cases = ["R51C", "A", "B", "C", "FieldsOnly51"] + extra
caseids = [0, 2, 3, 4, 1]
new = np.concatenate([paths[:, 0, caseids, 0, 30], cues], axis=1)
old = np.take(q[:, 0, :, 1:, 1, 0, :2], caseids + [0, 0], axis=1)
dis = 100 * (new[..., None] - old.transpose(0, 1, 3, 2))
mu = np.stack([dis[k].sum(0) / n[k].sum() for k in ix.values()])
value = mu.min(-1).mean(0)
rr = np.random.default_rng(520036)
reps = []
for start in range(0, 50000, 512):
    size = min(512, 50000 - start)
    e = []
    for g in ix.values():
        k = len(g)
        w = rr.multinomial(k, np.full(k, 1 / k), size=size)
        e.append(((w / (w @ n[g])[:, None]) @ dis[g].reshape(k, -1)).reshape(size, 7, 2, 16))
    centered = np.stack(e, axis=1) - mu
    high = centered.max(axis=-1).mean(axis=1)
    low = -centered.min(axis=-1).mean(axis=1)
    reps.append(np.maximum(low, high).max(axis=(1, 2)))
half = np.quantile(np.concatenate(reps), 0.95, method="higher")
for row in rows("uniform/uniform.csv"):
    p = value[cases.index(row["arm"]), M.index(row["metric"])]
    same([p, half, p - half, p + half], [row[x] for x in ("mean_pp", "radius", "lower", "upper")])
# Accounting by image. Select the historical leaders, not a new rule on each batch.
overview = []
flips = []
rescore = []
groups = []
for s in S:
    I = photoSrc == s
    for j, a in enumerate(order):
        v = lambda x: np.mean(x[I, j])
        overview.append(
            dict(
                source=s,
                method=a,
                n=I.sum(),
                O=100 * v(O),
                M=100 * v(B),
                U=100 * v(U),
                hit_surplus_pp=100 * v(Term1),
                reference_surplus_pp=100 * v(Term2),
                incidence_pp=100 * v(Term3),
                gap_positive=int((Term3[I, j] > 1.0e-9).sum()),
                reference_px=v(D),
                submitted_px=v(L),
                hit_px=v(H),
                covered_px=v(G),
                assigned_px=v(T),
                repeat_px=v(Y - G),
                charge=v(C),
                risk=v(R),
                actions=v(A),
                images_empty=int((L[I, j] == 0).sum()),
                nonhit_px=v(L - H),
            )
        )
    for j, a in enumerate(P):
        leaders = [order.index(clean(paired[a, s, k]["opponent"])) for k in M]
        refO, refU = leaders
        for leader, h in zip(SHORT, leaders):
            y = ranktab[a, s, M[SHORT.index(leader)]]
            assert order[h] == y["opponent"]
            deltaO = (O[I, j] - O[I, h]) * 100
            deltaU = (U[I, j] - U[I, h]) * 100
            dT = (T[I, j] - T[I, h]) * (scale[I, j] + scale[I, h]) * 50
            dL = (scale[I, j] - scale[I, h]) * (T[I, j] + T[I, h]) * 50
            same(deltaU, dT + dL)
            same(
                [deltaO.mean(), deltaU.mean(), dT.mean(), dL.mean()],
                [
                    y[k]
                    for k in [
                        "delta_O_pct",
                        "delta_U_pct",
                        "U_matched_capacity",
                        "U_submitted_length",
                    ]
                ],
            )
            pos = deltaO > 1e-8
            neg = deltaO < -1e-8
            win = deltaU > 1e-8
            loss = deltaU < -1e-8
            cells = [(neg & win).sum(), (pos & loss).sum(), (pos & win).sum(), (neg & loss).sum()]
            cells.append(I.sum() - sum(cells))
            same(
                cells,
                [
                    y[k]
                    for k in [
                        "photos_loss_to_win",
                        "photos_win_to_loss",
                        "photos_both_wins",
                        "photos_both_losses",
                        "photos_any_tie",
                    ]
                ],
            )
            for b in ix[s]:
                XG = photoBatch == b
                delta = lambda x: (x[XG, j] - x[XG, h]).mean() * 100
                flips.append(
                    dict(
                        arm=a,
                        source=s,
                        batch=bid[b],
                        leader=leader,
                        opponent=order[h],
                        n=n[b],
                        O=delta(O),
                        M=delta(B),
                        U=delta(U),
                        assigned_px=delta(T) / 100.0,
                        submitted_px=delta(L) / 100.0,
                    )
                )
        agg = lambda v: v[I, :].mean(0) * 100
        mO, mM, mU = map(agg, (O, B, U))
        oldGap = mO[j] - mO[refO]
        gapM = mM[j] - mM[refO]
        gapU = mU[j] - mU[refO]
        added = mU[refU] - mU[refO]
        diff = mU[j] - mU[refU]
        same(diff, gapU - added)
        same([diff, oldGap], [paired[a, s, k]["delta_pp"] for k in M[::-1]])
        ugroup = [r for r in flips if r["source"] == s and r["arm"] == a and r["leader"] == "O"]
        rescore.append(
            dict(
                arm=a,
                source=s,
                control_O=order[refO],
                control_U=order[refU],
                O=oldGap,
                M_fixed=gapM,
                U_fixed=gapU,
                bulk_effect=gapM - oldGap,
                incidence_effect=gapU - gapM,
                reselection=added,
                U_best=diff,
                M_best=mM[j] - max(mM[2:]),
                M_leader=order[2 + mM[2:].argmax()],
                batch_OM=sum(z["O"] < -1.0e-8 and z["M"] > 1.0e-8 for z in ugroup),
                batch_OU=sum(z["O"] < -1.0e-8 and z["U"] > 1.0e-8 for z in ugroup),
                batch_MU=sum((z["M"] * z["U"]) < -1.0e-12 for z in ugroup),
            )
        )
        # Deliberately descriptive. This tabulates all controls to show the extent of contrast selection.
        for h in range(2, 18):
            a0 = mO[j] - mO[h]
            a1 = mU[j] - mU[h]
            groups.append(
                dict(
                    arm=a,
                    source=s,
                    opponent=order[h],
                    O_pp=a0,
                    U_pp=a1,
                    switch=int(a0 * a1 < -1.0e-12),
                    O_loses_U_wins=int(a0 < -1.0e-8 and a1 > 1.0e-8),
                    U_loses_O_wins=int(a0 > 1.0e-8 and a1 < -1.0e-8),
                )
            )
csvout("by_method.csv", overview)
csvout("leader_by_batch.csv", flips)
csvout("score_bridge.csv", rescore)
csvout("all_controls.csv", groups)
# Report where directly the comparator for interruption differs from the terminal rule.
r = rows("control_prefix.csv")
tracks = np.full((6, 16, 31, 2), np.nan)
for row in r:
    s = S.index(row["source"])
    t = int(row["cap"])
    if row["method"] == "R51C":
        same([row["O"], row["U"]], paths[ix[S[s]], 0, 0, 0, t].sum(0) / SZ[s])
    else:
        tracks[s, CTRL.index(row["method"]), t] = [float(row[c]) for c in SHORT]
assert np.isfinite(tracks).all()
curve = []
for s0, s in enumerate(S):
    tr = tracks[s0]
    same(tr[:, 30, :], Btot[ix[s], 2:, :2].sum(0) / SZ[s0])
    for j, a in enumerate(P):
        plan = paths[ix[s], 0, j, 0, :, :].sum(0) / SZ[s0]
        step0 = paths[ix[s], 0, j, 1, :, :].sum(0) / SZ[s0]
        for m in range(2):
            h = tr[:, 1:, m].mean(1).argmax()
            for t in range(31):
                curve.append(
                    dict(
                        source=s,
                        arm=a,
                        metric=SHORT[m],
                        cap=t,
                        control=CTRL[h],
                        plan=100 * plan[t, m],
                        step=100 * step0[t, m],
                        ordinary=100 * tr[h, t, m],
                        vs_step=100 * (plan[t, m] - step0[t, m]),
                        vs_control=100 * (plan[t, m] - tr[h, t, m]),
                        best_here=100 * tr[:, t, m].max(),
                    )
                )
csvout("curves.csv", curve)
avg = []
for a in P:
    for m in SHORT:
        for t in range(31):
            rs = [row for row in curve if (row["arm"], row["metric"], row["cap"]) == (a, m, t)]
            assert len(rs) == 6
            avg.append(
                dict(
                    arm=a,
                    metric=m,
                    cap=t,
                    **{
                        key: np.mean([y[key] for y in rs])
                        for key in [
                            "plan",
                            "step",
                            "ordinary",
                            "vs_step",
                            "vs_control",
                            "best_here",
                        ]
                    },
                )
            )
csvout("curves_equal_groups.csv", avg)
summary = dict(
    images=len(roles),
    batches=len(n),
    image_method_pairs=len(hits),
    group_weights="equal over six groups",
    maximum_score_equation_residual=float(abs(O - U - Full).max()),
    strict_checks=len(paired) + len(price) + len(step),
    joint_radius=float(half),
    mean_O_restricted=float(value[4, 0]),
    mean_U_restricted=float(value[4, 1]),
)
sn = []
for a in P:
    reg = [r for r in groups if r["arm"] == a]
    ta = [r for r in avg if r["arm"] == a and r["cap"] > 0]
    sn.append(
        dict(
            arm=a,
            vs16=np.mean([r["vs_control"] for r in ta]),
            vs_step=np.mean([r["vs_step"] for r in ta]),
            O_to_U=sum(r["O_loses_U_wins"] for r in reg),
            U_to_O=sum(r["U_loses_O_wins"] for r in reg),
        )
    )
    print(a, "prefix mean vs ordinary, step and reversal counts", sn[-1])
summary["diagnostics"] = sn
(out / "verification.json").write_text(
    json.dumps(summary, indent=2, default=float) + "\n", encoding="utf8"
)
print(
    "Verified duplicate-credit identity, rankings, %d paired comparisons and joint band."
    % summary["strict_checks"]
)
print(json.dumps(summary, default=float))
