"""Post hoc analyses of the locked paths. All reference-dependent calculations are retrospective.
Integral weights are uniform in offered budget, never in the number of steps.
"""

import gzip
import json
from collections import defaultdict
import numpy as np
from replay import DATA, read_rows, save, replay, upto

arms = ["R51C", "FieldsOnly51"]


def pack(s, b, n, name, ctrl, pl, bl, role):
    end = 30 * n
    common = min(pl[0][-1], bl[0][-1])
    assert 0 < common <= end + 1e-7
    knots = np.unique(np.concatenate((pl[0], bl[0], [end, common])))
    knots = np.clip(knots, 0, end)
    widths = np.diff(knots) / end
    ab = (upto(pl, knots) - upto(bl, knots))[:, :2] * (100 / n)
    mid = knots[:-1] < common
    charges = common / end
    assert abs(np.sum(widths[mid]) - charges) < 1e-8
    rev = (ab[:-1, 0] < -1e-8) & (ab[:-1, 1] > 1e-8)
    inv = (ab[:-1, 1] < -1e-8) & (ab[:-1, 0] > 1e-8)
    full = (ab[:-1, :] * widths[:, None]).sum(0)
    early = (ab[:-1, :][mid] * widths[mid, None]).sum(0)
    later = full - early
    change = ab[:, 1] - ab[:, 0]
    ec = np.searchsorted(knots, common)
    w = change[ec]
    moved = change[-1] - w
    return dict(
        source=s,
        batch=int(b),
        images=n,
        planner=name,
        leader=ctrl,
        selected_on=role,
        planner_fee=pl[0][-1] / n,
        ordinary_fee=bl[0][-1] / n,
        limit_mean=common / n,
        terminal_O=ab[-1, 0],
        terminal_U=ab[-1, 1],
        earlier_O=ab[ec, 0],
        earlier_U=ab[ec, 1],
        score_shift_at_earlier=w,
        score_shift_after_earlier=moved,
        score_shift_terminal=change[-1],
        common_area_O=early[0],
        common_area_U=early[1],
        later_area_O=later[0],
        later_area_U=later[1],
        integral_O=full[0],
        integral_U=full[1],
        reversal_share_earlier=widths[rev & mid].sum(),
        reversal_share_later=widths[rev & ~mid].sum(),
        reversal_share=widths[rev].sum(),
        opposite_share=widths[inv].sum(),
    )


def summarize(rows):
    rhs = [
        k
        for k in rows[0]
        if k not in ("source", "batch", "images", "planner", "leader", "selected_on")
    ]
    sections = defaultdict(list)
    for r in rows:
        sections[r["source"], r["planner"], r["leader"], r["selected_on"]].append(r)
    out = []
    for key, group in sections.items():
        s, a, c, j = key
        w = np.array([u["images"] for u in group])
        n = sum(w)
        one = {k: np.average([u[k] for u in group], weights=w) for k in rhs}
        assert (
            abs(
                one["score_shift_terminal"]
                - (one["score_shift_at_earlier"] + one["score_shift_after_earlier"])
            )
            < 1e-7
        )
        for m in ("O", "U"):
            assert (
                abs(one["integral_" + m] - one["common_area_" + m] - one["later_area_" + m]) < 1e-7
            )
        out.append(
            dict(
                source=s,
                arm=a,
                leader=c,
                selected_on=j,
                photos=n,
                batches=len(group),
                plan_stops_first=sum(u["planner_fee"] < u["ordinary_fee"] - 1e-7 for u in group),
                **one,
            )
        )
    return out


with gzip.open(DATA / "contact_graphs.json.gz", "rt", encoding="utf8") as ff:
    records = json.load(ff)["records"]
leaders = {
    (r["source"], r["arm"], r["leader"]): r["opponent"]
    for r in read_rows("../results/same_pairs.csv")
}
batchrows = []
grid = []
for rec in records:
    s, b, pages, paths = (rec[k] for k in ("source", "batch", "pages", "paths"))
    n = len(pages)
    cache = [{} for _ in pages]
    rp = {}

    def run(k):
        if k not in rp:
            rp[k] = replay(pages, paths[k], cache)
        return rp[k]

    for a in arms:
        one = run(a + "/plan")
        for metric in ["O", "U"]:
            c = leaders[s, a, metric]
            two = run("sharedA/" + c)
            r = pack(s, b, n, a, c, one, two, metric)
            batchrows.append(r)
            for price in list(range(1, 31)) + ["shared"]:
                budget = n * (price if price != "shared" else r["limit_mean"])
                va, vb = upto(one, budget) / n, upto(two, budget) / n
                grid.append(
                    dict(
                        source=s,
                        batch=b,
                        n=n,
                        arm=a,
                        control=c,
                        leader=metric,
                        price=price,
                        limit=budget / n,
                        O_pp=100 * (va[0] - vb[0]),
                        U_pp=100 * (va[1] - vb[1]),
                        plan_price=va[2],
                        ordinary_price=vb[2],
                        plan_O=va[0] * 100,
                        plan_U=va[1] * 100,
                        ordinary_O=vb[0] * 100,
                        ordinary_U=vb[1] * 100,
                        plan_L=va[7],
                        ordinary_L=vb[7],
                        plan_T=va[10],
                        ordinary_T=vb[10],
                        plan_excess=va[11] - va[9],
                        ordinary_excess=vb[11] - vb[9],
                    )
                )
out = summarize(batchrows)
for rr in read_rows("../results/same_pairs.csv"):
    if rr["arm"] not in arms or rr["cap"] not in ("terminal", "smaller_spend"):
        continue
    (rs,) = [
        r
        for r in out
        if (r["source"], r["arm"], r["leader"], r["selected_on"])
        == (rr["source"], rr["arm"], rr["opponent"], rr["leader"])
    ]
    assert int(rr["images"]) == rs["photos"]
    for m in ["O", "U"]:
        assert (
            abs(
                rs[("earlier_" if rr["cap"] == "smaller_spend" else "terminal_") + m] - float(rr[m])
            )
            < 1e-7
        )
assert len(batchrows) == 123 * 2 * 2 and len(out) == 6 * 2 * 2
save("budget_intervals.csv", batchrows)
save("budget_summary.csv", out)
save("budget_points.csv", grid)
for r in out:
    if r["source"] == "masonry":
        print(r)
