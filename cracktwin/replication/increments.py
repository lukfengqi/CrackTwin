"""Retrospective test of the per-action criterion for change in single-credit F1.
Works from the ordered contact graphs. The threshold uses observed evaluation quantities.
It does not define a rule available to a deployed planner.
"""

import json
import gzip
import math
from collections import defaultdict
from replay import DATA, read_rows, save, replay
import numpy as np

planners = ["R51C", "FieldsOnly51"]
avoidance = 1.0e-9


def changes(record, n, chain, run):
    v = run[1]
    # All actions change just one photograph, so the change in the sum of
    # photograph scores is exactly the change on that photograph.
    inc = np.diff(v, axis=0)
    before = np.zeros((n, 13))
    before[:, 6] = [p[1] for p in record["pages"]]
    bef = np.zeros((len(chain), 13))
    for i, (p, _, __) in enumerate(chain):
        bef[i, :] = before[p]
        before[p] += inc[i]
    assert np.max(np.abs(before - run[2])) < 1e-6
    denom = bef[:, 6] + bef[:, 7] + inc[:, 7]
    marginal = (2 * inc[:, 10] - bef[:, 1] * inc[:, 7]) / denom
    assert np.allclose(marginal, inc[:, 1], rtol=0, atol=1.0e-8)
    # Merging a candidate can change allocations to previously selected rows.
    assert np.all(inc[:, 10] >= -1.0e-7)
    assert np.all(inc[:, 10] <= inc[:, 8] + 1.0e-7)
    assert np.all(inc[:, 9] >= -1.0e-7)
    assert np.all(inc[:, 9] <= inc[:, 11] + 1.0e-7)
    assert np.all(inc[:, 7] > 0)
    up = inc[:, 0] > avoidance
    falls = inc[:, 1] < -avoidance
    flat = inc[:, 9] < avoidance
    dead = inc[:, 10] < avoidance
    contact = inc[:, 11] > avoidance
    return dict(
        actions=np.ones(len(chain)),
        L=inc[:, 7],
        dH=inc[:, 8],
        dG=inc[:, 9],
        dT=inc[:, 10],
        dY=inc[:, 11],
        dO=inc[:, 0],
        dU=inc[:, 1],
        price=inc[:, 2],
        exterior=inc[:, 3],
        u_falls=falls,
        o_gains=up,
        opposed=up & falls,
        opposite=(inc[:, 0] < -avoidance) & (inc[:, 1] > avoidance),
        no_extra_capacity=dead,
        no_new_reach=flat,
        contact_only_old=flat & contact,
        old_with_capacity=flat & contact & (~dead),
        old_contact_opposed=flat & contact & up & falls,
        no_new_reach_opposed=flat & up & falls,
        no_extra_capacity_opposed=dead & up & falls,
        opposed_L=np.where(up & falls, inc[:, 7], 0),
        opposed_dG=np.where(up & falls, inc[:, 9], 0),
        opposed_dT=np.where(up & falls, inc[:, 10], 0),
        opposed_dO=np.where(up & falls, inc[:, 0], 0),
        opposed_dU=np.where(up & falls, inc[:, 1], 0),
    )


def derive():
    with gzip.open(DATA / "contact_graphs.json.gz", "rt", encoding="utf8") as fp:
        records = json.load(fp)["records"]
    leaders = {
        (r["source"], r["arm"], r["leader"]): r["opponent"]
        for r in read_rows("../results/same_pairs.csv")
    }
    observations = []
    allgroups = defaultdict(list)
    special = []
    for rec in records:
        s, b, pages, paths = (rec[k] for k in ("source", "batch", "pages", "paths"))
        n = len(pages)
        cache = [{} for _ in pages]
        reads = {}

        def run(k):
            if k not in reads:
                ru = replay(pages, paths[k], cache)
                reads[k] = ru, changes(rec, n, paths[k], ru)
            return reads[k]

        for a in planners:
            plan = run(a + "/plan")
            for m in ("O", "U"):
                c = leaders[s, a, m]
                competitor = run("sharedA/" + c)
                end = min(plan[0][0][-1], competitor[0][0][-1])
                for name, (sim, split) in [(a, plan), (c, competitor)]:
                    loc = sim[0][1:]
                    early = loc <= end + 1e-9
                    for phase, idx in [
                        ("through", early),
                        ("after", ~early),
                        ("all", np.ones(len(early), dtype=bool)),
                    ]:
                        x = {k: float(v[idx].sum()) for k, v in split.items()}
                        assert x["actions"] == idx.sum()
                        assert x["opposed"] <= min(x["o_gains"], x["u_falls"])
                        tagged = dict(
                            source=s,
                            batch=b,
                            n=n,
                            arm=a,
                            control=c,
                            leader=m,
                            queue=name,
                            phase=phase,
                            **x,
                        )
                        observations.append(tagged)
                        allgroups[s, a, c, m, name, phase].append(tagged)
                    if s == "masonry" and a == planners[1] and m == "O":
                        for k, j in enumerate(paths["sharedA/" + c if name == c else a + "/plan"]):
                            special.append(
                                dict(
                                    batch=b,
                                    n=n,
                                    queue=name,
                                    action=k + 1,
                                    image=pages[j[0]][0],
                                    segment=j[1],
                                    offered_per_image=loc[k] / n,
                                    first_limit=end / n,
                                    phase="through" if early[k] else "after",
                                    **{
                                        p: float(v[k])
                                        for p, v in split.items()
                                        if not p.startswith("opposed_")
                                    },
                                )
                            )
    totals = []
    for key, z in allgroups.items():
        s, a, c, m, k, f = key
        n = sum(r["n"] for r in z)
        h = {x: math.fsum(r[x] for r in z) for x in split}
        totals.append(
            dict(
                source=s,
                arm=a,
                control=c,
                leader=m,
                queue=k,
                phase=f,
                images=n,
                batches=len(z),
                **h,
            )
        )
    assert len(observations) == 123 * 2 * 2 * 2 * 3 and len(totals) == 6 * 2 * 2 * 2 * 3
    for h in read_rows("../results/budget_summary.csv"):
        for q, col in zip(
            ["through", "after", "all"],
            ["score_shift_at_earlier", "score_shift_after_earlier", "score_shift_terminal"],
        ):
            a, b = [
                x
                for x in totals
                if (x["source"], x["arm"], x["leader"], x["phase"])
                == (h["source"], h["arm"], h["selected_on"], q)
            ]
            assert a["queue"] == h["arm"]
            shift = (a["dU"] - a["dO"] - b["dU"] + b["dO"]) * 100 / a["images"]
            assert abs(shift - float(h[col])) < 1e-7
    save("increment_batches.csv", observations)
    save("increment_totals.csv", totals)
    save("increment_example.csv", special)
    print("Verified the marginal identity and recomposed all earlier, later and terminal shifts.")
    for x in totals:
        if x["source"] == "masonry" and x["arm"] == planners[1] and x["leader"] == "O":
            print(
                *[
                    f"{k} {x[k]}"
                    for k in [
                        "queue",
                        "phase",
                        "actions",
                        "opposed",
                        "no_new_reach",
                        "contact_only_old",
                        "u_falls",
                        "o_gains",
                        "old_contact_opposed",
                        "no_extra_capacity_opposed",
                        "opposed_dO",
                        "opposed_dU",
                    ]
                ]
            )


if __name__ == "__main__":
    derive()
