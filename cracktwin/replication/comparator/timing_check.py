"""Evaluate pre-specified comparisons of archived queue prefixes and stopping times.
Python 3.12 and NumPy. Results describe development workloads only.
"""

import argparse
import hashlib
import sys
import os
from pathlib import Path

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from comparator import GROUPS, METRICS, csv_text, rows, close

RULES = ("within_group", "same_rule_all_six", "choose_on_other_five")
EPS = 1e-10
if not __debug__:
    raise RuntimeError("Run without -O")


def check(root, stored):
    with np.load(root / "timing_sums.npz", allow_pickle=False) as Q:
        sources, ids, n, seeds, arms, controls, when, D = [
            Q[k]
            for k in (
                "source",
                "batch",
                "n",
                "seeds",
                "arms",
                "controls",
                "timing",
                "photo_differences",
            )
        ]
    assert D.shape == (3, 123, 4, 2, 16, 2) and np.isfinite(D).all()
    assert np.all(np.abs(D) <= n[None, :, None, None, None, None] + 1e-7)
    assert list(arms) == ["R51C", "FieldsOnly51"] and list(seeds) == [-1, 46031, 46037, 46049]
    assert list(controls) == sorted(controls) and len(set(controls)) == 16
    assert list(when) == ["terminal", "mean_prefix", "smaller_spend"]
    assert set(sources) == set(GROUPS)
    groups = np.stack([sources == g for g in GROUPS])
    assert [sum(n[g]) for g in groups] == [390, 97, 493, 95, 178, 184]
    meta = {r["arm"]: float(r["radius"]) for r in rows(stored["uniform.csv"])}
    close(meta["FieldsOnly51"], meta["R51C"])
    detail = {
        (r["arm"], r["metric"], r["rule"], r["source"]): r
        for r in rows(root / "comparator_detail.csv")
    }
    checkterm = {(r["arm"], r["metric"], r["source"]): r for r in rows(stored["R52_Paired.csv"])}
    checkprice = {
        (r["arm"], r["metric"], r["source"]): r
        for r in rows(stored["price_paired.csv"])
        if r["comparison"] != "step"
    }
    assert len(checkprice) == 60

    # Output axes after aggregation: 3 x 2 x 2 x 6 x 16. Ties take the first rule name.
    def aggregate(cdata, batch=None):
        groupsel = groups.copy()
        if batch is not None:
            groupsel[:, batch] = False
        weight = groupsel.astype(float)
        weight *= 100 / (weight @ n)[:, None]
        return np.einsum("gb,tbacm->tamgc", weight, cdata)

    # Objective equals the planner-minus-rule margin, including at pair-specific limits.
    def choose(margin):
        global_s = margin.mean(axis=-2, keepdims=True)
        ranks = np.stack(
            [
                margin,
                np.broadcast_to(global_s, margin.shape),
                (global_s * len(GROUPS) - margin) / (len(GROUPS) - 1),
            ]
        )
        chosen = np.argmax(ranks <= np.min(ranks, axis=-1, keepdims=True) + EPS, axis=-1)
        pos = np.stack(
            [chosen[:, 0], chosen[:, 1], chosen[:, 2], chosen[:, 0], chosen[:, 0]], axis=1
        )
        arr = np.broadcast_to(margin[None, [0, 1, 2, 1, 2]], pos.shape + (len(controls),))
        best = np.take_along_axis(arr, pos[..., None], axis=-1)[..., 0]
        assert np.min(best[1:, :3] - best[[0], :3]) >= -EPS * 2
        return best, pos

    trials = []
    sels = []
    for ix in range(4):
        b, q = choose(aggregate(D[:, :, ix]))
        trials.append(b)
        sels.append(q)
    v = np.stack(trials)
    pick = np.stack(sels)
    assert v.shape == (4, 3, 5, 2, 2, 6)
    drop = []
    dp = []
    for j in range(len(n)):
        b, q = choose(aggregate(D[:, :, 0], j))
        drop.append(b)
        dp.append(q)
    drop = np.stack(drop)
    dp = np.stack(dp)
    table = []
    raw = []
    delete = []
    scenarios = (
        "terminal",
        "mean_prefix",
        "smaller_spend",
        "prefix_fixed_terminal",
        "smaller_fixed_terminal",
    )
    for idx in np.ndindex(3, 5, 2, 2):
        ru, tm, pl, me = idx
        a = arms[pl]
        metric = "OU"[me]
        key = dict(arm=a, metric=metric, timing=scenarios[tm], rule=RULES[ru])
        vals = v[(slice(None),) + idx]
        choices = pick[(slice(None),) + idx]
        deltas = drop[(slice(None),) + idx]
        dc = dp[(slice(None),) + idx]
        mean = vals[0].mean()
        single = controls[choices[0, 0]] if np.all(choices[0] == choices[0, 0]) else "varies"
        band = meta[a] if tm == 0 and ru < 2 else None
        table.append(
            dict(
                **key,
                ordinary=single,
                mean_pp=mean,
                low=mean - band if band is not None else "",
                high=mean + band if band is not None else "",
                positive_groups=int(np.sum(vals[0] > EPS)),
                min_group_pp=vals[0].min(),
                worst_group=GROUPS[int(vals[0].argmin())],
                seed_46031=vals[1].mean(),
                seed_46037=vals[2].mean(),
                seed_46049=vals[3].mean(),
                min_seed_mean=vals[1:].mean(axis=1).min(),
                min_drop_mean=deltas.mean(axis=1).min(),
                max_drop_mean=deltas.mean(axis=1).max(),
                min_seed_group=vals[1:].min(),
                min_drop_group=deltas.min(),
                seed_group_changes=int(np.sum(choices[1:] != choices[0])),
                drop_group_changes=int(np.sum(dc != choices[0])),
                drops_with_any_change=int(np.sum(np.any(dc != choices[0], axis=1))),
            )
        )
        for g, source in enumerate(GROUPS):
            raw.append(
                dict(
                    **key,
                    source=source,
                    ordinary=controls[choices[0, g]],
                    delta_pp=vals[0, g],
                    drop_min=deltas[:, g].min(),
                    drop_max=deltas[:, g].max(),
                    drop_reselections=int((dc[:, g] != choices[0, g]).sum()),
                    **{
                        "rule_" + str(seed): controls[choices[j, g]]
                        for j, seed in enumerate(seeds)
                        if j
                    },
                    **{"delta_" + str(seed): vals[j, g] for j, seed in enumerate(seeds) if j},
                )
            )
            if tm == 0:
                orig = detail[a, metric, RULES[ru], source]
                close(vals[0, g], float(orig["delta_pp"]))
                assert controls[choices[0, g]] == orig["competitor"], (
                    orig,
                    controls[choices[0, g]],
                )
            if ru == 0 and tm in (0, 2):
                verify = (checkterm if tm == 0 else checkprice)[a, METRICS[metric], source]
                close(float(verify["delta_pp" if tm == 0 else "delta"]), vals[0, g])
                close(float(verify["drop_min"]), deltas[:, g].min())
                for s, name in enumerate(seeds[1:], 1):
                    close(float(verify[("seed_" if tm == 0 else "seed") + str(name)]), vals[s, g])
        for j in range(len(n)):
            delete.append(
                dict(
                    **key,
                    omitted_source=sources[j],
                    omitted_batch=int(ids[j]),
                    omitted_n=int(n[j]),
                    mean_pp=deltas[j].mean(),
                    positive_groups=int(np.sum(deltas[j] > EPS)),
                    changed_groups=int(np.sum(dc[j] != choices[0])),
                    **dict(zip(GROUPS, deltas[j].tolist())),
                    selection="|".join(controls[dc[j]].tolist()),
                )
            )
    return {"timing_summary.csv": table, "timing_detail.csv": raw, "timing_deletions.csv": delete}


def main():
    import gzip

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--numbers", type=Path, default=HERE.parent / "Numbers")
    p.add_argument(
        "--root",
        type=Path,
        help="Use the complete replication directory for the three original summary files.",
    )
    p.add_argument(
        "--write", action="store_true", help="Add missing files, always verify existing files."
    )
    args = p.parse_args()
    q = args.numbers
    locs = {
        "R52_Paired.csv": "R52_Paired.csv",
        "uniform.csv": "uniform/uniform.csv",
        "price_paired.csv": "price/paired.csv",
    }
    paths = {k: (args.root / "data" / v if args.root else q / k) for k, v in locs.items()}
    output = check(q, paths)
    for f, seq in output.items():
        b = csv_text(seq).encode()
        if f.endswith("_deletions.csv"):
            b = gzip.compress(b, mtime=0)
            f += ".gz"
        dest = q / f
        if args.write and not dest.exists():
            with dest.open("xb") as fp:
                fp.write(b)
        raw = dest.read_bytes()
        if f.endswith(".gz"):
            assert gzip.decompress(raw) == gzip.decompress(b)
        else:
            assert b == raw, f
        print(f, len(seq), hashlib.sha256(raw).hexdigest())
    for row in output["timing_summary.csv"]:
        if row["arm"] == "FieldsOnly51":
            print(
                row["rule"],
                row["timing"],
                row["metric"],
                row["ordinary"],
                *(
                    round(float(row[c]), 4)
                    for c in (
                        "mean_pp",
                        "positive_groups",
                        "min_group_pp",
                        "min_seed_mean",
                        "min_drop_mean",
                        "min_seed_group",
                        "min_drop_group",
                        "drops_with_any_change",
                    )
                ),
            )


if __name__ == "__main__":
    main()
