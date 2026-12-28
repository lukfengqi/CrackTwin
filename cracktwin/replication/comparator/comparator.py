"""Check how group composition and comparator choice affect reported margins.
Python standard library. Reads terminal rows only. No refitting or queue changes.
Can recompute from the full archive's results/ and data/ or the review Numbers/.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import io
import math
from collections import defaultdict

HERE = Path(__file__).resolve().parent
PLANS = ("FieldsOnly51", "R51C")
METRICS = {"O": "original_f1", "U": "unique_f1"}
GROUPS = ("dev", "pagg", "masonry", "bfdd", "hrcds", "mm1000")


def expect(ok, msg):
    if not ok:
        raise ValueError(msg)


def rows(p):
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b):
    expect(math.isclose(a, b, rel_tol=0, abs_tol=1e-8), (a, b))


def csv_text(data):
    s = io.StringIO(newline="")
    w = csv.DictWriter(s, fieldnames=list(data[0]), lineterminator="\n")
    w.writeheader()
    for row in data:
        w.writerow({k: f"{v:.10f}" if type(v) == float else v for k, v in row.items()})
    return s.getvalue()


def sensitivity(data):
    method = data / "by_method.csv"
    paired = data / "R52_Paired.csv"
    if (data / "results/by_method.csv").is_file():
        method = data / "results/by_method.csv"
        paired = data / "data/R52_Paired.csv"
    M = rows(method)
    A = rows(paired)
    values = {}
    groups = defaultdict(set)
    sizes = defaultdict(set)
    for x in M:
        g, k = x["source"], x["method"]
        groups[g].add(k)
        sizes[g].add(int(x["n"]))
        for metric in METRICS:
            key = (g, k, metric)
            expect(key not in values, key)
            score = float(x[metric])
            expect(math.isfinite(score) and 0 <= score <= 100, (key, score))
            values[key] = score
        expect(float(x["U"]) <= float(x["M"]) + 1e-8 <= float(x["O"]) + 2e-8, x)
    expect(set(groups) == set(GROUPS), set(groups))
    methods = sorted(groups[GROUPS[0]] - set(PLANS))
    expect(
        len(methods) == 16 and all(groups[g] == set(methods) | set(PLANS) for g in GROUPS),
        "incomplete method set",
    )
    expect(all(len(v) == 1 for v in sizes.values()), "missing or inconsistent sample counts")
    n = {g: next(iter(v)) for g, v in sizes.items()}
    expect(n == dict(zip(GROUPS, [390, 97, 493, 95, 178, 184])), n)

    def avg(z, weights=None):
        w = weights or {g: 1 for g in z}
        return math.fsum(w[g] * val for g, val in z.items()) / sum(w[g] for g in z)

    def best(pool, metric):
        return min(methods, key=lambda j: (-math.fsum(values[g, j, metric] for g in pool), j))

    def summarize(z):
        return dict(
            group_mean_pp=avg(z),
            image_mean_pp=avg(z, n),
            positive_groups=sum(v > 1e-8 for v in z.values()),
            groups=len(z),
            worst_pp=min(z.values()),
            worst_group=min(z, key=z.get),
            images=sum(n[g] for g in z),
        )

    detail = []
    summary = []
    omitted = []
    for plan in PLANS:
        for metric in METRICS:
            by = {}
            for rule in ["within_group", "same_rule_all_six", "choose_on_other_five"]:
                z = {}
                winners = []
                for g in GROUPS:
                    others = [s for s in GROUPS if s != g]
                    pool = {
                        "within_group": [g],
                        "same_rule_all_six": GROUPS,
                        "choose_on_other_five": others,
                    }[rule]
                    if rule == "choose_on_other_five":
                        expect(len(pool) == 5 and g not in pool, "self selection")
                    control = best(pool, metric)
                    z[g] = values[g, plan, metric] - values[g, control, metric]
                    winners.append(control)
                    if rule == "within_group":
                        [x] = [
                            x
                            for x in A
                            if x["arm"] == plan
                            and x["metric"] == METRICS[metric]
                            and x["source"] == g
                        ]
                        close(float(x["delta_pp"]), z[g])
                        close(float(x["main_pct"]), values[g, plan, metric])
                        close(float(x["opponent_pct"]), values[g, control, metric])
                        # Multiple rules may tie on every photo. Verify the archived score as well.
                        close(
                            values[g, x["opponent"].split("_")[-1], metric],
                            values[g, control, metric],
                        )
                    else:
                        expect(z[g] >= by["within_group"][g] - 1e-8, (rule, g))
                    detail.append(
                        dict(
                            arm=plan,
                            metric=metric,
                            rule=rule,
                            source=g,
                            images=n[g],
                            competitor=control,
                            plan_pct=values[g, plan, metric],
                            competitor_pct=values[g, control, metric],
                            delta_pp=z[g],
                        )
                    )
                by[rule] = z
                summary.append(
                    dict(
                        arm=plan,
                        metric=metric,
                        rule=rule,
                        single_competitor=winners[0] if len(set(winners)) == 1 else "varies",
                        **summarize(z),
                    )
                )
            for missing in GROUPS:
                kept = {g: v for g, v in by["within_group"].items() if g != missing}
                omitted.append(
                    dict(arm=plan, metric=metric, excluded_from_mean=missing, **summarize(kept))
                )
            # Reconstruct the six-group mean from the six complementary means.
            close(avg(by["within_group"]), math.fsum(x["group_mean_pp"] for x in omitted[-6:]) / 6)
    expect((len(detail), len(summary), len(omitted)) == (72, 12, 24), "row counts")
    return {
        "comparator_detail.csv": detail,
        "comparator_summary.csv": summary,
        "omitted_group.csv": omitted,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=HERE.parent / "Numbers")
    p.add_argument(
        "--out", type=Path, help="Write new tables or require byte agreement with existing tables."
    )
    args = p.parse_args()
    data = sensitivity(args.source)
    output = args.out or HERE.parent / "Numbers"
    if args.out:
        output.mkdir(parents=True, exist_ok=True)
    for name, table in data.items():
        b = csv_text(table).encode()
        t = output / name
        if args.out and not t.exists():
            with t.open("xb") as h:
                h.write(b)
        expect(b == t.read_bytes(), "disagreement: " + name)
        print(name, len(table), hashlib.sha256(b).hexdigest())
    for r in data["comparator_summary.csv"]:
        print(
            r["arm"],
            r["metric"],
            r["rule"],
            r["single_competitor"],
            *(
                round(r[k], 4)
                for k in ("group_mean_pp", "image_mean_pp", "positive_groups", "worst_pp")
            ),
            r["worst_group"],
        )
    for r in data["omitted_group.csv"]:
        if r["arm"] == PLANS[0]:
            print("omit", r["excluded_from_mean"], r["metric"], round(r["group_mean_pp"], 5))


if __name__ == "__main__":
    main()
