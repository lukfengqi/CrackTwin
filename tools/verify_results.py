"""Read the measurements and reproduce the main reported comparisons without network access.
Usage: python tools/verify_results.py   (standard library, Python 3.10 or later).
"""

from pathlib import Path
from collections import Counter
from itertools import combinations
from math import isclose
import gzip
import hashlib
import csv
import json

here = Path(__file__).resolve().parents[1]
dat = here / "docs" / "results" / "numbers"
if not __debug__:
    raise SystemExit("Run with Python assertions enabled.")


def load(n):
    path = dat / n
    with (gzip.open if n.endswith(".gz") else open)(
        path, "rt", encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def close(a, b):
    return isclose(float(a), float(b), abs_tol=1e-8, rel_tol=1e-10)


def confirm_hashes():
    manifest = here / "SHA256SUMS.txt"
    seen = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = (here / name).resolve()
        if not path.is_relative_to(here) or path != here / name or path in seen or path == manifest:
            raise ValueError(f"Invalid manifest path: {name}")
        seen.add(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed file: {name}")
    if not {
        here / "README.md",
        here / "data/INPUT_SHA256.txt",
        Path(__file__).resolve(),
        *dat.glob("*"),
    }.issubset(seen):
        raise ValueError("Incomplete release manifest")
    print(f"Checked {len(seen)} release files.")


def sign(x):
    return (x > 0) - (x < 0)


def check():
    confirm_hashes()
    # O, M and U below are means of scores computed within photographs.
    ids = load("roles.csv")
    counts = Counter(x["source"] for x in ids)
    batches = Counter((x["source"], x["batch"]) for x in ids)
    assert len(ids) == len(set(x["image"] for x in ids)) == 1437
    assert len(counts) == 6 and len(batches) == 123 and len(set(x["component"] for x in ids)) == 13
    assert counts["masonry"] == 493 and counts["bfdd"] == 95
    means = {(x["source"], x["method"]): x for x in load("by_method.csv")}
    assert len(means) == 108
    for (g, k), r in means.items():
        assert (
            int(r["n"]) == counts[g]
            and float(r["O"]) + 1e-8 >= float(r["M"]) >= float(r["U"]) - 1e-8
        )
    methods = sorted(m for g, m in means if g == "dev" and m not in ("R51C", "FieldsOnly51"))
    assert len(methods) == 16
    full = set()
    approx = set()
    large = set()
    diffs = {}
    for g in counts:
        for l, r in combinations(methods, 2):
            x, y = means[g, l], means[g, r]
            item = (g, l, r)
            o, m, u = (float(x[v]) - float(y[v]) for v in "OMU")
            diffs[item] = (o, m, u)
            if o * u < 0:
                full.add(item)
                if min(abs(o), abs(u)) >= 1:
                    large.add(item)
            if o * m < 0:
                approx.add(item)
    assert (len(diffs), len(full), len(full & approx), len(approx - full), len(large)) == (
        720,
        175,
        165,
        4,
        51,
    )
    assert large <= approx
    assert max(abs(diffs[j][2]) for j in (full ^ approx)) < 0.08
    raw = [
        x for x in load("rules_pairs.csv.gz") if x["graph"] == "segment" and x["seed"] == "ensemble"
    ]
    sets = {}
    for stop in ("full", "earlier"):
        comp = [x for x in raw if x["stop"] == stop]
        assert len(comp) == 720
        flips = set()
        seen = set()
        for row in comp:
            ix = row["source"], row["first"], row["second"]
            assert ix in diffs and ix not in seen
            seen.add(ix)
            o = float(row["O"])
            u = float(row["U"])
            assert (o * u < 0) == bool(int(row["reverse"]))
            if stop == "full":
                assert close(o, diffs[ix][0]) and close(u, diffs[ix][2])
            if o * u < 0:
                flips.add(ix)
        sets[stop] = flips
    assert (
        sets["full"] == full and len(sets["earlier"]) == 194 and len(sets["earlier"] & full) == 126
    )
    print("Photographs / collections / batches / groups:", len(ids), 13, len(batches), len(counts))
    print("Pairs per group:", len(diffs) // 6, "  Reversals:", len(full), "of", len(diffs))
    print(
        "Reproduced by total cap:",
        len(full & approx),
        "including all",
        len(large),
        "large reversals",
    )
    print("Earlier stop:", len(sets["earlier"]), "  Both stops:", len(sets["earlier"] & full))
    stats = load("competition_batches.csv")
    comp = load("same_pairs.csv")
    planner = "FieldsOnly51"
    for g, rule, endpoint, n, nrev, win in [
        ("masonry", "Marginal", "full", 42, 42, 0),
        ("masonry", "Marginal", "earlier", 42, 9, 23),
        ("bfdd", "NormArc", "full", 8, 0, 3),
    ]:
        rows = [
            x
            for x in stats
            if x["graph"] == "segment"
            and x["source"] == g
            and x["timing"] == endpoint
            and x["arm"] == planner
            and x["opponent"] == rule
        ]
        assert len(rows) == len(set(x["batch"] for x in rows)) == n
        assert all(batches[g, x["batch"]] == int(x["n"]) for x in rows)
        reverse = sum(float(x["U"]) * float(x["O"]) < 0 for x in rows)
        assert reverse == nrev
        assert sum(float(x["O"]) > 0 for x in rows) == win
        assert sum(float(x["U"]) > 0 for x in rows) == win + nrev
        cap = "terminal" if endpoint == "full" else "smaller_spend"
        (pair,) = [
            v
            for v in comp
            if v["arm"] == planner
            and v["source"] == g
            and v["leader"] == "O"
            and v["opponent"] == rule
            and v["cap"] == cap
        ]
        for k in ("O", "U"):
            assert close(sum(float(x[k]) * int(x["n"]) for x in rows) / counts[g], pair[k])
        print(
            f"{g}, {endpoint}, {rule}: {reverse}/{n} reversals, simulated charges {float(pair['charge']):.2f} vs {float(pair['other_charge']):.2f}"
        )
    v = means["masonry", planner]
    strongest = max(methods, key=lambda r: float(means["masonry", r]["U"]))
    assert strongest == "StoppedGlobalPoint"
    w = means["masonry", strongest]
    score = float(v["U"]) - float(w["U"])
    length = float(v["assigned_px"]) - float(w["assigned_px"])
    assert round(score, 2) == 4.01 and round(length, 2) == -5.92
    print(
        f"Masonry vs {strongest}: {score:+.2f} pp on U, {length:+.2f} assigned pixels per photograph"
    )
    table = load("increment_totals.csv")
    (late,) = [
        x
        for x in table
        if x["source"] == "masonry"
        and x["arm"] == planner
        and x["leader"] == "O"
        and x["queue"] == "Marginal"
        and x["phase"] == "after"
    ]
    assert int(float(late["opposed"])) == 1409 and int(float(late["actions"])) == 2788
    assert round(100 * float(late["opposed"]) / float(late["actions"]), 1) == 50.5
    assert round(100 * float(late["dG"]) / float(late["L"]), 2) == 6.24
    print("Opposite score changes after matched spending: 1,409/2,788 (50.5%)")
    demo = json.loads((dat / "example.json").read_text(encoding="utf-8-sig"))
    a, b = demo["scores"]
    D = demo["reference"]
    for row in [a, b]:
        L = row["submitted"]
        H = row["hit"]
        G = row["covered"]
        T = row["allocated"]
        assert close(100 * 2 * H * G / (H * D + G * L), row["O"]) and close(
            100 * 2 * T / (D + L), row["U"]
        )
    dl = b["submitted"] - a["submitted"]
    dh = b["hit"] - a["hit"]
    dt = b["allocated"] - a["allocated"]
    assert (round(dl, 2), round(100 * dh / dl, 1), round(dl * a["U"] / 200, 2), dt) == (
        39.61,
        86.2,
        8.35,
        0.0,
    )
    assert (round(b["O"] - a["O"], 2), round(b["U"] - a["U"], 2)) == (0.52, -3.69)
    print("Action 80 in image 785: +0.52 pp on O, -3.69 pp on U. No new coverage.")
    print("All comparison checks passed.")


if __name__ == "__main__":
    check()
