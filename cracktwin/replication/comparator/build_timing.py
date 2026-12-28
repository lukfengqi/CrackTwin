"""Reconstruct batch sums for the timing and comparator audit from the unchanged archive.
Requires Python 3.12, NumPy, replay.py and the numerical replication data/.
Supply --root path/to/replication --out path/to/Numbers. No model calls.
"""

import argparse
import csv
import gzip
import hashlib
import json
import sys
import os
from pathlib import Path

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replay import replay, upto

if not __debug__:
    raise RuntimeError("Run without -O")


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def build(root, out):
    dat = root / "data"
    checked = {}
    for line in (root / "INPUT_SHA256.txt").read_text(encoding="utf8").splitlines():
        h, key = line.split(None, 1)
        if key.startswith("data/"):
            key = key[5:]
        checked[key] = h

    def source(key):
        path = dat / key
        assert digest(path) == checked[key], key
        return path

    with np.load(source("price/ledger.npz"), allow_pickle=False) as obj:
        n, src, bid, configs, alt, L = [
            obj[k] for k in ("n", "source", "batch", "arms", "alternatives", "sums")
        ]
    plans = configs[:2].tolist()
    methods = [str(z).split("Cal_")[-1] for z in alt[1:]]
    names = plans + methods
    assert plans == ["R51C", "FieldsOnly51"] and methods == sorted(methods) and len(methods) == 16
    assert L.shape == (123, 4, 5, 17, 2, 2, 6) and len(src) == len(bid) == len(n) == 123
    with np.load(source("step/scores.npz"), allow_pickle=False) as obj:
        assert all(
            np.array_equal(obj[k], v)
            for k, v in [("n", n), ("source", src), ("batch", bid), ("versions", configs)]
        )
        expected = obj["sum"][:, :, :2, 0, :, :]
        seeds = obj["seeds"]
    assert list(seeds) == [-1, 46031, 46037, 46049]

    def graphs(which):
        with gzip.open(source(which + ".json.gz"), "rt", encoding="utf8") as f:
            obj = json.load(f)
        return {(z["source"], int(z["batch"])): z for z in obj["records"]}

    full = graphs("contact_graphs")
    single = graphs("seed_graphs")
    assert full.keys() == single.keys() and len(full) == 123
    # Axes are batch, run, method, integer cap, metric. Values are sums of photo scores.
    scores = np.full((123, 4, 18, 31, 2), np.nan)
    # These are margin sums at the common charge of each planner-rule pair.
    early = np.full((123, 4, 2, 16, 2), np.nan)
    maxerr = 0.0

    def eq(x, y):
        nonlocal maxerr
        err = float(np.max(np.abs(np.asarray(x) - np.asarray(y))))
        assert err < 1e-7, err
        maxerr = max(maxerr, err)

    for j, (s, b, num) in enumerate(zip(src, bid, n)):
        row = (str(s), int(b))
        for which, runset in [(full, [0]), (single, [1, 2, 3])]:
            pages, paths = which[row]["pages"], which[row]["paths"]
            cache = [{} for pg in pages]
            assert len(pages) == num
            for r in runset:
                streams = []
                for k, method in enumerate(names):
                    label = (
                        str(r - 1) + "/" + method
                        if r
                        else method + "/plan"
                        if k < 2
                        else "sharedA/" + method
                    )
                    arr = replay(pages, paths[label], cache)
                    streams.append(arr)
                    a = upto(arr, num * np.arange(31))
                    scores[j, r, k] = a[:, :2]
                    eq(a[0, :2], 0.0)
                    if k < 2:
                        eq(a[:, :2], expected[j, r, k])
                    eq(a[-1, :6], L[j, r, k, 0, 0, 0] if k < 2 else L[j, r, 0, k - 1, 1, 0])
                for k in [0, 1]:
                    for c in range(16):
                        p, q = streams[k], streams[c + 2]
                        limit = min(p[0][-1], q[0][-1])
                        first, second = upto(p, limit), upto(q, limit)
                        eq(first[:6], L[j, r, k, c + 1, 0, 1])
                        eq(second[:6], L[j, r, k, c + 1, 1, 1])
                        early[j, r, k, c] = first[:2] - second[:2]
        if j % 25 == 0:
            print("batches", j + 1, "max error", maxerr, flush=True)
    assert np.isfinite(scores).all() and np.isfinite(early).all()
    with source("control_prefix.csv").open("r", encoding="utf-8-sig", newline="") as h:
        ver = list(csv.DictReader(h))
    assert len(ver) == 6 * 17 * 31
    for v in ver:
        keep = src == v["source"]
        eq(
            scores[keep, 0, names.index(v["method"]), int(v["cap"])].sum(0) / n[keep].sum(),
            [float(v["O"]), float(v["U"])],
        )
    totals = scores[:, :, :, 30]
    pre = scores[:, :, :, 1:].mean(3)

    def diffs(x):
        return x[:, :, :2, None, :] - x[:, :, None, 2:, :]

    values = np.stack((diffs(totals), diffs(pre), early), axis=0)
    assert values.shape == (3, 123, 4, 2, 16, 2)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "timing_sums.npz"
    d = dict(
        source=src,
        batch=bid,
        n=n,
        seeds=seeds,
        arms=np.array(plans),
        controls=np.array(methods),
        timing=np.array(["terminal", "mean_prefix", "smaller_spend"]),
        photo_differences=values,
    )
    if target.exists():
        with np.load(target, allow_pickle=False) as z:
            assert set(z.files) == set(d)
            for k, v in d.items():
                if k == "photo_differences":
                    eq(z[k], v)
                else:
                    assert np.array_equal(z[k], v)
    else:
        with target.open("xb") as f:
            np.savez_compressed(f, **d)
    print(
        json.dumps(
            dict(
                paths=123 * 4 * 18,
                paired_limits=123 * 4 * 2 * 16,
                ordinary_prefix_rows=len(ver),
                maximum_absolute_error=maxerr,
                bytes=target.stat().st_size,
                sha256=digest(target),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    build(args.root, args.out)
