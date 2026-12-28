"""Compare a completed replay with the numerical archive distributed with the article."""

from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "docs" / "results" / "numbers"
# These six files are immutable study records. They do not represent new model fits.
INPUTS = {
    "R52_Paired.csv": "R52_Paired.csv",
    "R52_Ranking.csv": "R52_Ranking.csv",
    "roles.csv": "roles.csv",
    "uniform.csv": "uniform/uniform.csv",
    "step_paired.csv": "step/paired.csv",
    "price_paired.csv": "price/paired.csv",
}


def raw(p):
    b = p.read_bytes()
    return gzip.decompress(b) if p.suffix == ".gz" else b


def require(ok, note):
    if not ok:
        raise ValueError(note)


def close(a, b):
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
        return (
            math.isfinite(x)
            and math.isfinite(y)
            and math.isclose(x, y, abs_tol=1e-8, rel_tol=1e-10)
        )
    except (TypeError, ValueError):
        return False


def compare_json(a, b, path):
    if isinstance(a, dict):
        require(isinstance(b, dict) and a.keys() == b.keys(), f"{path}: keys differ")
        for k in a:
            compare_json(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        require(isinstance(b, list) and len(a) == len(b), f"{path}: list sizes differ")
        for i, (v, w) in enumerate(zip(a, b, strict=True)):
            compare_json(v, w, f"{path}/{i}")
    else:
        require(close(a, b), f"{path}: values differ")


def compare(expected, observed):
    ref, cur = raw(expected), raw(observed)
    if ref == cur:
        return "exact"
    if expected.suffix == ".json":
        compare_json(json.loads(ref), json.loads(cur), expected.name)
    elif expected.suffix == ".npz":
        import numpy as np

        with np.load(expected, allow_pickle=False) as x, np.load(observed, allow_pickle=False) as y:
            require(set(x.files) == set(y.files), f"{expected.name}: keys differ")
            for k in x.files:
                if x[k].dtype.kind in "fc":
                    np.testing.assert_allclose(
                        x[k], y[k], atol=1e-8, rtol=1e-10, equal_nan=False, err_msg=k
                    )
                else:
                    np.testing.assert_array_equal(x[k], y[k], err_msg=k)
    else:

        def rows(data):
            return csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))

        for i, (a, b) in enumerate(zip_longest(rows(ref), rows(cur)), 1):
            require(
                a is not None and b is not None and len(a) == len(b),
                f"{expected.name}: row {i} has different shape",
            )
            for j, (x, y) in enumerate(zip(a, b, strict=True), 1):
                require(close(x, y), f"{expected.name}: mismatch at row {i}, column {j}")
    return "tolerance"


def check(directory):
    res = directory / "results"
    info = json.loads((res / "verified_run.json").read_bytes())
    inputs = ROOT / "data/INPUT_SHA256.txt"
    require(
        info["inputs"] == 41
        and info["manifest_sha256"] == hashlib.sha256(inputs.read_bytes()).hexdigest(),
        "Input set differs",
    )
    replay = json.loads((res / "replay.json").read_bytes())
    require(
        replay["trace_count"] == 5166 and replay["full_and_truncated_pairs"] == 10455,
        "Trace counts differ",
    )
    require(replay["max_absolute_error"] < 1.0e-7, "Excess replay residual")
    exact = 0
    generated = 0
    for path in sorted(TABLES.iterdir()):
        if path.name in INPUTS:
            require(
                path.read_bytes() == (ROOT / "data" / INPUTS[path.name]).read_bytes(),
                f"{path.name}: changed study input",
            )
            continue
        files = [
            f
            for base in (res, directory / "comparator")
            for name in sorted({path.name, path.name.removesuffix(".gz")})
            if (f := base / name).is_file()
        ]
        require(len(files) == 1, f"Missing or ambiguous output: {path.name}")
        exact += int(compare(path, files[0]) == "exact")
        generated += 1
    require(generated == 29, "Expected 29 generated tables")
    print(
        f"PASS | {generated} regenerated tables ({exact} byte matches after decompression) | {len(INPUTS)} archived records"
    )
    print(
        f"Traces {replay['trace_count']:,} | paired prefixes {replay['full_and_truncated_pairs']:,} | max error {replay['max_absolute_error']:.3g}"
    )
    print(
        "Sample assignments:",
        "recomputed from adjacency" if info["point_graphs_rebuilt"] else "loaded from cache",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="The output directory created by tools/reproduce.py")
    check(parser.parse_args().run)
