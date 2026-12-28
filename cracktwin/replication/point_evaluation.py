"""Point-level alternative on frozen paths. Run with CPython 3.11+ and NumPy.
No learning. No source imagery. Optional C++ implementation requires a C++17 compiler.
Default reads compressed point adjacency files from data/ and writes the numerical
ledger in results/. Aggregate statistics are computed separately in sensitivity.py.
"""

from pathlib import Path
import os
import sys
import ctypes
import math
import hashlib
import json
import csv
import io
import gzip
import lzma
import tempfile

for k in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

if not __debug__:
    raise RuntimeError("Assertions are required")
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RES = HERE / "results"
GROUPS = {"dev": 33, "pagg": 9, "masonry": 42, "bfdd": 8, "hrcds": 15, "mm1000": 16}


def compile_engine(folder):
    source = HERE / "pointflow.cpp"
    from compiler import build_library

    binpath = build_library(source, folder)
    proc = ctypes.CDLL(str(binpath)).allocate_points
    I, V = ctypes.c_int, ctypes.c_void_p
    proc.argtypes = [I] * 4 + [V] * 6 + [I, V]
    proc.restype = I
    return proc


def graph(proc, h, w, p, j, k, rows, r):
    val = np.zeros(6, "f8")
    ptr = [x.ctypes.data for x in (h, w, p, j, k, rows)]
    code = proc(len(h), len(w), len(j), len(rows), *ptr, r, val.ctypes.data)
    assert code == 0 and np.isfinite(val).all() and abs(val[3] - val[5]) < 1.0e-7
    return val


def selftest(proc):
    rand = np.random.default_rng(333412)
    for N in range(1, 10):
        for _ in range(15):
            h = rand.random(N)
            w = rand.random(15)
            rad = rand.integers(1, 6, (N, len(w)), dtype="u1")
            ii, j = np.where(rad <= 3)
            p = np.cumsum(np.r_[0, np.bincount(ii, minlength=N)], dtype="i4")
            k = rad[ii, j]
            rows = np.arange(N, dtype="i4")
            for r in [1, 2, 3]:
                L, H, G, T, D, cut = graph(proc, h, w, p, j.astype("i4"), k, rows, r)
                mat = rad <= r
                opts = []
                for m in range(1 << N):
                    side = ((m >> rows) & 1).astype(bool)
                    opts.append(h[~side].sum() + w[mat[side].any(0)].sum())
                np.testing.assert_allclose(
                    [L, H, G, T, D],
                    [h.sum(), h[mat.any(1)].sum(), w[mat.any(0)].sum(), min(opts), w.sum()],
                    atol=1e-8,
                    rtol=0.0,
                )
    print("405 random point-level flow checks passed.", flush=True)


def read_npz(stream):
    size = int.from_bytes(stream.read(8), "little")
    assert 0 < size < 500000000
    with np.load(io.BytesIO(stream.read(size)), allow_pickle=False) as a:
        return {k: a[k] for k in a}


def compute(proc, tag, recs):
    output = []
    tested = 0
    maxresidual = 0.0
    edges = 0
    points = 0
    images = 0
    with lzma.open(DATA / ("point_" + tag + ".xz"), "rb") as f:
        for b in range(GROUPS[tag]):
            g = read_npz(f)
            doc = recs[tag, b]
            paths = doc["paths"]
            names = ["R51C/plan", "FieldsOnly51/plan"] + sorted(
                x for x in paths if x.startswith("sharedA/")
            )
            assert len(names) == 18
            for im, page in enumerate(doc["pages"]):
                images += 1
                number, D, _, rows, cols = page

                def rv(k, t):
                    return np.ascontiguousarray(g[str(number) + "_" + k], dtype=t)

                h = rv("wt", "f8")
                w = rv("ref", "f8")
                j = np.cumsum(rv("shift", "i4"), dtype="i4")
                reg = rv("rad", "u1")
                p = np.cumsum(np.r_[0, rv("degree", "i4")], dtype="i4")
                layers = np.cumsum(np.r_[0, rv("parts", "i4")], dtype="i4")
                assert (
                    len(layers) == len(rows) + 1 and len(p) == len(h) + 1 and layers[-1] == len(h)
                )
                assert p[-1] == len(j) == len(reg) and abs(w.sum() - D) < 1e-7
                assert (j >= 0).all() and (j < len(w)).all()
                assert (reg >= 1).all() and (reg <= 3).all()
                edges += len(j)
                points += len(h)
                cache = {}
                for name in names:
                    keep = tuple(sorted(m for u, m, dx in paths[name] if u == im))
                    label = name.split("/")[0] if name.endswith("/plan") else name.split("/")[1]
                    if keep not in cache:
                        uses = (
                            np.concatenate(
                                [np.arange(layers[k], layers[k + 1], dtype="i4") for k in keep]
                            )
                            if keep
                            else np.array([], dtype="i4")
                        )
                        result = []
                        for radius in [1, 2, 3]:
                            L, H, G, T, Dr, cut = graph(proc, h, w, p, j, reg, uses, radius)
                            maxresidual = max(maxresidual, abs(T - cut))
                            O = 2 * H * G / (H * D + G * L) if H * D + G * L > 0 else 0.0
                            V = 2 * T / (L + D)
                            assert (
                                V <= O + 1e-8 and abs(D - Dr) < 1e-7 and 0 <= T <= min(H, G) + 1e-7
                            )
                            if radius == 2:
                                vals = [
                                    math.fsum(rows[k][2] for k in keep),
                                    math.fsum(rows[k][4] for k in keep),
                                    math.fsum(
                                        mass
                                        for mass, indices in cols
                                        if not set(indices).isdisjoint(keep)
                                    ),
                                ]
                                np.testing.assert_allclose([L, H, G], vals, atol=1e-6, rtol=0)
                            if result:
                                assert V >= result[-1][-1] - 1e-9 and O >= result[-1][-2] - 1e-9
                            result.append([L, H, G, T, O, V])
                        cache[keep] = result
                    for radius, answer in enumerate(cache[keep], 1):
                        output.append([tag, b, number, label, radius, D, *answer])
                tested += len(cache) * 3
        assert not f.read(1)
    print(tag, images, points, edges, tested, maxresidual, flush=True)
    return output, dict(
        images=images,
        samples=points,
        links=edges,
        distinct_flows=tested,
        max_abs_cut_error=maxresidual,
    )


def main():
    fn = DATA / "contact_graphs.json.gz"
    assert (
        hashlib.sha256(fn.read_bytes()).hexdigest()
        == "a65c57f47758a81efdefe39c4d763b5495a283d5698a572514ee696487d2ebc1"
    )
    with gzip.open(fn, "rt", encoding="utf8") as f:
        cases = json.load(f)["records"]
    recs = {(r["source"], r["batch"]): r for r in cases}
    RES.mkdir(exist_ok=True)
    part = Path(tempfile.mkdtemp(prefix="pointflow_", dir=RES))
    # Windows holds a loaded DLL open until the process exits.
    proc = compile_engine(part)
    selftest(proc)
    if "--test" in sys.argv:
        return
    book = {}
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow("source batch image method radius D L H G Tpoint O V".split())
    for key in GROUPS:
        rows, book[key] = compute(proc, key, recs)
        writer.writerows(rows)
        book[key]["sha256"] = hashlib.sha256(
            (DATA / ("point_" + key + ".xz")).read_bytes()
        ).hexdigest()
    assert sum(q["images"] for q in book.values()) == 1437
    bits = gzip.compress(out.getvalue().encode(), compresslevel=6, mtime=0)
    (RES / "point_scores.csv.gz").write_bytes(bits)
    (RES / "point_checks.json").write_text(json.dumps(book, indent=2) + "\n", encoding="utf8")
    print("Replayed", len(out.getvalue().splitlines()) - 1, "rows.", flush=True)


if __name__ == "__main__":
    main()
