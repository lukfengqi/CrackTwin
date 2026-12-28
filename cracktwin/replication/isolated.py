"""Alternative graph with separate copies of reference samples for each proposal.
At radius 2, each row is solved alone with the original point weights. No images.
"""

from pathlib import Path
import sys
import json
import gzip
import lzma
import hashlib
import tempfile
import shutil
import numpy as np

here = Path(__file__).resolve().parent
station = "--station" in sys.argv
spatial = here.parent / "sensitivity_1" if station else here
if station:
    assert here.name == "competition_2" and spatial.is_dir()
    assert shutil.disk_usage(here).free > 140 * 2**30
plan = here / ("PLAN.md" if station else "competition_plan.md")
assert (
    hashlib.sha256(plan.read_bytes()).hexdigest()
    == "af30c8c773d08bc0065ac5a332c92bb5b3e9385dea1a05d2dcc286b4cb3b92d2"
)
sys.path.insert(0, str(spatial))
from point_evaluation import compile_engine, graph, selftest, read_npz, GROUPS

data = spatial / "data"
result = here / "results"
result.mkdir(exist_ok=True)
assert __debug__


def main():
    fn = data / "contact_graphs.json.gz"
    assert (
        hashlib.sha256(fn.read_bytes()).hexdigest()
        == "a65c57f47758a81efdefe39c4d763b5495a283d5698a572514ee696487d2ebc1"
    )
    proof = json.loads(
        ((spatial / "results" if station else data) / "point_checks.json").read_bytes()
    )
    with gzip.open(fn, "rt", encoding="utf8") as fp:
        recs = {(r["source"], r["batch"]): r for r in json.load(fp)["records"]}
    proc = compile_engine(Path(tempfile.mkdtemp(prefix="singles_", dir=result)))
    selftest(proc)
    tab = {}
    err = 0.0
    dif = 0.0
    for tag, count in GROUPS.items():
        p0 = data / ("point_" + tag + ".xz")
        assert hashlib.sha256(p0.read_bytes()).hexdigest() == proof[tag]["sha256"]
        with lzma.open(p0, "rb") as f:
            for b in range(count):
                g = read_npz(f)
                for number, D, bank, rows, cols in recs[tag, b]["pages"]:
                    assert number not in tab

                    def rv(k, t):
                        return np.ascontiguousarray(g[str(number) + "_" + k], dtype=t)

                    h = rv("wt", "f8")
                    w = rv("ref", "f8")
                    j = np.cumsum(rv("shift", "i4"), dtype="i4")
                    r = rv("rad", "u1")
                    p = np.cumsum(np.r_[0, rv("degree", "i4")], dtype="i4")
                    limits = np.cumsum(np.r_[0, rv("parts", "i4")], dtype="i4")
                    assert (
                        len(limits) == len(rows) + 1
                        and len(p) == len(h) + 1
                        and limits[-1] == len(h)
                    )
                    assert p[-1] == len(j) == len(r) and abs(w.sum() - D) < 1e-7
                    hits = np.zeros(len(rows))
                    for mass, inds in cols:
                        hits[inds] += mass
                    z = []
                    for k, row in enumerate(rows):
                        idx = np.arange(limits[k], limits[k + 1], dtype="i4")
                        L, H, G, T, D0, cut = graph(proc, h, w, p, j, r, idx, 2)
                        err = max(err, abs(cut - T))
                        dif = max(
                            dif, abs(L - row[2]), abs(H - row[4]), abs(G - hits[k]), abs(D0 - D)
                        )
                        assert -1e-8 <= T <= min(H, G) + 1e-7 and dif < 1e-6
                        z.append(T)
                    tab[number] = z
            assert not f.read(1)
        print(tag, len(tab), sum(map(len, tab.values())), float(err), float(dif), flush=True)
    assert set(tab) == set(range(1, 1438))
    offset = np.cumsum([0] + [len(tab[i]) for i in range(1, 1438)], dtype="i4")
    caps = np.asarray([t for i in range(1, 1438) for t in tab[i]], dtype="f8")
    assert len(caps) == 53914 == offset[-1]
    if not station:
        with np.load(here / "data/isolated.npz", allow_pickle=False) as ref:
            np.testing.assert_allclose(caps, ref["caps"], atol=1.0e-7, rtol=0.0)
            assert np.array_equal(offset, ref["offset"])
    dest = result / "isolated.npz"
    if station:
        assert not dest.exists()
    np.savez_compressed(dest, offset=offset, caps=caps)
    print(hashlib.sha256(dest.read_bytes()).hexdigest(), dest.stat().st_size)


if __name__ == "__main__":
    main()
