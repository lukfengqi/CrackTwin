"""Restricted planner. Inputs are numeric prediction fields, without reference masks.

The native engines select an admissible set, then improve the interruptible
presentation order with that set held fixed. Each step is (photo, proposal).
"""

from __future__ import annotations

import ctypes as ct
from pathlib import Path
import math
import numpy as np

from .replication.compiler import build_library

I = ct.c_int
F = ct.c_double
P = ct.c_void_p
NATIVE = Path(__file__).resolve().parent / "native"


class Input(ct.Structure):
    _fields_ = (
        [(key, I) for key in ("n", "m", "ng")]
        + [("d", F)]
        + [
            (key, P)
            for key in (
                "row",
                "col",
                "group",
                "slot",
                "mass",
                "L",
                "h",
                "b",
                "r",
                "xy",
                "fee",
                "tail",
            )
        ]
        + [(key, F) for key in ("reliable", "scale", "dispersion", "credible")]
    )


class Options(ct.Structure):
    _fields_ = [(k, I) for k in ("mode", "greedy", "order", "search")] + [
        (k, F) for k in ("charge", "tau", "conf")
    ]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def photo(arrays: dict):
    """Validate CSR and the dense per-candidate fields before calling C++."""
    n, m = arrays["L"].size, arrays["mass"].size
    require(1 <= n < 2**30 and 1 <= m < 2**30, "invalid size")
    for key, value in arrays.items():
        require(value.dtype.kind in "iuf" and np.isfinite(value).all(), f"bad values in {key}")
    counts = {
        "mass": (m,),
        "row": (n + 1,),
        "stats": (5,),
        "xy": (n, 2),
        "col": (arrays["col"].size,),
    }
    for k in (
        "row",
        "col",
        "group",
        "slot",
        "mass",
        "L",
        "hit",
        "harm",
        "risk",
        "xy",
        "tail",
        "stats",
    ):
        require(arrays[k].shape == counts.get(k, (n,)), f"bad shape for {k}")
    row, col = arrays["row"], arrays["col"]
    require(
        row[0] == 0 and row[-1] == len(col) and np.all(row[1:] >= row[:-1]),
        "invalid CSR row pointers",
    )
    for k, limit in (("row", 2**31), ("col", m), ("group", 2 * n + 1), ("slot", 4)):
        a = arrays[k]
        require(a.dtype.kind in "iu" and np.all((0 <= a) & (a < limit)), f"invalid index in {k}")
    for k in ("mass", "hit", "harm", "risk", "tail"):
        require(np.all(arrays[k] >= 0), f"negative {k}")
    length = arrays["L"]
    den, reliable, scale, dispersion, credible = arrays["stats"]
    require(den >= 1 and np.all(length > 0), "invalid lengths")
    fee = 1 + length / 20 + np.minimum(0.5, 2.5 / np.maximum(1.0, length))
    data = [
        arrays[k] for k in ("row", "col", "group", "slot", "mass", "L", "hit", "harm", "risk", "xy")
    ] + [fee, arrays["tail"]]
    storage = [
        np.require(v, dtype="i4" if j < 4 else "f8", requirements=["C", "A"])
        for j, v in enumerate(data)
    ]
    x = Input(
        n,
        m,
        int(arrays["group"].max()) + 1,
        float(den),
        *[a.ctypes.data for a in storage],
        reliable,
        scale,
        dispersion,
        credible,
    )
    return x, storage


def charge(photos, path, allowance):
    """Enforce batch, image, risk and exclusion constraints on complete actions."""
    cost = 0.0
    per_photo = np.zeros(len(photos))
    risks = np.zeros(len(photos))
    used = set()
    last = None
    for index, (p, k) in enumerate(path):
        require(0 <= p < len(photos) and 0 <= k < len(photos[p]["L"]), "unknown proposal")
        a = photos[p]
        length = a["L"][k]
        price = 1 + length / 20 + min(0.5, 2.5 / max(1.0, length))
        slot = a["slot"][k]
        if last is not None:
            pp, ss, xy = last
            price += (
                0.70
                if (p, slot) != (pp, ss)
                else 0.25 * min(1.0, math.dist(xy, a["xy"][k]) / 224.0)
            )
        if cost + price > allowance * len(photos) + 1e-9:
            return float(cost), index
        key = (p, int(a["group"][k]))
        require(key not in used, "repeated exclusion group")
        used.add(key)
        last = p, slot, a["xy"][k]
        per_photo[p] += price
        risks[p] += a["risk"][k]
        require(per_photo[p] <= 60 + 1e-7 and risks[p] <= 100 + 1e-7, "per-photo cap exceeded")
        cost += price
    return float(cost), len(path)


def solve(photos, config, folder):
    """Generate the queue from the same prediction fields as the comparison rules."""
    count = len(photos)
    require(1 <= count <= 96, "invalid batch size")
    fields = [photo(x) for x in photos]  # holds array references throughout both native calls
    views = (Input * count)(*[x for x, _ in fields])
    opts = dict(config)
    cap = float(opts.pop("allowance_per_photo"))
    require(1 <= cap <= 30, "unsupported allowance")
    require(set(opts) == {k for k, _ in Options._fields_}, "invalid configuration")
    cfg = Options(**opts)
    out = np.empty((sum(x.n for x in views) + 1, 2), dtype="i4")
    cues = np.zeros((count, 2), dtype="f8")
    select = ct.CDLL(str(build_library(NATIVE / "selection.cpp", folder))).solveClosure51
    select.argtypes = [F, I, ct.POINTER(Input), ct.POINTER(Options), I, P, P]
    select.restype = I
    size = select(cap, count, views, ct.byref(cfg), len(out), out.ctypes.data, cues.ctypes.data)
    require(0 <= size <= len(out), "native selection failed")
    _, n = charge(photos, out[:size].tolist(), cap)
    seq = out[:n]
    if not n:
        return dict(initial=[], order=[], cost=0.0)
    order = ct.CDLL(str(build_library(NATIVE / "order.cpp", folder))).order51
    order.argtypes = [I, ct.POINTER(Input), I, P, F, P, P]
    order.restype = I
    idx = np.empty(n, dtype="i4")
    stats = np.empty(7, dtype="f8")
    result = order(count, views, n, seq.ctypes.data, cap, idx.ctypes.data, stats.ctypes.data)
    require(result == n and sorted(idx.tolist()) == list(range(n)), "native ordering failed")
    path = seq[idx].tolist()
    cost, stop = charge(photos, path, cap)
    require(stop == n and abs(stats[1] - cost) < 1e-8, "ledger differs from solver")
    return dict(initial=seq.tolist(), order=path, cost=cost)
