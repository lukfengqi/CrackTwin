"""Trace one reference-relative reversal using translated curve samples."""

import csv
import json
import math
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
data = here / "data"
out = here / "results"


def read(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sample(poly):
    xy = np.asarray(poly, float)
    v = np.diff(xy, axis=0)
    z = np.linalg.norm(v, axis=1)
    return np.vstack(
        [
            p + dv * ((0.5 + np.arange(k)) / k)[:, None]
            for p, dv, k in zip(xy[:-1], v, np.maximum(1, np.ceil(z / 0.5).astype(int)))
        ]
    )


def reached(a, b):
    return np.min(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2), axis=1) < (2.0 - 1.0e-7) ** 2


def main():
    rows = read(out / "increment_example.csv")
    pool = [
        r
        for r in rows
        if r["queue"] == "Marginal"
        and r["phase"] == "after"
        and int(float(r["old_contact_opposed"])) == 1
    ]
    assert len(pool) == 829
    x = np.array([[float(r[a]) for a in ("dO", "dU")] for r in pool])
    q = np.quantile(x, [0.25, 0.5, 0.75], axis=0)
    d = np.linalg.norm((x - q[1]) / (q[2] - q[0]), axis=1)
    r = pool[d.argmin()]
    info = json.loads((data / "example_geometry.json").read_bytes())
    for a in ["batch", "action", "image", "segment"]:
        assert int(r[a]) == info[a]
    ref = np.array(info["ref"])
    q1 = np.array(info["proposal_points"])
    old = np.vstack([sample(r[1]) for r in info["before"]])
    rw = np.array(info["ref_weights"])
    pw = np.array(info["length_weights"])
    hp = reached(q1, ref)
    w1 = reached(ref, q1)
    past = reached(ref, old)
    assert np.array_equal(hp, info["hit"]) and np.array_equal(w1, info["new_touches"])
    assert not (w1 & ~past).any() and np.array_equal(past, info["prior_cover"])
    assert abs(pw[hp].sum() - float(r["dH"])) < 1.0e-7
    assert abs(pw.sum() - float(r["L"])) < 1.0e-7
    assert abs(rw[w1].sum() - float(r["dY"])) < 1.0e-7
    D = float(
        next(
            z
            for z in read(data / "photographs.csv")
            if z["image"] == r["image"] and z["method"] == r["queue"]
        )["ref_length"]
    )
    pts = []
    for action in [info["action"] - 1, info["action"]]:
        rr = [
            z
            for z in rows
            if z["image"] == r["image"] and z["queue"] == r["queue"] and int(z["action"]) <= action
        ]
        L, H, G, T, so, su = [
            math.fsum(float(z[a]) for z in rr) for a in ("L", "dH", "dG", "dT", "dO", "dU")
        ]
        assert (
            abs(2 * H * G / (H * D + G * L) - so) < 1.0e-10 and abs(2 * T / (D + L) - su) < 1.0e-10
        )
        pts.append(
            dict(action=action, submitted=L, hit=H, covered=G, allocated=T, O=so * 100, U=su * 100)
        )
    summary = dict(
        n=len(pool),
        image=info["image"],
        batch=info["batch"],
        action=info["action"],
        segment=info["segment"],
        reference=D,
        medians=q[1].tolist(),
        iqr=(q[2] - q[0]).tolist(),
        distance=d.min(),
        scores=pts,
        increment=dict(
            (key, float(r[key]))
            for key in ["L", "dH", "dG", "dT", "dY", "dO", "dU", "price", "exterior"]
        ),
    )
    print(json.dumps(summary, indent=2))
    (out / "example.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
