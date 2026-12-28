"""One-sided certificate for choosing a complete queue in each batch.

A linear combination of the two score margins bounds their minimum from above.
A different queue may maximize this combination in each batch. We minimize that
upper bound over all weights. This calculation uses labels and cannot select a
policy at deployment.
"""

import numpy as np
from replay import DATA, save, read_rows

with np.load(DATA / "price/ledger.npz", allow_pickle=False) as a:
    src, n, bid, p, labels, t = [
        a[k] for k in ("source", "n", "batch", "arms", "alternatives", "sums")
    ]
assert p.tolist() == ["R51C", "FieldsOnly51", "A", "B", "C"]
score = t[:, 0, :, 0, 0, 0, :2]
ctrl = t[:, 0, 0, 1:, 1, 0, :2]
for j in [1, 2, 4]:
    np.testing.assert_allclose(t[:, 0, j, 1:, 1, 0, :2], ctrl, rtol=0, atol=1e-7)
out = []
pol = []


def certificate(x):
    # Each summand is a maximum of affine functions. A subgradient locates
    # a minimum. Re-evaluating this weight alone suffices for an upper bound.
    def result(w):
        a = w * x[:, :, 0] + (1 - w) * x[:, :, 1]
        opt = a.argmax(axis=1)
        q = x[np.arange(len(a)), opt, :]
        return float(a.max(axis=1).sum()), float((q[:, 0] - q[:, 1]).sum()), opt

    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if result(mid)[1] < 0:
            lo = mid
        else:
            hi = mid
    best = min([0.0, 0.5 * (lo + hi), 1.0], key=lambda w: result(w)[0])
    value, _, decision = result(best)
    assert value >= np.max(x.sum(axis=0).min(axis=1)) - 1e-9
    return best, value, decision


for tag in dict.fromkeys(src):
    ix = np.flatnonzero(src == tag)
    sizes = n[ix]
    base = ctrl[ix].sum(0).max(0) / sum(sizes)
    for alt, ix2 in [
        ("calibrated", []),
        ("original", [2, 4]),
        ("with_restricted", [2, 4, 1]),
        ("all_shared", [2, 4, 1, 0]),
    ]:
        data = np.concatenate((ctrl[ix], score[ix][:, ix2]), axis=1)
        names = [str(l).replace("WithField_Cal_", "") for l in labels[1:]] + [
            str(p[j]) for j in ix2
        ]
        x = 100 * (data - sizes[:, None, None] * base[None, None, :]) / sum(sizes)
        w, value, choice = certificate(x)
        out.append(
            dict(
                source=tag,
                pool=alt,
                options=len(names),
                weight_O=w,
                upper_pp=value,
                control_O=100 * base[0],
                control_U=100 * base[1],
                best_fixed_weaker_pp=x.sum(0).min(1).max(),
            )
        )
        for j, k in enumerate(choice):
            pol.append(
                dict(
                    source=tag,
                    pool=alt,
                    batch=int(bid[ix[j]]),
                    n=sizes[j],
                    chosen=names[k],
                    weighted_upper_contribution=w * x[j, k, 0] + (1.0 - w) * x[j, k, 1],
                    O_contribution=x[j, k, 0],
                    U_contribution=x[j, k, 1],
                )
            )
        if alt == "original":
            hist = next(
                r
                for r in read_rows("resolution/limits.csv")
                if r["pool"] == "exact" and r["source"] == tag
            )
            m0 = float(hist["whole_weight"])
            old = (m0 * x[:, :, 0] + (1 - m0) * x[:, :, 1]).max(1).sum()
            assert abs(old - float(hist["whole_upper"])) < 1.0e-6, (tag, old, hist)
            assert value <= old + 1.0e-7
        if tag == "masonry":
            print(out[-1])
save("bounds.csv", out)
save("bound_witness.csv", pol)
