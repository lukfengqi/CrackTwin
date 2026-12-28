"""Rebuild the restricted planner's queue from the public Crack900 batch 24."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "43c6fc57cb49c5869ea239615195f6ffcc62268e4445abdae3eea36c8f55b5bf"


def worker(folder):
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from cracktwin.planning import solve

    data = ROOT / "demo_data/masonry_24.npz"
    if hashlib.sha256(data.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Unexpected planner input")
    photos = [{} for _ in range(12)]
    with np.load(data, allow_pickle=False) as archive:
        for name in archive:
            view, key = name.split("_", 1)
            photos[int(view[1:])][key] = archive[name]
    cfg = json.loads((ROOT / "configs/restricted.json").read_text("utf-8"))
    path = solve(photos, cfg, folder)
    with (folder / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(path, stream)


def score_planned_route(path):
    """Only the evaluator has access to the archived contact graph."""
    import numpy as np

    sys.path.insert(0, str(ROOT / "cracktwin"))
    sys.path.insert(0, str(ROOT / "cracktwin/replication"))
    from replay import replay

    with gzip.open(ROOT / "data/contact_graphs.json.gz", "rt", encoding="utf-8") as stream:
        records = json.load(stream)["records"]
    (batch,) = [r for r in records if r["source"] == "masonry" and r["batch"] == 24]
    pages = batch["pages"]
    compressed = batch["paths"]["FieldsOnly51/plan"]
    # The replay graph only keeps actions visited by a recorded queue, so indices
    # are local to that graph. Match each action against its pre-compression fields.
    last = None
    route = []
    with np.load(ROOT / "demo_data/masonry_24.npz", allow_pickle=False) as archive:
        fields = {k: archive[k] for k in archive if k.endswith(("_L", "_slot", "_risk", "_xy"))}
    for (p, j), (photo, k, dx) in zip(path["order"], compressed, strict=True):
        prefix = f"p{p:02d}_"
        _, slot, length, risk, *_ = pages[photo][3][k]
        xy = fields[prefix + "xy"][j]
        distance = math.dist(last[2], xy) if last is not None and last[:2] == (p, slot) else 0.0
        if (
            p != photo
            or slot != fields[prefix + "slot"][j]
            or abs(length - fields[prefix + "L"][j]) > 1e-8
            or abs(risk - fields[prefix + "risk"][j]) > 1e-7
            or abs(dx - distance) > 1e-7
        ):
            raise RuntimeError("A generated action differs from the compact replay graph")
        last = (p, slot, xy)
        route.append([p, k, distance])
    print("Batch 24 scores at full allowance (percent)")
    for name, actions in (("Restricted", route), ("Marginal", batch["paths"]["sharedA/Marginal"])):
        fees, values, _ = replay(pages, actions, [{} for _ in pages])
        o, u = 100 * values[-1, :2] / len(pages)
        if name == "Restricted" and abs(fees[-1] - path["cost"]) > 1e-8:
            raise RuntimeError("Charge differs from replay")
        print(f"{name:12s} O = {o:.4f}   U = {u:.4f}   batch charge = {fees[-1]:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write the computed route to a new JSON file.")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        worker(args.worker)
        return
    # Run in a child so Windows releases both libraries before the build directory is removed.
    with tempfile.TemporaryDirectory(prefix="cracktwin_") as temp:
        subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", temp], check=True
        )
        computed = json.loads((Path(temp) / "result.json").read_text("utf-8"))
    expected = json.loads((ROOT / "tests/expected/masonry_24.json").read_text("utf-8"))
    for key in ("initial", "order"):
        if computed[key] != expected[key]:
            raise RuntimeError(f"Planner mismatch in {key}")
    if abs(computed["cost"] - expected["cost"]) > 1e-8:
        raise RuntimeError("Final charge mismatch")
    score_planned_route(computed)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(computed, f, indent=2)
            f.write("\n")
    print(
        f"PASS | 12 photographs | 16,739 proposals | {len(computed['order'])} actions | charge {computed['cost']:.8f}"
    )
    print("First four (photo, proposal) pairs:", computed["order"][:4])


if __name__ == "__main__":
    main()
