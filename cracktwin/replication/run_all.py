"""Offline numerical reproduction. No network, GPU, models, images or personal data."""

from pathlib import Path
import argparse
import subprocess
import sys
import os
import time
import hashlib
import json

here = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--points",
        action="store_true",
        help="Recompute the sample-level spatial flows with a local C++17 compiler.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip plotting. All numerical checks remain enabled.",
    )
    parser.add_argument(
        "--proof", action="store_true", help="Also render small previews of the figures."
    )
    opt = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Checks are mandatory. Disable Python optimization (-O).")
    ticks = {}
    t0 = time.perf_counter()
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    root = here / "results"
    root.mkdir(exist_ok=True)
    manifest = (here / "INPUT_SHA256.txt").read_text("utf-8").splitlines()
    for line in manifest:
        ref, name = line.split("  ", 1)
        a = (here / name).resolve()
        assert a.is_relative_to(here) and hashlib.sha256(a.read_bytes()).hexdigest() == ref, name
    print("Verified inputs", len(manifest), flush=True)

    def call(name, *args):
        st = time.perf_counter()
        print("Running", name, *args, flush=True)
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(here / (name + ".py")), *args],
            check=True,
            env=env,
            cwd=here,
        )
        ticks[name] = round(time.perf_counter() - st, 3)

    call("test_queue")
    call("audit")
    call("replay")
    call("intervals")
    call("increments")
    call("bounds")
    if opt.points:
        call("point_evaluation")
    call("sensitivity", *(["--fresh"] if opt.points else []))
    call("example")
    if opt.points:
        call("isolated")
    call("competition")
    call("seed_checks")
    call("rules")
    call("charge")
    call("comparator/run")
    if not opt.no_figures:
        call("plots", *(["--proof"] if opt.proof else []))
    ticks["all"] = round(time.perf_counter() - t0, 3)
    info = {
        "modules_seconds_on_this_machine": ticks,
        "python": sys.version.split()[0],
        "point_graphs_rebuilt": opt.points,
        "plots": not opt.no_figures,
        "inputs": len(manifest),
        "manifest_sha256": hashlib.sha256((here / "INPUT_SHA256.txt").read_bytes()).hexdigest(),
    }
    (root / "verified_run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("Checks completed", info, flush=True)


if __name__ == "__main__":
    main()
