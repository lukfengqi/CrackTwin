"""Replay all 123 review batches using archived proposal contacts and orders."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "cracktwin" / "replication"


def stage(work: Path):
    """Keep relative paths used in the study while leaving the source checkout untouched."""
    manifest = ROOT / "data" / "INPUT_SHA256.txt"
    files = manifest.read_text(encoding="utf-8").splitlines()
    if len(files) != 41:
        raise ValueError("The study replay needs all 41 input files.")
    names = set()
    for line in files:
        expected, name = line.split("  ", 1)
        src = (ROOT / name).resolve()
        if src != ROOT / name or not src.is_relative_to(ROOT / "data") or name in names:
            raise ValueError(f"Invalid input path {name}")
        names.add(name)
        if hashlib.sha256(src.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input differs from the release: {name}")
        dest = work / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    shutil.copyfile(manifest, work / manifest.name)
    for plan in (ROOT / "docs" / "plans").rglob("*.md"):
        target = work / plan.relative_to(ROOT / "docs" / "plans")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(plan, target)
    for item in [
        *ENGINE.glob("*.py"),
        *ENGINE.glob("*.cpp"),
        *(ENGINE / "comparator").glob("*.py"),
    ]:
        target = work / item.relative_to(ENGINE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, target)
    for src, dest in [
        ("cracktwin/flow.py", "flow.py"),
        ("cracktwin/scoring.py", "score_queue.py"),
        ("demo_data/toy_queue.json", "toy_queue.json"),
        ("tests/test_queue.py", "test_queue.py"),
    ]:
        shutil.copyfile(ROOT / src, work / dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--points",
        action="store_true",
        help="Build the C++17 sample-assignment engine and recompute the spatial checks.",
    )
    parser.add_argument(
        "--no-figures", action="store_true", help="Only calculate the numbers, skipping Matplotlib."
    )
    parser.add_argument(
        "--proof", action="store_true", help="Also render small PNG previews of the analysis plots."
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="New output directory. The default is a fresh directory inside outputs/.",
    )
    args = parser.parse_args()
    if args.proof and args.no_figures:
        parser.error("Use either --no-figures or --proof.")
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
        parser.error("Enable Python assertions before running the replay.")
    if args.out is not None:
        target = args.out.resolve()
        if target.exists():
            parser.error("Choose a fresh --out directory to preserve previous runs.")
        target.mkdir(parents=True)
    else:
        (ROOT / "outputs").mkdir(exist_ok=True)
        target = Path(tempfile.mkdtemp(prefix="run_", dir=ROOT / "outputs")).resolve()
    print(f"Run directory: {target}", flush=True)
    command = [sys.executable, "-B", "-X", "utf8", "run_all.py"]
    if args.points:
        command.append("--points")
    if args.no_figures:
        command.append("--no-figures")
    if args.proof:
        command.append("--proof")
    with tempfile.TemporaryDirectory(prefix=".compute_", dir=target) as name:
        work = Path(name).resolve()
        if work.parent != target:
            raise ValueError("Invalid working directory.")
        stage(work)
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
        with (
            (target / "run.log").open("x", encoding="utf-8") as log,
            subprocess.Popen(
                command,
                cwd=work,
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            ) as proc,
        ):
            for line in proc.stdout:
                print(line.rstrip(), flush=True)
                log.write(line)
                log.flush()
            if proc.wait() != 0:
                raise SystemExit(f"Replay failed. See {target / 'run.log'}.")
        info = json.loads((work / "results" / "verified_run.json").read_text("utf-8"))
        assert info["inputs"] == 41 and info["point_graphs_rebuilt"] == args.points
        assert info["plots"] == (not args.no_figures)
        shutil.copytree(work / "comparator" / "results", target / "comparator")
        if not args.no_figures:
            shutil.copytree(work / "figures", target / "figures")
        shutil.copytree(
            work / "results",
            target / "results",
            ignore=shutil.ignore_patterns(
                "pointflow_*", "singles_*", "*.dll", "*.obj", "*.lib", "*.exp", "*.so"
            ),
        )
    print("Verified run:", target / "results" / "verified_run.json")


if __name__ == "__main__":
    main()
