"""Comparator calculations for the alternative stopping points. Run after the main replay."""

from pathlib import Path
import sys
import subprocess

path = Path(__file__).resolve().parent
base = path.parent


def run(script, *args):
    subprocess.run(
        [sys.executable, "-B", "-s", "-X", "utf8", str(path / (script + ".py")), *map(str, args)],
        check=True,
        cwd=path,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not use -O")
    out = path / "results"
    run("comparator", "--source", base, "--out", out)
    run("build_timing", "--root", base, "--out", out)
    run("timing_check", "--numbers", out, "--root", base, "--write")
