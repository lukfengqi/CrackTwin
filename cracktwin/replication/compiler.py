"""Build a CPU-only C++17 library inside a disposable working directory."""

import os
import shutil
import subprocess
from pathlib import Path


def build_library(source: Path, folder: Path) -> Path:
    """Return the path of the compiled shared library. All paths are local."""
    source = source.resolve(strict=True)
    folder = folder.resolve(strict=True)
    binpath = folder / (source.stem + (".dll" if os.name == "nt" else ".so"))
    env = dict(os.environ)
    if os.name == "nt" and not (shutil.which("g++") or shutil.which("clang++")):
        c = shutil.which("cl")
        if not c or not (env.get("INCLUDE") and env.get("LIB")):
            roots = [
                Path(os.environ.get(x, y)) / "Microsoft Visual Studio"
                for x, y in [
                    ("ProgramFiles(x86)", "C:/Program Files (x86)"),
                    ("ProgramFiles", "C:/Program Files"),
                ]
            ]
            clpaths = [
                p for root in roots for p in root.glob("*/*/VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe")
            ]
            assert clpaths, "A C++17 compiler is needed for the native replication tools."
            c = max(
                clpaths, key=lambda z: tuple(int(part) for part in z.parents[3].name.split("."))
            )
            vc = c.parents[3]
            base = (
                Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)"))
                / "Windows Kits/10"
            )
            sdk = max(
                (
                    v
                    for v in (base / "Include").iterdir()
                    if (base / "Lib" / v.name / "um/x64/kernel32.lib").is_file()
                    and (v / "ucrt/stdio.h").is_file()
                ),
                key=lambda z: tuple(map(int, z.name.split("."))),
            )
            env["INCLUDE"] = os.pathsep.join(
                map(str, [vc / "include", sdk / "ucrt", sdk / "um", sdk / "shared"])
            )
            env["LIB"] = os.pathsep.join(
                map(
                    str,
                    [
                        vc / "lib/x64",
                        base / "Lib" / sdk.name / "ucrt/x64",
                        base / "Lib" / sdk.name / "um/x64",
                    ],
                )
            )
            env["PATH"] = str(c.parent) + os.pathsep + env["PATH"]
        cmd = [
            str(c),
            "/nologo",
            "/O2",
            "/fp:precise",
            "/EHsc",
            "/LD",
            "/MT",
            "/std:c++17",
            str(source),
            "/Fe:" + binpath.name,
        ]
    else:
        c = shutil.which("g++") or shutil.which("clang++") or "c++"
        cmd = [c, "-std=c++17", "-O3", "-shared", "-fPIC", str(source), "-o", str(binpath)]
    subprocess.run(cmd, env=env, cwd=folder, check=True)
    return binpath
