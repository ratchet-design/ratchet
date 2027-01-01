"""Build every native/*.cpp into a library named by a hash of its source (run by `pixi run --frozen build`).

`fm_x.cpp` -> `fm_x_<12 hex digits>.dll` (win) or `libfm_x_<12 hex digits>.so` (linux, and macOS, which loads it under that name too).
The digits cover the source, the headers of native/ it includes and this file. A library that exists is not rebuilt, so a build never
writes a file another process has loaded. fast/kernels.py finds the libraries by lib_path(). Standard library only. Exit 1 when a compile fails.
"""
import glob
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = os.name == "nt"
# x86-64-v3 (AVX2, FMA, BMI2: Intel Haswell 2013 and AMD Excavator 2015 on) is the one target of every library for x86-64, on every system:
# the same instructions everywhere, and fast/kernels.py refuses to load them on an older CPU instead of dying on an illegal instruction.
# Another processor (ARM64) gets the compiler's default; fm_simd.h takes the AVX2 of the sources from SIMDe there.
# lib_path() hashes this file too, so a change of flags builds new libraries.
ARCH = ["-march=x86-64-v3", "-mtune=generic"]
FLAGS = ["-O3", "-DNDEBUG", "-std=c++17", "-fno-math-errno", "-fno-trapping-math", "-shared"]
FLAGS += ["-static", "-static-libgcc", "-static-libstdc++"] if WIN else ["-pthread", "-fPIC", "-fvisibility=hidden"]
# -ffp-contract=off in all of them: the mesh must not depend on what the compiler puts inline, and the exact predicates of fm_tet need every rounding as written
EXTRA = {"fm_surf": ["-ffp-contract=off"], "fm_sweep": ["-ffp-contract=off"], "fm_kernels": ["-ffp-contract=off"], "fm_tet": ["-ffp-contract=off"]}


def compiler():
    """The command up to the sources: the compiler of the pixi environment, else $CXX, else the one of the system."""
    names = {"win32": ["x86_64-w64-mingw32-g++"], "darwin": []}.get(sys.platform, ["x86_64-conda-linux-gnu-g++", "aarch64-conda-linux-gnu-g++"])
    cxx = next(([n] for n in names if shutil.which(n)), None) or shlex.split(os.environ.get("CXX", ""), posix=not WIN) \
        or ["clang++" if sys.platform == "darwin" else "g++"]
    try:
        target = subprocess.run([*cxx, "-dumpmachine"], capture_output=True, text=True).stdout.strip()  # what it builds for, whatever runs this script
    except OSError:
        sys.exit(f"[build] no C++ compiler ({cxx[0]}): run `pixi run --frozen build` in fastmesh, or set CXX")
    if target.startswith(("x86_64", "amd64")):
        return cxx + ARCH + FLAGS
    prefix = os.path.join(os.environ.get("CONDA_PREFIX", ""), "include")
    return cxx + FLAGS + (["-isystem", prefix] if os.path.isdir(os.path.join(prefix, "simde")) else [])


def lib_path(stem):
    """Where the library made from the current native/<stem>.cpp belongs."""
    h, todo = hashlib.sha1(), [os.path.join(HERE, stem + ".cpp"), os.path.abspath(__file__)]
    for p in todo:
        with open(p, "rb") as f: text = f.read()
        h.update(text)
        for m in re.findall(rb'^[ \t]*#[ \t]*include[ \t]*"([^"/]+)"', text, re.M):
            q = os.path.join(HERE, m.decode())
            if q not in todo and os.path.exists(q): todo.append(q)
    name = f"{stem}_{h.hexdigest()[:12]}"
    return os.path.join(HERE, name + ".dll" if WIN else f"lib{name}.so")


def main():
    rc, cmd = 0, None
    for src in sorted(glob.glob(os.path.join(HERE, "*.cpp"))):
        stem = os.path.splitext(os.path.basename(src))[0]
        out = lib_path(stem)
        name = os.path.basename(out)
        if os.path.exists(out):
            print(f"[build] {name} up to date", flush=True)
            continue
        tmp = os.path.join(HERE, f"tmp{os.getpid()}_{name}")  # same suffix: the .gitignore rule covers it
        cmd = cmd or compiler()
        p = subprocess.run(cmd + EXTRA.get(stem, []) + ["-o", tmp, src])
        if p.returncode != 0 or not os.path.exists(tmp):
            print(f"[build] FAILED {stem} (exit {p.returncode})", flush=True)
            if os.path.exists(tmp):
                os.remove(tmp)
            rc = 1
            continue
        os.replace(tmp, out)
        print(f"[build] built {name}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
