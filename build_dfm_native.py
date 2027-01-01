"""Build app/dfm_native.c into a content-hashed shared library for dfm.py (zero runtime DLL deps).
Usage: python build_dfm_native.py   (outputs dfm_native_<12hex>.dll on Windows or libdfm_native_<12hex>.so/.dylib on POSIX)."""
import hashlib
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "dfm_native.c")
WIN = os.name == "nt"
MAC = sys.platform == "darwin"


def lib_name(src=SRC):
    """Library name from the source hash; line endings are made LF first so a CRLF checkout names the same build."""
    with open(src, "rb") as f:
        h = hashlib.sha1(f.read().replace(b"\r\n", b"\n")).hexdigest()[:12]
    if WIN:
        return f"dfm_native_{h}.dll"
    return f"libdfm_native_{h}.dylib" if MAC else f"libdfm_native_{h}.so"


def find_cc():
    if env_cc := os.environ.get("DFM_CC") or os.environ.get("CC"):
        if shutil.which(env_cc) or os.path.isfile(env_cc):
            return env_cc
    candidates = (
        ["x86_64-w64-mingw32-gcc", "gcc", "clang"] if WIN else ["cc", "gcc", "clang"]
    )
    for c in candidates:
        if p := shutil.which(c):
            return p
    if WIN:  # the usual MSYS2 install places (the user's home or the default C:\msys64)
        for root in (os.path.join(os.path.expanduser("~"), "msys64"), os.path.join(os.environ.get("SystemDrive", "C:") + os.sep, "msys64")):
            for sub in ("ucrt64", "mingw64"):
                extra = os.path.join(root, sub, "bin", "gcc.exe")
                if os.path.isfile(extra):
                    return extra
    return None


def build():
    out = os.path.join(HERE, lib_name())
    if os.path.isfile(out):
        print(f"[dfm_native] {os.path.basename(out)} up to date", flush=True)
        return out
    cc = find_cc()
    if not cc:
        print("[dfm_native] no C compiler found (set DFM_CC or install gcc/clang)", file=sys.stderr, flush=True)
        return None
    tmp = os.path.join(HERE, f".tmp_{os.getpid()}_{os.path.basename(out)}")
    flags = ["-O3", "-DNDEBUG", "-std=c11", "-fno-math-errno", "-fno-trapping-math", "-Wall", "-Wextra"]
    # No -march / -mavx2 / -mfma: the kernels are plain scalar C, and the library must load on any x86-64 or ARM CPU.
    if WIN:
        flags += ["-shared", "-static", "-static-libgcc"]
    elif MAC:
        flags += ["-dynamiclib", "-fPIC"]
    else:
        flags += ["-shared", "-fPIC"]
    cmd = [cc, *flags, "-o", tmp, SRC] + ([] if WIN else ["-lm"])
    env = dict(os.environ)
    if WIN:
        cc_dir = os.path.dirname(cc)
        if cc_dir:
            env["PATH"] = cc_dir + os.pathsep + env.get("PATH", "")
    r = subprocess.run(cmd, env=env, text=True)
    if r.returncode != 0 or not os.path.isfile(tmp):
        if os.path.exists(tmp):
            os.remove(tmp)
        print(f"[dfm_native] build failed (exit {r.returncode})", file=sys.stderr, flush=True)
        return None
    os.replace(tmp, out)
    print(f"[dfm_native] built {os.path.basename(out)}", flush=True)
    return out


if __name__ == "__main__":
    sys.exit(0 if build() else 1)
