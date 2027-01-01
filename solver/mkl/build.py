"""Build CalculiX 2.24 with Intel MKL PARDISO + SPOOLES + ARPACK on this PC (Windows or Linux, x86-64, no admin rights).

Run from the repository folder:   pixi run fast-solver
Options: --jobs N (make -j, default cores-2)  --no-speed (leave out the solver/ccx_speed.py patches)  --clean (start from fresh sources)
         --skip-env (reuse the build environment as it is)

What it does (everything under <RATCHET_HOME or ~/RatchetDesign>/solver/, or $RATCHET_SOLVER_DIR):
  1. mkl-build/env/   a private pixi environment from conda-forge: gcc + gfortran (MinGW on Windows), make, mkl-devel, spooles (MT), arpack,
                      MKL-backed libblas/liblapack. It does not touch the app's own environment.
  2. mkl-build/src/   ccx_2.24.src.tar.bz2 from calculix.de (the code is checked by its sha256), the two source edits conda-forge also makes for MinGW
                      (no rename()-from-ifport, no clock_gettime), compiled with -DPARDISO.
  3. ccx-mkl/         ccx (ccx.exe) plus the libraries it needs (MKL runtime, gfortran, OpenMP, ARPACK). The app then runs it by itself (contract.ccx_exe()).
The result links Intel MKL, which is redistributable only under Intel's own license: build it on the PC that uses it and never ship it.
"""
import argparse, hashlib, os, platform, re, shutil, subprocess, sys, tarfile, urllib.request
from pathlib import Path

URL = "http://www.dhondt.de/ccx_2.24.src.tar.bz2"
SHA256 = "90a95f50814f12737cf47e39eb4a68f17592fa767453b85ab26d64dc95173bb8"  # of the code in the archive (code_sha256): calculix.de packs the same version anew now and then, with other build files
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("RATCHET_SOLVER_DIR") or Path(os.environ.get("RATCHET_HOME") or Path.home() / "RatchetDesign") / "solver")  # where contract.ccx_exe() looks
BUILD = ROOT / "mkl-build"
ENV_DIR = BUILD / "env"
PREFIX = ENV_DIR / ".pixi" / "envs" / "default"
SRC_DIR = BUILD / "src"
OUT = ROOT / "ccx-mkl"
LOG = BUILD / "build.log"
WIN = os.name == "nt"
CCX = OUT / ("ccx.exe" if WIN else "ccx")

PIXI_TOML = f"""[workspace]
name = "ratchet-ccx-mkl-build"
channels = ["conda-forge"]
platforms = ["{'win-64' if WIN else 'linux-64'}"]

[dependencies]
gcc_{'win-64' if WIN else 'linux-64'} = "*"
gfortran_{'win-64' if WIN else 'linux-64'} = "*"
{'intel-openmp' if WIN else 'patchelf'} = "*"
make = "*"
mkl-devel = "*"
spooles = ">=2.2"
arpack = "*"
libblas = {{ version = "*", build = "*mkl" }}
liblapack = {{ version = "*", build = "*mkl" }}
"""

if WIN:  # libblas.dll / liblapack.dll are conda-forge's forwarders into mkl_rt, so BLAS and LAPACK (and ARPACK's) run on MKL too
    TOOLS, INCLUDE = "x86_64-w64-mingw32-", "$(P)/Library/include"
    LIBS = ("$(P)/Library/lib/spoolesMT.a $(P)/Library/lib/spooles.a $(P)/Library/mingw-w64/lib/libarpack.dll.a "
            "$(P)/Library/bin/liblapack.dll $(P)/Library/bin/libblas.dll $(P)/Library/lib/mkl_rt.lib -lpthread -lm")
    NEED = ("Library/bin/x86_64-w64-mingw32-gfortran.exe", "Library/lib/mkl_rt.lib", "Library/lib/spoolesMT.a",
            "Library/mingw-w64/lib/libarpack.dll.a", "Library/bin/libblas.dll", "Library/include/mkl_service.h", "Library/include/spooles")
else:
    TOOLS, INCLUDE = "$(P)/bin/x86_64-conda-linux-gnu-", "$(P)/include"
    LIBS = "$(P)/lib/spoolesMT.a $(P)/lib/spooles.a -L$(P)/lib -larpack -llapack -lblas -lmkl_rt -lpthread -lm -ldl -Wl,-rpath,$(P)/lib"
    NEED = ("bin/x86_64-conda-linux-gnu-gfortran", "lib/libmkl_rt.so", "lib/spoolesMT.a", "lib/libarpack.so", "lib/libblas.so", "include/mkl_service.h", "include/spooles")

# upstream's Makefile_MT, as conda-forge uses it, plus -DPARDISO and the MKL include/link lines
MAKEFILE = r"""P = @PREFIX@
CC = @TOOLS@gcc
FC = @TOOLS@gfortran
AR = @TOOLS@ar
CFLAGS = -Wall -O2 -fopenmp -I @INCLUDE@/spooles -I @INCLUDE@ -DARCH="Linux" -DSPOOLES -DARPACK -DPARDISO -DMATRIXSTORAGE -DNETWORKOUT -DUSE_MT=1
FFLAGS = -Wall -O2 -fopenmp -cpp

.c.o :
	$(CC) $(CFLAGS) -c $<
.f.o :
	$(FC) $(FFLAGS) -c $<

include Makefile.inc

SCCXMAIN = ccx_2.24.c
OCCXF = $(SCCXF:.f=.o)
OCCXC = $(SCCXC:.c=.o)
OCCXMAIN = $(SCCXMAIN:.c=.o)

LIBS = @LIBS@

ccx_mkl: $(OCCXMAIN) ccx_mkl.a
	$(FC) $(FFLAGS) -o $@.exe $(OCCXMAIN) ccx_mkl.a $(LIBS)

ccx_mkl.a: $(OCCXF) $(OCCXC) buildinfo.o
	$(AR) vr $@ $?

buildinfo.o: $(OCCXMAIN) $(OCCXF) $(OCCXC)
"""

MKL_RUNTIME = re.compile(r"^(mkl_(rt|core|def|avx2|avx512|avx10|mc3|intel_thread|sequential)\.\d+|libiomp5md|libomp)\.dll$"
                         r"|^libmkl_(rt|core|def|avx2|avx512|avx10|mc3|gf_lp64|intel_lp64|gnu_thread|sequential)\.so[.\d]*$", re.I)

# Linux: gfortran's OpenMP and complex functions are GNU's, and MKL has to be told so before it starts
START = """#!/bin/sh
D=$(dirname "$(readlink -f "$0")")
export MKL_THREADING_LAYER=GNU MKL_INTERFACE_LAYER=GNU,LP64 LD_LIBRARY_PATH="$D/lib"
exec "$D/ccx.bin" "$@"
"""


def say(msg):
    print(f"[build] {msg}", flush=True)


def run(cmd, cwd=None, env=None):
    say("$ " + " ".join(str(c) for c in cmd)[:240])
    with open(LOG, "a", encoding="utf-8", errors="replace") as lg:
        lg.write("\n$ " + " ".join(str(c) for c in cmd) + "\n")
        lg.flush()
        r = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=lg, stderr=subprocess.STDOUT)
    if r.returncode:
        tail = LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
        sys.exit(f"FAILED (exit {r.returncode}): {' '.join(str(c) for c in cmd)[:200]}\n" + "\n".join(tail) + f"\nfull log: {LOG}")


def find_pixi():
    here, exe = Path(sys.executable).parent, "pixi.exe" if WIN else "pixi"
    for cand in (os.environ.get("PIXI_EXE"), shutil.which("pixi"), here / "Scripts" / exe, here / exe, Path.home() / ".pixi" / "bin" / exe):
        if cand and Path(cand).is_file():
            return str(cand)
    sys.exit("pixi not found: install it as the README says (From source), then run  pixi run fast-solver")


def make_env(pixi):
    ENV_DIR.mkdir(parents=True, exist_ok=True)
    (ENV_DIR / "pixi.toml").write_text(PIXI_TOML, encoding="utf-8")
    run([pixi, "install", "--manifest-path", ENV_DIR / "pixi.toml"], env=tool_env(tools=False))
    for need in NEED:
        if not (PREFIX / need).exists():
            sys.exit(f"build environment is missing {need}")


def code_sha256(tarball):
    """One hash of every source file of ccx in the archive, by name; None when it cannot be read."""
    try:
        with tarfile.open(tarball) as t:
            code = {Path(m.name).name: hashlib.sha256(t.extractfile(m).read()).hexdigest() for m in t if m.isfile() and re.search(r"/ccx_2\.24/src/[^/]+\.(c|f|h|inc)$", m.name)}
    except (OSError, EOFError, tarfile.TarError):
        return None
    return hashlib.sha256("\n".join(f"{k} {v}" for k, v in sorted(code.items())).encode()).hexdigest()


def fetch_source(clean):
    tarball = BUILD / "ccx_2.24.src.tar.bz2"
    if not tarball.exists() or code_sha256(tarball) != SHA256:
        say(f"downloading {URL}")
        urllib.request.urlretrieve(URL, tarball)
        got = code_sha256(tarball)
        if got != SHA256:
            tarball.unlink()
            sys.exit(f"the source code in {URL} is not the one this build was checked with: {got or 'the file cannot be read'}")
    if clean and SRC_DIR.exists():
        shutil.rmtree(SRC_DIR)
    if not SRC_DIR.exists():
        SRC_DIR.mkdir(parents=True)
        with tarfile.open(tarball) as t:
            t.extractall(SRC_DIR, filter="data")
    return next(SRC_DIR.glob("*/ccx_2.24/src"))


def edit(path, fn):
    s = path.read_text(encoding="latin-1")
    t = fn(s)
    if t != s:
        path.write_text(t, encoding="latin-1", newline="")


def patch_source(src):
    # same two edits as conda-forge's patches/avoid-ifport.patch and mingw_time.patch
    edit(src / "move.f", lambda s: s.replace("#if defined(__INTEL_COMPILER)\n      use ifport, only: rename\n#endif\n", "")
         .replace("#if defined(__GFORTRAN__) || defined(__INTEL_COMPILER)", "#if defined(__GFORTRAN__)"))
    edit(src / "ccx_2.24.c", lambda s: re.sub(r"^(\s*)(clock_gettime\(.*)$", r"\1// \2", s, flags=re.M))
    # the total-time lines after the commented clock_gettime calls would print garbage: drop the print
    edit(src / "ccx_2.24.c", lambda s: s.replace('printf("Total CalculiX Time: %lf\\n", totalCalculixTime);', ""))
    (src / "Makefile_mkl").write_text(MAKEFILE.replace("@TOOLS@", TOOLS).replace("@INCLUDE@", INCLUDE).replace("@LIBS@", LIBS).replace("@PREFIX@", PREFIX.as_posix()), encoding="utf-8")


def speed_patches(src):
    """solver/ccx_speed.py is ported to 2.24. Run it on a scratch copy of the source first; keep it only if every patch applied."""
    script = HERE.parent / "ccx_speed.py"
    probe = BUILD / "speed-probe"
    if probe.exists():
        shutil.rmtree(probe)
    shutil.copytree(src, probe)
    r = subprocess.run([sys.executable, str(script), str(probe)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    say(f"ccx_speed.py on the 2.24 sources: exit {r.returncode}\n{(r.stdout + r.stderr)[-800:]}")
    shutil.rmtree(probe, ignore_errors=True)
    if r.returncode:
        say("speed patches do not apply to 2.24: skipped")
        return False
    run([sys.executable, str(script), str(src)])
    return True


def tool_env(tools=True):
    """The environment of the build's own programs: not that of the app, which pixi run has set."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CONDA_", "PIXI_")) or k in ("PIXI_HOME", "PIXI_CACHE_DIR")}
    if tools:
        env["PATH"] = os.pathsep.join([str(PREFIX / d) for d in (("Library/bin", "Library/mingw-w64/bin") if WIN else ("bin",))] + [env["PATH"]])
    return env


def compile_ccx(src, jobs):
    exe = src / "ccx_mkl.exe"
    env = tool_env()
    run([PREFIX / ("Library/bin/make.exe" if WIN else "bin/make"), "-f", "Makefile_mkl", f"-j{jobs}"], cwd=src, env=env)
    if not exe.exists():
        sys.exit("make finished but ccx_mkl.exe is missing")
    return exe


def dll_imports(exe, env):
    out = subprocess.run([str(PREFIX / "Library" / "bin" / "x86_64-w64-mingw32-objdump.exe"), "-p", str(exe)], capture_output=True, text=True, env=env, encoding="utf-8", errors="replace").stdout
    return re.findall(r"DLL Name: (\S+)", out)


def install_linux(exe):
    """ccx-mkl/ccx (a start script), ccx.bin and lib/ with every library of the build environment it loads."""
    lib = OUT / "lib"
    shutil.rmtree(OUT, ignore_errors=True)  # a library of an earlier build under another version would stay
    lib.mkdir(parents=True)
    shutil.copy2(exe, OUT / "ccx.bin")
    out = subprocess.run(["ldd", str(exe)], capture_output=True, text=True, env=dict(tool_env(), LD_LIBRARY_PATH=str(PREFIX / "lib")), encoding="utf-8", errors="replace").stdout
    # MKL loads its core / threading / CPU-kernel libraries by name at run time; libblas and liblapack are libmkl_rt under another name, which ldd shows only once
    for n in {*re.findall(r"^\s*(\S+) => ", out, flags=re.M), "libblas.so.3", "liblapack.so.3", *(f.name for f in (PREFIX / "lib").iterdir() if MKL_RUNTIME.match(f.name))}:
        f = PREFIX / "lib" / n
        if not f.exists():
            continue  # the system's own (libc, libm)
        real = f.resolve()
        if not (lib / real.name).exists():
            shutil.copy2(real, lib / real.name)
        if n != real.name:
            (lib / n).symlink_to(real.name)
    run([PREFIX / "bin" / "patchelf", "--set-rpath", "$ORIGIN/lib", OUT / "ccx.bin"])
    CCX.write_text(START, encoding="utf-8")
    CCX.chmod(0o755)
    say(f"installed {CCX} + {len(list(lib.iterdir()))} libraries ({sum(f.stat().st_size for f in lib.iterdir() if not f.is_symlink()) // 2**20} MB)")


def install(exe):
    if not WIN:
        return install_linux(exe)
    env = tool_env()
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exe, OUT / "ccx.exe")
    search = [PREFIX / "Library" / "bin", PREFIX / "Library" / "mingw-w64" / "bin"]
    seen, todo, copied = set(), [OUT / "ccx.exe"], []
    while todo:
        for dll in dll_imports(todo.pop(), env):
            if dll.lower() in seen:
                continue
            seen.add(dll.lower())
            for d in search:
                if (d / dll).is_file():
                    shutil.copy2(d / dll, OUT / dll)
                    copied.append(dll)
                    todo.append(OUT / dll)
                    break
    for d in search:  # MKL loads its core / threading / CPU-kernel libraries by name at run time
        for f in d.iterdir():
            if MKL_RUNTIME.match(f.name) and not (OUT / f.name).exists():
                shutil.copy2(f, OUT / f.name)
                copied.append(f.name)
    say(f"installed {OUT / 'ccx.exe'} + {len(copied)} DLLs ({sum(f.stat().st_size for f in OUT.iterdir()) // 2**20} MB)")


def smoke(exe):
    """Solve a 1-element deck with SOLVER=PARDISO; fail the build unless ccx says it used PARDISO."""
    d = BUILD / "smoke"
    d.mkdir(exist_ok=True)
    (d / "t.inp").write_text("""*NODE
1,0,0,0
2,1,0,0
3,0,1,0
4,0,0,1
*ELEMENT, TYPE=C3D4, ELSET=E
1,1,2,3,4
*MATERIAL, NAME=M
*ELASTIC
210000,0.3
*SOLID SECTION, ELSET=E, MATERIAL=M
*NSET, NSET=FIX
1,3,4
*BOUNDARY
FIX,1,3
*NSET, NSET=LD
2
*STEP
*STATIC, SOLVER=PARDISO
*CLOAD
LD,1,100.
*NODE FILE
U
*END STEP
""", encoding="utf-8")
    r = subprocess.run([str(exe), "-i", "t"], cwd=d, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="2"), encoding="utf-8", errors="replace")
    ok = r.returncode == 0 and "pardiso" in r.stdout.lower() and "Job finished" in r.stdout
    say("smoke test (PARDISO solve): " + ("ok" if ok else "FAILED\n" + (r.stdout + r.stderr)[-1500:]))
    if not ok:
        exe.unlink()  # contract.ccx_exe() would pick it
        sys.exit("The app keeps the solver it had.")


def prepare_source(clean, speed):
    """Sources ready to compile. <src>/.ccx_speed holds the sha256 of the ccx_speed.py that patched them."""
    src = fetch_source(clean)
    mark = src / ".ccx_speed"
    want = hashlib.sha256((HERE.parent / "ccx_speed.py").read_bytes()).hexdigest() if speed else None
    if mark.exists() and mark.read_text(encoding="utf-8") != want:  # patched by another ccx_speed.py, or the patches are not wanted: fresh sources
        src = fetch_source(True)
    patch_source(src)
    if speed and mark.exists():
        say("ccx_speed.py patches are already in these sources")
    elif speed and speed_patches(src):
        mark.write_text(want, encoding="utf-8")
    return src


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--speed", action=argparse.BooleanOptionalAction, default=True, help="apply solver/ccx_speed.py (default)")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--skip-env", action="store_true")
    a = ap.parse_args()
    if sys.platform not in ("win32", "linux") or platform.machine().lower() not in ("amd64", "x86_64"):
        sys.exit("Intel MKL needs Windows or Linux on x86-64. This PC uses the CalculiX of the app's own environment.")
    BUILD.mkdir(parents=True, exist_ok=True)
    LOG.write_text("", encoding="utf-8")
    if not a.skip_env:
        make_env(find_pixi())
    src = prepare_source(a.clean, a.speed)
    exe = compile_ccx(src, a.jobs)
    install(exe)
    smoke(CCX)
    say("done: Ratchet uses it from the next solve on" + (f", when RATCHET_CCX (now {os.environ['RATCHET_CCX']}) is not set" if os.environ.get("RATCHET_CCX") else ""))


if __name__ == "__main__":
    main()
