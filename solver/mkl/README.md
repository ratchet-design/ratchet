# CalculiX with Intel MKL PARDISO, for Windows and Linux (local build only)

Status: built and measured on Windows 11 (16 threads, 2026-12-13) and on
Linux (a container with 2 cores, 2026-12-22). x86-64 only.
Once the build exists, the app uses it by itself.

## Why

The app installs the conda-forge CalculiX (SPOOLES, multithreaded).
Intel MKL PARDISO solves the same decks faster. We do not distribute an
MKL-linked CalculiX (the Intel MKL licence is not GPL-compatible). A build made on the user's own PC for
their own use is fine. Do not copy the result to another machine or put it in
an installer or release.

## Measured result

One engine-written fine-mesh deck, 16 threads, one run each:

| Solver | Wall time | job.dat values |
|---|---|---|
| conda-forge ccx 2.24 (SPOOLES MT) | 345.2 s | 20,715 |
| this build (PARDISO) | 141.4 s | 20,715 |

The build was 2.44x faster. Across all 20,715 job.dat values the largest
difference is 3e-06 (absolute), 0.0000% of the largest value. Timings depend
on the PC and its load.

PaStiX was also tried. It was slower than SPOOLES, so the app does not use it.

## How to build

From the repository folder, on both systems: `pixi run fast-solver`.
No admin rights are needed. The data folder below is `RATCHET_HOME`, else
`~/RatchetDesign` (`%USERPROFILE%/RatchetDesign`); `RATCHET_SOLVER_DIR` replaces `<data folder>/solver`.

1. Creates a private pixi env in `<data folder>/solver/mkl-build/env` with
   gcc, gfortran, make, mkl-devel, spooles, arpack and MKL-backed
   libblas/liblapack from conda-forge (Windows: intel-openmp too, Linux:
   patchelf). It does not touch
   the app's own environment.
2. Downloads `ccx_2.24.src.tar.bz2` from dhondt.de and checks the sha256 of
   the source code in it. The archive itself is packed anew now and then.
3. Applies the same fixes as the conda-forge recipe for Windows (no ifport in
   move.f, no clock_gettime in ccx_2.24.c) and writes `Makefile_mkl`
   (SPOOLES MT + ARPACK + PARDISO, links `mkl_rt`). Then applies the
   `solver/ccx_speed.py` speed patches, kept only if every patch applies.
   The source folder records which `ccx_speed.py` patched it (`.ccx_speed`);
   a later build with another `ccx_speed.py`, or with `--no-speed`, starts
   from fresh sources.
4. Compiles with make, then copies the program plus the libraries it needs into
   `<data folder>/solver/ccx-mkl/`: `ccx.exe` with its DLLs, or on Linux `ccx`
   (a start script that tells MKL to use GNU's OpenMP), `ccx.bin` and `lib/`.
5. Runs a one-element smoke deck with `*STATIC, SOLVER=PARDISO` and requires
   "pardiso" in the output. If it fails, the program is removed again and the
   app keeps the solver it had.

Flags: `--jobs N`, `--no-speed` (build without the `solver/ccx_speed.py`
patches), `--clean`, `--skip-env`. Log: `mkl-build/build.log`.

## How the app finds it

Nothing to set. `engine.py` and `topo.py` call `contract.ccx_exe()`, which
picks the first of:

1. `RATCHET_CCX`, if set.
2. `<data folder>/solver/ccx-mkl/ccx` (`ccx.exe` on Windows), if it exists.
3. `ccx` on PATH (the conda-forge build in the pixi env).

Ratchet decks write no `SOLVER=` keyword. This build then picks PARDISO by
itself: ccx prints "Factoring the system of equations using the symmetric
pardiso solver". To go back to the stock solver, delete the `ccx-mkl` folder
or set `RATCHET_CCX=ccx`.

## Not checked

- The timing above is from a build without the speed patches (`--no-speed`).
  The patched build, now the default, was checked on 2026-12-18 against the
  unpatched build on three larger decks and 12 small feature decks (same
  iterations and cutbacks, assembly equal to 1e-16). It also ran the whole
  94-check benchmark: all 94 checks within tolerance (one case needed a
  second run after gmsh produced a degenerate element).
- Only the one deck above was timed. The published table (`BENCH.md`) is
  from the stock solver.
