# Ratchet Solver

The finite element solver of Ratchet, in C++17. It reads CalculiX `.inp` decks. In this repo and as a program it is called `fastsolve`.

## What it solves

- linear static parts and assemblies, with glued faces, contact, friction, bolts and springs
- large deflection, plasticity and rubber
- natural frequencies, vibration over time and buckling, also of a preloaded part
- steady and changing temperatures, and the stress they cause
- solid tetrahedra, shells and beams

`external.json` holds the exact list (`can`), and [APP_DECKS.md](APP_DECKS.md) the cards of a static deck.

## What it does not solve

It refuses a deck it cannot run and says why. Ratchet then uses CalculiX, which comes with it. Examples:

- heat together with rubber or large deflection
- heat across a contact that opens or closes
- a remote load or support that joins more than 1000 reference nodes
- cards and element types that are not in its list, such as hexahedra
- a solve that does not converge

## Build

You need [pixi](https://pixi.sh). It brings the compiler and the libraries. The steps are the same on Windows, Linux and macOS:

    cd fastsolve
    pixi run --frozen build

The program is `build/fastsolve` (`build/fastsolve.exe` on Windows). Without the pixi task, inside `pixi shell`:

    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build

On an Intel or AMD processor it needs AVX2, FMA and F16C (x86-64-v3). `-DFASTSOLVE_NATIVE=ON` tunes it for your own processor; it may then not start on another PC. Ratchet's installers cover Windows and Linux. A macOS build is set up in `pixi.toml` but not tested as part of Ratchet 1.0.

The GPU program is in `ocl/` and experimental. Build it after the solver:

    pixi run --frozen build-gpu

It is `ocl/build/fastsolve_ocl`. It needs an OpenCL card with float64 and its driver, so it does not run on Apple chips. It was tested on one card, an AMD Radeon RX 6700S on Windows. Ratchet's installers bring it along, switched off.

## How Ratchet finds it

`pixi run native` in Ratchet's top folder builds the solver and the mesher and puts them into `native/`. To use your own build instead, copy `external.json` into the folder `solver` of Ratchet's data folder and set `"program"` in it to the full path of your `fastsolve`.

Ratchet looks at these places, in this order:

1. the file named by `RATCHET_EXTERNAL_SOLVER` (`off`: use CalculiX only)
2. `solver/external.json` in Ratchet's data folder
3. `native/external.json` in Ratchet itself

## Run it by hand

    build/fastsolve <deck.inp> [--method pmg|amg] [--tol <relative residual>] [--threads N]

`build/fastsolve --help` lists the rest. `--serve` keeps the program running for many jobs.

## Test

Build first. The tests use the Python of the app and its CalculiX, so run them from the folder that holds `engine.py`:

    pixi run --frozen python -m pytest <path to fastsolve>/tests/test_cli.py
    pixi run --frozen python -m pytest <path to fastsolve>/tests
    pixi run --frozen python <path to fastsolve>/tests/test_app_decks.py contact_curved

The first line takes seconds, the second runs everything, the third compares one deck of the app with CalculiX. The build also makes unit test programs in `build/` (`fastsolve_nl_tests` and four more).

## Folders

| Folder | What |
|---|---|
| `src/` | deck reader, model, linear solvers (p-multigrid, algebraic multigrid, sparse Cholesky) and the analyses |
| `ocl/`, `gpu/` | the GPU program; `gpu/` holds some of its kernels and the packages for its build |
| `am/` | Python tool for the distortion of printed metal parts ([AM.md](AM.md)) |
| `tests/`, `bench/` | tests; speed measurements against CalculiX ([results](bench/OVERNIGHT_BENCHMARK.md)) |

Methods: [NONLINEAR.md](NONLINEAR.md), [THERMAL.md](THERMAL.md), [MODAL.md](MODAL.md), [BUCKLE.md](BUCKLE.md).

## Licence

GPL-3.0-or-later ([LICENSE](LICENSE)). The software of others in it: [THIRD_PARTY.md](THIRD_PARTY.md) and `licenses/`.
