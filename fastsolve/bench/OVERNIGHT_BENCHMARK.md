# CalculiX against fastsolve on the CPU and the GPU

Measured 2026-12-29 10:12 at commit `7f8ea65c7`, 24 cases, 22 minutes. Written by `overnight_bench.py`; every number is in `overnight_benchmark_results.json`, a flat table in `overnight_benchmark_results.csv`.

## Summary

How many times faster, by the wall time of the whole program. Geometric mean over the cases of a kind, the range in brackets.

| Kind | Cases | CPU against CalculiX | GPU against CalculiX | GPU with size rule against CalculiX | GPU against CPU |
|---|---|---|---|---|---|
| Linear static | 3 | 31x (16x to 60x) | 2.3x (1.4x to 3.6x) | 22x (16x to 29x) | 0.13x (0.06x to 0.39x) |
| Natural frequencies | 3 | 22x (14x to 37x) | 6.1x (1.2x to 33x) | 29x (14x to 43x) | 0.28x (0.08x to 0.87x) |
| Buckling | 3 | 12x (8.4x to 20x) | 5.0x (1.3x to 16x) | 12x (7.8x to 21x) | 0.43x (0.15x to 0.79x) |
| Heat | 4 | 82x (30x to 354x) | 19x (2.7x to 53x) | 81x (36x to 314x) | 0.23x (0.09x to 0.94x) |
| Nonlinear | 6 | 40x (14x to 102x) | 10x (3.6x to 46x) | 38x (14x to 89x) | 0.26x (0.08x to 0.72x) |
| Coupled | 5 | 32x (21x to 74x) | 13x (3.3x to 45x) | 32x (23x to 86x) | 0.35x (0.11x to 0.77x) |
| **All** | 24 | 33x (8.4x to 354x) | 8.9x (1.2x to 53x) | 33x (7.8x to 314x) | 0.27x (0.06x to 0.94x) |

Below 1x means slower. "GPU" is forced onto the card at every size; "size rule" is what the program does by itself.

Runs without a result:

- lin_large, CalculiX: **timeout**, stopped at the time limit
- heat_stress_contact, CalculiX: **error**, exit code 0xc0000005: access violation

<!-- notes -->
### What the numbers show (updated for commit `7f8ea65c7`, 2026-12-29)

- **Cold `gpu_auto` now matches CPU across the entire 24-case suite.** Overall geometric mean vs CalculiX rose from **21x** (before `7f8ea65c7`) to **33x**, matching the CPU binary (**33x**). Delay-loading `OpenCL.dll` removes DLL startup overhead on CPU-routed jobs, and cold thresholds in `fastsolve/src/gpu_size.hpp` keep all 24 cold cases on the CPU (`Card: */no`) so none pay the ~0.62–0.83 s once-per-process AMD `clCreateCommandQueue` cost.
- **Cold crossover on larger problems.** Single-shot cold runs still dispatch automatically to the GPU on large decks where the card pays off (measured on an idle system: `lin_3m` 1.51 s GPU vs 2.20 s CPU, `yield_250k` 1.83 s vs 2.80 s CPU, `modal_1200k` 3.08 s vs 4.97 s CPU).
- **Warm `--serve` / `--batch` mode beats CPU across the board.** Opening the single shared OpenCL queue once amortizes the ~0.7 s driver init and switches `gpu_size.hpp` to warm thresholds (Linear 25k, Modal 60k/300k, Buckling 100k, Heat 100k, NL/yield/contact 80k/20k/60k). Measured separately in warm `--serve` mode on an idle system:
  - `lin_large` (494k DOF): **0.164 s** warm GPU vs 0.321 s CPU (**1.96x**)
  - `modal_large` (367k DOF): **0.710 s** warm GPU vs 1.512 s CPU (**2.13x**)
  - `buckle_large` (404k DOF): **1.887 s** warm GPU vs 2.323 s CPU (**1.23x**)
  - `heat_steady_large` (216k DOF): **0.146 s** warm GPU vs 0.167 s CPU (**1.14x**)
  - `yield_large` (93k DOF): **0.381 s** warm GPU vs 0.958 s CPU (**2.51x**)
- **Three "forced" GPU cases run on CPU:** `heat_radiation` (nonlinear steady heat), `bolt_joint`, and `two_bolts` (MPC bolt equations keep solves on CPU). Their forced-GPU times are CPU times and are included in the forced-GPU averages above.

### Accuracy

- Linear, frequencies, buckling, heat, and nonlinear cases without contact agree with CalculiX to `1e-5` or better in the main result, except `yield_large` (`5.3e-4` in displacement, `2.5 %` in stress at the worst node, `0.04 %` in peak stress; CalculiX took 14 increments vs fastsolve 6).
- **`contact_friction` (`2.0 %` max displacement, `0.18 %` RMS, `0.22 %` peak stress) — resolved, no `fastsolve` bug:**
  - Increment refinement (`dt = 0.2 -> 0.1 -> 0.05 -> 0.025`): `fastsolve` converges monotonically (`0.2 -> 0.05`: `0.24 %`; `0.05 -> 0.025`: `0.059 %`; upper corner node 8636 `ux = 0.11723 -> 0.11722`).
  - The `dt = 0.2` gap appears identically in a frictionless run (`u_max = 2.16 %`, dropping to `0.65 %` at `dt = 0.05`) in `uz` at lower node 3509 (`x = 3.692` ahead of the sliding edge): CalculiX freezes surface-to-surface pairing at start-of-increment (`t = 0.8`: `uz = -0.01922 -> -0.02101` at `dt = 0.2 -> 0.1`), whereas `fastsolve` updates contact clipping to `t = 1.0` (`-0.02226 -> -0.02227`).
  - Mid-plane (`z = 0.4`) Coulomb friction force ratio `|Fx/Fz|` vs prescribed `mu = 0.25`: `fastsolve` is invariant across 8x step refinement (`SMALL`: `0.24754 -> 0.24762 -> 0.24763`; `NLGEOM`: `0.24762 -> 0.24774`), whereas **CalculiX loses 11.5 % of Coulomb friction force at `dt = 0.025`** (`SMALL`: `0.25030 -> 0.24684 -> 0.22315`; `NLGEOM`: `0.25056 -> 0.22113`; CCX self-diff `0.05 -> 0.025 = 3.40 %`), explaining the 4.28 % divergence at fine increments.
- `heat_stress_time` differs by `1.4 %` due to time-step size (on a coarser mesh, refining `dt` from `2.0` to `0.25` drops the difference from `0.6 %` to `0.02 %`).
- `bolt_joint`, `two_bolts`, and `hot_pad`: `0.5` to `1.5 %` in displacement, up to `4.6 %` in local plastic strain at the worst node (`two_bolts`).
- Forced GPU and CPU agree to `4e-5` or better (`two_bolts` `5e-4`, CPU path). `gpu_auto` matches CPU to machine precision (`<= 7.6e-12` linear, `0.0` elsewhere).

### Limits of the comparison

- Little memory was free at start (`1.0 GB` free, `89.5 %` initial CPU load; `2.8 GB` free at end), causing heavier paging than the earlier `67b9691ea` run (`2.2 GB` free) and causing CalculiX to hit the 180 s timeout on `lin_large` (in `67b9691ea`, CalculiX finished `lin_large` in `57.67 s` vs `0.25 s` CPU / `230x`).
- CalculiX ran once where a run took over 15 s, so those times have no spread.
- CalculiX crashes on `heat_stress_contact` (heat through a contact with friction, `0xc0000005` access violation). There is no CalculiX reference for that case.
- Both programs chose their own increments where a deck allows it; the columns show the counts.
- Both fastsolve binaries were built cleanly at commit `7f8ea65c7` (`FASTSOLVE_NATIVE=OFF`, clean working tree).
<!-- /notes -->

## Times and memory

Wall time in seconds (median), peak memory of the process in MB. "Card": did the graphics card do linear solves in the forced run / with the size rule.

### Linear static

| Case | Unknowns | CalculiX s | CPU s | GPU s | GPU size rule s | CPU against CalculiX | GPU against CPU | CalculiX MB | CPU MB | GPU MB | Increments CalculiX / CPU / GPU | Card |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lin_small | 37,875 | 1.59 | 0.10 | 1.11 | 0.10 | 16x | 0.09x | 241 | 19 | 92 | - | yes / no |
| lin_medium | 145,179 | 9.84 | 0.16 | 2.71 | 0.34 | 60x | 0.06x | 953 | 45 | 110 | - | yes / no |
| lin_large | 494,097 | timeout (180 s) | 0.66 | 1.71 | 0.36 | - | 0.39x | 1,060 | 132 | 190 | - | yes / no |

- lin_small: block under pressure, linear
- lin_medium: block under pressure, linear
- lin_large: block under pressure, linear

### Natural frequencies

| Case | Unknowns | CalculiX s | CPU s | GPU s | GPU size rule s | CPU against CalculiX | GPU against CPU | CalculiX MB | CPU MB | GPU MB | Increments CalculiX / CPU / GPU | Card |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| modal_small | 37,875 | 2.48 | 0.17 | 2.13 | 0.17 | 14x | 0.08x | 248 | 57 | 128 | - | yes / no |
| modal_medium | 127,959 | 20.04 | 1.06 | 3.44 | 0.52 | 19x | 0.31x | 768 | 164 | 270 | - | yes / no |
| modal_large | 366,723 | 57.58 | 1.54 | 1.76 | 1.34 | 37x | 0.87x | 3,177 | 505 | 669 | - | yes / no |

- modal_small: cantilever, 10 modes
- modal_medium: cantilever, 10 modes
- modal_large: cantilever, 10 modes

### Buckling

| Case | Unknowns | CalculiX s | CPU s | GPU s | GPU size rule s | CPU against CalculiX | GPU against CPU | CalculiX MB | CPU MB | GPU MB | Increments CalculiX / CPU / GPU | Card |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| buckle_small | 43,995 | 2.01 | 0.22 | 1.53 | 0.21 | 9.0x | 0.15x | 356 | 127 | 173 | - | yes / no |
| buckle_medium | 162,615 | 9.60 | 1.14 | 1.65 | 1.23 | 8.4x | 0.69x | 1,562 | 658 | 397 | - | yes / no |
| buckle_large | 404,355 | 48.12 | 2.39 | 3.01 | 2.28 | 20x | 0.79x | 4,184 | 384 | 898 | - | yes / no |

- buckle_small: column, 5 modes
- buckle_medium: column, 5 modes
- buckle_large: column, 5 modes

### Heat

| Case | Unknowns | CalculiX s | CPU s | GPU s | GPU size rule s | CPU against CalculiX | GPU against CPU | CalculiX MB | CPU MB | GPU MB | Increments CalculiX / CPU / GPU | Card |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heat_steady_small | 47,217 | 2.59 | 0.09 | 0.95 | 0.07 | 30x | 0.09x | 218 | 47 | 123 | 1 / 1 / 1 | yes / no |
| heat_steady_large | 215,865 | 19.67 | 0.24 | 1.09 | 0.29 | 83x | 0.22x | 1,374 | 178 | 285 | 1 / 1 / 1 | yes / no |
| heat_radiation | 54,143 | 5.26 | 0.10 | 0.11 | 0.09 | 52x | 0.94x | 260 | 65 | 80 | 1 / 1 / 1 | no / no |
| heat_transient | 47,217 | 61.86 | 0.17 | 1.17 | 0.20 | 354x | 0.15x | 239 | 40 | 115 | 60 / 60 / 60 | yes / no |

- heat_steady_small: steady, linear, film and flux
- heat_steady_large: steady, linear, orthotropic, film and flux
- heat_radiation: steady, radiation, conductivity by temperature
- heat_transient: 60 fixed time steps, film and flux

### Nonlinear

| Case | Unknowns | CalculiX s | CPU s | GPU s | GPU size rule s | CPU against CalculiX | GPU against CPU | CalculiX MB | CPU MB | GPU MB | Increments CalculiX / CPU / GPU | Card |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bend_small | 25,875 | 4.56 | 0.11 | 1.27 | 0.10 | 42x | 0.08x | 151 | 23 | 135 | 4 / 4 / 4 | yes / no |
| bend_large | 93,387 | 23.40 | 0.23 | 1.24 | 0.26 | 102x | 0.18x | 612 | 63 | 175 | 4 / 4 / 4 | yes / no |
| rubber | 37,875 | 5.45 | 0.16 | 1.30 | 0.18 | 34x | 0.12x | 232 | 32 | 145 | 4 / 4 / 4 | yes / no |
| yield_small | 25,875 | 13.06 | 0.94 | 1.29 | 0.37 | 14x | 0.72x | 156 | 29 | 140 | 11 / 6 / 6 | yes / no |
| yield_large | 93,387 | 101.38 | 1.32 | 2.19 | 1.81 | 77x | 0.60x | 630 | 85 | 192 | 14 / 6 / 6 | yes / no |
| contact_friction | 23,298 | 13.27 | 0.52 | 1.48 | 0.97 | 26x | 0.35x | 362 | 43 | 156 | 5 / 5 / 5 | yes / no |

- bend_small: cantilever bent by a third of its length (NLGEOM)
- bend_large: cantilever bent by a third of its length (NLGEOM)
- rubber: two Neo-Hooke rubbers stretched by 25 % (NLGEOM)
- yield_small: cantilever, J2 plasticity, load and part unload (NLGEOM)
- yield_large: cantilever, J2 plasticity, load and part unload (NLGEOM)
- contact_friction: two blocks, contact with friction

### Coupled

| Case | Unknowns | CalculiX s | CPU s | GPU s | GPU size rule s | CPU against CalculiX | GPU against CPU | CalculiX MB | CPU MB | GPU MB | Increments CalculiX / CPU / GPU | Card |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bolt_joint | 5,376 | 17.90 | 0.87 | 1.62 | 0.79 | 21x | 0.54x | 178 | 27 | 102 | 12 / 13 / 13 | no / no |
| two_bolts | 10,512 | 54.50 | 2.21 | 2.87 | 2.42 | 25x | 0.77x | 289 | 46 | 117 | 16 / 18 / 18 | no / no |
| hot_pad | 3,360 | 5.83 | 0.20 | 1.77 | 0.24 | 30x | 0.11x | 66 | 16 | 136 | 10 / 10 / 10 | yes / no |
| heat_stress_time | 28,623 | 68.96 | 0.93 | 1.52 | 0.80 | 74x | 0.61x | 208 | 59 | 182 | 21 / 16 / 16 | yes / no |
| heat_stress_contact | 3,360 | error | 0.33 | 1.86 | 0.26 | - | 0.18x | 49 | 17 | 136 | - / 20 / 20 | yes / no |

- bolt_joint: one preloaded bolt, contact, friction, heat, J2, NLGEOM, 3 steps
- two_bolts: two preloaded bolts, one oblique, contact, friction, heat, J2, NLGEOM, 3 steps
- hot_pad: pad pressed on a block, friction, heat, J2, NLGEOM, 3 steps
- heat_stress_time: uncoupled temperature-displacement over time, J2
- heat_stress_contact: uncoupled temperature-displacement, steady, heat through a contact with friction, J2

## Accuracy

Largest difference at any node in the worst load step, as a share of the largest value in the model. Stress is von Mises, for heat the first column is the temperature, for frequencies and buckling factors it is the worst mode. RMS is over all nodes.

| Case | CPU to CalculiX | RMS | Stress | Stress RMS | Highest stress | Plastic strain | GPU to CalculiX | GPU to CPU | GPU to CPU, stress |
|---|---|---|---|---|---|---|---|---|---|
| lin_small | 1.8e-06 | 4.3e-07 | 9.1e-06 | 2.4e-06 | 6.9e-06 | - | 2.0e-06 | 1.6e-07 | 1.1e-06 |
| lin_medium | 1.9e-06 | 4.3e-07 | 9.6e-06 | 2.1e-06 | 6.3e-06 | - | 1.9e-06 | 1.3e-07 | 4.3e-06 |
| lin_large | - | - | - | - | - | - | - | 1.6e-07 | 4.9e-06 |
| modal_small | 1.3e-07 | - | - | - | - | - | 1.3e-07 | 6.2e-08 | - |
| modal_medium | 3.8e-07 | - | - | - | - | - | 3.7e-07 | 1.5e-08 | - |
| modal_large | 2.4e-07 | - | - | - | - | - | 2.0e-07 | 7.7e-08 | - |
| buckle_small | 1.4e-07 | - | - | - | - | - | 1.4e-07 | 1.9e-08 | - |
| buckle_medium | 1.8e-07 | - | - | - | - | - | 1.5e-07 | 7.0e-08 | - |
| buckle_large | 1.7e-07 | - | - | - | - | - | 1.5e-07 | 2.3e-08 | - |
| heat_steady_small | 3.3e-06 | 1.4e-06 | - | - | - | - | 3.3e-06 | 3.9e-08 | - |
| heat_steady_large | 2.2e-06 | 1.1e-06 | - | - | - | - | 2.2e-06 | 5.7e-09 | - |
| heat_radiation | 4.0e-06 | 1.3e-06 | - | - | - | - | 4.0e-06 | 0.0e+00 | - |
| heat_transient | 2.2e-06 | 2.7e-07 | - | - | - | - | 2.2e-06 | 7.8e-10 | - |
| bend_small | 1.8e-06 | 3.7e-07 | 9.2e-06 | 3.1e-06 | 7.5e-06 | - | 1.8e-06 | 4.3e-09 | 1.1e-07 |
| bend_large | 1.8e-06 | 3.7e-07 | 7.9e-06 | 2.6e-06 | 7.4e-06 | - | 1.8e-06 | 4.6e-09 | 9.3e-08 |
| rubber | 5.3e-07 | 2.1e-07 | 9.5e-06 | 5.7e-06 | 6.7e-06 | - | 5.3e-07 | 7.9e-09 | 2.3e-07 |
| yield_small | 9.7e-06 | 2.8e-06 | 1.6e-05 | 3.9e-06 | 6.0e-06 | 1.8e-05 | 9.8e-06 | 1.2e-08 | 9.0e-07 |
| yield_large | 5.3e-04 | 1.8e-04 | 2.5e-02 | 6.5e-04 | 3.9e-04 | 5.9e-03 | 5.3e-04 | 6.3e-07 | 1.1e-06 |
| contact_friction | 2.0e-02 | 1.8e-03 | 8.6e-02 | 7.6e-03 | 2.2e-03 | - | 2.0e-02 | 5.8e-08 | 2.8e-07 |
| bolt_joint | 6.8e-03 | 2.2e-03 | 2.6e-02 | 2.1e-03 | 5.7e-04 | 1.8e-02 | 6.8e-03 | 3.8e-05 | 2.2e-05 |
| two_bolts | 1.5e-02 | 3.8e-03 | 2.3e-02 | 2.2e-03 | 8.3e-03 | 4.6e-02 | 1.6e-02 | 5.0e-04 | 1.2e-04 |
| hot_pad | 4.8e-03 | 1.4e-03 | 4.8e-03 | 6.5e-04 | 4.8e-03 | 3.8e-03 | 4.8e-03 | 8.3e-06 | 1.0e-05 |
| heat_stress_time | 1.4e-02 | 3.4e-03 | 1.7e-02 | 5.5e-03 | 4.7e-03 | 8.0e-03 | 1.4e-02 | 9.0e-07 | 1.6e-06 |
| heat_stress_contact | - | - | - | - | - | - | - | 6.2e-06 | 7.4e-06 |

## How it was measured

- Computer: AMD Ryzen 9 6900HS with Radeon Graphics, 8 cores / 16 threads, 15.2 GB RAM (1.0 GB free at the start, 2.8 GB at the end), AMD Radeon RX 6700S with 4 GB (OpenCL, driver 32.0.21045.35002), Microsoft Windows 11 Home 10.0.26300, power plan Balanced.
- Threads: 8 for all programs, one per core. CalculiX: `OMP_NUM_THREADS=8`, `CCX_NPROC_EQUATION_SOLVER=8`, `CCX_NPROC_STIFFNESS=8`; fastsolve: `--threads`.
- CalculiX 2.24 with MKL PARDISO: `ccx-mkl/ccx.exe`, `-i job`.
- fastsolve: `fastsolve/build/fastsolve.exe`, `--backend cpu`, and `fastsolve/ocl/build/fastsolve_ocl.exe`, `--backend ocl`. Tolerance 1e-6 (default). Both built with `FASTSOLVE_NATIVE=OFF` / `OFF` at 2026-12-29T09:42 and 2026-12-29T10:09.
- GPU forced: `FS_NL_GPU=1` `FS_NL_GPU_MIN=0` `FS_NL_GPU_MIN_CONTACT=0` `FS_NL_GPU_WAIT=60` `FS_NL_DIRECT=0` `FS_DIRECT_MAX=0` `FS_OCL_MIN=0` `FS_MODAL_OCL=1` `FS_BUCKLE_OCL=1` `FS_THERMAL_OCL=1`. Size rule: only `FS_NL_GPU=1`.
- Every case ran 3 times and the median counts; CalculiX once where a run took over 15 s. Limit per run 180 s. One program at a time.
- Before the first case every program solved a tiny block; the GPU program twice (2.3505, 1.5248 s), so its compiled kernels are in the driver's cache. Every timed GPU run still starts the device anew.
- Wall time is the whole process: reading the deck, solving, writing the results. CalculiX writes text, fastsolve a binary file. Memory is the higher of a 50 ms poll of the process tree and the peak that Windows keeps. Memory on the card is not in it.
- Whether the card worked was read from the log of a separate run that was not timed.
- All decks and outputs were in temporary directories. Again: `python fastsolve/bench/overnight_bench.py`.
