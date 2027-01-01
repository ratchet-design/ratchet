# fastsolve Thermal Solver Infrastructure

This document describes the dedicated 1-DOF steady-state and transient heat transfer solver built on top of `fastsolve/` for CalculiX `C3D10` decks. It reuses the shared nonlinear Krylov and surface infrastructure (`krylov.cpp`, `nl_surface.cpp`, `nl_contact.cpp`) and keeps the existing linear structural fast path (`amg.cpp`, `pmg.cpp`, `tet10_kernel.h`, `solve.cpp`, `ocl/*`) untouched.

## 1. Module Boundaries

All thermal infrastructure lives in dedicated source files:

| File | Responsibility |
|---|---|
| `src/thermal.hpp` | Public API: `ThermalSolveOpts`, `ThermalSolveOut`, `solve_thermal`, and the `thermal_debug_eval` diagnostic / unit-test entry point. |
| `src/thermal.cpp` | Thermal problem (conduction, capacitance, `*FILM`, `*RADIATE`, `*DFLUX`, `*CFLUX`, `*TIE`, `*GAP CONDUCTANCE`), outer Newton-Raphson + Backward Euler / `DELTMX` time stepping driver, matrix-free `Pack4`/`Pack8` element packs, scalar p-multigrid (`tet10 -> tet4`) with sparse Cholesky / smoothed-aggregation coarse solve, mass-dominated coarse bypass, A-orthogonal POD warm start (`ThermalPodSubspace`), and `HFL` nodal flux recovery. |
| `src/thermal_parts.hpp`, `src/thermal_ops.cpp`, `src/thermal_pre.cpp` | The parts `src/thermal.cpp` is made of: the shared classes, the element products and tangents, the preconditioner with the linear solvers. |
| `src/thermal_kernel.h` | AVX2/FMA `C3D10` heat-conduction kernels: 4-wide FP64 and 8-wide FP32 `AFF`, `ISO_AFF`, and `GEN` (curved/general) gather/scatter, Gauss-point evaluation, metric, and element apply/diagonal kernels. |
| `bench/bench_thermal.py` | 7-case thermal benchmark suite (steady linear, steady radiation, transient direct/adaptive, `*TIE` + `*FILM` assembly, `*GAP CONDUCTANCE` assembly) with `--save-ref` / `--check-ref` accuracy gating and geomean `TH_SCORE`. |
| `tests/thermal_unit_tests.cpp` | 12 C++ unit tests (FD tangent and Galerkin coarse exactness across ISO/ORTHO/`*TIE`/STS-gap/NTS-gap, ortho `HFL` recovery, Kirchhoff $k(T)$ convergence). |
| `tests/test_thermal.py` | End-to-end `pytest` checks against CalculiX `ccx.exe` FRD `NT` / `HFL` output. |
| `src/coupled.hpp`, `src/coupled.cpp`, `tests/test_heat_jobs.py` | Heat and thermal stress as the app runs them (Section 9). |

Minimal, surgical changes to existing files:
- `CMakeLists.txt`: adds `src/thermal*.cpp` to the `fastsolve` executable and a `fastsolve_thermal_tests` target (`FS_HAS_NONLINEAR`, OpenMP).
- `src/fastsolve.hpp` / `src/deck.cpp` / `src/model.cpp`: thermal material tables, `Model::is_thermal`, thermal step records (`thermal_steps`), `T_init`, `n_free_thermal()`, and parsing of the keywords listed in Section 2.
- `src/krylov.hpp` / `src/krylov.cpp`: adds `pcg` alongside the shared `fcg`, `fgmres`, and `minres` Krylov solvers.
- `src/main.cpp`: `m.is_thermal` dispatch to `solve_thermal`, `--write-t` / `--write-hfl` output, and FRD `NT` / `HFL` comparison.
- `src/nl_surface.cpp`: flat `tri6` analytical closest-point fast path and OpenMP-parallel BVH `*TIE` projection; `src/nl_contact.cpp`: 2-line hook copying `has_gap_conductance` / `gap_conductance` from the surface interaction into each contact pair.
- `src/amg.cpp`, `src/pmg.cpp`, `src/tet10_kernel.h`, `src/solve.cpp`, `ocl/*`: **untouched**.

## 2. Public API, Deck Support & Multi-Step Data Model

```cpp
struct ThermalSolveOpts {
    double tol = 1e-6;          // relative residual tolerance
    double tol_T = 1e-6;        // relative temperature increment tolerance for nonlinear Newton
    int max_newton = 20;        // max Newton iterations per increment before cutback
    int max_krylov = 500;       // max Krylov iterations per linear solve
    int fgmres_restart = 40;    // FGMRES restart dimension (for nonsymmetric k(T) tangents)
    int max_ls = 6;             // max backtracking halvings in line search
    bool verbose = false;
};

struct ThermalSolveOut {
    std::vector<Vec> T, hfl;                       // per *STEP: nodal T and q = -k grad T (3*n_nodes)
    std::vector<double> rel_res;
    std::vector<int> incs_per_step, cutbacks_per_step, newton_per_step, krylov_per_step;
    int total_incs, total_cutbacks, total_newton, total_krylov;
    int precond_builds, precond_refreshes, precond_rebuilds;
    bool any_nonlinear, all_steady;
    double t_residual, t_tangent, t_precond, t_krylov, t_hfl, t_total;
    std::string precond_info;
};

ThermalSolveOut solve_thermal(const Model &m, const ThermalSolveOpts &opt = ThermalSolveOpts{});
void thermal_debug_eval(const Model &m, int step_idx, const Vec &T, const Vec &T_prev,
                        double t_step, double dt, Vec &res_out, const Vec *v_in = nullptr,
                        Vec *Jv_out = nullptr, double *galerkin_max_err = nullptr);
```

`main.cpp` sets `tol = so.tol`, `tol_T = max(10 * tol, 1e-6)` and `max_krylov = min(maxiter, 1000)`. Each `*HEAT TRANSFER` step is solved in order, chaining the converged temperature field as the next step's initial state.

| Keyword | Supported options |
|---|---|
| `*HEAT TRANSFER` | `STEADY STATE`, transient (Backward Euler), `DIRECT` (fixed increments), `DELTMX` (adaptive) |
| `*CONDUCTIVITY` | `TYPE=ISO` / `ORTHO`, tabular $k(T)$ |
| `*SPECIFIC HEAT`, `*DENSITY` | tabular $c_p(T)$, constant $\rho$ |
| `*PHYSICAL CONSTANTS` | `ABSOLUTE ZERO` $T_0$, Stefan-Boltzmann $\sigma$ |
| `*INITIAL CONDITIONS` | `TYPE=TEMPERATURE` |
| `*BOUNDARY` | DOF 11 prescribed temperature (model- and step-level) |
| `*CFLUX`, `*DFLUX` | nodal flux; `BF` body flux, `S` / `S1..S4` face flux |
| `*FILM` | `F` / `F1..F4` convection $h$, $T_\infty$ |
| `*RADIATE` | `R` / `R1..R4` emissivity $\varepsilon$, $T_\infty$ |
| `*TIE` | thermal tie of non-matching surfaces |
| `*CONTACT PAIR` + `*GAP CONDUCTANCE` | STS and NTS, tabular $h_{\text{gap}}(\bar{T})$ |
| `*AMPLITUDE` | time scaling of loads and prescribed temperatures |
| `OP=MOD` / `OP=NEW` | step-level load and boundary replacement |

CLI: `--write-t file` and `--write-hfl file` write per-step nodal $T$ and $q$ in deck node order; `--frd job.frd` compares against CalculiX `NT` and `HFL` blocks. `--warm-deck` is rejected on thermal decks.

## 3. Outer Newton-Raphson, Time Stepping & Krylov Solvers

1. **Residual & Time Integration**:
   - Each increment solves $r(T) = f_{\text{ext}}(t) - f_{\text{int}}(T, T_n, \Delta t) = 0$ on free DOFs, with Backward Euler capacitance for transient steps and $\Delta t \to \infty$ (no capacitance) for `STEADY STATE`.
   - `DELTMX` steps adapt $\Delta t$ to the maximum nodal temperature change; an early Newton `DELTMX` violation triggers cutback with full state rollback. Increments snap to `*AMPLITUDE` breakpoints.
   - Predictor: up to 4th-order Lagrange extrapolation in time (`FS_TH_PRED`: `0` constant, `1` linear, `2` quadratic, `3` cubic variable-$\Delta t$, `4` quartic constant-$\Delta t$, default `4`).
2. **Nonlinear Convergence**:
   - Eisenstat-Walker forcing terms set the inner Krylov tolerance; backtracking line search (`max_ls = 6` halvings) reuses the trial residual as the next Newton residual.
   - Symmetric quasi-Newton tangent (`FS_TH_SYM_QN=1`): omits the nonsymmetric conduction term $k'(T)\nabla T \cdot N_j$ but keeps the symmetric capacitance term $c_p'(T)(T - T_n)/\Delta t$, so the tangent stays SPD and PCG/FCG apply. The QN tangent is reused across increments and lagged within an increment.
3. **Krylov Stack**:
   - FP32 inner solves with FP64 outer iterative refinement (`solve_sym_f32_ir`, `solve_fgmres_f32_ir`); outer residuals stay strictly FP64.
   - 2-barrier Chronopoulos-Gear FP32 Jacobi-PCG on mass-dominated transients; PMG-PCG on linear SPD preconditioners and PMG-FCG($m$) (`FS_TH_FCG_M`, default `1`) otherwise (`FS_TH_KRYLOV` forces `pcg` / `fcg`); FGMRES (`fgmres_restart = 40`) as fallback for nonsymmetric tangents.
   - A solve that needs more than 200 iterations goes to a sparse factor of the matrix in double precision (`ThermalFactor`), as the preconditioner of the same solve, checked by the true residual. Later solves of the step use it from the start. Not above 3 GB (`FS_TH_FACTOR_MB`). From then on every solve has to reach a residual 100 times lower, because at flat elements a small residual can hide a wrong temperature. Without the factor the solve goes on by itself; if it does not get there, or if a `*TIE` gap stays open, the step ends with an error and never with those temperatures. This is for meshes with very flat elements, where the hierarchy stalls.
   - A-orthogonal POD warm start (`ThermalPodSubspace`, dimension 4 per step, up to 16 via `FS_TH_POD_M`) projects each new RHS onto previous solutions. It runs only on PMG solves unless `FS_TH_POD_M` is set explicitly, because the Jacobi-PCG path converges in too few iterations to repay the projection.

## 4. Thermal PMG Preconditioner, Coarse Solvers & AVX2 SIMD Kernels

1. **Matrix-Free Element Packs**:
   - `C3D10` elements are packed into `Pack4` (FP64, 4-wide) and `Pack8` (FP32, 8-wide) SoA batches, split per thread into interior (race-free scatter) and boundary slabs. Applies run on the `fsspin` spin pool (`FS_TH_SPIN`) to avoid MinGW libgomp barrier overhead.
   - Pack modes: `AFF` (constant linear affine), `ISO_AFF` (isotropic affine with compile-time templated PWL `ThPwlV4<KM/CM>` tables and cached Gauss-point `T_prev` in `Tpg`), and `GEN` (curved / general).
   - An element counts as affine when its Jacobian varies by less than a relative `1e-6`. This tolerance matches the ~9-digit coordinates of `.inp` decks; a tighter test pushed straight-sided elements into `GEN`.
2. **Scalar p-Multigrid**:
   - `tet10 -> tet4` coarse space with a Chebyshev smoother (`FS_TH_CHEB_DEG`, default `2`) and Lanczos $\lambda_{\max}$ estimate (`FS_TH_LANCZOS_K`, default `3` steps).
   - Exact Galerkin coarse operator $P^T A P$ including `*TIE`, `*GAP CONDUCTANCE`, `*FILM` and `*RADIATE` contributions.
   - Coarse solve: supernodal sparse Cholesky (`src/spchol.cpp`) in FP32 (default) or FP64 with minimum degree ordering, or scalar smoothed-aggregation Coarse AMG (`FS_TH_COARSE_AMG`) once the coarse size exceeds `FS_TH_COARSE_MIN` (`1200`).
   - Mass-dominated bypass: when `mass_diag_ratio >= FS_TH_MASS_THRESH` (`0.06`) on a transient step without `*GAP CONDUCTANCE`, $A = K + M/\Delta t$ is well conditioned; coarse assembly, factor and solve are skipped and the solver switches to pure 2-barrier FP32 Jacobi-PCG.
3. **Surface Acceleration**: flat `tri6` faces use an analytical closest-point fast path, and `*TIE` slave-node projection runs an OpenMP-parallel BVH query in `nl_surface.cpp`.

## 5. C3D10 Heat Transfer Physics & Post-Processing

At each of the 4 Gauss points per `C3D10` element (strict FP64 residual):
- Conduction: $f^{k}_i = \int_\Omega \nabla N_i \cdot \mathbf{k}(T)\,\nabla T\,dV$ with isotropic $\mathbf{k} = k(T)\mathbf{I}$ or orthotropic $\mathbf{k} = \operatorname{diag}(k_1, k_2, k_3)(T)$.
- Consistent capacitance: $f^{c}_i = \int_\Omega \rho\,c_p(T)\,\frac{T - T_n}{\Delta t}\,N_i\,dV$.
- Body and face flux: $f^{q}_i = \int_\Omega q_V N_i\,dV + \int_{\Gamma} q_S N_i\,dA$.
- Convection (`*FILM`, 3-point `tri6`): $f^{h}_i = \int_\Gamma h\,(T - T_\infty)\,N_i\,dA$.
- Radiation (`*RADIATE`, 3-point `tri6`): $f^{r}_i = \int_\Gamma \varepsilon\sigma\left[(T - T_0)^4 - (T_\infty - T_0)^4\right] N_i\,dA$ with tangent $4\varepsilon\sigma(T - T_0)^3$.
- `*TIE`: Augmented Lagrangian coupling of slave nodes to master `tri6` faces (penalty `FS_TH_TIE_ALPHA`, default `20`); steady steps use inexact AL tightening across Newton iterations.
- `*GAP CONDUCTANCE`: $q = h_{\text{gap}}(\bar{T})\,(T_s - T_m)$ for STS and NTS pairs, with $\bar{T}$ the mean interface temperature.
- Heat flux (`HFL`): $\mathbf{q} = -\mathbf{k}(T)\nabla T$ at the Gauss points, extrapolated to corner nodes, interpolated to mid-side nodes, and averaged over adjacent elements (matching CalculiX `C3D10` output).

## 6. Optimization Climb & Benchmarks

Optimization trajectory:
- Matrix-free `Pack4`/`Pack8` AVX2/FMA kernels replacing assembled CSR, on the `fsspin` spin pool.
- FP32-IR Krylov and 2-barrier Chronopoulos-Gear Jacobi-PCG.
- Mass-dominated coarse bypass on transient steps.
- Symmetric QN tangent with inter-increment reuse and intra-increment lagging.
- Flat-`tri6` closest-point fast path and parallel BVH `*TIE` projection.
- POD warm start gated off on Jacobi-PCG solves.
- `1e-6` relative affine tolerance plus templated PWL `eval_res_iso4_fast`, removing the fallback of 9-digit-coordinate decks to `do_nl_gen`.

Rejected: a Fine FP32 CSR operator with Eisenstat SGS preconditioning was slower. It costs a ~14 MB CSR assembly plus serial triangular sweeps, against only 5.5–7 Jacobi-PCG iterations per solve.

Measured via `python fastsolve/bench/bench_thermal.py --tol 1e-6 --check-ref` on AMD Ryzen 9 6900HS (Zen3+, AVX2/FMA). Times in ms; `res / tan / pre / kry / hfl` are phase breakdowns.

**8 threads (`TH_SCORE = 40.6 ms`, 100% `--check-ref` PASS):**

| Case | DOFs | inc | cb | nwt | kry | rf | res | tan | pre | kry (ms) | hfl | **tot** | T range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `steady_lin_50k` | 46,128 | 1 | 0 | 1 | 8 | 1 | 0.5 | 0.4 | 7.3 | 7.3 | 0.7 | **20.2** | [25.000, 152.342] |
| `steady_lin_150k` | 128,376 | 1 | 0 | 1 | 13 | 1 | 1.1 | 1.2 | 16.0 | 30.0 | 1.8 | **61.3** | [25.000, 227.468] |
| `steady_nl_rad_60k` | 52,988 | 1 | 0 | 5 | 16 | 1 | 1.7 | 2.3 | 9.7 | 16.6 | 0.9 | **36.3** | [172.909, 450.000] |
| `trans_dir_50k` | 46,128 | 60 | 0 | 60 | 371 | 0 | 11.5 | 0.6 | 0.0 | 43.1 | 0.7 | **60.3** | [20.122, 220.000] |
| `trans_adapt_40k` | 34,936 | 20 | 2 | 71 | 508 | 0 | 14.2 | 3.6 | 0.0 | 51.2 | 0.7 | **73.5** | [20.000, 320.000] |
| `asm_tie_film_50k` | 45,363 | 16 | 0 | 19 | 239 | 1 | 2.9 | 0.6 | 7.1 | 29.2 | 1.2 | **46.9** | [70.534, 300.000] |
| `asm_gap_35k` | 31,665 | 1 | 0 | 3 | 11 | 1 | 0.6 | 0.6 | 6.1 | 7.8 | 0.5 | **19.6** | [117.729, 240.000] |

**1 thread (`TH_SCORE = 101.6 ms`, 100% `--check-ref` PASS; 2.50x 8-thread geomean speedup):**

| Case | `steady_lin_50k` | `steady_lin_150k` | `steady_nl_rad_60k` | `trans_dir_50k` | `trans_adapt_40k` | `asm_tie_film_50k` | `asm_gap_35k` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **tot (ms)** | 39.7 | 156.3 | 84.2 | 182.7 | 205.3 | 148.2 | 38.6 |

### Verification
- `fastsolve/build/fastsolve_thermal_tests.exe`: **12/12** passing (FD tangent + Galerkin coarse exactness for ISO, ORTHO, `*TIE`, STS-gap and NTS-gap; ortho `HFL` recovery; Kirchhoff $k(T)$ convergence).
- `fastsolve/build/fastsolve_nl_tests.exe`: **ALL PASS** (shared `krylov.cpp`, `nl_surface.cpp`, `nl_contact.cpp` unchanged in behavior).
- `pytest`: **58 passed** across `test_cli.py`, `test_nonlinear.py` and `test_thermal.py`.

## 7. Runtime Diagnostic & Tuning Knobs

All 30 knobs are read in `src/thermal*.cpp`. A value of `0` disables boolean knobs.

| Environment Variable | Default | Purpose |
|---|---|---|
| `FS_TH_PROF` | `0` | Set `1` to print per-phase solver profiling and Krylov workspace timings. |
| `FS_TH_KRYLOV` | `auto` | Force `pcg` (`p`/`1`) or `fcg` (`f`/`2`); auto picks PCG on linear SPD preconditioners, else FCG. |
| `FS_TH_FCG_M` | `1` | Truncation window $m$ of FCG($m$) (`1..4`). |
| `FS_TH_PRED` | `4` | Temporal predictor order (`0..4`). |
| `FS_TH_POD_M` | `4` per step | POD warm-start subspace size (`0..16`); setting it also enables POD on Jacobi-PCG solves. |
| `FS_TH_F32` | `1` | Set `0` to disable the FP32 operator / preconditioner path (FP64 only). |
| `FS_TH_F32_IR` | `1` | Set `0` to disable FP32-inner / FP64-outer iterative refinement. |
| `FS_TH_SYM_QN` | `1` | Set `0` to use the exact nonsymmetric $k'(T)$ tangent (FGMRES) instead of the symmetric QN tangent. |
| `FS_TH_SPIN` | all threads | `fsspin` pool size (`0` off, `1` all threads, `N` capped at thread count); off below 1024 DOFs. |
| `FS_TH_FACTOR_MB` | `3000` | Largest factor in MB for solves that stall; `0` forbids it. |
| `FS_TH_CHEB_DEG` | `2` | PMG Chebyshev smoother degree (`1..4`). |
| `FS_TH_LANCZOS_K` | `3` | Lanczos steps for Chebyshev $\lambda_{\max}$ (`3..16`). |
| `FS_TH_MASS_THRESH` | `0.06` | `mass_diag_ratio` threshold for the mass-dominated coarse bypass (`0` or `>= 1` disables). |
| `FS_TH_MASS_DEG` | `1` | Smoother degree on the bypass path (`1` = Jacobi, up to `7` Chebyshev). |
| `FS_TH_MASS_TIE` | `1` | Set `0` to forbid the bypass on decks with `*TIE`. |
| `FS_TH_TIE_ALPHA` | `20.0` | `*TIE` Augmented Lagrangian penalty multiplier (min `1`). |
| `FS_TH_CHOL_F32` | `1` | Set `0` to factor the coarse operator in FP64. |
| `FS_TH_COARSE_AMG` | `1` | Set `0` to force a direct coarse solve on all sizes. |
| `FS_TH_COARSE_MIN` | `1200` | Coarse size above which Coarse AMG replaces the direct solve (min `64`). |
| `FS_TH_CAMG_TOP` | `2` | Top-level iterations on $A_c$: `1` single cycle, `2` 2-step FCG. |
| `FS_TH_CAMG_EARLY` | `0.04` | Early-exit tolerance of the top-level coarse iteration. |
| `FS_TH_CAMG_MAX` | `750` | Coarsest-level size factored directly (min `64`). |
| `FS_TH_CAMG_AGG` | `10` | Maximum aggregate size (min `3`). |
| `FS_TH_CAMG_THETA` | `0.25` | Strength-of-connection threshold. |
| `FS_TH_CAMG_OMEGA` | `1.0` | Prolongator smoothing weight. |
| `FS_TH_CAMG_PAR` | `1` | Set `0` to run Coarse AMG levels serially. |
| `FS_TH_CAMG_PAR_MIN` | `3000` | Minimum level size for parallel Coarse AMG kernels (min `512`). |
| `FS_TH_CAMG_SLAB` | `1500` | Rows per parallel Coarse AMG slab (min `256`). |

## 8. Linear Structural Fast-Path Invariant

`main.cpp` checks `m.is_thermal` right after deck parsing and routes thermal decks to `solve_thermal`, then writes `--write-t` / `--write-hfl` output and the FRD `NT` / `HFL` comparison. All other decks keep their previous dispatch: linear structural decks run the exact untouched pipeline (`build_model` -> `solve` -> `nodal_stress`), and nonlinear decks run the solver in `NONLINEAR.md`. The thermal branch adds one boolean test and no allocations on the structural path, and `amg.cpp`, `pmg.cpp`, `tet10_kernel.h`, `solve.cpp` and `ocl/*` remain completely untouched.

## 9. Heat and thermal stress for the app

`--job job.json` writes `temperature` and `heat_flux` of a `*HEAT TRANSFER` deck, and with them the fields of the stresses of an `*UNCOUPLED TEMPERATURE-DISPLACEMENT` deck (`src/coupled.cpp`):

1. The temperatures are solved on the shape before the movement: all heat steps come first, on the model without its supports, forces, equations and springs. `*TIE` and `*CONTACT PAIR` stay: heat crosses them. CalculiX conducts through the grown body, which changes the temperatures by about the heat strain (0.04 % for steel heated by 160 °C; ten times the expansion gives ten times that).
2. Each result time becomes one static step with the temperatures of that time and with every load and moving support at its value of that time. A load over time without `*AMPLITUDE` is refused: its ramp would be a guess.
3. A material that yields, and contact with friction, remember the way to a state. For them there are also steps between the result times: one whenever a node has changed by more than 2 % of the temperature range, and one at every point of a load table.

A steady step has its result at index 0. A run over time has one result for each entry of `*TIME POINTS`, with its time; the time step ends on each of them. Steps before a run over time only make its start temperatures (and the stresses that come with them): the file does not have them.

Heat crosses a contact where the parts touch at the start. After the stresses the area that touches at every result time is compared with the area that carried heat. When more than 0.2 % of it differs, because the contact opened or closed, the run is refused and CalculiX solves it.

`FS_HEAT_OPENS=1` solves such a contact here instead: temperatures and stresses again with the contact as the stress pass left it, until both agree within 0.2 % (at most 1 % after 20 passes). It is off because it is not proven. On two bars that tilt it meets CalculiX within 0.1 %. On a heated plate of 40 x 40 mm that warps the passes also agree, but the mean temperature of the top is 29.91 C, where CalculiX gives 29.54 C and, with the step repeated until nothing moves, 28.34 C (2026-12-24). A tighter limit changes nothing; the cause is open.

Heat with rubber or with large deflection (`NLGEOM`) is refused too: CalculiX conducts through the deformed shape and this solver through the shape before the loads (section 9). On a bonded rubber block the temperature was 1.5 % off and the stress 19 %.

Refused in one sentence: `*UNCOUPLED TEMPERATURE-DISPLACEMENT` together with another kind of step, and in it `*TEMPERATURE`, `*INHERENT STRAIN` or `*MODEL CHANGE`.

`tests/test_heat_jobs.py` compares both kinds, steady and over time, linear and with yielding, with CalculiX at every result time. The textbook cases of the app run with `tests/run_reference.py --solver external`.
