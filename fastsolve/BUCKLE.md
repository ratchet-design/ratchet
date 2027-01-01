# `fastsolve` Native Matrix-Free Linear Buckling (`*BUCKLE`)

This document describes the native matrix-free linear buckling (`*BUCKLE`) solver implemented in `fastsolve/`. It pairs a zero-allocation parallel ASCII deck reader with `fastsolve`'s block-batched `C3D10` p-multigrid preconditioner (`Pmg` / `NlPmg` + `OrderedAmg` FastGeo), a pulled-back matrix-free geometric stiffness operator $K_G(\sigma_0)$, an exact `tet4` coarse warm-start, and Skip-Ortho block-batched $K$-orthonormal LOBPCG, achieving **26x–64x** speedup over CalculiX MKL Pardiso (**45x–221x** over SPOOLES) at `~1e-7` eigenvalue parity while leaving `ocl/*` untouched.

## 1. Module Boundaries & Core Changes

All buckling-specific kernels, eigensolver routines, tests, and benchmarks live in dedicated files:

| File | Responsibility |
|---|---|
| `src/buckle_kernel.h` | Pulled-back `C3D10` geometric stiffness kernels (`fs_buckle_pullback_gp`, scalar `fs_tet10_kg_scalar_ref`, 4-wide AVX2 FP64 `fs_tet10_kg_scalar_b4`, reference 30x30 `fs_tet10_kge`), exact `tet4` coarse kernel (`fs_tet4_kg_scalar`), Total Lagrangian perturbation stress (`fs_tet10_gp_stress_tl`), and Sylvester principal-stress sign tests (`fs_stress_has_compression`, `fs_stress_has_tension`). |
| `src/buckle.{hpp,cpp}` | `KgOp` (SoA lane-interleaved pulled-back $K_G(\sigma_0)$ + exact `tet4` $\bar{M}$), block-batched `CoarseBsrOp` & `CoarseKgOp`, `ConstraintProj` (plain / orthogonal-projected / rigid-mode `*EQUATION` + coarse restriction $C_c = C P$), AVX2+FMA tiled dense-block LA (`dot_panel_j_avx2`, templated `block_lincomb`), Skip-Ortho & DGKS+SVQB block-batched $K$-orthonormal LOBPCG (`run_lobpcg`), `solve_buckle()`, and CalculiX-compatible `.dat` / `.frd` writers. |
| `tests/buckle_unit_tests.cpp` | C++ unit test suite (6 suites / 12 checks): pulled-back $K_G$ vs explicit 30x30 (affine, curved, AVX2 4-wide), exact `tet4` $P^T K_G P = \bar{M}$, `KgOp` symmetry & `apply_block`, Sylvester pure-tension / negative symmetry, TL perturbation stress vs central FD, Euler column convergence, $K$-orthonormality, and scale invariance. |
| `tests/test_buckle.py` | 12 end-to-end `pytest` tests verifying `*BUCKLE` against CalculiX `ccx` across single-step `*CLOAD`, `.dat`/`.frd`/binary outputs, scale invariance, multi-step `*STATIC` + `*BUCKLE`, linear & `NLGEOM` `*STEP, PERTURBATION`, multi-material, `*DLOAD` (`P1..P4` & `GRAV`), `*RIGID BODY`, `*EQUATION` (orthogonal & rigid-mode), curved meshes, pure tension, and `--buckle-negative`. |
| `bench/bench_buckle.py` | 4-case benchmark harness (`col_40k`, `col_100k`, `col_200k`, `plate_200k`) comparing `fastsolve` against CalculiX MKL Pardiso and SPOOLES with eigenvalue accuracy verification. |

Minimal, surgical changes to existing files:
- `src/deck.cpp`, `src/fastsolve.hpp`, `src/model.cpp`: parse `*BUCKLE` (`nev`, optional accuracy / Lanczos / maxiter parameters) via a zero-allocation `std::string_view` + OpenMP parallel ASCII deck reader, track `OP=NEW` on `*CLOAD` / `*DLOAD`, and expose `Model::has_buckle` and block-batched `apply_block` interfaces on `MfOp`, `Amg`, `OrderedAmg`, and `Pmg`.
- `src/pmg.cpp`: add `MfOp::apply_block` (`run_cat_block_t<AFF, BD>`) to amortize packed 4-wide AVX2 geometry loads across active LOBPCG block vectors, and `Pmg::apply_block` combining L2-hot single-vector fine pre-smooth + restriction (`rc_b_`) with block-batched coarse `OrderedAmg::apply_block` and fine post-smooth.
- `src/amg.cpp`: raise `FastGeo::compute_cheb` default `FS_AMG_LANCZOS` from `5` to `8` so thin-plate coarse Chebyshev smoothers reliably bound $\lambda_{\max}(D^{-1}A)$ and keep $M$ strictly SPD (`r^T M r > 0`); add block-batched `OrderedAmg::apply_block` / `Amg::apply_block` / `FastGeo::solve_coarsest_block`, AVX2+FMA parallel `dense_mm_f32` and multi-RHS `Direct::solve_block_f32`.
- `src/nl_solid.{hpp,cpp}`, `src/nonlinear.{hpp,cpp}`: add `NlBuckleContext` / `solve_buckle_preload_general` to run general/multi-step/perturbation preloads while retaining $K_T$, `NlPmg`, and coarse `tet4` operators, plus linear-base perturbation buckling tangent support (`cur_pert_lin_buckle_`).
- `src/main.cpp`, `CMakeLists.txt`: add `--buckle-tol`, `--buckle-negative`, `--write-dat`, `--write-frd`, `--write-modes`, JSON output schema, `*BUCKLE` dispatch, and `fastsolve_buckle_tests` target.
- `ocl/*`: **untouched**.

## 2. Governing Equations & Mathematical Formulation

### Generalized Eigenproblem & Reciprocal Formulation
Linear buckling finds the critical load factors $\lambda$ and mode shapes $\phi$ satisfying:

$$(K + \lambda K_G(\sigma_0))\,\phi = 0.$$

To exploit `fastsolve`'s SPD stiffness preconditioner $M \approx K^{-1}$ directly without factoring or inverting the indefinite geometric stiffness $K_G$, `fastsolve` solves the equivalent reciprocal eigenproblem for the **largest algebraic positive eigenvalues** $\theta = 1/\lambda > 0$:

$$(-K_G(\sigma_0))\,\phi = \theta\,K\,\phi, \qquad \phi^T K \phi = 1, \qquad \lambda = \frac{1}{\theta}.$$

When `--buckle-negative` is enabled, a second pass solves $(+K_G(\sigma_0))\,\phi = \theta\,K\,\phi$ ($\lambda = -1/\theta < 0$), and the positive/negative modes are merged and sorted by $|\lambda|$ (retaining the `nev` smallest magnitudes).

### Pulled-Back `C3D10` Geometric Stiffness
At each of the 4 Gauss points $g \in \{0..3\}$ of element $e$, physical shape gradients satisfy $\nabla_x \phi_i = J_g^{-T} \nabla_\xi \phi_i$, giving the exact identity (on both affine and curved `C3D10` elements):

$$w_g\,(\nabla_x \phi_i)^T \sigma_{0,g} (\nabla_x \phi_i) = (\nabla_\xi \phi_i)^T M_{e,g} (\nabla_\xi \phi_i), \qquad M_{e,g} = J_g^{-1} (w_g \sigma_{0,g}) J_g^{-T} \in \mathbb{R}^{3\times 3}_{\text{sym}}.$$

Key consequences:
- **Compact storage**: $M_{e,g}$ is symmetric $3\times 3$ — only **6 doubles/GP** (**24 doubles/element**), with zero `jinv` loads inside the eigensolver hot loop.
- **Component-decoupled factored kernel**: $K_G$ is block-diagonal across displacement components $(x, y, z)$ with identical $10\times 10$ scalar blocks. Reusing the factored `C3D10` reference pullback/pushforward (`GB4`/`CB4`/`S4`) in 4-wide AVX2 FP64 (`fs_tet10_kg_scalar_b4`) amortizes each load of $M_{e,0..3}$ across all $3B$ scalar fields of a $B$-vector LOBPCG block.

### Exact `tet4` Coarse Galerkin Geometric Stiffness
Under linear `tet4` prolongation $P_e$, the reference gradient $\nabla_\xi (P_e v_c) = (v_1 - v_0,\; v_2 - v_0,\; v_3 - v_0)^T$ is constant over all 4 Gauss points. Summing across $g = 0..3$ gives an **algebraically exact** Galerkin restriction on both affine and curved meshes:

$$P_e^T K_{G,e} P_e = K_{G,e}^{\text{tet4}}(\bar{M}_e), \qquad \bar{M}_e = \sum_{g=0}^{3} M_{e,g} \quad (6\text{ doubles/elem}).$$

### `*STEP, PERTURBATION` Total Lagrangian Linearized Stress
When `*BUCKLE` runs inside `*STEP, PERTURBATION` following a prior linear `*STATIC` or nonlinear `*STATIC, NLGEOM` base step with displacement $u_{\text{base}}$ and perturbation preload displacement $u_{\text{pert}}$, the perturbation 2nd Piola-Kirchhoff stress at each Gauss point (`fs_tet10_gp_stress_tl`) is:

$$F_{\text{base}} = I + \nabla_X u_{\text{base}}, \qquad H_{\text{pert}} = \nabla_X u_{\text{pert}},$$
$$\Delta E = \tfrac{1}{2}\left(F_{\text{base}}^T H_{\text{pert}} + H_{\text{pert}}^T F_{\text{base}}\right), \qquad \Delta S = \lambda \operatorname{tr}(\Delta E)\,I + 2\mu\,\Delta E,$$

paired with the committed base tangent stiffness $K_T(u_{\text{base}})$ to match CalculiX's perturbation buckling formulation.

About yielded metal or stretched rubber the elastic matrix of $\Delta S$ is the one the law has at the state of the preload: for
metal the elastic one (a small buckling load yields nothing further), for rubber the slope of its law at that stretch.

### Pressure That Turns With the Wall (`PressureTerm`)
A `*DLOAD` pressure in the `*BUCKLE` step stays normal to its face, so its change joins $-K_G$ (Hibbitt 1979). CalculiX leaves it out: a ring under outside pressure then folds at $4EI/R^3$ instead of $3EI/R^3$.
- The term is symmetric, and exact where the loaded faces close on themselves or their edge is held. At a free edge the true stiffness is not symmetric (such a load can flutter instead of buckle). There the half-sum of the matrix and its transpose would raise the factor of a column under a pressed end, so the part along the edge is left out: a pressure on a flat end keeps its direction, as a weight does. One line on stderr says so, with the share of that edge in factor 1.
- What is taken out runs along each rim: $\tfrac{p}{2}\oint (v\cdot N\;u\cdot o + v\cdot o\;u\cdot N)\,ds$ with $o = t \times N$ and one direction $N$ for the whole rim, the normal of the area it goes round. Then no shift of the part does work, whatever the shape of the face between the rims (domed, hollow, bulged by the preload). Taken with the normal of the face at each point, as it was at first, only a flat face had that property. An annular face has two rims; areas that touch in a node alone have one each. An edge whose nodes are held in one direction across it adds nothing (the stiffness is symmetric there); if that direction lies in the face the edge lies on a plane of symmetry, and the rim counts together with its mirror image. Each rim is tested: a shift the held edges allow must do no work; if one does, the rims between the same planes get one direction together. A rim without a clear direction (its area cancels and it is not flat), or one that equations tie to another rim (a sector of a wheel), leaves the turning out as a whole, with a line on stderr and without the note.
- A dome over the rim adds the moment $2pV\theta$ of its volume $V$ when it turns by $\theta$, which the stresses in the dome take back. The same pressure as fixed forces on the dome's nodes lacks the first part, so its factor differs; fixed forces along the rim are the load to compare with.
- Where two loaded faces share an edge, the pressure they have in common closes there; what one has more counts as a free edge (`free_edges.hpp`). Without that, 0.1 % of the end's pressure on the sides of a column raised its factor from 4.16 to 16.1.
- An `*EQUATION` of one node (n . u = 0) holds that direction as a `*BOUNDARY` does. A seam joined by `*TIE` between two loaded faces is no free edge: the pressure both sides share closes there and the rims go on across it, as in a mesh without the seam. If the two sides do not match (length, or a pressure that varies along them), they get one direction together, and the run says so if there is none. A rim that ends on two parallel planes of symmetry closes no area of its own and takes the direction of the whole outline.
- On a preloaded sheet or beam the pressure that grows is put on the wall where the preload has moved it, computed there and not with the symmetric matrix, which misses the part along a free edge. Beams also take their stresses and the turning in the moved axes. The factors are not those of an unstressed part of the same shape: the bending stress of the preload counts too.
- A pressure of the static steps before a `PERTURBATION` step enters $K$ with its symmetric part, as for the modes of a preloaded part, and with the same rule at free edges (the modes do not have that rule).
- A run in which a pressure turned says so: `@note pressure_turns` with `--job`, `"pressure_turns": true` in the JSON. If the edge of the pressed faces has no clear direction (the sides of a wheel sector tied by equations), the pressure keeps its direction and the run says `@note pressure_turns_unclear`, `"pressure_turns_unclear": true`. Shells and beams (`thinwall.cpp`) follow the same rule and say the same lines; a chain of loaded beams has two ends in place of a rim, and one direction across the line between them.
- Not taken: the turning part of a pressure on shells applied element by element in the search, in place of the stored matrix. On a tube of 45,451 nodes the peak was about 180 MB lower (1,500 -> 1,322 MB) with the same factors, but it was 5.2 % slower on average over two runs, and the limit was 5 %. It is on the branch `r2/shell-turn-elements` (bd4da260); loaded beams, edges and a preload were not run on it.
- A part that only equations hold gets springs in its factor, up to 600,000 unknowns. Above that, or if the part can still move freely, the run ends with the reason; it never reports a factor near zero.
- The coarse start leaves the term out; it only gives start vectors.
- Check: `test_pressure_that_turns_ring_and_tube` ($3EI/R^3$, $E/(4(1-\nu^2))\,(t/R)^3$, and the ring with half of the load before the step); `test_pressure_on_a_free_end` (two pressures, two loads on one face, half of the load before the step).

### Fast Pure-Tension Early Exit
During Stage 2 (`KgOp` construction), every Gauss-point stress tensor is checked via Sylvester's criterion (`fs_stress_has_compression` / `fs_stress_has_tension`, tolerance $10^{-5}\|\sigma\|_F$). If no Gauss point exhibits compressive principal stress (and `--buckle-negative` is not set), `solve_buckle()` exits immediately with `pure_tension = true` and zero LOBPCG iterations.

## 3. Three-Stage Architecture & Performance Optimizations

### Input Deck Reader: Zero-Allocation Parallel ASCII Parsing (`src/deck.cpp`)
- `slurp` pre-sizes the binary file buffer via `ios::ate`/`tellg`, and `take` stores buffers in `std::deque<std::string>` while splitting lines via `std::memchr` into `std::string_view` rows (eliminating per-line string allocations and `std::cctype` overhead with inline ASCII helpers `is_ws`/`is_sep`/`is_dig`).
- For large sections (`nr >= 4096`), OpenMP parallel `std::from_chars`/integer parsers (`deck_threads`, capped at 8 threads) accelerate `*NODE`, `*ELEMENT, TYPE=C3D10`, and non-`GENERATE` `*NSET`/`*ELSET` with exact fallback, cutting 200k-DOF deck read time from `90–100 ms` to `8.5–8.7 ms`.

### Stage 1: Tight Preload Solve & Preconditioner Retention
- **Fast single-material linear path (`solve_fast_preload`)**: solves the preload linear system via PCG to `preload_tol = min(so.tol, 1e-7)` using `MfOp` + `Pmg` (`Coarse` + `OrderedAmg` FastGeo), handling plain BCs, orthogonal-projected `*EQUATION`, and 6-DOF rigid-mode `*EQUATION` (`ConstraintProj`), and retains `MfOp`, `Pmg`, `Coarse`, and `OrderedAmg` directly for Stage 3.
- **General / multi-step path (`solve_buckle_preload_general`)**: handles multi-material models, `*DLOAD` (`P1..P4`, `GRAV`), `*TRANSFORM`, non-zero `*BOUNDARY`, and prior `*STATIC` / `*STATIC, NLGEOM` + `*STEP, PERTURBATION` steps via `NlSolidProblem`, returning `NlBuckleContext` with retained $K_T$, `NlPmg`, and coarse `tet4` operators.

### Stage 2: Pulled-Back `KgOp` & Exact `tet4` `Mbar` Construction
- A single parallel pass computes Gauss-point preload stresses (linear or TL perturbation), runs Sylvester sign checks, builds exact 6-double/element `Mbar`, and packs 4-element lane-interleaved SoA `KgCat` batches (`cat[2*r]` interior, `cat[2*r+1]` boundary) reusing `MfOp`'s thread node-range partitioning (`nlo`, `el_in`, `el_bd`) for race-free direct scatter.

### Stage 3: Coarse `tet4` Warm-Start + Fine Block-Batched $K$-Orthonormal LOBPCG
1. **Stage 3a — Exact `tet4` Coarse Warm-Start**:
   - Enabled when `m.n_elems >= 32` and `FS_BUCKLE_COARSE != 0`.
   - Restricts linear constraints $C_c = C P$ (`build_coarse_proj`), wraps the coarse stiffness from `OrderedAmg` FastGeo BSR3 (`CoarseBsrOp`, or assembled CSR fallback) alongside exact `CoarseKgOp(Mbar)`, and runs block-batched coarse LOBPCG (`CoarseBsrOp::apply_block`, `CoarseKgOp::apply_block`, `OrderedAmg::apply_block`) to `c_tol = max(1e-2, 100 * eig_tol)` (overridable via `FS_BUCKLE_CTOL`, up to `20` iterations).
   - Prolongs converged coarse modes $X_0 = P X_c$ (projected into the constrained subspace) as the initial fine subspace.
2. **Stage 3b — Fine `tet10` Skip-Ortho Block-Batched LOBPCG (`run_lobpcg`)**:
   - Uses block width $m = n_{\text{ev}} + \text{clamp}(\lfloor n_{\text{ev}} / 4 \rfloor, 2, 4)$ when starting cold, and trims to $m_{\text{fine}} = n_{\text{ev}} + \text{clamp}(\lfloor n_{\text{ev}} / 8 \rfloor, 1, 3)$ after Stage 3a warm-start (`FS_BUCKLE_FINE_GUARD`). Preallocates all work pools (`X, KX, GX, W, KW, GW, P, KP, GP, Tmp`) once with zero per-iteration heap allocations and AVX2 gather-safe padding.
   - **Skip-Ortho LOBPCG**: runs an initial Rayleigh-Ritz pass on `X0` and tracks compact Gram blocks (`H_XX`, `H_XP`, `H_PP`) across iterations using the $K$-orthonormality of $[X, P]$, eliminating redundant full-vector orthogonalization passes.
   - **Block-batched preconditioning (`Pmg::apply_block` -> `OrderedAmg::apply_block` / `Amg::apply_block`)**: computes preconditioned residuals $W_j = M(G x_j - \theta_j K x_j)$ and $r_j^T M r_j$ across active vectors by keeping each vector's fine pre-smooth + restriction (`apply_pre1_f8` -> `rc_b_`) L2-hot, running a single block-batched coarse AMG V-cycle (with parallel AVX2+FMA `dense_mm_f32` or multi-RHS `Direct::solve_block_f32` on the coarsest grid), and finishing with L2-hot fine post-smooth. If $r_j^T M r_j \le 0$ or non-finite on a nonzero residual, falls back safely to $\sqrt{\|r_j\|_2 \|W_j\|_2}$ so LOBPCG can never report a false zero residual or falsely converge/lock.
   - Applies prefix soft locking ($\eta_j = \sqrt{r_j^T M r_j}/|\theta_j| \le 0.5\,\text{tol}$), block-batched $K W$ (`MfOp::apply_block`) and $G W$ (`KgOp::apply_block`), conditional SVQB re-orthogonalization when $\kappa > 10^4$, and dense symmetric Rayleigh-Ritz via `Eigen::SelfAdjointEigenSolver`.
3. **SIMD, Threading & Smoother Robustness**:
   - **AVX2+FMA tiled block LA**: `block_dot_ptr` uses `KC = 512` cache blocking with `dot_panel_j_avx2<NJ>` $2\times N_J$ panels (up to $N_J = 6$, computing only the upper triangle when symmetric); templated `block_lincomb` handles `SUB` and up to `M = 12` columns in output-stationary AVX2+FMA loops. Both dispatch onto the active `fsspin` team while `SpinScope` guards against OpenMP oversubscription.
   - **Thin-plate coarse Chebyshev stability (`FS_AMG_LANCZOS = 8`)**: raising `FastGeo::compute_cheb` from 5-step to 8-step Lanczos fixes spectral underestimation on thin plates (e.g., on `plate_200k`, true $\lambda_{\max} = 2.459$: 5-step gave $1.927 \times 1.2 = 2.313$, making the smoother indefinite $r^T M r < 0$; 8-step gives $2.258 \times 1.2 = 2.709$, keeping $M$ strictly SPD and also cutting `plate_200k` preload CG from 27 to 24 iterations).

## 4. CLI, Output Formats & Environment Knobs

### CLI Options
```text
fastsolve <deck.inp> [--tol 1e-6] [--buckle-tol 1e-6] [--buckle-negative]
                     [--threads N] [--method pmg|amg] [--verbose]
                     [--json out.json] [--write-dat out.dat] [--write-frd out.frd]
                     [--write-modes modes.f64] [--write-u u.f64] [--write-vm vm.f64]
```

- `--buckle-tol <val>`: scale-invariant LOBPCG convergence tolerance $\sqrt{r^T M r}/|\theta|$ (default `1e-6`).
- `--buckle-negative`: also search negative buckling factors and return the `nev` modes with smallest $|\lambda|$.
- `--write-dat <file>`: writes a CalculiX-compatible `BUCKLING FACTOR OUTPUT` table (`MODE NO`, `BUCKLING FACTOR`).
- `--write-frd <file>`: writes CalculiX-compatible ASCII `.frd` containing mesh (`2C` nodes, `3C` `C3D10` elements), preload block (`100CL 101`, factor `0.0`, `DISP` and `STRESS`), and mode blocks (`100CL 102+`, buckling factor value, `DISP`).
- `--write-modes <file>`: raw little-endian `float64` mode shapes (`n_modes x N x 3`, nodes in deck order).
- `--write-u` / `--write-vm`: raw little-endian `float64` preload nodal displacements (`N x 3`) and preload nodal von Mises stress (`N`) in deck order.
- `--json <file>` (and stdout): emits `buckle: true`, `eig_tol`, `equations`, `n_modes_requested`, `n_modes`, `pure_tension`, `buckling_factors`, `mode_residuals`, `preload_iters`, `preload_rel_res`, `coarse_iters`, `fine_iters`, `u_max_preload`, `vm_peak_preload`, stage timings (`t_read`, `t_model`, `t_setup`, `t_preload`, `t_kg_build`, `t_coarse_eig`, `t_fine_eig`, `t_solve`, `t_write`, `t_total`), and `peak_rss_mb`.

### Runtime Environment Knobs

| Environment Variable | Default | Purpose |
|---|---|---|
| `FS_BUCKLE_COARSE` | `1` | Set `0` to disable Stage 3a exact `tet4` coarse warm-start. |
| `FS_BUCKLE_TOL` | `0` *(unset)* | Positive override for `--buckle-tol`. |
| `FS_BUCKLE_CTOL` | `max(1e-2, 100 * eig_tol)` | Positive override for Stage 3a coarse LOBPCG tolerance. |
| `FS_BUCKLE_FINE_GUARD` | `clamp(nev / 8, 1, 3)` | Guard vectors added to `nev` in Stage 3b after coarse warm-start (`m_block_fine = nev + fg`; set `< 0` to keep full `m_block`). |
| `FS_BUCKLE_PROF` | `0` | Set `1` to print per-phase LOBPCG profiling breakdown (`init`, `M`, `K`, `G`, `oW`, `RR`). |
| `FS_AMG_LANCZOS` | `8` | Lanczos steps in `FastGeo::compute_cheb` for coarse Chebyshev upper-eigenvalue estimation. |

## 5. Verification & CalculiX Parity Coverage

- **C++ unit tests**:
  - `fastsolve/build/fastsolve_buckle_tests.exe`: **12/12 PASS** across `test_pulled_back_kg` (affine, curved, 4-wide AVX2), `test_exact_tet4_mbar` (affine/curved element & curved mesh), `test_kgop_symmetry_and_block`, `test_sylvester_and_pure_tension`, `test_tl_perturbation_stress_fd`, and `test_euler_column_convergence` (including $K$-orthonormality and scale invariance).
  - `fastsolve/build/fastsolve_nl_tests.exe`: **ALL PASS** (zero regression on nonlinear infrastructure).
- **End-to-end `pytest` suite (`test_cli.py`, `test_nonlinear.py`, `test_buckle.py`)**: **55/55 PASSED**. `test_buckle.py` verifies parity against CalculiX `ccx` across:
  - `test_cpp_buckle_unit_tests`
  - `test_single_step_cload_parity_and_outputs` (`.dat`, `.frd`, `--write-modes`, `--write-u`, `--write-vm`, JSON)
  - `test_scale_invariance`
  - `test_two_step_static_then_buckle`
  - `test_perturbation_linear_parity` & `test_perturbation_nlgeom_parity`
  - `test_multimaterial_parity`
  - `test_dload_pressure_and_grav_parity`
  - `test_rigid_body_parity`
  - `test_equation_ortho_and_rigid_mode_parity`
  - `test_curved_mesh_parity`
  - `test_pure_tension_and_negative_flag`

## 6. Multi-Scale Benchmarks vs CalculiX

Measured via `python fastsolve/bench/bench_buckle.py --cases col_40k,col_100k,col_200k,plate_200k --repeats 2` (4 buckling modes per case, `--tol 1e-6`, `--buckle-tol 1e-6`, best of 2 repeats for `fastsolve`) against CalculiX with MKL Pardiso and SPOOLES:

| Case | DOFs | `fs_tot` | Breakdown (`read / setup / pre / kg / cEig / fEig` s) | Iters (`p / c / f`) | Peak RSS | CCX MKL (Speedup) | CCX SPOOLES (Speedup) | Max `eigRel` vs CCX |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `col_40k` (6x6x48 column) | 43,488 | **0.090 s** | `0.00 / 0.011 / 0.009 / 0.001 / 0.008 / 0.055` | `17 / 7 / 11` | 53 MB | 2.38 s (**26.3x**) | 4.04 s (**44.6x**) | `1.36e-7` |
| `col_100k` (8x8x72 column) | 111,024 | **0.203 s** | `0.01 / 0.022 / 0.021 / 0.002 / 0.017 / 0.128` | `21 / 7 / 13` | 124 MB | 8.70 s (**42.7x**) | 16.59 s (**81.5x**) | `1.08e-7` |
| `col_200k` (10x10x92 column) | 215,832 | **0.409 s** | `0.01 / 0.029 / 0.055 / 0.003 / 0.039 / 0.260` | `25 / 8 / 13` | 215 MB | 26.14 s (**63.9x**) | 90.40 s (**220.9x**) | `1.33e-7` |
| `plate_200k` (3x28x104 thin plate) | 222,768 | **0.566 s** | `0.01 / 0.055 / 0.055 / 0.003 / 0.046 / 0.388` | `24 / 11 / 23` | 221 MB | 17.19 s (**30.4x**) | 36.09 s (**63.8x**) | `1.27e-7` |

All four benchmark cases complete in `0.090–0.566 s` (`0.409–0.566 s` at ~220k DOFs, with `8.5–8.7 ms` standalone deck read time), achieving **26x–64x** speedup over MKL Pardiso (**45x–221x** over SPOOLES) at `~1e-7` relative eigenvalue agreement against CalculiX and `< 222 MB` peak RSS.
