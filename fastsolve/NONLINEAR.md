# `fastsolve` Nonlinear Solver Infrastructure

This document describes the shared nonlinear solver infrastructure built on top of `fastsolve/`, keeping the existing linear fast path (`amg.cpp`, `pmg.cpp`, `tet10_kernel.h`, `solve.cpp`, `ocl/*`) untouched.

Related documents:
- [`AM.md`](AM.md): additive manufacturing on this solver: thermal and inherent eigenstrain (`*EXPANSION`, `*TEMPERATURE`, `*INHERENT STRAIN`, `FSEIG001`), `*MODEL CHANGE` element masks and strain-free birth, the compact AM fast path and `bench_am.py`, the `fastsolve/am/` tool, and `FSMESH01` / `--write-steps` fast I/O.
- [`THERMAL.md`](THERMAL.md): the separate matrix-free `C3D10` heat transfer solver (`*HEAT TRANSFER`, `solve_thermal()`), whose `--write-t` output feeds `*TEMPERATURE, FILE=`.

## 1. Module Boundaries

All nonlinear infrastructure lives in dedicated source files:

| File | Responsibility |
|---|---|
| `src/krylov.{hpp,cpp}` | Right-preconditioned **FGMRES(m)** (2-barrier `fsspin` block CGS2), **Notay FCG(m)** (`m=1` default; O(1) memory/BLAS with AVX2-accelerated fused spin reductions and Hestenes-Stiefel energy-norm early stop), preconditioned **MINRES**, reusable `KrylovWorkspace`, and **Eisenstat-Walker** forcing terms on top of `fs::LinOp` and `fs::blas`. |
| `src/nonlinear.{hpp,cpp}` | Physics-agnostic `NonlinearProblem` / `ForceContributor` interfaces, outer **Newton-Raphson + adaptive load-stepping** driver (guarded quadratic/linear predictor, exact linearized Dirichlet lifting, Crisfield directional energy + residual line search, cutback/rollback), `F32OuterOp`, and lagged `NlPmg` preconditioner reusing `Coarse` + `OrderedAmg::refresh_bsr()` / `refresh()`. |
| `src/nl_kernel.h` | Batched AVX2/FMA `C3D10` Total Lagrangian kernels (4-wide FP64 & 8-wide FP32, affine and curved element variants, SVK, 17-vec spatial Neo-Hookean, 29-vec spatial J2 plasticity, 1-GP factored smoother kernels, padded 4-float/node `nl_gath_f8`/scatter, fused 4-wide FP64 residual kernels, and 8-wide FP32/FP64 `diag3` & coarse BSR3 tangent kernels). |
| `src/nl_solid.{hpp,cpp}` | Matrix-free `C3D10` Total Lagrangian `NLGEOM` solid mechanics (St. Venant-Kirchhoff `*ELASTIC`, compressible Neo-Hookean `*HYPERELASTIC`, and small-strain / Simo-1988 finite-strain J2 isotropic-hardening `*PLASTIC`), `*AMPLITUDE` time scaling & breakpoint guards, `*TRANSFORM` local coordinate systems, `*STEP, PERTURBATION` linear perturbation steps, element-weighted `nlo_` partitioning, unified 12-group `(bd, mat_kind, curv)` SIMD batches, compact FP32 state path (`compact_state_`, 1-GP `st8_sm` smoother), fused `eval_residual` & `pack_tangent_state_f32`, AVX2 3x3 block diagonal, fused degree-1 FP32 V-cycle smoothers (`apply_pre1_f32`/`apply_post1_f32`), zero-alloc pre-packed affine AVX2 BSR3 + CSR `tet4` coarse Galerkin tangent assembly, cached follower face pressure (`*DLOAD` `P1..P4`) + precomputed gravity (`GRAV`), per-Gauss-point state storage, and Cauchy nodal stress extrapolation. |
| `src/nl_surface.{hpp,cpp}` | `*SURFACE` (`TYPE=ELEMENT`/`NODE`), curved `tri6` BVH closest-point projection, and `*TIE` (`POSITION TOLERANCE`, `ADJUST=YES/NO`) via harmonic-mean nodal stiffness penalty + Augmented Lagrangian (`TieContributor`) with native FP32 `apply_tangent_f32_4` and exact coarse `tet4` Galerkin coupling. |
| `src/nl_contact.{hpp,cpp}` | Surface-to-surface (Mortar/Gauss) and node-to-surface `*CONTACT PAIR` (`SMALL SLIDING` & `FINITE SLIDING`; `HARD`, `LINEAR`, `EXPONENTIAL` pressure-overclosure) plus Coulomb `*FRICTION` stick/slip return mapping (`ContactContributor`) with `1.5 * mean_edge` pre-seeded coarse halo coupling, `fsspin::pfor` multi-threaded evaluation/tangent/diag kernels (`ContactTls`), compact FP32 tangent cache, and history commit/rollback. |
| `src/nl_spring.{hpp,cpp}` | Linear and nonlinear tabular `*SPRING` elements (`SPRING1`, `SPRING2`, `SPRINGA`, `SpringContributor`) with `*TRANSFORM`-aware local DOFs, FP32 `apply_tangent_f32_4`, 3x3 block diagonal, and exact coarse `tet4` Galerkin coupling. |
| `tests/test_nonlinear.py`, `tests/nl_unit_tests.cpp` | 25 C++ `test_*()` functions with 35 `[PASS]` assertions (FD tangents, symmetry, `diag3`, and coarse Galerkin checks across SVK, Neo-Hookean, follower `*DLOAD`, small-strain & Simo-1988 J2 `*PLASTIC`, curved `tri6` `*TIE`, STS/NTS contact, `*TRANSFORM`, linear/nonlinear `*SPRING`, STS/NTS `*FRICTION`, `*STEP, PERTURBATION`, the eigenstrain hook, anisotropic SVK and J2 eigenstrain/birth FD tangents, compact AM state and birth fast path, `Amg::refresh()`, FGMRES/MINRES, forced cutback/rollback) and the end-to-end `pytest` / CalculiX `ccx.exe` verification tests (including `*MODEL CHANGE`). |
| `tests/test_eigenstrain.py`, `tests/test_inherent_strain.py`, `tests/test_am_build.py`, `tests/test_am_physics.py`, `tests/test_am_tool.py`, `tests/test_fastio.py`, `tests/test_am_staging_integration.py` | AM verification against `ccx.exe`: `*EXPANSION` / `*TEMPERATURE` thermal strain, `*INHERENT STRAIN` inline and `FSEIG001`, layered strain-free builds and baseplate cut-off, J2 eigenstrain/birth and load carryover, the `fastsolve/am/` tool, `FSMESH01` / `--write-steps` I/O (see [`AM.md`](AM.md)). |
| `bench/bench_am.py` | 3-tier AM inherent-strain build benchmark (`AM_SCORE`, `--save-ref` / `--check-ref`, optional `ccx.exe` comparison; see [`AM.md`](AM.md) §8). |
| `bench/bench_nl.py` | Multi-scale nonlinear benchmark suite: `default` (`cantilever_25k`, `cantilever_100k`, `follower_30k`, `neohookean_40k`) and `extended` (`plastic_25k`, `tie_30k`, `contact_sts_25k`, `contact_fric_20k`, `transform_spring_25k`) with `--save-ref` / `--check-ref` accuracy gating and geomean `NL_SCORE`. |

Minimal, surgical changes to existing files:
- `src/fastsolve.hpp` / `src/deck.cpp` / `src/model.cpp`: multi-material (`*MATERIAL`, `*ELSET`, `*SOLID SECTION`), `*STEP, NLGEOM, INC=N`, `*STEP, PERTURBATION`, `*STATIC`, `*AMPLITUDE`, `*DLOAD` (`P1..P4`, `GRAV`), non-zero `*BOUNDARY` (model- and step-level), `*DENSITY`, `*PLASTIC`, `*HYPERELASTIC`, `*SURFACE`, `*TIE`, `*CONTACT PAIR` / `*SURFACE INTERACTION` / `*SURFACE BEHAVIOR` / `*FRICTION`, `*TRANSFORM`, and `*SPRING`. A `Model::single_material` fast path keeps single-material linear decks at zero overhead.
- AM additions in the same files (`058b3122`, `338c7337`, `99e8ffd7`, `4947fac8`, then `6a4180fb`, `e3fb95fb`, `f5858de2`, `e73248e9`; details in [`AM.md`](AM.md)):
  - `*EXPANSION` (`ISO`/`ORTHO`/`ANISO`, tabular `alpha(T)`, `ZERO=`), `*INITIAL CONDITIONS, TYPE=TEMPERATURE`, and step `*TEMPERATURE` (inline, `OP=NEW`, `FILE=` `.frd` or `--write-t` binary, `BSTEP=`) set `Model::has_eigenstrain` and `StepData::T`.
  - `*INHERENT STRAIN` (`OP=MOD|NEW`, `RAMP=YES|NO`, `FILE=` `FSEIG001` sidecar, `STEP=`; 1/3/6 values in tensor-shear order `xx yy zz xy yz zx`) fills `StepData::elem_eigen` and sets `Model::has_eigenstrain`.
  - `*MODEL CHANGE, TYPE=ELEMENT` (`REMOVE`, `ADD` = `ADD=STRAIN FREE`, `ADD=WITH STRAIN`) fills `StepData::elem_active`, `added_strain_free`, `added_with_strain` and the dead-node `StepData::hold`, and sets `Model::has_model_change`. `NlSolidProblem` applies the mask per step (`apply_element_mask`) and captures strain-free birth stress offsets (`sf_s0_`, `capture_birth_offsets()`).
  - Thermal strain and eigenstrain enter `NlSolidProblem` through `gp_eigenstrain()`: additive `C : (eps - e0)` in small strain, multiplicative `F = Fe * Fth` with `Fth = I + e0` under `NLGEOM` (`eigen_svk_stress()`). Rejected with `*HYPERELASTIC`. J2 `*PLASTIC` works with eigenstrain and strain-free birth in small-strain and `NLGEOM` steps (plastic birth offsets `sf_eps0_` / `sf_D0_`; `e3fb95fb`).
  - `*CLOAD` / `*DLOAD` carry over between steps (`OP=MOD` default, `OP=NEW`), and `*MESH BINARY, FILE=` reads an `FSMESH01` binary mesh (`src/mesh_bin.{hpp,cpp}`).
- `src/main.cpp`: auto-dispatch to the nonlinear/general solver when `*STEP, NLGEOM`, `*STEP, PERTURBATION`, multiple materials, `*PLASTIC`, `*HYPERELASTIC`, `*DLOAD`, non-zero `*BOUNDARY`, `*TIE`, `*CONTACT PAIR`, `*SPRING`, `*TRANSFORM`, thermal strain or `*INHERENT STRAIN` (`has_eigenstrain`), or `*MODEL CHANGE` (`has_model_change`) are present (`Model::needs_general_solver()`), gated under `#ifdef FS_HAS_NONLINEAR` while preserving all 8 `fs_rep(...)` hooks required by `ocl/CMakeLists.txt`.
- `src/amg.cpp`, `src/pmg.cpp`, `src/tet10_kernel.h`, `src/solve.cpp`, `ocl/*`: **untouched** across all nonlinear phases and optimization climbs.

## 2. Physics-Agnostic `NonlinearProblem` & Per-Gauss-Point State

The Newton driver interacts with physics exclusively through `fs::NonlinearProblem`:

```cpp
struct NonlinearProblem {
    virtual int nq() const = 0;
    virtual const Model &model() const = 0;
    virtual void begin_step(int step_idx) = 0;
    virtual bool is_linear_step(int step_idx) const;
    virtual bool is_path_dependent() const;
    virtual void apply_dirichlet(double load_factor, Vec &q_total) const = 0;
    virtual const std::vector<char> &step_fixed() const = 0;
    virtual double dirichlet_gap(double load_factor, const Vec &q_total, Vec &du_bc) const;
    virtual void apply_tangent_unmasked(const Vec &dq_full, Vec &y_free) const;
    virtual bool eval_residual(const Vec &q_total, double load_factor, Vec &f_int, Vec &f_ext) = 0;
    virtual const LinOp &update_tangent(const Vec &q_total, double load_factor) = 0;
    virtual const Vec &fine_diag() const = 0;
    virtual const Vec *fine_diag3() const;
    virtual double mean_diag() const = 0;
    virtual bool tangent_is_symmetric() const = 0;
    // Optional fast SIMD / FP32 hooks for V-cycle smoothing, outer Krylov, and direct BSR3 coarse assembly:
    virtual bool apply_tangent_f32(const float *x, float *y) const;
    virtual bool apply_tangent_f32_outer(const Vec &x, Vec &y) const;
    virtual void add_extra_tangent(const Vec &dq, Vec &y) const;
    virtual bool apply_pre1_f32(const double *r, const float *dinv3_f32, float w1, float *z32, float *res32) const;
    virtual bool apply_post1_f32(const double *r, const float *dinv3_f32, float w1, const Coarse &co, const Vec &ec,
                                 float *z32, double *z_out) const;
    virtual Csr assemble_coarse_tangent(const Coarse &co, bool spd_fallback = false) const = 0;
    virtual bool assemble_coarse_bsr_tangent(const Coarse &co, bool spd_fallback, Bsr3 &out) const;
    virtual void commit_state() = 0;
    virtual void rollback_state() = 0;
    virtual void compute_nodal_stress(const Vec &q_total, Vec &S_nodes) const = 0;
};
```

### Implemented Physics & `ForceContributor` Extensions (Phases 1–4)
- **Per-Gauss-point state (`4 * n_elems`)**: `NlSolidProblem` maintains paired `state_committed_` and `state_trial_` arrays (`GpState` holding `F[9]`, `S[6]`, `J`, `eps_p[6]`, `eq_p`, plus `Fp_inv` / elastic left Cauchy-Green state for finite-strain Simo-1988 plasticity), `NhGpCache` for Neo-Hookean tangent scalars, and `PlasticGpCache` for 29-vec spatial J2 tangent scalars. For path-independent elasticity (`!m_.has_plastic`), `eval_residual` writes `state_trial_` in one fused 4-wide FP64 AVX2 pass without copying `state_committed_`; if `det(F) <= 0` or return-mapping fails, `eval_residual` returns `false` to trigger a line-search backtrack or step cutback. On increment convergence `commit_state()` commits `state_trial_ -> state_committed_`; on cutback `rollback_state()` restores `state_trial_ = state_committed_`; on `*STEP, PERTURBATION`, the linear step evaluates about the committed tangent/state without mutating history.
- **Composable `ForceContributor` hooks**: `TieContributor` (`*TIE`), `ContactContributor` (`*CONTACT PAIR` + `*FRICTION`), and `SpringContributor` (`*SPRING`) attach as `ForceContributor` instances providing `eval_force`, `apply_tangent`, padded FP32 `apply_tangent_f32_4`, `add_diag`/`add_diag3`, `collect_coarse_pairs`/`assemble_coarse`, `coarse_pattern_version`, `augment` (Augmented Lagrangian updates), `is_symmetric`, `commit`, and `rollback`. When any contributor is non-symmetric (frictional slip), `tangent_is_symmetric()` returns `false` and the driver automatically routes to right-preconditioned FGMRES.
- **Path-dependent continuation & `*AMPLITUDE` breakpoints**: `step_time_breakpoints()` clips automatic load increments to land exactly on `*AMPLITUDE` kinks/reversals and disables predictor extrapolation across path-dependent breakpoints (`allow_extrap`), avoiding plastic unloading overshoot and cutbacks.

## 3. Outer Newton-Raphson, Continuation & Krylov Solvers

1. **Predictor & Exact Linearized Dirichlet Lifting**:
   - For `inc >= 2`, uses a **guarded quadratic Lagrange predictor** whenever previous increments converged cleanly (`max(err_hist2, err_hist1, err_cur) <= 2e-3`). Hyperelastic blocks track the post-step residual-estimated `last_rel_dq_est` to unlock quadratic extrapolation after loose continuation increments, while slender non-hyperelastic beams retain actual `last_rel_dq` to prevent quadratic overshoot into spurious axial compression / indefinite `K_geo`; falls back to linear extrapolation and finally `q_committed`.
   - When non-zero prescribed `*BOUNDARY` jumps occur (`bc_gap > 1e-12`), builds the exact lifted linear RHS `rhs_f = r_f - K_{T,fb} * du_bc` so the initial elastic displacement is smooth without boundary-layer distortion.
2. **Inexact Newton & Continuation Tolerances**:
   - Path-independent intermediate continuation increments (`!is_final_inc && !is_path_dependent()`) use lighter equilibrium tolerances (`inc_tol_f = max(tol_f, 1e-2)`, `inc_tol_u = max(tol_u, 2e-2)`); the final increment and path-dependent steps enforce full `tol_f`/`tol_u` (override with `FS_NL_STRICT_INC=1`).
   - Linear tolerances combine **Eisenstat-Walker Choice 2** driven by normalized `(rel_r, inc_tol_f)` (preventing `f_ref` collapse after predictor axial-tension relief from crushing `lin_tol`, with `eta_max = 2e-2` intermediate / `1e-2` final on symmetric non-hyperelastic steps and `5e-3` otherwise), a `5e-2` relaxation tolerance at high-residual `it == 0 && rel_r > 0.5`, an `O(rel_dq^2)` oversolve floor (`0.15 * last_rel_dq`), with contact or plasticity a floor of half the share of the residual that the last step left beyond its linear solve (at most `2e-2`), and a targeted `final_polish` tolerance (`need_eta = clamp(0.4 * tol_f / rel_r, 1e-5, 5e-2)` with `etol = 0`).
3. **Auto Krylov Dispatch (`src/krylov.cpp`)**:
   - **Symmetric tangents (`auto` default)**: **Notay truncated FCG(1)** (configurable via `FS_NL_FCG_M`) with AVX2-accelerated fused `fsspin` vector/dot kernels and Hestenes-Stiefel energy-norm early stopping (`etol`) on intermediate solves. If `p^T K_T p <= 0` (indefinite geometric stiffness), continues seamlessly in exact FP64 **FGMRES(m)** using the best iterate.
   - **Non-symmetric tangents** (frictional contact; follower pressure only where its unsymmetric part matters, see Follower Pressure): right-preconditioned **FGMRES(m)** with 2-barrier `fsspin` block CGS2 orthogonalization and Givens fast-exit for inexact solves (`tol >= 1e-4`).
   - **Mixed-precision outer operator (`F32OuterOp`)**: uses 2-barrier fused FP64->FP32->FP64 matrix-free tangent applies (`apply_tangent_f32_outer`) on inexact Newton steps and a single-try `final_polish` (auto-falling back to exact FP64 `K_T` if polish does not converge), while outer Newton residuals (`f_ext - f_int`) remain strictly FP64 at every iteration.
4. **Crisfield Directional Energy + Residual Line Search**:
   - Evaluates directional work `g(alpha) = -dq^T r(q + alpha * dq)` alongside residual norm, with secant bracketing when `g` changes sign, full first-iteration acceptance (`full_it0`), and automatic step-size cutback (`dt *= 0.25` on inversion, `0.5` on non-convergence) with full Gauss-point rollback.
   - **Steps grow when the increments would run out**: if the increments left (`INC`) times the step now are less than the way to go and Newton needed fewer than 10 iterations, the next step is up to 1.5 times longer.
   - **Limit load (plastic metal, contact)**: after each increment the stiffness `S = (dF/dt) / (du/dt)` is measured along the loads against the stiffest one of the step (current stiffness parameter, Bergan 1978). Near a limit load `S` falls like the square root of the distance to it, so a stiffness below 10 % that halved within the last 1 % of the load puts the limit within about 0.3 %. When two tries in a row then find no balance and the last one was at most 0.2 % further, the solver stops with "no balance above the limit load", the last share of the load with a balance and the first one without. Before, it halved the step down to the smallest one (13 to 17 cutbacks). A part that softens and goes on is not stopped: every converged increment starts the count again.
5. **`*MODEL CHANGE, REMOVE` Release Fallback** (`on_increment_cutback()`):
   - A removal step releases the removed elements' internal force at once (CalculiX semantics), so plain cutbacks replay the same release. `NlSolidProblem::capture_removal_release()` stores that force at the step start (`rel_q_`: committed Gauss-point states, or recomputed from the previous step-end displacement for the compact state).
   - Both cutback sites call `NonlinearProblem::on_increment_cutback()` (default: no-op). If the removal step's first increment is cut back before any increment of it has converged, `NlSolidProblem` switches on `rel_ramp_on_`, and the retry ramps the release out as `-(1 - lambda) * rel_q_` in `f_ext`. At `lambda = 1` the step is the plain removal; steps that converge without a cutback are unchanged. Details and results: [`AM.md`](AM.md) §12.2.
   - A stalling damped Newton iteration on such an increment (`it >= 5`, `alpha < 1`, residual down < 2x over 3 iterations, `cutback_has_fallback()`) cuts back to the ramp at once. A zero-load breakpoint sliver (`dt <= 1e-6 t_end`) is accepted at `it = 0` with the increment tolerance ([`AM.md`](AM.md) §13.2).

## 4. `NlPmg` Preconditioner & AVX2 SIMD Kernels

`NlPmg` (in `src/nonlinear.cpp`) pairs matrix-free AVX2 fine smoothers with `fastsolve`'s untouched `Coarse` + `OrderedAmg` FastGeo FP16/sparse Cholesky coarse solver:

1. **Element-Weighted Partitioning & SIMD Batching (`src/nl_kernel.h`, `src/nl_solid.cpp`)**:
   - Thread node ranges (`nlo_`) are partitioned by element count (`elem_owner_`) into interior (`el_in_`, race-free direct scatter) and boundary (`el_bd_`) subgroups split by `(bd, nh, curv)` into 4-wide FP64 (`nb4`) and 8-wide FP32 (`nb8`) SoA batches, with specialized affine/boundary fast paths.
   - Uses the exact factored `GB4`/`CB4`/`S4` reference pullback/pushforward generalized to non-symmetric first Piola-Kirchhoff stress $P$ and incremental tangent $\Delta P$, plus a 17-vec spatial Neo-Hookean tangent kernel (`fs_nl_nh_apply_b8f`), with zero `pow()` or 3x3 inversions inside the Krylov loop.
   - 1-pass AVX2 4-wide FP64 fused `eval_residual` (linear/SVK/NH) with a compact FP32 state path (`compact_state_` for path-independent elasticity; see the eligibility note below) that populates 8-wide `st8` and 1-GP element-averaged smoother state `st8_sm` directly, plus 8-wide FP32 `diag3` (`fs_nl_diag3_{svk,nh}_b8f`) and `fsspin` reductions; FP64 tangent buffers (`st4`) are packed lazily (`ensure_tangent_state_f64()`) only when an FP64 outer apply runs.
   - **`compact_state_` eligibility at `e2a5fb28`** (`NlSolidProblem` constructor, `src/nl_solid.cpp`): `FS_NL_HAVE_SIMD` build, `!m_.has_plastic`, `!m_.has_transform`, `m_.n_elems > 64`, no rigid-body slaves (`m_.slaves.empty()`), `m_.nq_nodes == m_.n_nodes`, and `FS_NL_NO_COMPACT` not `1`. Since Track 1 (`f5858de2`) `has_eig_` no longer disables it: thermal strain, `*INHERENT STRAIN`, `*MODEL CHANGE` and strain-free birth decks run compact FP32 (FP32 tangent, exact FP64 residual; anisotropic eigenstrain uses a scalar-fit quasi-Newton tangent on this path). Plastic decks, AM ones included, run on the per-Gauss-point state path (`state_committed_` / `state_trial_`), which has the exact 6-component anisotropic SVK eigenstrain tangent (`eig_svk_`).
2. **Fused Degree-1 FP32 V-Cycle Smoother & 3x3 Block Jacobi**:
   - Safeguarded 3x3 symmetric node-block Jacobi inverse (`dinv3_f32`/`dinv3_f64`, scalar fallback on indefinite blocks) updated cheaply every Newton step.
   - `apply_pre1_f32` and `apply_post1_f32` operate on padded 4-float/node buffers (`u4_f32_`, `f4_f32_`, `conn8 = 4 * node`) with AVX2 `nl_gath_f8` gathers/scatters and factored 1-GP `st8_sm` element-averaged smoother kernels, fusing pre-smooth + residual and prolong + post-smooth into 4 total `fsspin` fine barriers per V-cycle.
   - 5-step FP32 Lanczos `estimate_lmax()` (parallel SplitMix64 initialization) runs only on coarse build/rebuild/stale/high-drift (`>= 30%`), avoiding redundant spectral estimates on routine refreshes.
3. **Zero-Alloc AVX2 BSR3 Coarse Tangent & Lagged `OrderedAmg` Refresh**:
   - One-time topology build constructs `Coarse co = build_coarse(m)`, direct element-to-BSR block maps (`c_t_elems_`, `c_e2b_`, `c_diag_b_`), and per-thread pre-packed affine all-free coarse element batches (`CoarseSvkGroup`, `CoarseNhGroup`).
   - On FastGeo meshes (`co.mc.nq() > FS_DIRECT_MAX`), `assemble_coarse_bsr_tangent` runs 8-wide AVX2 FP32 coarse tangent kernels (`fs_nl_coarse_{svk,nh}_b8f`) scattering directly into `Bsr3::bval` with zero heap scratch and refreshes via `OrderedAmg::refresh_bsr()` (reusing aggregates, prolongators, and symbolic factors; CSR `refresh()` on small direct-factored meshes).
   - Smart refresh policy: on finite-rotation non-hyperelastic structures (where spin-parallel scalar `diag_drift` is blind to rigid rotation), refreshes after the initial elastic step (`inc=0, it=1`) and on alternating increments plus the final increment (`odd inc_done || is_final_inc`); on hyperelastic stretch/shear blocks relies on `refresh_diag_drift = 0.25` and Krylov-growth `coarse_stale` triggers; falls back to an SPD material-only coarse tangent (`spd_fallback=true`) if compressive `K_geo` makes `K_T` indefinite.
4. **Follower Pressure & Gravity Caching**:
   - Constant Total Lagrangian `*DLOAD GRAV` nodal forces are precomputed once per step (`grav_f_cur_`).
   - Follower face pressure tangents (`*DLOAD P1..P4`) are precomputed once per Newton step into compact `FaceTanEntry` cross-product tables (`apply_face_tan_cached`).
   - The Krylov solve takes the symmetric part of that tangent (FCG, less memory) when all the rest is symmetric. After each step the part left out is held against the residual: above 5 % of it the run goes on with the whole tangent and FGMRES. `FS_NL_SYM_LOADS=0` switches this off.

## 5. Total Lagrangian `C3D10` Kinematics & Constitutive Laws

At each of the 4 Gauss points per `C3D10` element (strict FP64 residual & state):
- Reference physical gradients: $G_{a,K} = \partial N_a / \partial X_K$ via precomputed `m.jinv` and `m.wdet`.
- Displacement gradient $H_{iK} = \sum_a u_{a,i} G_{a,K}$, deformation gradient $F = I + H$, Jacobian $J = \det(F)$.
- Green-Lagrange strain $E = \frac{1}{2}(H + H^T + H^T H)$ (cancellation-free at small strains).
- 2nd Piola-Kirchhoff stress $S$:
  - **St. Venant-Kirchhoff (`*ELASTIC` + `NLGEOM`, matching CalculiX)**: $S = \lambda \operatorname{tr}(E) I + 2\mu E$.
  - **Compressible Neo-Hookean (`*HYPERELASTIC, NEO HOOKE`)**: $W = C_{10}(\bar{I}_1 - 3) + \frac{1}{D_1}(J - 1)^2$, $S = 2 C_{10} J^{-2/3}(I - \frac{1}{3} I_1 C^{-1}) + \frac{2}{D_1} J(J - 1) C^{-1}$.
  - **J2 Isotropic-Hardening Plasticity (`*PLASTIC`)**: Piecewise-linear yield/hardening table $\sigma_y(\bar{\varepsilon}^p)$ with radial return mapping in small-strain mode and Simo-1988 multiplicative hyperelasto-plasticity ($F = F^e F^p$, volumetric-deviatoric neo-Hookean elastic potential, spectral/deviatoric Kirchhoff trial stress return mapping) under `NLGEOM`, paired with its exact consistent algorithmic tangent and 29-vec spatial AVX2 kernels.
  - **Repeated loads and contact (small strain)**: in a model with contact, and where a load or a prescribed displacement goes one way, back and that way again (`NlSolidProblem::loads_repeat()`, over all steps with their amplitudes), each return follows the strain of the increment in a straight line, in 10 pieces (`j2_return_path()` in `src/nl_j2.hpp`). One return per increment gives the plastic strain the direction of the stress at the end of the increment, and that error adds up from cycle to cycle and with every turn that contact gives the stress. The tangent is that of the exact path. The lengths of the increments then come from the error of the returns (`yield_error()`, target 0.012 with contact and 0.1 without) and no longer from the Newton iterations; with contact the first one is a quarter of the deck's, unless every pair has friction: its first touch is solved in four parts anyway. Lengths that the deck sets stay. Loads that come once in a model without contact are solved as before, and so are `NLGEOM` steps, kinematic hardening, curves by temperature, thermal strain and `*MODEL CHANGE`. CalculiX takes one return per increment, so on repeated loads the two agree only with short increments.
- Internal force: $f_{\text{int},a,i} = \sum_g w_0 (F S)_{iK} G_{a,K}$.
- Consistent tangent action: $(K_T \Delta u)_{a,i} = \sum_g w_0 (\Delta F \, S + F \, \Delta S)_{iK} G_{a,K}$ combining geometric ($\Delta F \, S$) and material ($F \, \Delta S$) stiffness matrix-free.
- Cauchy stress recovery: $\sigma = \frac{1}{J} F S F^T$ extrapolated from the 4 Gauss points to corner nodes, averaged to mid-side nodes, and element-averaged to nodes (matching CalculiX `C3D10` output).

## 6. Optimization Climb Summary & Benchmarks (W0 -> W8D)

Measured via `python fastsolve/bench/bench_nl.py --threads 8 --check-ref` (`--tol 1e-6`, `tot_ms = t_setup + t_solve`, zero accuracy drift against W0 reference and CalculiX `ccx.exe`). Low-contention 8-thread timings are shown below (6 post-build runs under concurrent desktop GPU/CPU load reproduced identical deterministic `nwt / kry / rf` counts with `78.0–81.0 ms` `NL_SCORE`, median `79.2 ms`):

| Benchmark Case | DOFs | W0 Baseline (`tot_ms`, nwt / kry) | W7 (`tot_ms`, nwt / kry / rf) | W8D Final (`tot_ms`, nwt / kry / rf) | Speedup (vs W0 / vs W7) | W8D Breakdown (`res / tan / pre / kry` ms) |
|---|---:|---:|---:|---:|---:|---:|
| `cantilever_25k` (SVK NLGEOM, 33% tip defl.) | 25,368 | 3,340.5 ms (28 / 445) | 84.4 ms (13 / 178 / 4) | **49.3 ms** (12 / 141 / 3) | **67.8x** / 1.71x | 2.0 / 1.4 / 10.6 / 33.1 |
| `cantilever_100k` (SVK NLGEOM, 33% tip defl.) | 92,304 | 6,181.1 ms (24 / 448) | 329.6 ms (13 / 164 / 4) | **178.5 ms** (12 / 122 / 3) | **34.6x** / 1.85x | 10.4 / 6.6 / 45.3 / 111.6 |
| `follower_30k` (non-sym pressure + gravity) | 28,992 | 2,564.3 ms (21 / 269) | 79.7 ms (11 / 108 / 4) | **56.6 ms** (11 / 91 / 3) | **45.3x** / 1.41x | 3.3 / 2.1 / 11.5 / 37.0 |
| `neohookean_40k` (2-mat NH + 30% prescr. BC) | 37,008 | — *(added post-W0; W6: 99.8 ms)* | 71.9 ms (8 / 78 / 2) | **42.8 ms** (6 / 61 / 0) | *(2.33x vs W6 / 1.68x vs W7)* | 4.7 / 1.1 / 8.4 / 25.2 |
| **3-case W0-common geomean** | — | **3,755.0 ms** | **130.4 ms** | **79.3 ms** | **47.4x** / 1.64x | — |
| **4-case `NL_SCORE` (geomean, 8 threads)** | — | — | **112.4 ms** | **67.9 ms** | *(1.66x vs W7)* | — |

### Summary of Waves W0–W8D
- **W1–W2 (Krylov & Continuation)**: Notay FCG(2) + fused `fsspin` vector/CGS2 loops, lighter path-independent intermediate tolerances, Eisenstat-Walker + `O(rel_dq^2)` floor, Crisfield directional energy line search, exact linearized Dirichlet lifting, `KrylovWorkspace` reuse.
- **W3–W4 (Preconditioner & Coarse Refresh)**: Safeguarded 3x3 block-Jacobi smoother, degree-1 FP32 V-cycle (`apply_pre1_f32`/`apply_post1_f32`), direct BSR3 coarse tangent + `OrderedAmg::refresh_bsr()` (FastGeo FP16), `F32OuterOp`, `NhGpCache`, precomputed `GRAV` & cached follower `FaceTanEntry`.
- **W5–W6 (SIMD Kernels & Fine Parallelism)**: `nl_kernel.h` 4-wide FP64 & 8-wide FP32 AVX2/FMA kernels (affine/curved, SVK/NH), lazy FP64 `st4` packing, Hestenes-Stiefel `etol` early stop in FCG, `full_it0` line-search acceptance.
- **W7A–W7B (Micro-Architecture & Predictor Polish)**: Guarded quadratic Lagrange predictor, 1-try `F32OuterOp` on `final_polish`, 5-step Lanczos `estimate_lmax()` skipped on routine refreshes, smart hyperelastic `rf_inc` skip, element-weighted `nlo_` + `elem_owner_`, padded 4-float/node AVX2 `nl_gath_f8`/scatter, 1-pass AVX2 4-wide FP64 `eval_residual`, fused `pack_tangent_state_f32(true)` with 4-wide FP64 `diag3_q_`, and zero-alloc direct `assemble_coarse_bsr_tangent` (`c_t_elems_`, `c_e2b_`, `c_diag_b_`).
- **W8A (Continuation, Spin Drift & AVX2 Krylov)**: Looser path-independent continuation tolerance (`5e-3` -> `1e-2` in W8D), near-target EW floor, `fsspin` parallel `diag_drift`, and AVX2-vectorized Krylov dot/axpy reductions.
- **W8B (Factored Smoother, 17-Vec Spatial NH & FCG(1))**: 1-GP element-averaged factored SVK/NH smoother kernels (`st8_sm`), 17-vec spatial Neo-Hookean tangent kernel (`fs_nl_nh_apply_b8f`), and Notay `FCG(1)` default.
- **W8C (Compact FP32 State & AVX2 Diag3 / Coarse BSR)**: Compact FP32 state path (`compact_state_`), 8-wide AVX2 FP32 `diag3` (`fs_nl_diag3_{svk,nh}_b8f`) and pre-packed affine `CoarseSvkGroup`/`CoarseNhGroup` BSR3 assembly (`fs_nl_coarse_{svk,nh}_b8f`), plus affine/boundary fast paths.
- **W8D (Convergence & Refresh Tuning)**: Normalized `(rel_r, inc_tol_f)` Eisenstat-Walker input (eliminating `f_ref`-collapse over-solving), `inc_tol_f = 1e-2` on path-independent intermediate increments, `eta_max = 2e-2` / `1e-2` on symmetric non-hyperelastic steps with `5e-2` high-residual `it=0` relaxation, hyperelastic-only `last_rel_dq_est` quadratic predictor gate, alternating-increment + final-increment coarse refresh (`3` refreshes on cantilevers/follower), and `refresh_diag_drift = 0.25` (`0` refreshes on `neohookean_40k`).

### Phase 5 Extended Suite Optimization Climb (Waves 1–5)

Measured via `python fastsolve/bench/bench_nl.py --threads 8 --suite extended --check-ref --ref fastsolve/build/nl_bench_decks/ref_extended.json` (`--tol 1e-6`, `tot_ms = t_setup + t_solve`, zero accuracy drift against pre-Phase-5 reference). Low-contention 8-thread timings are reported below (3 back-to-back runs reproduced identical deterministic `nwt / kry / rf` counts with `180.7–205.0 ms` `NL_SCORE[extended]`, median `192.4 ms`; default 4-case `NL_SCORE` remained `67.5 ms` low-contention / `74.4 ms` median with identical W8D `nwt / kry / rf`):

| Extended Benchmark Case | DOFs | Pre-Phase-5 Baseline (`tot_ms`, nwt / kry / rf / reb) | Phase 5 Final (`tot_ms`, nwt / kry / rf / reb) | Speedup | Phase 5 Breakdown (`res / tan / pre / kry` ms) |
|---|---:|---:|---:|---:|---:|
| `plastic_25k` (J2 NLGEOM + `*AMPLITUDE` unload) | 25,368 | 2,708.0 ms (47 / 1,149 / 15 / 0, 1 cb) | **270.0 ms** (26 / 512 / 8 / 0, 0 cb) | **10.0x** | 27.8 / 15.4 / 28.9 / 195.4 |
| `tie_30k` (non-matching `*TIE` cantilever) | 35,622 | 468.4 ms (14 / 537 / 3 / 0) | **153.4 ms** (15 / 273 / 4 / 0) | **3.05x** | 4.9 / 3.2 / 16.9 / 124.6 |
| `contact_sts_25k` (STS frictionless finite-sliding) | 27,171 | 298.7 ms (7 / 43 / 0 / 5) | **133.0 ms** (7 / 43 / 3 / 0) | **2.25x** | 26.0 / 8.2 / 66.6 / 29.0 |
| `contact_fric_20k` (STS Coulomb friction stick/slip) | 22,245 | 803.3 ms (19 / 125 / 1 / 7) | **292.0 ms** (17 / 118 / 4 / 0) | **2.75x** | 39.3 / 14.3 / 123.5 / 112.2 |
| `transform_spring_25k` (`*TRANSFORM` + `*SPRING` + `PERTURBATION`) | 23,387 | 159.5 ms (12 / 120 / 3 / 0) | **119.9 ms** (12 / 120 / 3 / 0) | **1.33x** | 3.7 / 4.4 / 30.8 / 78.4 |
| **5-case `NL_SCORE[extended]` (geomean, 8 threads)** | — | **546.0 ms** | **180.7 ms** *(median 192.4 ms)* | **3.02x** *(median 2.84x)* | — |

#### Summary of Phases 1–5
- **Phase 1**: `*AMPLITUDE` piecewise-linear time tables and J2 isotropic-hardening `*PLASTIC` (small-strain radial return & Simo-1988 finite-strain multiplicative plasticity with coarse `tet4` Galerkin tangent).
- **Phase 2**: `*SURFACE` (`ELEMENT`/`NODE`), curved `tri6` BVH projection, and `*TIE` (`POSITION TOLERANCE`, `ADJUST`) via harmonic-mean penalty + Augmented Lagrangian (`TieContributor`) with coarse Galerkin coupling.
- **Phase 3**: Frictionless `*CONTACT PAIR` (STS Mortar/Gauss & NTS, `SMALL`/`FINITE SLIDING`, `HARD`/`LINEAR`/`EXPONENTIAL`) in `ContactContributor` with active-set tangent, 3x3 block diagonal, and coarse halo coupling.
- **Phase 4**: `*TRANSFORM` (rectangular/cylindrical local nodal frames), `*SPRING` (`SPRING1`/`SPRING2`/`SPRINGA`, linear/nonlinear), Coulomb `*FRICTION` (STS/NTS stick/slip non-symmetric consistent tangent), and `*STEP, PERTURBATION`.
- **Phase 5 Waves 1–5**:
  - **Wave 1 (Path-Dependent Breakpoints)**: `*AMPLITUDE` step-time breakpoint clipping (`step_time_breakpoints`) and guarded extrapolation at path-dependent reversals (`allow_extrap`), eliminating the cutback on `plastic_25k` (`47 -> 26` Newton iters, `1,149 -> 512` Krylov iters).
  - **Wave 2 (SIMD J2 Plasticity)**: 29-vec spatial J2 plastic AVX2 kernels (`fs_nl_pl_apply_b4`, `fs_nl_pl_apply_b8f`, 1-GP `fs_nl_pl_apply_b8f_sm`, `fs_nl_diag3_pl_b4`) integrated into unified 12-group `(bd, mat_kind, curv)` batching and fused FP32 V-cycle smoothers (`plastic_25k`: `2,708.0 ms -> 270.0 ms`, **10.0x**).
  - **Wave 3 (Native FP32 Contributor & `*TRANSFORM` Paths)**: Padded 4-float/node `apply_tangent_f32_4` across `TieContributor`, `SpringContributor`, `ContactContributor`, and `*TRANSFORM` (`q_to_u_f32`/`u_to_q_f32`), keeping `F32OuterOp` and degree-1 FP32 smoothers active on all extended physics (`transform_spring_25k`: `159.5 ms -> 119.9 ms`, `tie_30k`: `468.4 ms -> 232.7 ms`).
  - **Wave 4 (Contact Coarse Halo Pre-Seeding & Multi-Threading)**: `1.5 * mean_edge` candidate proximity coarse halo pre-seeding (`cnode_cq_`, `seeded_cq_pairs_`, reducing `precond_rebuilds` from `5`/`7` to `0` on `contact_sts_25k`/`contact_fric_20k`), `fsspin::pfor` parallelization of `evaluate_active_state`, `apply_tangent`, `apply_tangent_f32_4`, `add_diag`, and `add_diag3` via persistent `alignas(64) ContactTls` with deterministic merge, compact `ActivePtF32`/`ActiveFricF32` cache, symmetric `quad_L_M5_L_sym6`, deduplicated `tri6_shape`, and hoisted `CommitScratch` (`contact_sts_25k`: `298.7 ms -> 133.0 ms`, `contact_fric_20k`: `803.3 ms -> 292.0 ms`).
  - **Wave 5 (`*TIE` Conditioning Tuning)**: Lowered default `FS_NL_TIE_ALPHA` from `200.0` to `10.0` after sweeping `5..200` on nonlinear/linear `tie_30k`, unit tests, and 1000:1 material-contrast checks, halving `tie_30k` Krylov iterations (`537 -> 273`, `232.7 ms -> 153.4 ms`, **3.05x** vs baseline).

### Verification
The counts below are from the W8D / Phase 5 climbs; the current base counts follow in the next subsection.
- `fastsolve/build/fastsolve_nl_tests.exe`: **23/23** C++ unit tests passing (curved SVK `9.82e-10`, NH `7.28e-9`, follower `4.78e-10`, J2 small-strain `1.59e-10` & Simo-1988 NLGEOM `7.57e-10`, J2 coarse Galerkin `3.80e-16`, curved `tri6` `*TIE` `FD=1.21e-11` / `AL_gap=4.40e-8`, STS/NTS contact `HARD`/`LINEAR`/`EXPONENTIAL` & active-set open/close, `*TRANSFORM` `5.57e-11`, linear/nonlinear `*SPRING`, STS/NTS `*FRICTION` stick/slip, `*STEP, PERTURBATION` `1.22e-8`, coarse Galerkin `2.89e-16`, `Amg::refresh()`, FGMRES/MINRES, forced cutback/rollback `2.64e-11`).
- `pytest -q fastsolve/tests`: **41/41** passing (verified against CalculiX `ccx.exe` across NLGEOM, Neo-Hookean, multi-cutback severe bending, `*AMPLITUDE`, `*PLASTIC`, `*TIE`, `*CONTACT PAIR`, `*FRICTION`, `*TRANSFORM`, `*SPRING`, `*STEP, PERTURBATION`, and CLI checks).
- `python fastsolve/bench/bench_nl.py --threads 8 --check-ref` (default) and `--suite extended --check-ref --ref fastsolve/build/nl_bench_decks/ref_extended.json`: 3x verified, zero accuracy drift against baseline references.

### Verification with additive manufacturing
- `fastsolve_nl_tests`: **35/35** `[PASS]` assertions across **25** `test_*()` functions ("ALL NONLINEAR UNIT TESTS PASSED"): the 23 above, `test_eigenstrain_hook()` (`elem_eigen` vs `*EXPANSION, TYPE=ANISO` in small strain and `NLGEOM`), and the AM tests `test_fd_tangent_eig_svk_nlgeom`, `test_fd_tangent_j2_eig_birth`, `test_eig_free_expansion_and_objectivity`, `test_am_compact_eig_nlgeom`, `test_am_iso_eig_exact_tangent`, `test_am_strain_free_history`, `test_am_compact_first_tangent`, `test_am_tangent_reuse_fingerprint`, `test_am_birth_fast_path`, `test_am_deferred_amg_layers`, `test_am_eig_compact_v4_parity`.
- `fastsolve_thermal_tests`: **12/12** passing (see [`THERMAL.md`](THERMAL.md)).
- `pytest fastsolve/tests`: **171/171** passing across 10 files (`test_am_build.py` 3, `test_am_physics.py` 10, `test_am_staging_integration.py` 3, `test_am_tool.py` 23, `test_cli.py` 12, `test_eigenstrain.py` 7, `test_fastio.py` 51, `test_inherent_strain.py` 11, `test_nonlinear.py` 34, `test_thermal.py` 17).
- `python fastsolve/bench/bench_nl.py --threads 8`: `NL_SCORE = 65.9 ms`.
- `python fastsolve/bench/bench_am.py --check-ref` (8 threads): `AM_SCORE = 3744.5 / 2458.0 / 2271.5 ms` at `--tol 1e-8 / 1e-5 / 1e-4`, all `vs_ref` PASS (per-tier table and caveats in [`AM.md`](AM.md) §8.4 and §11).

### Verification with the plastic workflow and the real-part suite
- Waves 3A (plastic workflow) and 3B (real-part suite) merged; removal-release fallback and voxel-grid datum fix added ([`AM.md`](AM.md) §12).
- `fastsolve_nl_tests`: **35/35** `[PASS]`. `fastsolve_thermal_tests`: 0 failures. `pytest fastsolve/tests`: **211/211** passing across 12 files.
- `python fastsolve/bench/bench_nl.py --threads 8 --check-ref`: `NL_SCORE = 67.8 ms`, `rc 0`.
- `python fastsolve/bench/bench_am.py --check-ref`: `AM_SCORE = 3590.4 / 2409.5 / 2276.3 ms` at `--tol 1e-8 / 1e-5 / 1e-4`, all `vs_ref` PASS; `tier1` `vs_ccx` `2.57e-5` is the pre-existing gate miss ([`AM.md`](AM.md) §11, §12.6).

## 7. Runtime Diagnostic & Tuning Knobs

| Environment Variable | Default | Purpose |
|---|---|---|
| `FS_NL_TRACE=1` | `0` | Print per-Newton-iteration Krylov/tolerance/drift trace, `[PMG]` per-stage timings, and `[KRY]` M/A/orth breakdown. |
| `FS_NL_KRYLOV` | `auto` | Force `fcg`, `fgmres`, or `minres` (default: FCG(1) on symmetric with FGMRES fallback; FGMRES on non-symmetric). |
| `FS_NL_PATH` | by the model | `1`: returns that follow the strain through the increment for every small-strain `*PLASTIC` run, `0`: never. |
| `FS_NL_FCG_M` | `1` | Truncation window `m` in Notay FCG(m) (`1..4`). |
| `FS_NL_F32_OUTER` | `1` | Set `0` to disable `F32OuterOp` and run all outer Krylov applies in FP64. |
| `FS_NL_F32_SMOOTH` | `1` | Set `0` to disable FP32 V-cycle smoothing (use FP64 Chebyshev). |
| `FS_NL_BLOCK3` | `1` | Set `0` to disable 3x3 nodal block-Jacobi smoother (use scalar Jacobi). |
| `FS_NL_BSR` | `1` | Set `0` to force CSR coarse assembly instead of direct BSR3 FastGeo. |
| `FS_NL_STRICT_INC` | `0` | Set `1` to enforce full `tol_f`/`tol_u` on all intermediate increments. |
| `FS_NL_RF_INC` | `1` | Set `0` to disable alternating/final-increment coarse refresh on non-hyperelastic steps. |
| `FS_NL_PMG_DEGREE` | `1` | Polynomial smoother degree in `NlPmg`. |
| `FS_NL_REFRESH_EVERY` | `8` | Maximum Newton age before refreshing lagged coarse AMG. |
| `FS_NL_TIE_ALPHA` | `10.0` | Penalty stiffness multiplier (`k = alpha * kh`) for `*TIE` Augmented Lagrangian constraints. |
| `FS_NL_NO_COMPACT` | unset | Set `1` to disable the compact FP32 state path (`compact_state_`) and keep per-Gauss-point state (reference path for tests and debugging). |
| `FS_NL_W1_FAC` | `1.50` | Degree-1 smoother weight factor, `w1 = w1_fac / lmax` (clamped to `0.5..1.95`). |
| `FS_NL_ETOL_FAC` | `1.0` | FCG energy-norm early stop `etol = min(0.02, etol_fac * lin_tol)` on intermediate solves; `0` turns it off. |
| `FS_NL_FULL_IT0` | `1` | Set `0` to disable full first-iteration line-search acceptance (`full_it0`). |
| `FS_NL_FULL_IT0_FAC` | `1e4` | `full_it0` accepts the full first step when its trial residual is at most `fac * max(res_norm, f_ref)`. |
| `FS_DIRECT_MAX` | `4000` | Coarse size at or below which the coarse tangent uses CSR + direct factorization instead of BSR3 FastGeo `refresh_bsr()`. |
| `FS_NL_COARSE_FACTOR` | unset | Direct coarse factor (`nl_coarse_factor.hpp`) in place of the multigrid coarse level. Unset: off with contact and yielding in one deck, elsewhere used where it pays. `1`: also allowed with contact and yielding. `0`: never. |
| `FS_PLASTIC_LIMIT` | `2e-3` | Error of the plastic strain an increment may add; it sets the length of the next one and what is thrown away. |
| `FS_PLASTIC_REJECT` | `1` | Set `0` to keep every increment that converged, however large that error is. |
| `FS_PLASTIC_EARLY` | `1` | Set `0` to throw an increment away only after Newton has converged, not on the way. |

## 8. Linear Fast-Path Invariant

Any deck with a single `*ELASTIC` material, zero `*BOUNDARY` values, no `*DLOAD`, no `*AMPLITUDE`, no `*STEP, NLGEOM` / `PERTURBATION`, no `*PLASTIC` / `*HYPERELASTIC` / `*TIE` / `*CONTACT PAIR` / `*SPRING` / `*TRANSFORM`, no thermal strain or `*INHERENT STRAIN` (`has_eigenstrain`), and no `*MODEL CHANGE` (`has_model_change`) executes the exact untouched linear pipeline (`build_model` -> `solve` -> `nodal_stress`). No extra allocations, branches, or runtime overhead occur on the linear fast path, and `amg.cpp`, `pmg.cpp`, `tet10_kernel.h`, `solve.cpp`, and `ocl/*` remain completely untouched.

`Model::needs_general_solver()` (`src/fastsolve.hpp`) at `e2a5fb28`:

```cpp
return has_nlgeom || !single_material || has_nonzero_bc || has_step_bc || has_dload || has_hyperelastic || has_plastic ||
       has_amplitude || has_tie || has_contact || has_transform || has_spring || has_perturbation ||
       has_eigenstrain || has_model_change;
```

Thermal decks (`Model::is_thermal`, any `*HEAT TRANSFER` step) dispatch to `solve_thermal()` before this check (see [`THERMAL.md`](THERMAL.md)). The AM commits `18f6f9cd..e2a5fb28` leave `amg.cpp`, `pmg.cpp`, `tet10_kernel.h`, `solve.cpp`, and `ocl/*` unchanged (empty diff; see [`AM.md`](AM.md) §11).

## 9. Starts from a coarse path

A coarse mesh of the same part is solved first, its path is carried over to the fine mesh, and every increment of the fine solve starts from it. All switches are off by default; without them `u` and `vm` are bit-identical to `ae8f88f23` (26 decks up to 40k nodes).

| Switch | What it does |
|---|---|
| `--write-path <file>` | Writes every committed increment of the static steps: header `FSPATH01` + 4 `int32` (nodes, steps, contact, plastic), then per increment 84 bytes of numbers (step, increment, times, plastic strain, contact forces) and `3 N` `float64` displacements in deck order. |
| `--init-du <file>` | Starts the increment `t_cur -> t` from `q_committed + path(t) - path(t_cur)`, straight between the increments of the file; supports are set to their values. The file must be on the nodes of this deck. Plastic strain and friction history stay those of this mesh. Ignored on a deck that is not worthy (below). |
| `--init-du-force` | With `--init-du`: takes the path on a deck that is not worthy too: a yielding part whose coarse mesh followed its own path (below), tests and research. The answer can then differ by more than 0.5 % (loose contact of `cp_app_small` 40k: 1.4-1.8 % in the peak stress), because the increments differ. |
| `--init-du-coarse <coarse.inp>` | With `--init-du`: the file is on the nodes of this coarser deck of the same part (tet10). The solver carries it over to this deck in memory; no mapped file is written. |
| `--init-du-every` | With `--init-du` or `--ladder` (there for every mesh after the first): an increment ends on every saved time of the path, none is skipped, also while starts from the path are refused, paused or dropped. An increment is never longer than the largest one of the deck, and a cutback puts shorter ones in between. Not for steps with `*STATIC, DIRECT`. Off: saved times within the length at hand are skipped (below). |
| `--ladder <c0.inp,c1.inp,...>` | Solves these decks first, coarsest first, each from the path of the one before, then the deck of the command line, all in one process and without path files. Takes every path, like `--init-du-force`: where the path does not pay it costs time. The other options go to the last deck; the coarse ones share `--threads`, `--method`, `--maxiter`, `--backend` and `--verbose`. Not with `--init-du` or `--job`. |
| `--ladder-tol <x>` | `--tol` of the coarse decks of `--ladder`, default `1e-3`. |
| `--check-init-du` | Prints `{"init_du_worthy": ..., "init_du_if_followed": ..., "reason": ...}` and ends without a solve. The nonlinear `--json` always holds `init_du_worthy`. |

**Transfer between the meshes** (`src/path_map.cpp`). For every fine node the coarse element that holds it is searched, body by body, on straight-sided elements; the value comes from the 10 shape functions of that element. A node outside the coarse mesh (curved surfaces) takes the nearest clamped point of the best of the 48 elements with the nearest centroids. Supports keep the values of the fine deck. All increments of the path are in memory at once: 24 bytes per fine node and increment (1M nodes, 20 increments: 0.5 GB). The JSON holds `t_path_map_read` (coarse path), `t_path_map_search`, `t_path_map_apply` and their sum `t_path_map`; `t_path_map_deck` is the reading of the coarse deck, which is not in the sum. With `--ladder` the JSON of the last deck also holds `ladder` (one line per coarse deck), `t_ladder` (all decks) and `t_ladder_path_map` (all transfers); its `t_total` is the last deck alone.

**When it pays (before the solve).** `init_du_worthy` is true with all of: contact with friction, a static step with a force, at least 15000 nodes, no plastic material. Elsewhere the normal start already takes few iterations (no friction, prescribed displacements), or the coarse solve costs more than it saves. The caller asks with `--check-init-du` before it solves the coarse mesh. `--init-du` on a deck that is not worthy does not read the file and runs the normal solve, with the same bits; the JSON then holds `"init_du_ignored": true` and `init_du_ignore_reason`.

**A part that yields** can win the most (`drag` beam) or lose (`cp_app_large`), and the deck does not tell which. What the path holds wrong is not the plastic strain itself but the contact: any start a little off, by the lag of the yield zone or by the mesh alone, makes a wide contact change partners without end. The next coarser mesh shows it. With `"init_du_if_followed": true` (all but the plastic material fits) the caller solves two coarse meshes, the second one with `--init-du-force` from the path of the first, and gives the path to the fine mesh, with `--init-du-force`, only if the JSON of the second says `"init_du_followed": true`: no start from the path failed, none of the ways back below ended it, and at least half of the increments began from it.

**Way back (in every increment).** A start whose residual is not finite is refused. Without contact it must be at most `1.05 x` the residual of the normal start, which keeps a path that leads to another branch out (snap-through). With contact the penalty stiffness makes large forces out of small mesh differences. Where the normal start is an extrapolation of the last increments, the path is refused above `3 x` its residual (beam and wedge: 0.1-0.6 x; `cp_app_large`: 2-40 x); where it is not, above `1e3 x max(normal start, force size)`. Newton gives such a start up when two iterations in a row leave more than 90 % of the residual, or when from the fourth one on it gains less than half in two iterations and is still above 1 %. The same increment then runs again from the normal start, with the contact partners as they were and no cutback. Two starts in a row that are refused or fail are followed by a pause of 2 increments, then one more by a pause of 4, and one more drops the path for the rest of the solve; a start that converges sets the count back. Two cutbacks of increments that began from the path drop it for the rest of the step. The contact partners are looked for anew at such a start. This limits a loss, it does not exclude one: forced on `cp_app_large` 100k the run was at 43 % of the load after 236 s, the normal one takes 61 s. With `--init-du` the JSON holds `init_du_ignored`, `init_du_followed`, `du_used_incs`, `du_rejected_res`, `du_rejected_div`, `du_pauses`, `du_dropped_steps` and `du_dropped`.

**Length of the increments.** Between two increments of the file the path is a straight line. A beam that yields through between them does not follow it: the start is off by several times, and two of those dropped the path. So an increment ends on the last time of the file within the length at hand; without one it goes on to the next time of the file (not after a cutback), and the length at hand stays what it was. With `--init-du-every` it ends on the first time of the file after `t_cur` instead, so a path with placed load steps keeps all of them. A file with few increments therefore costs accuracy where the part yields: write it from a coarse run with increments no longer than the fine deck's. Few iterations after such a start tell of the start, not of the path. With friction or plastic strain they do not lengthen the increment; only a length lost to a cutback comes back.

Times include the coarse solve and the transfer (8 threads, median of 3); `err_fn` is the error of the normal contact force against a run with 160 increments:

| Deck | Normal | With path | Saved | `err_fn` normal | `err_fn` prototype | `err_fn` now |
|---|---|---|---|---|---|---|
| `fr_wedge_clamp` 16k nodes | 2.77 s | 0.92 s | 67 % | 4.80e-4 | 8.45e-4 | 4.49e-4 |
| `fr_wedge_clamp` 39k nodes | 4.27 s | 2.53 s | 41 % | 2.27e-4 | 4.05e-4 | 2.11e-4 |
| `fr_cantilever_drag` 15k nodes | 3.89 s | 1.35 s | 65 % | 5.4e-7 | 1.0e-6 | 6.2e-7 |
| `fr_cantilever_drag` 41k nodes | 12.62 s | 3.00 s | 76 % | 5.0e-7 | 1.6e-6 | 5.6e-7 |

Yielding `fr_cantilever_drag`, yield 70 MPa, 9.7k nodes, against a run with 160 increments (largest error at any node, as a share of the peak; the coarse solve is not in the times). At the same increments both starts give the same errors, so the increments set the accuracy and the start only the time:

| Run | Increments | Time | `vm` | `peeq` | Nodes above 1 % `peeq` |
|---|---|---|---|---|---|
| Normal, own increments | 251 | 14.9 s | 0.33 % | 0.26 % | 0 |
| Normal, the 31 increments of a coarse run | 31 | 3.5 s | 1.5 % | 1.5 % | 18 |
| With path, the same 31 increments | 31 | 2.6 s | 1.5 % | 1.5 % | 18 |
| With path (file of 31 increments) | 12 | 1.7 s | 1.6 % | 2.1 % | 100 |
| With path (file of 13 increments) | 13 | 1.5 s | 2.3 % | 2.2 % | 350 |

`--ladder`, every mesh about 3 x the nodes of the one before, starting at 1100-1600 nodes; wall time of the whole process, 8 threads on a cloud server, `FS_NL_DIRECT=0`, median of 3 runs (`drag` normal and the 1M run: one run). The copies are the sum over all levels; errors against the normal run (largest at any node, as a share of the peak):

| Deck | Normal | `--ladder` | Copies | `u` | `vm` |
|---|---|---|---|---|---|
| Punch, yielding, 241k nodes | 8.81 s | 8.42 s | 74 ms | 0.03 % | 0.7 % |
| Plate with a hole, yielding, 244k nodes | 4.54 s | 3.97 s | 63 ms | 0.11 % | 0.4 % |
| `fr_cantilever_drag`, yield 130 MPa, 255k nodes | 201 s | 15.1 s (12.3-16.6) | 81 ms | 0.01 % | 0.4 % |
| `fr_cantilever_drag`, elastic, 1.04M nodes | not run | 94.8 s | 223 ms | | |

A small deck pays for few coarse meshes only. Punch at 28k nodes, median of 5: normal 0.86 s, with one coarse mesh of 4k nodes 0.76 s, of 10k nodes 0.83 s, with three coarse meshes 1.22 s.

**Tried and dropped.** Taking the contact state too (`--init-contact`) brought nothing more: the contact search finds it from the displacements. Correcting the start at the contact points only, and trying shortened starts, did not finish `cp_app_large` 100k in 400 s.

Tests: `tests/test_path_solver.py`.

## 10. Increments thrown away

The plastic strain of an increment has an error (`plastic_error()`), and `FS_PLASTIC_LIMIT` is what it may be. It is a share
of the stress of all points (rms), but of no more than ten times the stress (squared) of those that have yielded: otherwise a
large elastic part around a small yield zone hides the error of that zone. Where the yielded points hold less than a
thousandth of the whole they count as a thousandth, so a few points that just yield do not shorten the increments. A model
where they hold a tenth or more, or none, is not affected. An increment
that ends with more than twice that is thrown away and repeated with `max(dt / 10, 0.9 dt sqrt(limit / e))`; from the second
Newton step on, more than four times the limit ends it at once. Lengths that the deck sets, the smallest length and steps
that would run out of increments stay.

- It takes the way of a cutback back to the last committed state (`step_reject` in `nonlinear.cpp`) and is not counted as
  one: nothing failed. The JSON has `step_rejects`, `step_rejects_early` (of these, on the way) and `reject_starts`.
- The repeat starts from the way of the increment thrown away, cut to its length, when the residual there passes the check of
  a start from a path; otherwise from its normal start.
- `FS_NL_TRACE=1` prints the error after each Newton step from the second on, and the final one (`[PE]`).

## 11. Friction from one increment to the next

With finite sliding, surface to surface, the contact points are the points of the overlaps of the faces: they move with the
sliding, and their number changes. At the end of an increment the solver keeps the friction stress of every contact point as
the friction law left it, with its place on the slave face (`FaceFric` in `nl_contact.hpp`). A point of the next increment
starts from the mean of the kept points of its slave face, weighted by 1 / distance^4. A point that has not moved starts from
exactly its own stress, so a load that is held changes nothing.

Before, a linear field per slave face was fitted to these stresses. It was not the limited stress, and every increment lost
friction, also where nothing moved.

Small sliding and node to surface have fixed points on the slave side, which keep their own stress.

Where a part yields, friction follows its way, as the returns of the plastic strain follow the strain (section 5, "Repeated
loads and contact"), and with large displacements too (`FrictionWay` in `nl_contact.cpp`). The friction law taken once, at
the end of an increment, sets all the slip of the increment against the last pressure. A point that touches on the way, or
that is pressed harder while it slides, then sticks with friction it never had, and a contact that grows while it slides
leaves the wrong stress in the part next to it. Now slip and clearance go in a straight line from the place where the point
touches, in 10 pieces, and the law returns at each one. The tangent is that of this way. Without yielding and with
`FS_NL_PATH=0` the law is taken once, as before. The graphics card follows both ways too (`small_path` and `ct_points` in
`ocl/kernels/nl_bsr.cl`): the result does not depend on where a part is solved.

Tests: `tests/test_friction_hold.py`, `tests/test_localized_yielding.py`.

### What hard mixtures of these need

- **Surface to surface with large sliding**: each slave face is cut along the master faces under it. Where two edges almost lie
  on each other, those parts change from iteration to iteration and friction never balances. So after the start of an increment
  a face keeps its parts until the area over one master face has changed by 1e-4 of the face (`PairData::differ`). Before the
  increment is accepted they are compared once more (`renew_pairing`).
  A node on the edge of two faces can be sent from each to the other by every renewal. With small displacements and
  without friction both faces then carry it for the rest of the increment, each with half of its area.
- **Ties**: the iterations that only close the glue of a `*TIE` do not make an increment count as a hard one, with contact too.
- **Heat and yielding with large deflection**: in `log_plastic` the energy belongs to the stress-free volume (J0), as in
  `linear_law`.

Test: `tests/test_multiphysics_stress.py`, against CalculiX and card against processor.

## 12. The coarse level with contact or yielding

Two separate things, easy to mix up:

- **Renewal of the multigrid coarse level.** The solver keeps the multigrid coarse level of an earlier tangent as long as it
  serves. It renews the multigrid coarse level when a solve runs long on an old one: more than 4 times the iterations of the
  last solve on a fresh level, and at least 40. The solve goes on from where it was. This holds for steps with contact and for
  increments that have yielded. `FS_NL_TRACE=1` prints `coarse level renewed`.
- **Direct coarse factor** (`nl_coarse_factor.hpp`). It takes the place of the multigrid coarse level by a sparse Cholesky
  factor. A deck with contact and yielding does not use it: both change the tangent all along the path, so the first solves
  with the factor do not tell what the later ones cost. `FS_NL_COARSE_FACTOR=1` allows it there too, by the same rule as in
  other decks; `0` turns it off everywhere. A plastic law of the general kind (several temperatures, kinematic or combined
  hardening) never uses it.

## 13. The first touch with friction and yielding

Friction remembers the way from the first touch on, and where a part yields the stress keeps what that way was. So an
increment in which a contact pair with friction carries for the first time in its load step is solved again in four equal
parts. This holds for static steps with friction and `*PLASTIC` whose lengths the solver chooses; a length that the deck sets
stays, and so does every other analysis.

- A pair carries when one of its points is pressed (pressure above zero). It is marked for the rest of the step when an
  increment in which it carries at the end is taken. A pair that carried at the end of the step before starts with its mark.
- Each Newton iterate is looked at once the prescribed displacements are fully there. A pair that touches where the run
  starts splits the first increment at once. The increment goes back to the last committed state and starts from its normal
  start; that is neither a cutback nor a `step_rejects`.
- The parts are cut further by a cutback or by the errors of plastic strain and of a turning slide, never split again. After
  the last one the length planned before comes back, under the limit of the plastic strain.
- No split where a quarter is below the smallest increment, or where `INC=` would run out.
- Where friction follows its way (section 11), the iterate that shows the touch is still the free motion, a straight line. The
  solver keeps the place on it where the pair touches first (`friction_touches()`), and friction counts the slip from there:
  what the part moved before is no slip. An increment that is not split, as one whose length the deck sets, starts over once
  with that place. This is no cutback and no `step_rejects`. The place is forgotten when the pair carries at the end of an
  increment, or when the increment ends past it without contact.
- The JSON has `touch_splits` and `touch_false`: of these, the ones where a pair that carried at a Newton iterate does not
  carry at the end of the four parts. Such a pair stays without its mark and may split a later increment.

A linear perturbation step (`*STEP, PERTURBATION`) is a single linear solve about the state at the end of the last general
step: the rules for the increments (sections 9, 10 and 13) do not touch it, and the choice of the coarse level (section 12)
changes only its preconditioner, never its equations.

Tests: `tests/test_touch_split.py`, `tests/test_localized_yielding.py`.
