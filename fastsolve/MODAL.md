# `fastsolve` Modal (`*FREQUENCY`) Solver Infrastructure

This document describes the native matrix-free generalized eigenvalue (`*FREQUENCY`) solver built on top of `fastsolve/`, keeping the existing linear fast path (`amg.cpp`, `pmg.cpp`, `tet10_kernel.h`, `solve.cpp`, `ocl/*`) untouched.

## 1. Module Boundaries

All modal infrastructure lives in dedicated source files:

| File | Responsibility |
|---|---|
| `src/modal.hpp` | Public modal API (`ModalOpts`, `ModalOut`, `solve_modal`, `write_modal_dat`, `write_modal_frd`). |
| `src/modal_kernel.h` | 4-Gauss-point `C3D10` consistent mass and stiffness kernels (scalar + 4-wide FP64 AVX2 `batch4`) and exact `fs_tet4_me4` coarse Galerkin mass element kernels. |
| `src/modal.cpp`, `src/modal_ops.cpp`, `src/modal_pre.cpp`, `src/modal_direct.cpp` | Native matrix-free modal solver: 64-byte `AlignedMat` + AVX2 Gram kernels, L1-tiled `fused_rr_update_pair` with non-temporal stores, single-pass `fused_lobpcg_gram_all`, `*TIE`/`*SPRING`/`*EQUATION`/`*TRANSFORM`/`*RIGID BODY` constraint couplings, supernodal sparse Cholesky multi-RHS FP32 coarse solver (`src/spchol.cpp`) (with `OrderedAmg` fallback), matrix-free multi-RHS fine `K`/`M` operator, coarse `tet4` Galerkin assembly, coarse eigen-initialization + harmonic mid-side condensation (`smooth_x0_midside`), p-MG Chebyshev preconditioner with fused `||Z||^2`, implicit-SVQB Block LOBPCG with soft locking / guard modes / `P`-pruning, dense fallback for small models, and CalculiX-compatible `.dat`/`.frd` post-processing. |
| `tests/modal_unit_tests.cpp`, `tests/test_modal.py` | 20 C++ unit tests (4-GP `C3D10` consistent mass/Galerkin/AVX2 `batch4`, 1-tet CalculiX parity, SVQB, constraint operators) and 12 end-to-end `pytest` / CalculiX tests covering `pmg`/`amg`, curved elements, multi-material decks, free-free 6 rigid-body modes, repeated eigenvalues, `*TIE`, `*RIGID BODY`, `*EQUATION`, `*TRANSFORM` (`R`/`C`), `*SPRING` (`1`/`2`/`A`), step BCs + frequency windows, and `.dat`/`.frd` roundtrips. |
| `bench/bench_modal.py` | Multi-scale modal benchmark & parity suite (`default`: `2.5mm-20m`, `freefree-12m`, `cantilever-modal-01`, `2.0mm-10m`; `all` adds `cantilever-modal-01-coarse`, `fixed-fixed-398k`) against MKL PARDISO CalculiX (`ccx-mkl/ccx.exe`) with `--save-ref` / `--check-ref` accuracy gating. |

Minimal, surgical changes to existing files:
- `src/fastsolve.hpp` / `src/deck.cpp` / `src/model.cpp`: parses `*FREQUENCY` (`nev`, `fmin`, `fmax`, `STORAGE=YES/NO`), validates positive `*DENSITY` on all active materials for frequency steps, and exposes `Model::has_frequency` plus step-level frequency parameters.
- `src/main.cpp`: auto-dispatches to `solve_modal` when `m.has_frequency` is set, adds `--write-dat` and `--write-frd` (alongside `--write-u` multi-mode raw float64 export), prints the JSON modal summary (`eigenvalues`, `freq_rad`, `freq_hz`, `rel_res`, `participation_factors`, `effective_mass`, `total_effective_mass`, timings, `peak_rss_mb`), and rejects `--warm-deck` on `*FREQUENCY` decks.
- `CMakeLists.txt`: compiles `src/modal*.cpp` into `fastsolve` and adds the `fastsolve_modal_tests` target sharing the OpenMP, Eigen3 and AVX2 configuration.
- `tests/test_cli.py` / `tests/test_nonlinear.py`: updates the two negative `*FREQUENCY` test expectations from `"not implemented yet"` to `"*DENSITY"`.
- `src/amg.cpp`, `src/pmg.cpp`, `src/tet10_kernel.h`, `src/solve.cpp`, `ocl/*`: **untouched**.

## 2. Modal Problem, API & Supported Physics

The solver finds the lowest `nev` eigenpairs (or all modes within `[fmin, fmax]` Hz) of the symmetric positive semi-definite generalized eigenproblem

$$K \phi_i = \omega_i^2 M \phi_i, \qquad \phi_i^T M \phi_j = \delta_{ij}$$

using a shifted SPD preconditioner operator $A_\sigma = K + \sigma M$ (handling free-free rigid-body modes cleanly without singular solves) and exact mass-normalized mode output.

```cpp
struct ModalOpts {
    double tol = 1e-6;         // relative eigenpair residual tolerance
    int maxiter = 200;         // max fine LOBPCG iterations
    std::string method = "pmg";
    bool verbose = false;
};

struct ModalOut {
    int nev_requested = 0;
    int n_converged = 0;
    int n_dof = 0;             // active free DOFs of the frequency step
    int iters = 0;
    double shift = 0.0;        // preconditioner shift sigma (K + sigma*M)
    std::vector<double> eigenvalues;           // omega^2
    std::vector<double> freq_rad;              // omega (rad/time)
    std::vector<double> freq_hz;               // f = omega / (2*pi)
    std::vector<double> rel_res;               // per-mode relative residual
    std::vector<Vec> modes_q;                  // mass-normalized mode shapes on q
    std::vector<Vec> modes_u;                  // expanded global mode shapes (3*n_nodes, solver node order)
    std::vector<std::array<double, 6>> participation_factors;
    std::vector<std::array<double, 6>> effective_mass;
    std::array<double, 6> total_effective_mass = {0, 0, 0, 0, 0, 0};
    double t_setup = 0.0;
    double t_coarse_init = 0.0;
    double t_solve = 0.0;
    double t_post = 0.0;
    std::string info;
};

ModalOut solve_modal(const Model &m, const ModalOpts &opts);
void write_modal_dat(const std::string &path, const ModalOut &out);
void write_modal_frd(const std::string &path, const Model &m, const ModalOut &out);
```

### Supported Physics & Deck Features
- **Elements & Materials**: Affine and curved `C3D10` tetrahedra with exact 4-Gauss-point consistent mass and stiffness integration across single- and multi-material `*ELASTIC` + `*DENSITY` models.
- **Boundary Conditions & Constraints**: Supported and free-free models (6 rigid-body modes), step-level `*BOUNDARY` overrides, `*TIE`, `*RIGID BODY`, `*EQUATION` linear multi-point constraints, `*TRANSFORM` (`TYPE=R`/`C`) local nodal frames, and `*SPRING` (`SPRING1`, `SPRING2`, `SPRINGA`).
- **Outputs**: CalculiX-format `.dat` (`--write-dat`) with eigenvalues, circular/cyclic frequencies, 6-DOF participation factors, effective modal masses, and total effective modal masses; CalculiX-format `.frd` (`--write-frd`) with deck-ordered mode shapes; raw little-endian float64 displacements (`--write-u`); and structured JSON (`--json` / stdout).

### Modes of a preloaded part (`src/dynamics.cpp`)

Static steps followed by `*STEP, PERTURBATION` with `*FREQUENCY` give the modes of the loaded part:
`K_T phi = omega^2 M phi`, with `K_T` the tangent at the end of the static steps.

- `K_T` holds the elastic stiffness, the stress stiffness (also when the static step has no `NLGEOM`), the contacts in the
  state the preload left them, and locked bolts. Follower pressure enters with its symmetric part, also without `NLGEOM`.
- After `*DLOAD, CENTRIF` it loses `omega^2 M` across the axis (spin softening). Coriolis forces are left out, as in CalculiX: they
  split the in-plane modes of a fast rotor into forward and backward ones.
- A contact in range holds sideways with its stick slope, also one that slid in the preload: a small vibration
  reverses the sliding, and a contact that reverses sticks first (Mindlin & Deresiewicz 1953). Without friction it is free to slide.
  For contacts that hold, the sideways modes equal CalculiX's (block on a contact: 4102.8 Hz in both). For contacts that slid,
  CalculiX's value depends on the load increments (2344, 2197, 2039 Hz for steps of 0.1, 0.05, 0.02 and the same static result).
  Points just off the surface count too: the pressure law gives them a tiny tension, so a tiny friction limit, and nearly all of
  them slid. On the bolted lug (`bolt_lug`, friction 0.2) this makes the first eight frequencies up to 2.5 % higher than
  CalculiX's; with all slid points free they would be up to 13 % lower. CalculiX lies in between and itself moves by up to 1.9 %
  with the load increments. The 7th mode is the most sensitive: 17279 Hz here, 16923 in CalculiX, 15587 when only touching points hold.
- Without `PERTURBATION` the static steps are ignored, as in CalculiX.
- The static steps run in the Newton solver; the modes come from the K-orthonormal LOBPCG of `src/buckle.cpp`
  (`solve_pencil`) on `M phi = theta K_T phi` with the preconditioner of the last Newton step.
- Stiff contact and friction springs are hard for the multigrid preconditioner. When one solve with `K_T` takes more than 100 iterations, the
  sparse factor of `K_T` (`NlDirect`) takes its place if it is cheaper than the iterations it saves (`NlBuckleContext::use_factor`).
  When the iteration stands still although all residuals are within 10 times the tolerance, the modes count as found.
- A preload above the buckling load (or the critical speed) ends with an error that says so. Refused: `*MODEL CHANGE`
  before the modes.
- About yielded metal the swing is elastic: no point yields further, as in CalculiX. About rubber the stiffness is the slope of its law
  at the stretch it has. Nearly incompressible rubber keeps its pressures as unknowns inside the preconditioner (`VolumeInverse`).
- A preload or modes that do not settle are refused as well (exit code 3 with one sentence, no result file), so the app can use CalculiX.
- The spring of a closed contact is the slope of its pressure law (sideways its stick slope), so a block on a contact swings as a rod on
  that spring. CalculiX 2.24 acts about 7 times stiffer than its own law in this step (measured on a block on a soft contact:
  12.4 kHz by the law, 12.05 here, 30.1 there). On the stiff contacts the app writes this hardly shows.
- With `*RIGID BODY` CalculiX counts rotations of the rigid body as translation in its table of participation factors and effective
  masses. Here the table is `phi' M r` with translations only; it agrees with an integration of CalculiX's own mode shapes.
- Check: `tests/test_prestressed_modes.py`: beam with axial force, spinning beam and a rod on a contact spring by formula;
  pressure, spin and parts written by the app against CalculiX.

## 3. Architecture: Kernels, p-MG Preconditioner & Implicit-SVQB LOBPCG

### 3.1 Consistent `C3D10` Kernels & Fine Matrix-Free Operator (`src/modal_kernel.h`, `src/modal.cpp`)
- **4-GP Consistent Mass & Stiffness**: Evaluates exact 4-point Gauss quadrature for both stiffness $K$ and consistent mass $M$ on affine and curved `C3D10` elements via scalar and 4-wide FP64 AVX2 `batch4` kernels, alongside exact `fs_tet4_me4` coarse Galerkin mass assembly.
- **Multi-RHS Fine Operator**: Applies $K$ and $M$ jointly across blocks of vectors (`FS_MODAL_BS_F64=4` in FP64, `FS_MODAL_BS_F32=8` in FP32) inside `fsspin` parallel regions to amortize element geometry loads and coordinate gathers across multiple LOBPCG columns.
- **Constraint Operators**: `*TIE`, `*SPRING`, `*EQUATION`, `*TRANSFORM`, and `*RIGID BODY` contributions are applied consistently in both the fine matrix-free operator and the coarse `tet4` Galerkin assembly.

### 3.2 Coarse `tet4` Solver, Eigen-Initialization & p-MG Preconditioner
- **Coarse `tet4` Assembly & Solver**: Builds exact `tet4` Galerkin $K_c$ and $M_c$ matrices on the corner-node hierarchy. For `n_c <= FS_MODAL_CHOL_MAX` (`100000`, `FS_MODAL_COARSE_SOLVE=auto`), factors $K_c + \sigma M_c$ with the supernodal sparse Cholesky of `src/spchol.cpp` (FP32, FP64 when the FP32 factor meets a non-positive pivot; `FS_MODAL_CHOL_F32=1`) and solves multi-RHS coarse blocks 8 columns at a time with L3-aware multi-slot `fsspin` parallelism (`FS_MODAL_CHOL_PAR`). Larger coarse meshes are factored too when that is cheap (`FS_MODAL_CHOL_OPS`); the others and `--method amg` route seamlessly to `OrderedAmg`. Very small models (`n_dof <= FS_MODAL_DENSE_MAX=60`) solve directly via an exact dense generalized eigensolver fallback.
- **Coarse Eigen-Init & Harmonic Mid-Side Condensation**: Before entering fine LOBPCG, solves the coarse `tet4` eigenproblem in a Krylov space of two blocks (`coarse_eigen_init`: only the first block is made orthonormal, `coarse_gram` projects both matrices in one pass), prolongates the coarse modes to `tet10`, and runs `FS_MODAL_X0_SMOOTH=3` Chebyshev harmonic mid-side smoothing sweeps (`smooth_x0_midside`) so the fine iteration starts close to the converged eigenspace (4 to 5 fine iterations on parts of 50,000 nodes).
- **Stress of the modes**: `ModalStress` gives the nodal stress of eight modes in one pass over the elements. Ask for the modes in ascending order.
- **p-MG V-Cycle Preconditioner**: Combines degree-3 Chebyshev pre/post smoothers (`FS_MODAL_SMOOTH_DEG=3`, `FS_MODAL_PRE_DEG=3`, `FS_MODAL_POST_DEG=3`) with fused residual-norm accumulation (`||Z||^2`) and the shifted coarse correction $(K_c + \sigma M_c)^{-1}$.

### 3.3 Implicit-SVQB Block LOBPCG & Cache-Blocked Rayleigh-Ritz
- **Soft Locking, Extra Vectors & Guard Modes**: Converged eigenpairs are soft-locked out of active operator applies while remaining in the Rayleigh-Ritz projection basis. The working subspace includes `n_extra = min(max(3, nev_work / 8), 4)` extra vectors (`FS_MODAL_EXTRA`) plus `FS_MODAL_GUARD=2` guard modes checked at `FS_MODAL_GUARD_TOL` (`1x` for `n_check <= 4`, `10x` otherwise) to prevent missed modes in clustered or repeated spectra.
- **Single-Pass Implicit-SVQB Step**: Instead of explicit full-grid $M$-orthogonalization of $W$ and $P$ every iteration, `fused_lobpcg_gram_all` (`FS_MODAL_GRAM_BLK=64`) accumulates all `(X, W, P)` Gram blocks in a single streaming pass over `AlignedMat` buffers (64-byte cache-line-aligned column stride with capacity-preserving `resize()` to avoid Windows `VirtualAlloc` churn). Conditioning guards (`FS_MODAL_W_PROJ_MIN=1e-5`, `FS_MODAL_SW_MAX=500`) verify subspace stability and fall back to explicit SVQB (`fb`) only if needed — recording `fb = 0` across all 6 benchmark suites. Inactive $P$ directions are pruned (`FS_MODAL_PRUNE_P=1`), and redundant $X$-$P$ coupling is dropped (`FS_MODAL_DROP_CXP=1.0`).
- **L1-Tiled Fused Basis Updates with Non-Temporal Stores**: `fused_rr_update_pair` updates `(X, P)`, `(KX, KP)`, and `(MX, MP)` in L1-blocked AVX2 micro-kernels using non-temporal streaming stores (`FS_MODAL_NT_XN=1`, `FS_MODAL_NT_PN=1`) whenever the combined footprint exceeds `FS_MODAL_NT_MIN_MB=48` MB, eliminating write-allocate DRAM traffic on large meshes.

### 3.4 Flat Elements: Direct Shift-Invert
The preconditioner of 3.2 stands on the `tet4` mesh of the corners. A flat `tet4` is too stiff in bending by about (edge / thickness)^2 (shear locking), so for a plate with one or two elements over its thickness the preconditioner misses the bending modes and the residual stands still: `modal-nafems-fv12` (10 x 10 x 0.05 m, free) had no converged mode after 500 iterations.
- **Switch** (`FS_MODAL_DIRECT=1`): chosen by counts that stand before the first step, so every processor takes the same way. The steps of the iteration are foretold by the shape of the elements: four times the mean over the volume of (longest edge / height)^2, 1 for a regular element. A step costs by unknowns times columns, the direct solution by the operations and entries of its factor (`src/direct_cost.hpp`). Where the foretold steps cost more, `solve_modal_direct` takes over after four steps, which a free part needs for its shift. Any other part gets as many steps as the direct solution is worth, because a few slivers spoil the preconditioner too and are not foretold. The first count is from a lower bound; the symbolic analysis of the factor sets the last one. `FS_MODAL_SWITCH_IT` sets the first limit by hand (0 = by the counts).
- **Measured again**: a step takes X' M X = 1 and X' K X = the values for granted. Where W lies in the space of X, the step loses digits of both, and with nothing to bring them back they drifted until the iteration broke down. From the first such step on both are measured from the exact products of X, and X is turned to fit.
- **Stop of the iteration**: a mode is done when its error in the energy norm, sqrt(r' B^-1 r / lam) with the preconditioner B and the observed speed, is below `FS_MODAL_TOL_E` sqrt(tol); the eigenvalue is off by the square of that.
- **Stress of the shapes**: with shapes asked for, a mode that is good by energy must also pass on stress: the peak von Mises of this step's correction over that of the mode, times what the observed speed leaves over, at most `FS_MODAL_TOL_S` (0.8) sqrt(tol), 0.08 % by default. It is asked when all wanted modes are ready or four of them are. Only the motions of a part that is not held go unasked: an eigenvalue under 1e-10 (held part 1e-14) of the last *wanted* one. The spare modes of the block are no measure for that; against them a heavy mass on a soft part looked free and stayed 0.5 % off. Below the default, `--tol` tightens both limits in proportion to `tol`, not to its root.
- **Glued faces**: a tied direction of a corner follows its masters on the coarse mesh too, direction by direction. An element with a tied middle node gets its exact coarse stiffness, P'KP over all ten nodes. The V-cycle runs in single precision with ties, rigid bodies and springs too (not with `*TRANSFORM`), and the diagonal of the smoother has the cross terms of the glued nodes.
- **Exact solve on a glued face** (`FS_MODAL_FACE=1`): the V-cycle also solves for the nodes of a glued face exactly. It is dropped after the first step where it took less than `FS_MODAL_FACE_PART` (0.3) of the error out of the start.
- **Held middle nodes**: where a middle node is held and an end of its edge is free, the elements around it get their exact coarse stiffness too, P'KP with that node standing still. Without it the coarse mesh is far too soft for one shape: the largest eigenvalue of B K was 6633 for the shock deck (about 1 is right), every mode got the same direction from the preconditioner and the iteration stood still from step 5 to step 27.
- **Free parts**: motions of a rigid body without energy are put into the start block exactly, in double.
- **Solve**: the stiffness of the `C3D10` elements themselves (all constraints of the iteration eliminated, `src/thin_core.cpp`) is factored with the supernodal Cholesky, `(K + shift M)^-1 M` goes through block Lanczos with full orthogonalization (Grimes, Lewis, Simon 1994). A part that is held gets shift 0, a free part the size of its first elastic eigenvalue.
- **What the factor is worth**: the entries of K carry rounding of the size of its stiffest motions. A long thin part has motions 1e13 times softer, and a factor of the assembled K knows them to 1e-3 only, however well its solves are refined with the same K: a strip of 2000 x 200 x 1 mm was refused by the check of the residuals, and Lanczos alone put its first mode 0.6 % off. Strains made element by element lose only the root of that. So one solve is held against the products of the fine operator. Is it off by more than `FS_MODAL_FACTOR_WORTH`, the factor is only the preconditioner of block Davidson with those products. The same is done when the check of the modes fails.
- **Count**: a search can miss one of two modes of the same frequency (a ring), with every residual small. After Davidson the modes under the last one are counted by Sylvester's law of inertia. The factor exists for definite matrices only, so K - s M gets springs on some nodes; the negative eigenvalues of K - s M are those of a small matrix made of the flexibility at the springs. Are there more modes than found, the search goes on with new random fields; it never ends with fewer. `FS_MODAL_COUNT=0` leaves the count out. Flat held parts (more steps foretold by the shape of the elements than the direct solution is worth) go through Davidson from an error of the factor of 3e-8 on, since Lanczos then needs repeated solves: a plate of 40x40 cells takes 0.92 instead of 1.47 s, 80x80 4.5 instead of 6.6 s, 14x14 0.18 instead of 0.27 s, 40 modes 2.8 instead of 10.0 s. With a better factor (a tube, a ring, a plate of thicker cells: 1e-8 and less) the count would make them 31 to 37 % slower, and Lanczos stays. It has no count: its block finds modes of the same frequency up to its width. On solid parts solved directly Davidson takes 1.4 to 2.3 times as long. `FS_MODAL_FACTOR_WORTH` set by hand holds for all parts: 0 is always Davidson, 1e9 always Lanczos.
- **Open**: `FS_MODAL_DIRECT=2` (direct at once) on a free flat plate of 100 x 100 x 5 cells: expected 1.803 Hz for the first elastic mode, seen 1.805 Hz (0.1 %). The shift comes from a poor first estimate there and is far too large. The default way, which goes direct after some steps of the iteration, gives 1.803 Hz.
- **Memory**: the size of the factor is known before it is computed. Above `FS_MODAL_DIRECT_GB` the iteration goes on instead.

### 3.5 Modal Post-Processing (`.dat` / `.frd`)
- Normalizes converged eigenvectors to unit generalized mass ($\phi_i^T M \phi_i = 1$), expands reduced/transformed coordinates to global nodal mode shapes `modes_u`, and computes 6-DOF modal participation factors $\Gamma_{i,d}$, effective modal masses $m_{\text{eff},i,d} = \Gamma_{i,d}^2$, and cumulative `total_effective_mass` matching CalculiX `ccx` output conventions.

## 4. Benchmarks vs MKL PARDISO CalculiX

Measured via `python fastsolve/bench/bench_modal.py --suite all --threads 8 --no-ccx --check-ref` against MKL PARDISO CalculiX (`ccx-mkl/ccx.exe`). All 6 cases run with zero explicit-SVQB fallbacks (`imp = ALL`, `fb = 0`). Round-robin min-of-3 knob sweeps on `2.0mm-10m` verified all current defaults as optimal.

### Default Accuracy (`--tol 1e-6`, min-of-3 wall time)

| Benchmark Case | DOFs | Modes | Iters (`imp / fb`) | `fastsolve` Fresh PL2 | `fastsolve` Sustained PL1 | MKL CCX | Speedup (Fresh / Sust.) | Max `EigRel` vs CCX |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2.5mm-20m` | 32,880 | 20 | 12 (`ALL / 0`) | **0.230 s** | 0.252 s | 1.024 s | **4.46x** / 4.05x | `2.36e-7` |
| `freefree-12m` | 71,121 | 12 | 11 (`ALL / 0`) | **0.363 s** | — | 2.286 s | **6.30x** | `2.25e-7` |
| `cantilever-modal-01` | 149,274 | 2 | 16 (`ALL / 0`) | **0.483 s** | 0.485 s | 4.226 s | **8.75x** / 8.71x | `1.57e-7` |
| `2.0mm-10m` | 161,700 | 10 | 11 (`11 / 0`) | **0.661 s** | 0.774 s | 7.084 s | **10.72x** / 9.15x | `2.45e-7` |
| `cantilever-modal-01-coarse` | 49,875 | 2 | 16 (`ALL / 0`) | **0.150 s** | 0.194 s | 1.360 s | **9.09x** / 7.00x | `1.57e-7` |
| `fixed-fixed-398k` | 397,938 | 2 | 16 (`ALL / 0`) | **1.359 s** | 1.635 s | 15.144 s | **11.14x** / 9.26x | `1.11e-7` |

**`2.0mm-10m` Profile Breakdown (`FS_MODAL_PROF=1`, fresh PL2 `0.661 s` total, `10.72x` vs MKL CCX, `< 0.70 s` target met):**
- `setup = 138 ms`: CHOLMOD factor `82.4 ms`, coarse eigen-init `39.0 ms`
- `solve = 469 ms`: `x0` harmonic mid-side smooth `42.1 ms`, residuals `11.3 ms`, p-MG preconditioner `192.8 ms` (`sm = 107.7 ms`, coarse `c = 56.9 ms`), fine `(K, M)` applies `77.8 ms`, Rayleigh-Ritz `122.3 ms` (`gram = 44.8 ms`, tiled `upd = 77.4 ms`), polish `14.3 ms`

### Tight Accuracy (`--tol 1e-8`, min-of-3 wall time)

| Benchmark Case | DOFs | Modes | Iters | `fastsolve` (`tol=1e-8`) | MKL CCX | Speedup | Max `EigRel` vs CCX |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2.5mm-20m` | 32,880 | 20 | 16 | **0.326 s** | 1.024 s | **3.14x** | `<= 2.45e-7` |
| `freefree-12m` | 71,121 | 12 | 17 | **0.533 s** | 2.286 s | **4.29x** | `<= 2.45e-7` |
| `cantilever-modal-01` | 149,274 | 2 | 23 | **0.640 s** | 4.226 s | **6.61x** | `<= 2.45e-7` |
| `2.0mm-10m` | 161,700 | 10 | 15 | **1.080 s** | 7.084 s | **6.56x** | `<= 2.45e-7` |
| `cantilever-modal-01-coarse` | 49,875 | 2 | 23 | **0.221 s** | 1.360 s | **6.14x** | `<= 2.45e-7` |
| `fixed-fixed-398k` | 397,938 | 2 | 23 | **2.018 s** | 15.144 s | **7.50x** | `<= 2.45e-7` |

*(All `tol=1e-8` eigenvalue differences sit at CalculiX `.dat`'s 7-significant-digit ASCII output floor.)*

## 5. Parity, Stability & Test Verification

- **Bit-Exact Determinism**: 5 repeated runs of `2.0mm-10m` (`tol=1e-6`, 8 threads) produced zero run-to-run variance (`eig_spread = 0.00`, `11 iters`, `conv = 10/10`, `max_res = 7.64e-7`, `imp = 11`, `fb = 0` on all 5 runs).
- **Strict `.frd` / `.dat` Parity vs MKL CCX** (identical results at both `tol=1e-6` and `tol=1e-8`, bounded by `.dat`/`.frd` ASCII precision):
  - `2.0mm-10m` (10 modes, 54,509 active nodes): `eig_rel = 2.45e-7`, `mode_raw_max_rel = 1.47e-6`, `mode_unit_max_rel = 1.48e-6`, `norm_ratio = 1.000000`, `eff_mass_rel = 2.53e-7`, `tot_eff_mass_rel = 2.63e-7`.
  - `cantilever-modal-01` (2 modes, 50,143 active nodes): `eig_rel = 1.57e-7`, `mode_raw_max_rel = 7.73e-6`, `norm_ratio = 1.000000`, `eff_mass_rel = 2.78e-7`, `tot_eff_mass_rel = 1.69e-7`.
- **C++ & Python Verification Suites**:
  - `fastsolve/build/fastsolve_modal_tests.exe`: **20/20** passed (4-GP `C3D10` consistent mass/stiffness, exact `fs_tet4_me4` Galerkin, AVX2 `batch4`, 1-tet CalculiX parity, SVQB, constraint operators).
  - `fastsolve/build/fastsolve_nl_tests.exe`: **23/23** passed (zero nonlinear regression).
  - `pytest -q fastsolve/tests/test_modal.py fastsolve/tests/test_cli.py fastsolve/tests/test_nonlinear.py`: **53/53** passed (`12.45 s`), including all 12 modal integration tests (`pmg`/`amg`, curved elements, multi-material, free-free 6 rigid-body modes, repeated eigenvalues, `*TIE`, `*RIGID BODY`, `*EQUATION`, `*TRANSFORM R/C`, `*SPRING 1/2/A`, step BCs + frequency windows, and `.dat`/`.frd` roundtrip).

## 6. Runtime Diagnostic & Tuning Knobs

| Environment Variable | Default | Purpose |
|---|---|---|
| `FS_MODAL_PROF` | `0` | Set `1` to print detailed per-stage timing and `imp`/`fb` counts (`setup`, `x0`, `res`, `pre[sm,c]`, `km`, `rr[gram,upd]`, `polish`). |
| `FS_MODAL_COARSE_SOLVE` | `auto` | Coarse-grid solver selection (`auto`, `chol`, or `amg`). |
| `FS_MODAL_CHOL_MAX` | `100000` | Maximum coarse `tet4` DOFs factored by the sparse Cholesky in `auto` mode. |
| `FS_MODAL_CHOL_OPS` | `4e6` | Above `FS_MODAL_CHOL_MAX`, `auto` still factors when this takes at most so many operations per coarse unknown; otherwise multigrid. |
| `FS_MODAL_OCL` | by size | Only in `fastsolve_ocl`: `0` never iterates on the GPU, `1` at any size; unset: with `--backend ocl` from 600,000 unknowns when unknowns times modes reach 6 million, and once the driver is open (`--serve`, `--batch`) from 60,000 when they reach 300,000 (`src/gpu_size.hpp`); below that the GPU costs more than it saves. If the GPU fails, the CPU solves. |
| `FS_MODAL_OCL_THREADS` | half the logical processors + 2 | OpenMP threads of the setup while the driver of the GPU opens: it compiles on the same cores, and more threads slow both. As soon as it is open (at once in a later job of `--serve`), at the latest after the factorization, all threads work again. `0`: all from the start. |
| `FS_MODAL_F32_TOL` | `5e-7` | From this `--tol` on the GPU takes its steps in FP32 (X and all sums stay FP64); below it everything but the V-cycle is FP64. Slender parts with stretched elements get FP64 at any `--tol`, see `FS_MODAL_F32_HARD`. |
| `FS_MODAL_F32_HARD` | `5e8` | Up to this the GPU steps stay in FP32: stiffness of the elements over the first elastic mode of the coarse mesh, times the steps by the shape of the elements. `--verbose` prints the value of the part. |
| `FS_MODAL_KERNELS` | next to the program | Folder of `tet10_modal.cl`; unset: `../kernels`, then `kernels`, seen from the program. |
| `FS_MODAL_OCL_CHOL` | `1` | With the GPU the solves with the coarse factor run there too, so nothing crosses the bus during an iteration. Set `0` to keep them on the CPU, as also happens when the factor does not fit into the memory of the card, is FP64 or is multigrid. |
| `FS_MODAL_GPU_CHOL` | `1` | The GPU forms the largest updates of the coarse factorization, if its driver is already open (from the second job of `--serve` on). Set `0` to keep the factorization on the CPU, as also happens after any OpenCL error, then from the start. |
| `FS_MODAL_GPU_CHOL_MIN` | `2.5e9` | Smallest update that goes there: columns of the front times the square of the rows below them. All of them together must reach 20 times this, else the GPU is not asked at all. |
| `FS_MODAL_GPU_CHOL_SPLIT` | `960` | Width in columns of the pieces into which a wide front is cut for this. |
| `FS_MODAL_COARSE_MORE` | `1` with the GPU, else `0` | Extra solves of the coarse mesh for better start modes; one saves the GPU an iteration or two. Read only with the GPU. |
| `FS_MODAL_COARSE_OCL` | `1` | The solves for the start modes run on the GPU as soon as the coarse factor is there, before that on the CPU. `2`: wait for the factor, `0`: always on the CPU. |
| `FS_MODAL_OCL_GROUPS` | `2` | Only when the coarse solve stays on the CPU: vectors, in eights, that go there at once; the GPU smooths the next ones meanwhile. A large number switches this overlap off. |
| `FS_MODAL_CHOL_F32` | `1` | Set `0` to factor and solve the coarse level in FP64. |
| `FS_MODAL_CHOL_PAR` | `0` | Number of parallel multi-RHS solve slots (`0` picks it from the block width and the size of the factor). |
| `FS_MODAL_CHOL_FACT_THR` | `0` | Thread override for the coarse factorization (`0` = automatic). |
| `FS_MODAL_DIRECT` | `1` | Direct solve for flat elements: `0` never, `1` when it is cheaper by the counts, `2` at once. |
| `FS_MODAL_FACTOR_WORTH` | `1e-6`, flat held parts `3e-8` | Error of one solve up to which the factor serves Lanczos; above it, it only preconditions Davidson. |
| `FS_MODAL_COUNT` | `1` | Set `0` to leave out the count of the modes after Davidson. |
| `FS_MODAL_START` | `6` | Polynomials in the start block of Davidson; the other fields are random. |
| `FS_MODAL_DIRECT_GB` | `3` | Largest factor (GB) of the direct solve. |
| `FS_MODAL_DENSE_MAX` | `60` | Maximum `n_dof` solved via exact dense generalized eigensolver fallback. |
| `FS_MODAL_BS_F64` | `4` | Column batch size for FP64 matrix-free `(K, M)` block applies. |
| `FS_MODAL_BS_F32` | `8` | Column batch size for FP32 matrix-free smoother applies. |
| `FS_MODAL_SMOOTH_DEG` | `3` | Default Chebyshev polynomial smoother degree in the modal p-MG V-cycle. |
| `FS_MODAL_PRE_DEG` | `FS_MODAL_SMOOTH_DEG` (`3`) | Pre-smoother Chebyshev degree override. |
| `FS_MODAL_POST_DEG` | `FS_MODAL_SMOOTH_DEG` (`3`) | Post-smoother Chebyshev degree override. |
| `FS_MODAL_X0_SMOOTH` | `3` | Harmonic mid-side Chebyshev smoothing sweeps (`smooth_x0_midside`) applied to prolongated coarse eigenvectors. |
| `FS_MODAL_EXTRA` | `min(max(3, nev_work/8), 4)` | Extra working vectors appended to the LOBPCG active block. |
| `FS_MODAL_GUARD` | `2` | Number of guard modes monitored beyond `nev` to prevent missed clustered/repeated modes. |
| `FS_MODAL_GUARD_TOL` | `1.0` (`n_check<=4`) / `10.0` | Residual tolerance multiplier applied to guard modes. |
| `FS_MODAL_PREPROJ_W` | `0` | Set `1` to explicitly pre-project $W$ against $X$ before implicit Gram assembly. |
| `FS_MODAL_NO_IMP` | `0` | Set `1` to disable implicit-SVQB and force explicit SVQB every iteration. |
| `FS_MODAL_W_PROJ_MIN` | `1e-5` | Minimum relative norm threshold for $W$ projection stability before falling back to explicit SVQB. |
| `FS_MODAL_SW_MAX` | `500.0` | Maximum allowed norm bound on implicit $X$-$W$ coupling (`Sw`) before explicit SVQB fallback. |
| `FS_MODAL_PRUNE_P` | `1` | Set `0` to disable pruning of inactive/converged $P$ directions in Rayleigh-Ritz updates. |
| `FS_MODAL_DROP_CXP` | `1.0` | Threshold for dropping redundant `C_xp` coupling during fused Rayleigh-Ritz basis updates. |
| `FS_MODAL_GRAM_BLK` | `64` | Row-blocking tile size for single-pass `fused_lobpcg_gram_all`. |
| `FS_MODAL_NT_XN` | `1` | Set `0` to disable non-temporal streaming stores for updated `X`/`KX`/`MX` in `fused_rr_update_pair`. |
| `FS_MODAL_NT_PN` | `1` | Set `0` to disable non-temporal streaming stores for updated `P`/`KP`/`MP` in `fused_rr_update_pair`. |
| `FS_MODAL_NT_MIN_MB` | `48` | Minimum combined buffer footprint (MB) to enable non-temporal streaming stores in `fused_rr_update_pair`. |

### The GPU steps (`ocl/ocl_modal.cpp`): one process for many jobs, and what did not pay

- `fastsolve_ocl --serve` opens the device once for all jobs, before the first one. The OpenCL programs of the static solve are built when the first static job comes, so never for frequency jobs alone.
- Tried and left out: steps of the CPU while the driver opens (they slow the driver by more than they save), the start block on the CPU meanwhile (its upload takes what the GPU saves), settings of the AMD driver (none makes opening the queue faster, about 0.6 s).
- **Stress check of the modes on the GPU: do not repeat it as it was.** It gained about 4 ms of 26 ms a pass, and with it in the program Windows stopped twice within an hour (once recorded: stop code 0x119, the graphics scheduler; Radeon RX 6700S), the second time seconds after the program started. No proof that the kernel was the cause, but without it the same runs went through. The CPU does this check, beside the GPU: `lanes()` starts the copy of the columns and returns, the step goes on (Rayleigh-Ritz, update, K and M times the new X), and the answer is due before the next step chooses its columns. After the last step the update and the copy of X to the host run beside it.
- **Where the time of a large part goes** (`cube1m`: 1,265,625 unknowns, coarse mesh 164,616, 15 modes, 7 steps, Ryzen 6900HS and RX 6700S; one run with `FS_MODAL_PROF=1`, ms):

  | Setup | ms | Solve | ms |
  |---|---|---|---|
  | fine operator | 31 | start vectors | 116 |
  | coarse matrices | 50 | smoother | 183 |
  | coarse factor, order and numbers | 830 (numbers alone 575-610), on the CPU alone | residual, restriction, prolongation | 59 |
  | coarse start modes | 452 | coarse solves | 136 |
  | smoother | 115 | K and M | 93 |
  | wait for the GPU | 96 | Rayleigh-Ritz and update, with the last stress check | 202 |
  | | | copy of the modes | 41 |

  The check of the modes after the solve takes another 77 ms.
- **The coarse factorization, partly on the GPU.** It is 295 Gflop: 54 in 30,559 small fronts, one thread each, and 241 in the 16 largest, cut into tiles that all threads share. The CPU alone reaches about 500 Gflop/s, what these eight cores give in FP32. In a warm process the GPU now forms the large updates `C -= L21 L21^T` (kernel `c_syrk`, at most 1024 groups of 64 a launch); the CPU keeps the diagonal blocks, the panels and the parts of the children. The numbers of `cube1m` take 488 ms instead of 651 (medians of 12 warm jobs), the whole job 2.82 s instead of 3.00 (30 jobs each). The first job of a process gains nothing, its driver is not open in time.
  - A wide front is cut into a chain of fronts of 960 columns. What is left to update stays on the card, and only the columns of the next front come back.
  - Why not more: every front of the chain waits for the one before it, and its panel and its columns cross the bus.
  - Smaller parts (`free430`, `ff398`) stay on the CPU: the two extra queues alone cost them 40-90 ms a job, so these are opened only at the first large front.
  - Tried and left out: `clEnqueueReadBufferRect` (28-88 ms a read; whole slabs into mapped host memory are faster), pinned memory for all copies, buffers kept between jobs, pieces of 600, 700 and 1300 columns.
  - This was the third round in a row that gained less than 10 %, so the work on speed ends here.
- **Opening the driver holds back the first job.** It takes 0.7-0.9 s beside one busy CPU thread and 1.2-1.9 s beside 8-16. The work is in threads of the AMD driver, which then need 1.4-1.8 times the processor time. A higher priority, or loading the programs side by side, did not help.
- **Start modes of the coarse mesh, partly on the GPU.** Three solves with the coarse factor; each goes to the GPU if the factor is already there. In the first job of a process it is not, so nothing changes. Medians of warm jobs of `cube1m`, on a busy PC, so only roughly: the start modes take 454 ms instead of 521 with one of three solves on the GPU, and 423 when all three wait for the factor. Waiting is not the default, because a first job would then wait for the driver too.
  - Without the extra solve (`FS_MODAL_COARSE_MORE=0`) the start modes are 75-105 ms faster, but `cube1m` then needs 9 steps instead of 7, so it stays.
  - The products with the coarse mass matrix stay on the CPU: about 40 ms in all.
- **FP32 fails on slender parts with stretched elements, held or free.** K times a step is off by about 1e-7 of the stiffness of single elements, far above the first modes of such a part, and the stress of the shapes never settles (500 steps, 5 or 6 of 10 modes). On about 30 parts there was no loss up to `FS_MODAL_F32_HARD` = 7e8 (one small plate at 6.8e7 took 34 steps instead of 26); steps were lost from 9e8, and from 7e9 most never ended. Above the limit the GPU works in FP64: the free part of `test_free_motions_are_not_asked_for_their_stress` then takes 27 steps, as on the CPU.
- **A preload without `NLGEOM`** (static steps, `CENTRIF` too) also ends in steps on the GPU: the element kernels take the CPU's whole tangent under the load, less the spin softening, not K plus a separate K_G. With `NLGEOM` the general solver finds the modes, on the CPU. `test_prestressed_modes.py` runs on the GPU with `FASTSOLVE_EXE=<fastsolve_ocl> FASTSOLVE_ARGS="--backend ocl" FS_MODAL_OCL=1`.
- In FP64 the GPU reads the nodes of the elements as 16-bit offsets in groups of 16 elements, 20 bytes an element instead of 40. In FP32 the numbers inside the clusters have 16 bits as before.
- The host threads that sort the nodes and build the clusters follow `--threads`: half of them, at least 3 and at most 8.

## 7. Linear Fast-Path Invariant

Any deck without `*FREQUENCY` has `Model::has_frequency == false` and bypasses `solve_modal` completely, executing the exact untouched linear static pipeline (`build_model` -> `solve` -> `nodal_stress`) or general nonlinear pipeline with zero extra allocations or runtime overhead. `src/amg.cpp`, `src/pmg.cpp`, `src/tet10_kernel.h`, `src/solve.cpp`, and `ocl/*` remain completely untouched.
