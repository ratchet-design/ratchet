# `fastsolve` Additive Manufacturing (AM) Inherent-Strain & Layer-by-Layer Build Simulation

This document describes the native `fastsolve` support for metal AM distortion and residual-stress prediction: thermal and inherent (eigen)strain loading, layer-by-layer element activation (`*MODEL CHANGE`), and the offline thermal → structural workflow. Everything runs in `fastsolve` itself. CalculiX `ccx.exe` is used only as a verification and benchmark reference (the `test_*.py` `ccx` comparisons). It is never a runtime dependency.

Related documents:
- [`NONLINEAR.md`](NONLINEAR.md): the general nonlinear solver (`NonlinearProblem`, Newton driver, `NlPmg`, `NlSolidProblem`) that every AM deck runs on.
- [`THERMAL.md`](THERMAL.md): the matrix-free `C3D10` heat transfer solver that produces the temperature histories used here.

## 1. Overview & Module Map

Any deck with thermal strain, inherent strain or an element mask sets `Model::has_eigenstrain` or `Model::has_model_change`. Both flags are part of `Model::needs_general_solver()` (`src/fastsolve.hpp`), so these decks always run on the general nonlinear path (`NlSolidProblem`). The linear fast path (`amg.cpp`, `pmg.cpp`, `tet10_kernel.h`, `solve.cpp`, `ocl/*`) is untouched.

| Commit | Feature | Main files |
|---|---|---|
| `058b3122` | Thermal strain and per-element eigenstrain (`*EXPANSION`, `*TEMPERATURE`, `*INITIAL CONDITIONS, TYPE=TEMPERATURE`) | `src/deck.cpp`, `src/fastsolve.hpp`, `src/model.cpp`, `src/nl_solid.{hpp,cpp}`, `src/nonlinear.{hpp,cpp}`, `tests/nl_unit_tests.cpp`, `tests/test_eigenstrain.py` |
| `338c7337` | `*MODEL CHANGE, TYPE=ELEMENT` with a per-step element mask | `src/deck.cpp`, `src/fastsolve.hpp`, `src/model.cpp`, `src/nl_solid.{hpp,cpp}`, `src/nonlinear.{hpp,cpp}`, `tests/test_nonlinear.py` |
| `99e8ffd7` | Strain-free element birth (`*MODEL CHANGE, ADD`) for AM builds | `src/nl_solid.{hpp,cpp}`, `tests/test_am_build.py`, `tests/test_nonlinear.py` |
| `0dbb9564` | Matrix-free `C3D10` steady/transient heat transfer solver | `src/thermal.{hpp,cpp}`, `src/thermal_kernel.h`, `THERMAL.md`, `bench/bench_thermal.py`, `tests/test_thermal.py`, `tests/thermal_unit_tests.cpp` |
| `4947fac8` | Native `*INHERENT STRAIN` card and `FSEIG001` binary sidecar | `src/deck.cpp`, `src/fastsolve.hpp`, `src/model.cpp`, `src/nl_solid.cpp`, `tests/test_inherent_strain.py` |
| `01546853`, `4774bb85` (Tracks 3+5) | Standalone metal AM tool `fastsolve/am/` (slice, solve, calibrate, compensate) | `am/*.py`, `tests/test_am_tool.py` |
| `6a4180fb` (Track 6) | `--write-steps`, skip of unused nodal stress, `FSMESH01` binary mesh (`*MESH BINARY`) | `src/main.cpp`, `src/mesh_bin.{hpp,cpp}`, `src/deck.cpp`, `tests/test_fastio.py` |
| `e3fb95fb` (Track 2) | J2 `*PLASTIC` with eigenstrain and strain-free birth (small strain and `NLGEOM`), `*CLOAD`/`*DLOAD` step carryover, exact anisotropic SVK `NLGEOM` tangent | `src/nl_solid.{hpp,cpp}`, `src/model.cpp`, `src/deck.cpp`, `tests/nl_unit_tests.cpp`, `tests/test_am_physics.py` |
| `e0dfb152` | Stage 2A integration tests (`fastsolve.am` + `FSMESH01` + `--write-steps` + J2 AM builds) | `tests/test_am_staging_integration.py` |
| `633a9591`, `f5858de2`, `e73248e9` (Track 1) | 3-tier AM benchmark, compact FP32 state under eigenstrain / model change, layer-birth fast path | `bench/bench_am.py`, `src/nl_solid.{hpp,cpp}`, `src/nonlinear.{hpp,cpp}`, `src/krylov.cpp`, `tests/nl_unit_tests.cpp` |

Restrictions that apply to all eigenstrain decks (`NlSolidProblem` constructor, `src/nl_solid.cpp`):
- Thermal expansion and eigenstrain are rejected with `*HYPERELASTIC` materials. `ADD=STRAIN FREE` is rejected for hyperelastic elements (use `ADD=WITH STRAIN`).
- J2 `*PLASTIC` works with eigenstrain and strain-free birth in small-strain and `NLGEOM` steps (Track 2, §9).
- `compact_state_` (compact FP32 state, §8) is no longer turned off by `has_eig_`. It needs a SIMD build, `!has_plastic`, `!has_transform`, `n_elems > 64`, no rigid-body slaves and `nq_nodes == n_nodes`; `FS_NL_NO_COMPACT=1` turns it off. Plastic AM decks run on the per-Gauss-point state path.

## 2. Thermal Eigenstrain

### 2.1 `*EXPANSION` (inside `*MATERIAL`, `src/deck.cpp`)

| Form | Values per row | Meaning |
|---|---:|---|
| `TYPE=ISO` (default) | 1 (+ optional temperature) | `alpha`, same in xx, yy, zz |
| `TYPE=ORTHO` | 3 (+ optional temperature) | `a11, a22, a33` |
| `TYPE=ANISO` | 6 (+ optional temperature) | CalculiX order `a11, a22, a33, a12, a13, a23` |
| `ZERO=<T>` | parameter | Reference temperature `exp_zero` of the secant coefficients (default `0.0`) |

- The optional last column of each row is the temperature. Rows must have non-decreasing temperatures. The table is piecewise linear and clamped at its ends.
- `ANISO` reorder: the deck order `(11, 22, 33, 12, 13, 23)` is stored in the fastsolve order `(xx, yy, zz, xy, yz, zx)` by swapping the last two entries (`a[4] = v[5]`, `a[5] = v[4]`). CalculiX `13` (= `zx`) and `23` (= `yz`) therefore change place.
- Rejected: `*EXPANSION` outside a `*MATERIAL`, a second `*EXPANSION` in one material, `USER`, empty rows, non-finite values, and decreasing temperatures.

### 2.2 Temperatures

- **`*INITIAL CONDITIONS, TYPE=TEMPERATURE`**: rows `node_or_nset, T`. Only `TYPE=TEMPERATURE` is accepted. It sets the reference state `T0` (`Model::T_init`, Gauss-point values `Tgp0_`).
- **`*TEMPERATURE`** (inside a `*STEP`):
  - Inline rows `node_or_nset, T` with exactly 2 fields (temperature gradients are rejected).
  - `OP=NEW` clears earlier inline and file temperatures of the step.
  - `FILE=<path>` (resolved relative to the deck) reads a whole nodal field. A card with `FILE=` takes no data lines.
  - `BSTEP=<n>` (integer `>= 1`, default `1`) selects the step inside the file. `BSTEP=` without `FILE=` is rejected.
  - Rejected parameters: `AMPLITUDE=`, `USER`, `SUBMODEL`, `TIME DELAY`.
  - `*TEMPERATURE` is rejected in `*HEAT TRANSFER` and `*STEP, PERTURBATION` steps (`src/model.cpp`).

### 2.3 `read_temperature_file()` (`src/model.cpp`)

| File type | Detection | Read |
|---|---|---|
| CalculiX `.frd` | extension `.frd` (case-insensitive) | the last `NDTEMP` block whose step number equals `BSTEP`, via `read_frd()` |
| fastsolve binary | any other file | the `fastsolve --write-t` format: contiguous blocks of `n_nodes` FP64 values per thermal step, in deck `*NODE` order. Block `BSTEP - 1` is read and scattered through `m.deck_pos[k]`. |

### 2.4 `eval_eth` (`src/fastsolve.hpp`)

`MatProps::eval_alpha(T, a[6])` interpolates the `*EXPANSION` table. `MatProps::eval_eth(T, T0, eth[6])` returns the thermal strain with the same secant convention as CalculiX `materialdata_me`:

```
eth[c] = alpha(T)[c] * (T - exp_zero) - alpha(T0)[c] * (T0 - exp_zero)      c = xx, yy, zz, xy, yz, zx
```

At run time, `Tgp_start_` and `Tgp_end_` hold the Gauss-point temperatures at the start and end of a step (nodal values interpolated with the `tet4` corner shape functions, `interp_gp_temp`). `gp_eigenstrain(gid, lambda, mp, e0)` builds the total eigenstrain of one Gauss point at load factor `lambda`:

```
e0 = e_inh(lambda) + eval_eth(T(lambda), T0_gp)
e_inh(lambda) = a + lambda * (b - a)          (a = step-start, b = step-end inherent strain)
T(lambda)     = Tgp_start + lambda * (Tgp_end - Tgp_start)
```

Residual scale: a self-equilibrated free expansion has no external load, so `force_ref_norm()` adds the nodal force norm of `C : e0` at step end, and its change over the step, to the Newton force reference.

## 3. `*INHERENT STRAIN` Card (fastsolve extension)

`*INHERENT STRAIN` is a fastsolve keyword (CalculiX has no equivalent). It gives per-element eigenstrain targets for a step. It is allowed only inside a `*STEP` and is rejected in `*HEAT TRANSFER` and `*STEP, PERTURBATION` steps.

```
*INHERENT STRAIN [, OP=MOD|NEW] [, RAMP=YES|NO] [, FILE=<path> [, STEP=<n>]]
elem_or_elset, e                                  (1 value: isotropic, exx = eyy = ezz = e, shear 0)
elem_or_elset, exx, eyy, ezz                      (3 values: diagonal, shear 0)
elem_or_elset, exx, eyy, ezz, exy, eyz, ezx       (6 values: full tensor, tensor shear)
```

| Parameter | Values | Effect |
|---|---|---|
| `OP=` | `MOD` (default) | Later rows and cards add to or replace targets per element. Elements not listed keep their current target. |
| | `NEW` | Drops earlier `*INHERENT STRAIN` cards of the same step and sets every element not listed to zero (`elem_eigen_reset`). With `RAMP=NO` the reset is applied at step start; with `RAMP=YES` it ramps over the step. |
| `RAMP=` | `YES` (default) | The target ramps linearly from the step-start value to the new value with the load factor. |
| | `NO` | The target applies at once at step start (`eig_start_ = eig_end_` for those elements). |
| `FILE=` | path | Reads a `FSEIG001` sidecar (§4), resolved relative to the deck. A card with `FILE=` takes no data lines. |
| `STEP=` | integer `>= 1` | Step inside the file. Needs `FILE=`. Omitted: step 1 of a one-step file, else the current structural step number (1-based, counting only steps that are neither `*HEAT TRANSFER` nor `PERTURBATION`). |

Any other parameter is rejected. Each data row needs an element or elset and exactly 1, 3 or 6 finite values.

Precedence and hold (`src/model.cpp`, `NlSolidProblem::begin_step`): inside a step, later rows and cards win per element (one entry per element, so a later `RAMP=` also replaces an earlier one). Entries are sorted by solver element index into `StepData::elem_eigen`. A step-end target holds into later steps until a later card changes it or `OP=NEW` clears it.

### 3.1 Shear Convention

The 6 components are always in **fastsolve order with tensor shear**:

```
[exx, eyy, ezz, exy, eyz, ezx]      exy = e_12, eyz = e_23, ezx = e_31  (tensor components e_ij)
```

- Tensor shear `e_ij` is half the engineering shear: `gamma_ij = 2 * e_ij`. Write `exy`, not `gamma_xy`.
- The order is not the CalculiX `*EXPANSION, TYPE=ANISO` order `(11, 22, 33, 12, 13, 23)`: the last two entries are swapped (`yz` before `zx`).
- `FSEIG001` records use the same order and convention.

## 4. `FSEIG001` Binary Sidecar (`read_fseig()`, `src/model.cpp`)

All integers and floats are little-endian. Offsets in bytes.

| Offset | Size | Field | Validation |
|---:|---:|---|---|
| `0` | 8 | `char magic[8] = "FSEIG001"` | exact match, else "bad magic" |
| `8` | 4 | `uint32 n_steps` | `>= 1` |
| `12` | 4 | `uint32 flags` | must be `0` (FP64 values, tensor shear `xx yy zz xy yz zx`) |
| `16` | `16 * n_steps` | step table: `n_steps x {uint64 record_offset; uint64 record_count}` | offset and count are in **records**, from the start of the record array; each step needs `offset <= total` and `count <= total - offset` |
| `16 + 16 * n_steps` | `56 * total` | records `{int64 deck_eid; double e[6]}` (56 bytes each) up to end of file | `(file_size - table_end) % 56 == 0`; every `e[c]` finite; `deck_eid` must be a deck element (`find_elem()`) |

Other checks: files shorter than 16 bytes, a step table past end of file, and a `STEP=` (or automatic step) outside `1..n_steps` are rejected with a message that names the file. Steps of one file may share or overlap record ranges.

## 5. Constitutive Treatment of Eigenstrain

### 5.1 Small Strain (additive)

```
eps_mech = eps - e0,     sigma = C : (eps - e0)
```

The strain-free birth offset `s0` (§6.3) is taken off the stress directly: `S[k] -= s0[k]`.

### 5.2 `NLGEOM` (multiplicative split, `eigen_svk_stress()`, `src/nl_solid.cpp`)

```
F   = Fe * Fth,      Fth = I + e0       (symmetric; det(Fth) > 1e-12 and finite, else the residual fails)
Fe  = F * Fth^-1
Se  = S_svk(Fe)                          (St. Venant-Kirchhoff of the elastic part)
S   = det(Fth) * Fth^-1 * (Se - s0) * Fth^-1
```

For isotropic `e0 = eth * I` this is CalculiX's `(1 + eth) S_svk(F / (1 + eth))`. `s0` is the strain-free birth offset (null when the element has none). The unoffset `Se` can be returned (`se`), which is how `capture_birth_offsets()` records `s0`. The C++ unit test `test_eigenstrain_hook()` (`tests/nl_unit_tests.cpp`) checks `elem_eigen` against an equivalent `*EXPANSION, TYPE=ANISO` in small strain and `NLGEOM`.

## 6. `*MODEL CHANGE, TYPE=ELEMENT` & Strain-Free Birth

### 6.1 Card (`src/deck.cpp`)

```
*MODEL CHANGE, TYPE=ELEMENT, REMOVE
*MODEL CHANGE, TYPE=ELEMENT, ADD                  (= ADD=STRAIN FREE, the CalculiX default)
*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE
*MODEL CHANGE, TYPE=ELEMENT, ADD=WITH STRAIN
elem_or_elset [, elem_or_elset ...]
```

- `*MODEL CHANGE` and `*MODELCHANGE` are both accepted. Blanks in parameters are ignored and matching is case-insensitive (as in CalculiX). Allowed in any step, the first one included.
- Needs `TYPE=ELEMENT`. `TYPE=CONTACT PAIR` and `MECH STRAIN TO RESIDUAL` are rejected.
- Exactly one of `ADD` and `REMOVE`. The data lines must list at least one element or elset.
- `ADD=STRAIN FREE` (or plain `ADD`) needs `*STEP, NLGEOM`. Small-strain steps must use `ADD=WITH STRAIN`.

### 6.2 Element Mask & Dead Nodes (`src/model.cpp`)

- `Model::has_model_change` is set. A running `active` mask is kept across steps. Each step with an inactive element stores it in `StepData::elem_active` (empty means all active), plus `added_strain_free` and `added_with_strain`.
- Validation: an element listed twice in one step, `REMOVE` of a removed element and `ADD` of an active element are rejected (CalculiX would flip them back). Removing an element with a `*CONTACT PAIR` face is rejected. A node of a `*TIE` or `*CONTACT PAIR` surface that only removed elements use is rejected.
- Dead nodes: a node that only removed elements use (and that is not fixed, not on a spring, rigid body or slave) gets its free DOFs added to `StepData::hold`. Held DOFs act as fixed DOFs that keep the displacement of the previous step end, like CalculiX `mastruct.c` / `resultsini.c`. `*CLOAD`s on them are dropped.
- `NlSolidProblem::apply_element_mask(step_idx)` rebuilds the thread element lists `el_in_` / `el_bd_` from `el_in_all_` / `el_bd_all_`, calls `build_simd_layout()` and bumps `active_ver_` when the mask changes. The re-activation hook `on_elements_added()` runs once per step (`hook_step_done_`).

### 6.3 Strain-Free Birth (stress offset)

fastsolve stores a **birth stress offset** per Gauss point, not a displacement offset:

| Member | Size | Role |
|---|---|---|
| `sf_s0_` | `24 * n_elems` (6 components x 4 Gauss points) | `S_svk(Fe)` of the element at its birth, subtracted afterwards |
| `sf_on_` | `n_elems` | `1` once the element's offset is captured |
| `sf_pending_` | list | elements added strain-free in the current step, offset not yet captured |

1. Constructor: any `added_strain_free` element sets `has_sf_ = true` and `has_eig_ = true` (birth runs on the eigenstrain path). `ADD=STRAIN FREE` on a hyperelastic element is rejected (use `ADD=WITH STRAIN`). J2 plastic elements store the birth offset as a mechanical strain before the return mapping (`sf_eps0_`, `sf_D0_`, 24 values per element) instead of `sf_s0_` (§9).
2. `on_elements_added()` runs for `ADD=STRAIN FREE` only: it sets `sf_on_[e] = 0` and pushes `e` to `sf_pending_`. `ADD=WITH STRAIN` needs nothing (the stress follows from the total displacement; an earlier birth offset and plastic state stay, as in CalculiX).
3. `capture_birth_offsets(lambda)` runs at the first residual of a non-perturbation step, after the step temperatures are set. It builds `F` from the previous step-end displacement `q_prev_step_end_` and `e0 = gp_eigenstrain(..., lambda, ...)`, stores `S_svk(Fe)` in `sf_s0_[24*e + 6*g]`, sets `sf_on_[e] = 1` and clears `sf_pending_`. The element so starts stress-free in the position its nodes have, also where a node was never active. This matches CalculiX, which takes `prestr` in the step's first `results()` call.

## 7. Thermal Solver Integration (`0dbb9564`)

The thermal solver is documented in [`THERMAL.md`](THERMAL.md). Decks with a `*HEAT TRANSFER` step set `Model::is_thermal` and run in `solve_thermal()`. Mixing `*STATIC` and `*HEAT TRANSFER` steps in one deck is rejected, so the AM coupling is **decoupled and offline**:

1. Thermal deck (`*HEAT TRANSFER`, steady or transient) → `fastsolve thermal.inp --write-t T.bin` (FP64 temperatures per thermal step, deck `*NODE` order). A CalculiX `.frd` with `NDTEMP` blocks works as well.
2. Structural deck (same nodes) → `*INITIAL CONDITIONS, TYPE=TEMPERATURE` for `T0`, then per step `*TEMPERATURE, FILE=T.bin, BSTEP=<k>`, with `*EXPANSION` in the materials and optional `*MODEL CHANGE` / `*INHERENT STRAIN`.

`test_eigenstrain.py::test_heat_transfer_drives_thermal_strain` covers this chain end to end.

## 8. Compact-State Fast Path & 3-Tier AM Benchmark Ladder

### 8.1 Compact FP32 State under Eigenstrain and Model Change

- `compact_state_` now stays on for eigenstrain, strain-free birth and element-mask decks. Eligibility (`NlSolidProblem` constructor, `src/nl_solid.cpp`): `FS_NL_HAVE_SIMD` build, `!has_plastic`, `!has_transform`, `n_elems > 64`, no rigid-body slaves, `nq_nodes == n_nodes`. `FS_NL_NO_COMPACT=1` forces the per-Gauss-point reference path.
- Design: FP32 inner tangent and smoother state (`st8`, 1-GP `st8_sm`), FP64 outer residual. The residual, with its eigenstrain `e0` and birth offset `s0`, is always exact FP64; only the Krylov tangent and the V-cycle run in FP32.
- Anisotropic eigenstrain on the compact path uses a scalar fit of the eigenstrain tangent (a quasi-Newton tangent with an exact residual; results match the reference, §11 caveat 2). The non-compact path keeps the exact 6-component tangent (§9).
- Stress is streamed per step: `--write-u`-only runs skip `nodal_stress()` (Track 6, §10.2).

### 8.2 Layer-Birth Fast Path & Krylov Tuning

- Elastic eigenstrain steps are a near-linear Newton map, so the lagged AMG ages slowly: with no `FS_NL_REFRESH_EVERY` set, `refresh_every` is raised to at least `24` (`problem.is_elastic_eigenstrain()`, `src/nonlinear.cpp`).
- New tuning knobs: `FS_NL_W1_FAC` (`1.50`, smoother weight factor, clamped `0.5..1.95`), `FS_NL_ETOL_FAC` (`1.0`), `FS_NL_FULL_IT0` (`1`), `FS_NL_FULL_IT0_FAC` (`1e4`). See [`NONLINEAR.md`](NONLINEAR.md) §7.

### 8.3 `bench/bench_am.py`

- Geometry: a stepped L-cantilever overhang on a clamped baseplate, built layer by layer (strain-free birth with `*MODEL CHANGE, ADD`, then the layer's isotropic inherent strain), then the baseplate cut-off (`REMOVE` + 3-2-1 support). Mesh: alternating-parity 5-tet-per-hex `C3D10` on a boolean hex mask. Ti-6Al-4V (`E = 110000`, `nu = 0.3`), inherent strain `-3e-3` / `-2e-3` on odd / even layers.
- Two decks per tier, cached in `fastsolve/build/am_bench_decks/<tier>/`: `native.inp` + `build.fseig` (`*INHERENT STRAIN, FILE=`, `FSEIG001`) and `ccx.inp` (`*EXPANSION, ZERO=-1` + `*TEMPERATURE`, the companion deck for `ccx.exe`).
- `AM_SCORE` = geomean over the executed tiers of `t_wall` (ms), `t_wall = t_read + t_setup + t_solve + t_stress` (`t_write` left out).
- Accuracy gates: `vs_ref` against the saved reference (`--save-ref` / `--check-ref`, `fastsolve/build/am_bench_decks/ref_baseline.json`), `vs_ccx` against `ccx.exe` (gate `2e-5` on displacement and von Mises).
- Flags: `--tiers`, `--threads`, `--tol`, `--tols`, `--ccx` / `--no-ccx`, `--rerun-ccx`, `--ccx-threads`, `--ccx-timeout`, `--ccx-max-rss-gb`, `--save-ref`, `--check-ref`, `--ref`, `--trace`, `--out-json`, `--no-lock`. Env: `BENCH_CCX` / `FASTSOLVE_CCX` (reference `ccx.exe`), `FASTSOLVE_LOCK` (shared heavy-run lock file).

### 8.4 Results at `e2a5fb28` (`bench_am.py --check-ref`, 8 threads)

| Tier | DOF / layers / steps | `--tol` | `t_wall` (ms) | RSS (MB) | Newton / Krylov | `vs_ref` u / vm | `vs_ccx` u / vm |
|---|---|---|---:|---:|---:|---|---|
| `tier1` | 125k / 20 / 40 | `1e-8` | 1411 | 260 | 63 / 565 | `2.98e-8` / `7.26e-8` PASS | `2.57e-5` / `4.33e-5` (over the `2e-5` gate, §11) |
| | | `1e-5` | 953 | 241 | 42 / 297 | PASS | PASS |
| | | `1e-4` | 848 | 241 | 42 / 239 | PASS | PASS |
| `tier2` | 585k / 50 / 100 | `1e-8` | 19349 | 1659 | 153 / 1419 | `4.97e-8` / `1.30e-7` PASS | no run (ccx > 300 s) |
| | | `1e-5` | 11417 | 1608 | 102 / 730 | PASS | no run |
| | | `1e-4` | 10773 | 1608 | 102 / 597 | PASS | no run |
| `tier3` | 62.6k / 80 / 160 | `1e-8` | 1922 | 273 | 206 / 1759 | `1.68e-6` / `1.40e-7` PASS | `8.92e-6` / `8.85e-6` PASS |
| | | `1e-5` | 1365 | 274 | 170 / 1002 | PASS | PASS |
| | | `1e-4` | 1284 | 274 | 168 / 831 | PASS | PASS |

| `--tol` | `AM_SCORE` (ms) |
|---|---:|
| `1e-8` | **3744.5** |
| `1e-5` | **2458.0** |
| `1e-4` | **2271.5** |

- Speedup against `ccx.exe` on the tiers it runs: 67x-150x. All `vs_ref` checks pass.
- The nonlinear suite is unchanged by the AM work: `bench_nl.py --threads 8` gives `NL_SCORE = 65.9 ms` at `e2a5fb28`.

## 9. AM Physics Extensions

- **J2 `*PLASTIC` with eigenstrain and strain-free birth**, in small strain and `NLGEOM`. Plastic birth offsets are stored as the mechanical strain before the return mapping (`sf_eps0_`, `sf_D0_`). Verified against `ccx.exe` to `<= 3e-6`.
- **`*CLOAD` / `*DLOAD` step carryover** with `OP=MOD` (default, loads of earlier steps carry on) and `OP=NEW` (earlier loads dropped). Any other `OP=` is rejected (`src/deck.cpp`).
- **Exact 6-component anisotropic SVK `NLGEOM` tangent** for full-tensor eigenstrain (`eig_svk_` cache, non-compact path). FD tangent error `~3e-11..4e-11` after the Track 1+2 diagonal-shortcut fix.
- **Per-step stress snapshots**: `step_gp_cauchy_` keeps the Gauss-point Cauchy stress of each step, so multi-step stress recovery (`--write-vm` over several steps, `--write-steps`) is exact for plastic decks.
- Tests: `tests/test_am_physics.py` 10/10; new C++ unit tests in `tests/nl_unit_tests.cpp` include `test_fd_tangent_eig_svk_nlgeom`, `test_fd_tangent_j2_eig_birth`, `test_eig_free_expansion_and_objectivity` and `test_am_strain_free_history`.

## 10. Metal AM Vertical Tool & Fast I/O

### 10.1 `fastsolve/am/` (Tracks 3+5: `01546853`, `4774bb85`)

Pure numpy + scipy package; it drives the `fastsolve` executable (env `FASTSOLVE_EXE`, else relative discovery, `am/runner.py`).

CLI: `python -m fastsolve.am <command> ...` (`am/cli.py`).

| Command | Purpose | Main flags |
|---|---|---|
| common | STL in, build setup | `stl`, `--voxel-size`, `--layer-thickness` \| `--n-layers`, `--no-supports`, `--overhang-angle`, `--base-layers`, `--base-height`, `--out-dir`, `--steps-per-layer {1,2}`, `--material`, `--strain`, `--scan-rotation`, `--support-stiffness`, `--threads`, `--tol`, `--exe` |
| `slice` | Mesh and write the deck | `--binary-mesh` (writes `mesh.fsmesh` + `*MESH BINARY`) |
| `solve` | Slice, run, export | `--no-cutoff`, `--vtk`, `--json`, `--binary-mesh`, `--no-vm`, `--write-steps` |
| `calibrate` | Inherent strains from cantilever coupon deflections | `--mode {isotropic,in_plane_isotropic,orthotropic}`, `--measured-x`, `--measured-y`, `--x0`, `--method {linear_basis,least_squares}`, coupon spec, `--out-json` |
| `compensate` | Pre-warped STL by fixed-point iteration | `--out-stl`, `--max-iters`, `--alpha`, `--tol-max-err`, `--json` |

- Material presets (`MATERIALS`): `Ti6Al4V`, `IN718`, `SS316L`, `AlSi10Mg`.
- Meshing: layer-aligned voxel / hex-split `C3D10`, automatic baseplate, optional homogenized supports under overhangs steeper than `--overhang-angle`. One step per layer by default (`--steps-per-layer 1`).
- Python API (`am/__init__.py`):
  - STL: `STLMesh`, `read_stl`, `write_stl`, `make_box_stl`, `make_l_bracket_stl`, `make_cantilever_stl`, `make_sloped_wall_stl`, `is_watertight`.
  - Mesher: `AMMesh`, `voxelize`, `voxelize_and_mesh`, `mesh_from_voxels`, `verify_positive_jacobians`, `select_321_nodes`, `grid_of`.
  - Deck and binary I/O: `MaterialPreset`, `MATERIALS`, `get_material`, `write_fseig`, `rotate_strain_xy`, `generate_am_deck`, `DeckInfo`, `resolve_layer_strains`, `write_fsmesh`, `read_fsmesh`.
  - Runner and export: `AMResult`, `find_fastsolve_exe`, `run_fastsolve_am`, `export_vtk`, `export_summary_json`, `default_threads`.
  - Calibration: `CantileverSpec`, `build_cantilever_mesh`, `extract_cantilever_profile`, `CalibrationResult`, `calibrate_inherent_strain`, `simulate_cantilever_profile`.
  - Compensation: `interpolate_displacement_to_stl`, `CompensationResult`, `compensate_stl`.
- Measured: vectorized prep 11.5x faster; linear-basis calibration 6.24x faster (rel. error `2e-12..8e-12`); L-bracket pre-warp compensation removes 99.99% of the distortion on the fixed lattice and 87.25% on a fresh-grid round trip.
- Tests: `tests/test_am_tool.py` 23/23.

### 10.2 Fast I/O

- **`--write-steps <spec>`**: the load steps that `--write-u` / `--write-vm` / `--write-t` / `--write-hfl` hold, in step order (default `all`): `all`, `last`, `last2`, a 1-based step `k` or range `a-b`, or a comma list (`1,3,5-8,last`).
- **Unused nodal stress is skipped**: `nodal_stress()` runs only for steps that need it (`--write-vm`, `--frd` / `--ref-u`, the summary). A `--write-u`-only run recovers no stress. `src/main.cpp` replays `begin_step` up to `last_stress_step`, so eigenstrain carryover stays exact for the selected steps.
- **`*MESH BINARY, FILE=<mesh.fsmesh>`** (`FSMESH01`, `src/mesh_bin.{hpp,cpp}`), little-endian:

| Part | Layout |
|---|---|
| Header (40 B, `<8sIIQQII`) | `magic "FSMESH01"`, `uint32 version = 1`, `uint32 flags = 0`, `uint64 n_nodes`, `uint64 n_elems`, `uint32 n_nsets`, `uint32 n_elsets` |
| Nodes | `int64 node_ids[n_nodes]`, `double xyz[3 * n_nodes]` |
| Elements | `int64 elem_ids[n_elems]`, `int64 conn[10 * n_elems]` (`C3D10`) |
| Sets | `n_nsets` then `n_elsets` records `{uint32 name_len; uint64 count; char name[name_len]; int64 ids[count]}` |

  `am.write_fsmesh` writes the compact layout by default, `flags = 7`: no node or element id arrays (ids are 1..N and 1..E), `int32` connectivity and `int32` set ids. `compact=False` gives the full layout in the table.

- Measured: output 16x smaller, `t_read` 3.1x faster, `t_write` 18x faster.
- Tests: `tests/test_fastio.py` 51/51; `tests/test_am_staging_integration.py` 3/3 (`fastsolve.am` + `FSMESH01` + `--write-steps` + J2 AM builds, `e0dfb152`).

## 11. Known caveats

1. `tier1` `vs_ccx` at `--tol 1e-8` is `2.57e-5` (u) against the `2e-5` gate. `vs_ref` passes at `2.98e-8`.
2. The compact FP32 tangent uses a scalar fit for anisotropic eigenstrain: a quasi-Newton tangent with an exact residual, matching the reference. The non-compact path has the exact 6-component tangent (`~3e-11` FD error).
3. Plastic birth strains (`sf_eps0_` / `sf_D0_`) are not archived when an element is reborn (non-compact path only). This is benign for stress output, because plastic `compute_nodal_stress` uses `step_gp_cauchy_[s]`.
4. Open in `am/`:
   - `am/runner.py`: with `write_steps="last2"`, `u_as_built` / `vm_as_built` index the cut-off step (`1`) instead of the as-built step (`0`).
   - `generate_am_deck(nlgeom=False)` emits `ADD=WITH STRAIN` even for `*PLASTIC` materials.

## 12. Plastic workflow and real parts

### 12.2 Plastic cut-off on the compact path: removal-release fallback

- Symptom after the merge: four plastic AM tests (`test_plastic_single_step_matches_two_step[nlgeom]`, `test_elastic_vs_plastic_build[SS316L-strain0]`, `test_screen_then_verify_compensation`, `test_cli_plastic_smoke`) failed in the cut-off step (`REMOVE BASE, SUPPORTS` + `*BOUNDARY, OP=NEW` 3-2-1): `nonlinear step 7: did not converge (dt=0.000008 < dt_min=0.000010, cutbacks=17, ...)`.
- Cause: a removal step releases the removed elements' internal force at once, independent of the load factor. Every cutback therefore replays the identical release and fails the same way. The cut-off was marginal even before Track 1 (52 Newton iterations with line searches on the pre-Track 1 binary); Track 1's `nl_solid` changes tipped it over. A file-level bisect (pre-Track 1 `nl_solid.*` with the new `nonlinear.*` converges; the new `nl_solid.*` fails) located it in `nl_solid`.
- Fix (general, any `*MODEL CHANGE, REMOVE` step): `NlSolidProblem::capture_removal_release()` stores the removed elements' internal force at the step start (`rel_q_`, from committed Gauss-point states, or recomputed from `q_prev_step_end_` for the compact state). The default stays the instant release, as in CalculiX. If the first increment of the removal step is cut back before any increment of it has converged, the new `NonlinearProblem::on_increment_cutback()` hook switches on `rel_ramp_on_`, and the retry ramps the release out as `-(1 - lambda) * rel_q_` in `f_ext`. At `lambda = 1` the step is the plain removal.
- Result on the failing deck: `rc 0`, Newton `[4, 5, 5, 5, 5, 5, 22]` over the 7 steps, `t_solve 0.66 s`. The ccx model-change references (`test_ccx_model_change_cut_off_and_add_with_strain[plastic_small_strain / plastic_nlgeom]`) are unchanged, because they never cut back. An always-on ramp failed them (`u_err_rel 9.83e-4 > 5e-4`).

### 12.3 Half-voxel datum shift in the auto grid

- Symptom (Wave 3B): `housing/medium` fresh-grid reduction 11.8 % (fresh max error `0.304 mm` against `0.0317 mm` compensated).
- Cause: `voxelize()` with `grid=None` took `ceil(l / dx)` cells centred on the bounding box. For an extent that is not a multiple of the voxel size, the grid overhung the part by up to half a voxel on each side. The compensated STL, re-voxelized on its own fresh grid, then sat on a grid shifted relative to the target's.
- Fix: the cell count is `round(l / dx)` (at least 1), centred the same way, so the grid datum follows the part.
- `housing/medium` fresh-grid reduction: **11.8 % -> 87.3 %** (fresh max `0.3042 -> 0.0437 mm`). Same build and solver; only the mesher changed (old mesher run via the `HEAD~1` source).
- `ci` tier fresh-grid reductions: bracket 88.8 %, housing 85.5 %, manifold 95.2 % (floor 75 %).

### 12.4 Real-part benchmarks: compact FP32 fast path before / after

`bench_am_realparts.py`, 8 threads, at `a7da7d4b`. "Before" = `FS_NL_NO_COMPACT=1` (per-Gauss-point state, the pre-Track 1 state path); "after" = default (Track 1 compact FP32). Solve = the bench's `solve` column (fastsolve time of the first distortion solve); total = whole pipeline (mesh, deck, all solves, compensation iterations, fresh-grid verify).

| Part / tier | DOF | Solve before (s) | Solve after (s) | Speedup | Total before (s) | Total after (s) | Solver peak before (MB) | Solver peak after (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bracket/medium` | 179,607 | 14.99 | 4.05 | 3.7x | 60.9 | 17.2 | 428 | 333 |
| `housing/medium` | 178,335 | 16.59 | 6.15 | 2.7x | 65.2 | 22.4 | 418 | 331 |
| `manifold/medium` | 182,001 | 18.46 | 5.49 | 3.4x | 73.8 | 23.6 | 428 | 334 |
| `bracket/large` | 811,161 | 161.70 | 57.44 | 2.8x | 529.3 | 163.8 | 2816 | 1971 |

- Wave 3B reported `bracket/large` at 151.8 s solve and 3.93 GB peak RSS before the compact state path.
- Fidelity agrees between before and after: compensated reductions within 0.1 % (after: medium 99.4 / 90.8 / 89.6 %, `bracket/large` 91.0 %), fresh-grid reductions identical (medium 97.1 / 87.3 / 92.5 %, `bracket/large` 90.8 %).
- `manifold` cavity check: 0 part voxels inside the cavity and 0 part tet centroids in the core at every tier.

### 12.5 Verification at `a7da7d4b`

- `fastsolve_thermal_tests`: 0 failures. `fastsolve_nl_tests`: 35/35 `[PASS]` ("ALL NONLINEAR UNIT TESTS PASSED").
- `pytest fastsolve/tests`: **211/211** passed (77.8 s): `test_am_build.py` 3, `test_am_physics.py` 10, `test_am_plastic_workflow.py` 15, `test_am_realparts.py` 25, `test_am_staging_integration.py` 3, `test_am_tool.py` 23, `test_cli.py` 12, `test_eigenstrain.py` 7, `test_fastio.py` 51, `test_inherent_strain.py` 11, `test_nonlinear.py` 34, `test_thermal.py` 17.
- `bench_am_realparts.py`: `ci`, `medium` (3 parts) and `large` (bracket) all `rc 0`, `post ok` on every part.
- `bench_am.py --check-ref`: `AM_SCORE = 3590.4 / 2409.5 / 2276.3 ms` at `--tol 1e-8 / 1e-5 / 1e-4` (was 3744.5 / 2458.0 / 2271.5 ms at `e2a5fb28`). Every `vs_ref` passes; the only gate miss is the pre-existing `tier1` `vs_ccx` `2.57e-5` (§11 item 1), so the script still exits 2.
- `bench_nl.py --threads 8 --check-ref`: `NL_SCORE = 67.8 ms` (65.9 ms at `e2a5fb28`), `rc 0`.

### 12.6 Open Items

1. `tier1` `vs_ccx` `2.57e-5` against the `2e-5` gate (unchanged, §11 item 1).
2. One `bench_am` run of four showed a single-step `tier3` `vs_ref` von Mises spike at `--tol 1e-8` (`6.20e-4` at step 156; final step `1.40e-7`). Three reruns at the same build gave `1.40e-7` worst, with identical Newton / Krylov counts. Not reproduced; a thread race or the host's non-ECC DRAM (§11 item 6) are both possible.

## 13. M3: Warm Batch Mode & Plastic Multi-Step Newton

### 13.1 `fastsolve --batch`

- `fastsolve --batch` reads one job per stdin line (tab-separated CLI arguments; an optional leading `--cwd<TAB>dir`; `quit` ends) and prints `@@FSBATCH rc=<rc> t=<s>` after each job.
- The process keeps the parsed deck, the `Model` and the NL coarse hierarchy warm. A job reuses them when the deck text and every input file it read (`*INCLUDE`, `*MESH BINARY`, temperature and `FSEIG001` files, hashed with FNV-1a) are unchanged; a changed sidecar rebuilds the model from the cached deck. The JSON summary gets a `batch` field, e.g. `deck=hit model=rebuilt coarse=hit`.
- Python: `fastsolve.am.FastsolveBatch` / `open_batch()` (`FS_AM_BATCH=0` turns it off), and `run_fastsolve_am(..., batch=)`. `calibrate_inherent_strain` (each coupon) and `compensate` run their solves through one batch process. Results are bit-identical to separate runs (`test_batch_matches_separate_runs`).

### 13.2 Plastic multi-step Newton (`src/nonlinear.cpp`)

- Breakpoint sliver: the one-step-per-layer deck's `BIRTH_BP` increment (`dt <= 1e-6 t_end`, zero load) is accepted at `it = 0` with the increment tolerance, instead of one Krylov solve and a preconditioner refresh per layer.
- Stall cutback: a damped Newton iteration (`it >= 5`, line-search `alpha < 1`, residual down less than 2x over 3 iterations) on an increment whose cutback switches to the removal-release ramp (§12.2, `NonlinearProblem::cutback_has_fallback()`) cuts back at once instead of crawling on to `max_newton`. The one-step and two-step plastic decks then take the same ramp path at the cut-off (`test_plastic_single_step_matches_two_step`).

### 13.3 Before / after (base `5b7fb923`, 8 threads)

| Run | Before | After |
|---|---|---|
| `calibrate` (6 solves, elastic) | 0.837 s | 0.785 s |
| `calibrate` (6 solves, plastic) | 1.653 s | 1.333 s |
| `compensate` (3 iterations) | 13.96 s | 9.96 s |
| `compensate` + plastic verify | 51.56 s | 30.46 s |
| plastic verify alone (173k DOF, 27 steps) | 36.72 s | 20.36 s |
| plastic verify Newton / Krylov | 153 / 1639 | 123 / 1088 |

- The batch process saves about 15-18 % on `calibrate` (same mesh). On `compensate` the mesh changes every iteration, so only the process start-up is saved (about 1 %).
- `bench_am` and `bench_nl` decks do not use breakpoint slivers or removal-release cutbacks: their Newton and Krylov counts are unchanged (tier1/2/3: 63/565, 153/1419, 206/1759). The wall-time differences between runs are host load: `AM_SCORE` 5092 (before, loaded host) / 3759 ms (after), `NL_SCORE` 93.5 / 68.0 ms, `NL_SCORE[extended]` 213.2 / 178.0 ms.

### 13.4 Verification

- `fastsolve_nl_tests`: all passed. `fastsolve_thermal_tests`: 0 failures. `pytest fastsolve/tests`: **213/213** passed.
- `bench_am.py --check-ref`: every `vs_ref` passes; the only gate miss is still `tier1` `vs_ccx` `2.57e-5` (§12.6 item 1).

### 13.5 Open Items

1. Born plastic points (strain-free births under `NLGEOM`) still force the whole model onto the scalar per-point tangent (`exact_scalar_tangent()`). The exact tangent is `dP = Q dP_nb(Q^T dF) + (I - Q Q^T) dF S` with `Q = F N`, and `Q` is not orthogonal (`Q Q^T = I + O(D0)`). A Q-rotated SIMD state is exact only to `O(|D0|)`: it fails the exact-tangent FD unit test and changed the plastic increment path. An exact SIMD form needs the `Q^T` / `Q` pre- and post-multiply and the `(I - Q Q^T) dF S` term inside `fs_nl_pl_apply_b4` and its FP32 variant. Krylov time per iteration did not change with the rotated state (12.2 vs 12.9 ms), so the gain is about 2 s of the 20 s plastic verify.
2. §12.6 items 1-2 are unchanged.

## 14. MCP Tool Layer

Four tools that wrap the native AM pipeline for an MCP server. Each one takes JSON-typed arguments (file paths, numbers, lists, bools; type hints with `Literal` enums for `material`, `mode`, `method`), checks them, writes its outputs to `out_dir` and returns a JSON-serializable dict. Bad input or a failed solve raises `AMToolError` (a `ValueError`) with a one-line reason. The fastsolve message is kept when a solve fails.

| Tool | Inputs (required) | Writes | Returns (main keys) |
|---|---|---|---|
| `am_slice` | `stl_path`, `out_dir` | `job.inp`, `build.fseig`, `mesh.fsmesh`, `slice.json` | `n_dof`, `n_nodes`, `n_layers`, `part_voxels`, `support_elems`, deck paths, `warnings` |
| `am_calibrate` | `measured_x_path` (.csv `s,uz` or .json), `out_dir` | `calibration.json` (with predicted profiles) | `strain_tensor`, `params`, `rms_error`, `max_error`, `success`, `calibration_json` |
| `am_solve` | `stl_path`, `out_dir` | `am_summary.json`, `part.vtk` | `max_disp_as_built_mm`, `max_disp_cutoff_mm`, `max_vm_as_built_mpa`, `max_vm_cutoff_mpa`, `n_dof`, paths |
| `am_compensate` | `stl_path`, `out_stl_path`, `out_dir` | compensated STL, `predicted.stl`, `compensation.json` | `initial_max_error`, `final_max_error`, `error_reduction_pct`, `history`, `n_solves`, paths |

`inherent_strain` (solve, compensate) accepts `None` (the material preset), a number (isotropic), 3 or 6 strains `[exx, eyy, ezz(, exy, eyz, ezx)]`, or the path of a `calibration.json` from `am_calibrate`, so the tools chain through files. `|strain| > 0.1` is rejected as a units mistake. `plastic_curve` accepts `"sy:ep,sy:ep"` text or a list of `[sy, ep]` pairs. A calibration that does not converge comes back with `success: false`; it is not raised. An STL that is not watertight gives a warning in `warnings`, not an error.

Tests: `fastsolve/tests/test_am_mcp_tools.py` (27). Of these, 26 are argument and output checks that do not need the solver. One end-to-end test chains calibrate (synthetic coupon, truth `-0.003`), slice, solve and compensate (`max_iters=2`) on the Wave 3B aerospace bracket at the ci tier (`voxel_size 4.5`, `n_layers 9`, 10k-40k DOF) in about 2.5 s. It skips when no fastsolve binary is found.

### 14.1 Wiring into an MCP server

The module does not import the MCP SDK. `register_tools(server, prefix="")` adds the four tools to any server with a FastMCP-style `.tool(name=..., description=...)` decorator (`mcp.server.fastmcp.FastMCP` or `mcp.server.mcpserver.MCPServer`); the description is the tool's docstring. A standalone stdio server: `python -m fastsolve.am.mcp_tools` (needs `pip install mcp`; set `FASTSOLVE_EXE`).

Ratchet's own MCP server does not offer these tools: its test pins the exact set (`TOOLS` in the app's `tests/test_mcp.py`), and the app runs in its own pixi environment. To add them:

1. In the app's `mcp_server.py`, after `mcp = MCPServer("ratchet", instructions=WORKFLOW)`, put the repo root on `sys.path` and call `from fastsolve.am.mcp_tools import register_tools; register_tools(mcp)`. The app env needs numpy and scipy, and `FASTSOLVE_EXE` or `<repo>/fastsolve/build/fastsolve.exe`.
2. Add `am_slice`, `am_calibrate`, `am_solve`, `am_compensate` to `TOOLS` in `tests/test_mcp.py`.
3. Map `AMToolError` to the app's `ToolError`, for example with a thin wrapper per tool, so an agent sees the message as a tool error. The app scopes inputs to part folders (`console.part_dirs`). Paths from a remote client should be restricted the same way before they reach these tools, because the tools read and write any path they are given.

## 15. Verification

8 threads.

- `fastsolve_nl_tests`: 44/44 PASS. `fastsolve_thermal_tests`: 13 PASS, 0 failures.
- `pytest fastsolve/tests`: **240/240** passed (213 + 27 `test_am_mcp_tools.py`), 69.3 s. `fastsolve --batch` jobs: 61 in the whole suite, 7 of them from `test_am_mcp_tools.py` (`am_calibrate`, `am_compensate`); all `rc 0`.
- `bench_am.py --check-ref`: `AM_SCORE = 3645.3 / 2414.1 / 2371.5 ms` at `--tol 1e-8 / 1e-5 / 1e-4`. Newton / Krylov 63/565, 153/1419, 206/1759 (unchanged). Every `vs_ref` passes. The only gate miss is `tier1` `vs_ccx` u `2.57e-5` against `2e-5` (§12.6 item 1), so the script exits 2.
- `bench_nl.py --threads 8 --check-ref`: `NL_SCORE = 70.1 ms`, `NL_SCORE[extended] = 184.3 ms`, both `rc 0`.
- `bench_am_realparts.py` (solve = first distortion solve, total = whole pipeline, solver peak RSS), every part `rc 0`, `post ok`:

| Part / tier | DOF | Solve s | Total s | Solver peak MB | Comp. reduction % |
|---|---|---|---|---|---|
| bracket/ci | 28,653 | 0.20 | 1.3 | 58 | 94.8 |
| housing/ci | 39,207 | 0.27 | 1.9 | 67 | 85.7 |
| manifold/ci | 37,533 | 0.27 | 1.6 | 67 | 97.1 |
| bracket/medium | 179,607 | 3.20 | 14.5 | 332 | 99.4 |
| housing/medium | 178,335 | 3.29 | 14.3 | 331 | 90.8 |
| manifold/medium | 182,001 | 4.50 | 17.3 | 333 | 89.6 |
| bracket/large | 811,161 | 38.91 | 115.3 | 1,973 | 91.0 |

