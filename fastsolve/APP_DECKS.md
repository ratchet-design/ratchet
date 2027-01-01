# Static decks of the app: what fastsolve reads and writes

Every card that the app's `engine.py` and `connections.py` can write into a static deck, and the cards the app gets next
for materials and temperatures. Each row has a small deck in `tests/test_app_decks.py`: the decks are written by the
app's own engine (`tests/app_decks.py`), solved by fastsolve as the app calls it (`--job job.json`) and compared with
CalculiX 2.24. Limits: displacement 1e-4, nodal stress, principal stress and contact pressure 1e-3 of the peak,
reactions 1e-3 of the largest one. A card, a card parameter or a load type that is not in these lists is refused:
exit code 3 and a sentence that names it.

## Cards the app writes today

| Card | Written for | fastsolve | Test decks |
|---|---|---|---|
| `*INCLUDE`, `*NODE`, `*ELEMENT, TYPE=C3D10`, `*NSET`, `*ELSET[, GENERATE]` | mesh | yes | all |
| `*ELEMENT, TYPE=S6`, `*SHELL SECTION[, OFFSET=][, ORIENTATION=]` | shells | yes, see below | `test_shell_decks.py` |
| `*MATERIAL`, `*ELASTIC`, `*DENSITY`, `*SOLID SECTION` | one or more materials | yes | all; two materials: `tie`, `contact`, `pin_rigid` |
| `*BOUNDARY` | supports | yes | all |
| `*TRANSFORM, TYPE=C` | supports in a cylindrical system | yes | `cyl_support` |
| `*RIGID BODY` (`REF NODE`, `ROT NODE`) | force loads, kinematic couplings, their moments and supports; with `NLGEOM` they turn as far as the load takes them, and a moment on the rotation node and a force on any node of the body keep their direction in space. A `*BOUNDARY` on nodes of the body, turned by `*TRANSFORM` or not, holds the body in the directions these nodes allow; refused with `NLGEOM` when it lets the body turn out of a held direction, and when it moves in a direction that is not an axis of the model | yes | `force`, `kinematic_support`, `remote_offset` |
| `*EQUATION`, also chained | distributing couplings, rigid pins | yes | `coupled_supports`, `remote_offset`, `pin_rigid`, `chained_equations` |
| `*CLOAD[, OP=NEW]` | forces, moments, remote, distributed and bearing loads | yes | `force`, `distributed`, `bearing`, `remote_offset` |
| `*DLOAD[, OP=NEW]` `P1`-`P4` | pressure | yes | `pressure` |
| `*DLOAD` `CENTRIF` | centrifugal load on all or one body | yes, with `NLGEOM` at the moved radius | `centrifugal`, `centrifugal_body`, `large_spin`, `large_spin_ortho`, `large_spin_aniso` |
| `*SURFACE, TYPE=ELEMENT` / `TYPE=NODE` | ties, contact | yes | `tie`, `contact` |
| `*TIE, POSITION TOLERANCE, ADJUST=NO` | bonded faces, also next to a support | yes | `tie`, `centrifugal_body`, `tie_beside_support`, `tie_beside_turned_support` |
| `*SURFACE INTERACTION`, `*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR`, `*FRICTION`, `*CONTACT PAIR, TYPE=NODE TO SURFACE[, ADJUST=set]` | contact | yes | `contact`, `contact_friction`, `contact_curved` |
| `*ELEMENT, TYPE=SPRING2`, `*SPRING[, ORIENTATION=]` | pins with a stiffness; bolts in steps that iterate without `NLGEOM`: their direction stays | yes | `pin_spring`, `bolt_joint`, `turned_bolt` |
| `*ELEMENT, TYPE=SPRINGA`, `*BOUNDARY, FIXED` | other bolts with preload: tightened in one step, locked in the next | yes | `bolt_clamp` |
| `*STEP[, INC=]`, `*STATIC` with or without increments, `*END STEP` | load steps | yes | all |
| `*NODE FILE`, `*EL FILE`, `*NODE PRINT`, `*SECTION PRINT`, `*CONTACT PRINT` | output of CalculiX | skipped: `job.json` names the fields | all |

## Cards for materials, temperatures and moved supports

| Card | fastsolve | Test decks |
|---|---|---|
| `*BOUNDARY` with a value, on a mesh node or a node that only an `*EQUATION` uses | yes | `moved_support`, `moved_reference` |
| `*DLOAD` `GRAV` | yes | `gravity` |
| `*ELEMENT, TYPE=SPRING1`, `*SPRING`: a support with a stiffness, one spring to ground per node and direction. The spring forces are not in `reactions` (as in CalculiX's `RF`): stiffness times displacement gives them | yes | `spring_support`, `spring_support_only` |
| `*EXPANSION[, TYPE=ORTHO][, ZERO=]`, `*INITIAL CONDITIONS, TYPE=TEMPERATURE`, `*TEMPERATURE` | yes | `temperature`, `ortho_expansion` |
| `*ELASTIC` with rows by temperature | yes | `elastic_by_temperature`, `elastic_warm_start` |
| `*ELASTIC, TYPE=ORTHO` / `ENGINEERING CONSTANTS`, also by temperature | yes | `ortho_no_axes`, `ortho_stiffness`, `ortho_rectangular`, `ortho_by_temperature`, `large_ortho`, `large_by_temperature`, `large_ortho_by_temperature` |
| `*ORIENTATION, SYSTEM=RECTANGULAR` / `CYLINDRICAL` | yes | `ortho_rectangular`, `ortho_cylindrical` |
| `*ELASTIC, TYPE=ANISO` (21 constants), also by temperature | yes | `aniso`, `aniso_by_temperature`, `large_aniso` |

## Large deflection, plastic metal, rubber and motion

The app's own reference cases (`tests/reference` of the app: `large-deflection-*`, `plasticity-*`, `cyclic-*`, `rubber-*`,
`transient-*`, `orthotropic-*`) check these against textbook answers, `tests/test_materials.py` the rest.

| Card | fastsolve |
|---|---|
| `*STEP, NLGEOM`, `*PLASTIC[, HARDENING=ISOTROPIC / KINEMATIC / COMBINED]`, `*CYCLIC HARDENING`, also by temperature | yes |
| `*HYPERELASTIC` `NEO HOOKE`, `MOONEY-RIVLIN`, `YEOH`, `OGDEN` (1 to 3 terms) | yes. Above 25 times the shear modulus the pressure is a field of its own, linear between the corner nodes, which does not lock. With `*EXPANSION` and a temperature it grows the same in all directions (`TYPE=ORTHO`, `ANISO`, `*INHERENT STRAIN` and a `*BUCKLE` without `PERTURBATION` are refused then) |
| `*DYNAMIC[, DIRECT]` with `*DAMPING`, `*AMPLITUDE`, `*TIME POINTS`, contact | yes: the HHT method with alpha = -0.05. Refused with shells and beams, `*FREQUENCY`, `*BUCKLE`, `*MODEL CHANGE`, `PERTURBATION` and another `ALPHA` |
| the element `NL_ENERGY` that the app adds to a motion with contact | left out: it only steers CalculiX's time step |
| `*FREQUENCY` and `*BUCKLE` with orthotropic, anisotropic, temperature-dependent or heated material, also after a preload | yes. The stress of a mode is that of the material's own directions, on the preloaded shape, for solids, shells and beams alike; harmonic, random and shock runs build on it |
| `*FREQUENCY` and `*BUCKLE` about yielded metal or stretched rubber | yes. The swing and the buckling load are small and elastic: no point yields further, and rubber answers with the slope of its law at the stretch it has |

Where CalculiX is no reference: `*DYNAMIC` without `NLGEOM` (its stress holds the square of the rotation; ours is the
stress of the small strain), and `*BUCKLE` after a temperature (it takes no temperatures there, and its factor after a
heated static step is wrong). With `NLGEOM` and a temperature the two laws differ by the size of the heat strain.
For rubber: its factor of `*BUCKLE` is off in proportion to the buckling load (0.78 % at a load of 0.1, 0.0078 % at a load
of 0.001, ours does not move), it puts the shape of a mode into the law as if it were a real displacement, so the stress
of the mode means nothing, and nearly incompressible rubber locks in its elements. With K/G = 200 the frequencies and buckling
loads of a slender beam are within 2 % of CalculiX's on a mesh twice as fine, and nearer to it than CalculiX's own on the same mesh.

## Shells

A deck of `S6` elements is solved with an element of its own (`src/thin_shell.hpp` names the formulation and the
paper). `tests/test_shell_decks.py` has the textbook shells and the app's shell decks. Static steps, natural
frequencies (also after a preload) and buckling work, with supports, force and moment loads, `P1` and `P2`, `GRAV`,
`CENTRIF`, `*RIGID BODY`, `*EQUATION`, `*TRANSFORM`, `SPRING1`, `SPRING2`.

Results are given at the nodes of the shell, as the app reads them from CalculiX: the displacement at the middle of the
thickness, the stress of the side with the larger von Mises stress. `stress_sides` has both sides, for the sums of load cases
and for the materials that are not judged by the von Mises stress. As long as every edge is shorter than five
thicknesses the element is CalculiX's and the results agree to about 1e-5. Above that CalculiX's element gets too stiff
and fastsolve changes over to strains that do not lock: from ten thicknesses the results differ by the error of the mesh.
At a node whose supports are those of a plane of symmetry (two rotations held, or two translations and all three rotations)
the normal of the sheet is laid into that plane when the mesh misses it by less than 2 degrees: a quarter of a tube is then
the quarter of the whole tube.

The material may be orthotropic or anisotropic (`fibre_*`). As in CalculiX (manual 2.21, 6.2.14) axis 1 of `ORIENTATION`, or
the global x without one, is laid into the sheet and axis 3 is the normal of the sheet; where axis 1 stands on the sheet,
axis 3 is laid into it instead. Two differences: fastsolve does this at every point and not once per element, so fibres
follow a bend on a coarse net too (CalculiX is 11.5 % too soft with 2 elements around a quarter bend, 4 % with 4, 1 % with
8), and "stands" is up to 2 degrees, not 0.1, so the radial axis of `SYSTEM=CYLINDRICAL` works on a tube, where CalculiX
lets the axes of the elements point anywhere.

Refused in one sentence: shells and solids in one model, contact, `*TIE`, bolts (`SPRINGA`), temperatures, `NLGEOM`, a
material that is not linear or changes with the temperature, `P3` and `P4`, a moment about the normal of the shell.

## Beams

`B31`, `B31R`, `B32`, `B32R` and `B33` with `*BEAM SECTION` are solved as beams (`src/thin_beam.hpp` names the formulation
and the papers), alone or in one model with shells on shared nodes. `tests/test_beam_decks.py` has beam theory, the
frames of the app against its own frame program, and beams on shells. The app writes no such deck yet; `frame_deck` in
that file turns the `frame` block of a `setup.json` into one, pins included (a second node, tied by `*EQUATION`).

- `B33` is the element of the app's frame program: no deformation in shear, the same stress sum. `B31` and `B32` deform
  in shear. All of them are exact for forces, moments and even loads with one element for each member; vibration and
  buckling want about four. A `B32` counts as two beams, one on each side of its middle node.
- `SECTION=RECT`, `CIRC`, `PIPE` (outer radius, wall) and `BOX` with four equal walls; `OFFSET1` and `OFFSET2`; the next
  line gives direction 1, or 0, 0, -1. The first size lies along direction 1, the second along direction 2.
- Every node of a beam also turns: `*BOUNDARY` and `*CLOAD` take the directions 4 to 6, `*EQUATION` and `*TRANSFORM` too.
- Loads: forces, moments, `P1` and `P2` (pressure times the width, along direction 1 and 2), `GRAV`, `CENTRIF`.
- The stress of a node is that of the point of the section with the largest von Mises stress, where CalculiX prints the
  mean of the section. Do not compare the two, nor torsion (CalculiX is 7 to 15 % off) nor the buckling of a frame with
  corners: a square portal gives 32.2 with CalculiX's beams, 52.3 here, and 53.5 as solid elements in both solvers. The
  app's frame program gives 47.9: it leaves out what the end moments do.
- `*RIGID BODY` moves and turns the beam nodes in it. In CalculiX such a node is a hinge.
- A shell node in a `*RIGID BODY` only moves with it, as in CalculiX: a straight edge of a shell is a hinge there. To
  clamp an edge to the end of a beam, lay a stiff cross beam on it.
- A beam that stands on a shell passes its torque on through the turn of the shell in its own plane.

Refused in one sentence: beams and solids in one model, `T3D2`, other sections, a material that is not isotropic, and what is refused for shells.

## Result fields (`must` and `want` of `job.json`)

`displacement` (every node), `stress`, `principal_stress` (smallest first), `reactions` (CalculiX's `RF`),
`contact_pressure`, `contact_gap`, `contact_force` (one record for each pair, slave nodes; over time one for each pair and result time, with the time as `value`), `strain`, `plastic_strain`,
`velocity`, `untied_nodes`, for decks with `*PLASTIC` `judged_stress` and `judged_plastic_strain`,
and for static decks of shells and beams `stress_sides`.
A field that is not asked for costs no time. `principal_stress` and `contact_gap` are not in `app/CONTRACT.md`; the app
skips them.

`judged_stress` (6) is `stress` for a part that yields: in an element with a yielded Gauss point each corner takes the values
of the Gauss point next to it and a middle node the mean of its two; an element that stays elastic is extrapolated as
before; then the mean over the elements at the node. `judged_plastic_strain` (1) is the largest of the Gauss points next to
the node, so the peak of the field is the largest Gauss point of the body. The `--json` summary of a deck with `*PLASTIC`
has the Gauss points themselves: `gauss_points_per_step`, one entry per step with `{section's element set: {mises, mises_element,
mises_at, plastic_strain, plastic_strain_element, plastic_strain_at}}`.

`stress_sides` (12) is the stress of the bottom of the sheet and then of its top. A node on a fold has one row for each sheet
that meets there, so its number occurs more than once; each end of a beam has a row too, twice the same stress.

## What `external.json` may name

`can`, for static decks: `static`, `steps`, `materials`, `rigid_body`, `transform`, `equation`, `centrif`, `tie`,
`grav`, `boundary_value`, `contact_pair`, `friction`, `spring`, `element_spring1`, `element_spring2`, `element_springa`,
`boundary_fixed`, `expansion`, `initial_conditions`, `temperature`,
`orientation`, `elastic_ortho`, `elastic_engineering_constants`, `elastic_aniso`, `nlgeom`, `plastic`, `kinematic_hardening`,
`hyperelastic`. For motion over time also `dynamic`, `damping`, `amplitude`, `time_points` and `element_c3d4` (the
element `NL_ENERGY` above; other `C3D4` elements are refused). For modal and buckling decks also `frequency` and
`buckle`, `perturbation` for the modes of a preloaded part and `buckle_preload` for its buckling. For decks of shells also
`element_s6` and `shell_section`, for beams `element_b31`, `element_b32`, `element_b33` and `beam_section`. `B31R` and `B32R` run too, but no deck of the app has them and none is checked, so they are not named.
For heat and thermal stress (`THERMAL.md`, section 9) also `heat_transfer`, `heat_transfer_steady`,
`uncoupled_temperature-displacement`, `conductivity`, `specific_heat`, `film`, `dflux` and `gap_conductance`.

`fields`: `displacement`, `stress`, `reactions`, `contact_pressure`, `contact_force`, `eigenvalues`, `mode_shape`,
`participation`, `effective_mass`, `strain`, `plastic_strain`, `judged_stress`, `judged_plastic_strain`, `stress_sides`, `velocity`, `temperature`, `heat_flux`.
`principal_stress` and `contact_gap` may be added; the app does not ask for them.

## Friction and the size of the load steps

A contact that slides follows its path, so the answer depends a little on the load increments, in both solvers. On
`bolt_lug` with the app's increments (0.1, at most 0.5) the peak stress of the two solvers differs by 0.24 %; with
increments of 0.05 in every step by 0.024 %. CalculiX itself moves by 0.14 % from 0.1 to 0.05. The test therefore solves
this deck with the smaller increments in both solvers.

## Ties next to supports

A direction of a tied slave node that a support, a rigid body or the first term of an `*EQUATION` already sets is not
tied, as in CalculiX. For a support in a turned system (`*TRANSFORM`) the global direction closest to the held one is
left out. Static, `*FREQUENCY` and `*BUCKLE` steps use the same rule (`tie_directions` in `src/nl_surface.cpp`).
Refused by name with `*FREQUENCY`: an `*EQUATION` whose other terms are on a tied node.
