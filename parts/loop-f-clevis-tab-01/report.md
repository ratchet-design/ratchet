<!-- engine:begin -->
## Analysis (engine)

Static strength, tetrahedra with 10 nodes. Coarse mesh 2 mm, 105518 nodes; fine mesh 1.54 mm, 224387 nodes. Overall: **PASS**.

Solver: CalculiX 2.24 (the external solver is switched off).

Material: 4130 (E 205000 MPa, nu 0.29, yield 435 MPa).
Supports: S1 tie: Fixed, no rotation, the face can deform, held at -50, 0, 0 mm on X = -50 mm.
Loads, push: L1 Bearing force 5,000 N, +Y on a round face.
Loads, rest: none.

| Convergence (limit 2%) | Load case | Coarse | Fine | Change | Result |
|---|---|---|---|---|---|
| Highest von Mises stress, the whole part (MPa) | push | 199.28726 | 200.80305 | +0.76% | Converged |
| Highest von Mises stress, the zone X -12 to 22 mm and Y -32 to 32 mm and Z 10 to 30 mm (MPa) | push | 199.28726 | 200.80305 | +0.76% | Shown, not judged against the limit |
| Highest von Mises stress, a round face (MPa) | push | 109.67735 | 110.37044 | +0.63% | Shown, not judged against the limit |

These are separate load cases: a value stands for the load case that governs it.

| Load case, fine mesh | Highest von Mises stress, the whole part (MPa) | Highest von Mises stress, the zone X -12 to 22 mm and Y -32 to 32 mm and Z 10 to 30 mm (MPa) | Highest von Mises stress, a round face (MPa) |
|---|---|---|---|
| push | 200.80305 | 200.80305 | 110.37044 |
| rest | 0 | 0 | 0 |

Safety factor 2.17 = yield 435 MPa / 200.8 MPa, highest von Mises stress, the whole part, push, at x, y, z = -0.373, 20.37, 15.34 mm. Required 1.5: PASS.

Fatigue (stress history over push, rest; Goodman; endurance limit 240 MPa, tensile strength 670 MPa): lowest safety factor 1.762 at x, y, z = -0.741, -20.21, 15.99 mm (alternating stress 100.3 MPa, mean stress 100.3 MPa), required 1.2: PASS.

| Spot | At x, y, z (mm) | Safety factor | Alternating stress (MPa) | Mean stress (MPa) |
|---|---|---|---|---|
| 1 | -0.741, -20.211, 15.986 | 1.762 | 100.3 | 100.3 |
| 2 | 3.138, -20.19, 16.085 | 1.826 | 96.77 | 96.77 |
| 3 | -3.875, -20.323, 15.508 | 1.869 | 94.54 | 94.54 |
| 4 | 6.119, -20.581, 14.669 | 1.954 | 90.44 | 90.44 |
| 5 | -3.621, -20, 18.58 | 1.987 | 88.95 | 88.95 |

![fine-sf](pics/fine-sf.png)
![fine-fatigue_n](pics/fine-fatigue_n.png)
![fine-mises](pics/fine-mises.png)
![fine-umag](pics/fine-umag.png)
![fine-rest-umag](pics/fine-rest-umag.png)

| Connection | Kind | Load case | Force X, Y, Z (N) | Moment X, Y, Z (N mm) |
|---|---|---|---|---|
| S1 X = -50 mm | Support | push | 0, -5000, 0 | 374950, 0, -275000 |
| S1 X = -50 mm | Support | rest | 0, 0, 0 | 0, 0, 0 |

| Equilibrium (fine mesh) | Applied force (N) | Support forces + applied force (N) | Residual | Applied moment about the origin (N mm) | Support moments + applied moment (N mm) | Residual |
|---|---|---|---|---|---|---|
| push | 0, 5000, 0 | 0, 0, 0 | under 0.01% of applied force 5000 N | -374960, 0, 25000 | 0, 0, 0 | under 0.01% of 820100 N mm, the larger of applied moment 375800 N mm and 5000 N x model size 164 mm |
| rest | 0, 0, 0 | 0, 0, 0 | n/a | 0, 0, 0 | 0, 0, 0 | n/a |

## Support forces

The force and the moment each support puts on the part; the moment is about the centre of the support.

| Support | Load case | Force X, Y, Z (N) | Size (N) | Moment X, Y, Z (N mm) | About x, y, z (mm) |
|---|---|---|---|---|---|
| S1 X = -50 mm | push | 0, -5000, 0 | 5000 | 374960, 0, -275000 | -50, 0, 0 |
| S1 X = -50 mm | rest | 0, 0, 0 | 0 | 0, 0, 0 | -50, 0, 0 |
<!-- engine:end -->
<!-- dfm:begin -->
## DFM (cnc_3axis, steel aisi 4130 normalized, e 205 gpa, nu 0.29, yield 460 mpa, sut 670 mpa, density 7.85 g/cc): clean

Advisory Notes (do not block):
- Setups: aim for 1-2 workholding orientations; group features by approach direction.
- Tolerances: +/-0.1 mm is standard; only mating or bearing features need tighter.
- Surface finish: as-machined Ra 3.2 um is standard (Marin factor 'machined').
- Deep pockets: depth over 4 x cutter diameter is slow.
- Thin walls under 3 mm chatter; tall thin walls are slow.
- Stock: snap dimensions to standard plate and bar sizes.
- Fillets: use one inside corner radius throughout; floor-to-wall fillets need a bull-nose or ball cutter.
- Machinability: 6061 and free-machining steels are cheap; stainless and titanium are slow.
- Not checked: blind hole bottoms (118 deg drill point), internal threads (<= 3 d engagement, >= M2); pocket depth only where a vertical wall faces another part of the Part.
<!-- dfm:end -->

<!-- export:begin -->
## Export

IR rebuild (build123d from cad/features.json) vs analysed cad/part.step: volume 100328 mm3 (+0.0026 %), bbox within 0.0049 mm: **match**. Volumes are from a 0.01 mm triangulation.

| File | Bytes | Re-import volume (mm3) | d volume % | d bbox (mm) | Match |
|---|---|---|---|---|---|
| part.step | 65051 | 100325 | +0.0000 | 0.0000 | yes |
| part.iges | 61317 | 100325 | -0.0000 | 0.0000 | yes |
| part.brep | 21354 | 100325 | -0.0000 | 0.0000 | yes |
| part.stl | 444484 | 100311 | -0.0143 | 0.0028 | yes |
| part.3mf | 130003 | 100311 | -0.0143 | 0.0028 | yes |

Native rebuilds: .
<!-- export:end -->
