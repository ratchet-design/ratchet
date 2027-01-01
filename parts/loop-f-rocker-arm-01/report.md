<!-- engine:begin -->
## Analysis (engine)

Static, C3D10. Mesh 3.0 mm coarse, 1.88 mm fine. Coarse 15512 nodes, fine 51276 nodes. Overall: **PASS**.

Solver: CalculiX 2.24 (the external solver is switched off).

Material: 4130 (E 205000 MPa, nu 0.29, yield 435 MPa).
Supports: pivot on PIVOT held in x, y, z, ry, rz, coupling distributing, at [4, 20, 20]; damper on DAMP held in y, coupling distributing, at [4, 20, 70].
Loads: [push] bearing on PUSH, force [0, 0, 5000] N; [rest] bearing on PUSH, force [0, 0, 0] N.

| Convergence (limit 2%) | Coarse | Fine | Change | Result |
|---|---|---|---|---|
| vm_max | 265.77193 | 267.81662 | +0.77% | Converged |

Safety factor 1.62 = yield 435 / criteria stress vm_max 267.8 MPa @ step push (regions excluded: none) at node 7850 [3.998, 41.871, 39.913], required 1.5: PASS.

Fatigue (stress history over push, rest, Goodman, Sf 240.0 / Sut 670.0 MPa): n_min 1.789 at node 12338 [4.692, 14.577, 14.119] (sa 98.79 MPa, sm 98.79 MPa), required 1.2: PASS.

| Spot | Node | xyz (mm) | n | sa (MPa) | sm (MPa) |
|---|---|---|---|---|---|
| 1 | 12338 | [4.692, 14.577, 14.119] | 1.789 | 98.79 | 98.79 |
| 2 | 7850 | [3.998, 41.871, 39.913] | 1.792 | 133.91 | 0.0 |
| 3 | 12122 | [0.804, 14.51, 14.181] | 1.809 | 97.7 | 97.7 |
| 4 | 7818 | [3.201, 45.283, 37.519] | 1.821 | 131.8 | 0.0 |
| 5 | 7709 | [7.266, 43.319, 38.766] | 1.826 | 131.47 | 0.0 |

![fine-sf](pics/fine-sf.png)
![fine-fatigue_n](pics/fine-fatigue_n.png)
![fine-mises](pics/fine-mises.png)
![fine-umag](pics/fine-umag.png)
![fine-rest-umag](pics/fine-rest-umag.png)

| Step | vm_max | push_root_vm | damp_root_vm |
|---|---|---|---|
| push | 267.81662 | 143.42641 | 115.99074 |
| rest | 0 | 0 | 0 |

The steps are separate load cases: a probe without its own step is shown in the case that governs it.

| Probe | Step | Coarse | Fine |
|---|---|---|---|
| vm_max | push | 265.77193 | 267.81662 |
| push_root_vm | push | 142.59407 | 143.42641 |
| damp_root_vm | push | 115.86578 | 115.99074 |

| Connection | Step | Result |
|---|---|---|
| pivot | push | force [0.0, -5999.9996, -5000.0001], moment [0.0007, 0.0052, 0.0002] |
| pivot | rest | force [0.0, 0.0, 0.0], moment [0.0, 0.0, 0.0] |
| damper | push | force [-0.0, 5999.9996, -0.0], moment [-0.0, 0.0, 0.0] |
| damper | rest | force [0.0, 0.0, 0.0], moment [0.0, 0.0, 0.0] |

| Equilibrium (fine) | Applied force (N) | Reactions + applied force (N) | Residual | Applied moment (N mm, origin) | Reactions + applied moment (N mm) | Residual |
|---|---|---|---|---|---|---|
| push | [0.0, 0.0, 5000.0] | [9.50326e-10, 3e-05, -6.00009e-05] | 1.34e-06% of applied force 5000 N | [400000.0, -20000.0, 0.0] | [0.000721957, 0.000406093, 0.000379027] | 1.51e-07% of 6.034e+05 N mm, the larger of applied moment 4.005e+05 N mm and 5000 N x model size 121 mm |
| rest | [0.0, 0.0, 0.0] | [0.0, 0.0, 0.0] | n/a | [0.0, 0.0, 0.0] | [0.0, 0.0, 0.0] | n/a |

## Support forces (fine)

Force and moment each support puts on the part; the moment is about the centre of the support.

| support | load case | force [N] | size [N] | moment [N mm] | about [mm] |
|---|---|---|---|---|---|
| pivot | push | 0, -6000, -5000 | 7810.2 | 0.00065, 0.00516, 0.00025 | 4, 20, 20 |
| pivot | rest | 0, 0, 0 | 0 | 0, 0, 0 | 4, 20, 20 |
| damper | push | 0, 6000, 0 | 6000 | -1e-05, 0, 1e-05 | 4, 20, 70 |
| damper | rest | 0, 0, 0 | 0 | 0, 0, 0 | 4, 20, 70 |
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

IR rebuild (build123d from cad/features.json) vs analysed cad/part.step: volume 28584.8 mm3 (-0.0000 %), bbox within 0.0000 mm: **match**. Volumes are from a 0.01 mm triangulation.

| File | Bytes | Re-import volume (mm3) | d volume % | d bbox (mm) | Match |
|---|---|---|---|---|---|
| part.step | 44789 | 28584.8 | +0.0000 | 0.0000 | yes |
| part.iges | 47385 | 28584.8 | +0.0000 | 0.0000 | yes |
| part.brep | 8575 | 28584.8 | +0.0000 | 0.0000 | yes |
| part.stl | 140284 | 28585.1 | +0.0007 | 0.0000 | yes |
| part.3mf | 39208 | 28585.1 | +0.0007 | 0.0000 | yes |
| part.dxf | 17000 | 1 outer + 4 cutout loops, area 3573.08 mm2 | -0.0008 (area) | 0.0000 | yes |

Native rebuilds: .
<!-- export:end -->
