# Textbook cases

Built by `tests/reference_table.py` on 2026-12-25 from one run of every case in `tests/reference/` on CalculiX (commit 8a9a7da8, CalculiX 2.24 on a Linux test machine). Do not edit by hand.

**107 cases, 222 values, all within tolerance.** Median difference 0.04 %, 90th percentile 0.73 %, largest 6.82 %.

These are simple shapes with known answers. They show that the program computes them, not that your setup is right. Fatigue and topology optimization have no textbook case.

## Largest difference per analysis

| Analysis | Textbook cases | Largest difference |
|---|---|---|
| Static: loads and supports | 17 | 0.85 % |
| Contact (flat blocks, Hertz) | 3 | 1.57 % |
| Friction | 3 | 0.51 % |
| Preloaded bolts | 3 | 0.16 % |
| Natural frequencies | 6 | 1.31 % |
| Frequencies of a preloaded part | 4 | 0.54 % |
| Buckling | 5 | 1.44 % |
| Harmonic response | 4 | 0.48 % |
| Random vibration | 3 | 0.35 % |
| Shock spectrum | 4 | 0.47 % |
| Heat, steady and over time | 8 | 0.46 % |
| Thermal stress | 4 | 0.23 % |
| Properties that change with temperature | 4 | 0.89 % |
| Plasticity | 4 | 6.82 % |
| Reversing loads with plasticity | 3 | 2.88 % |
| Large deflection | 4 | 0.73 % |
| Rubber | 12 | 0.01 % |
| Orthotropic material | 6 | 0.54 % |
| Motion over time | 4 | 0.77 % |
| Thin shells | 3 | 0.84 % |
| Tube frames | 3 | 0.41 % |

## Static: loads and supports

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `static-beam-on-spring-support`: Cantilever whose tip rests on a spring | uz_tip (mm) | -0.61584 | -0.61491 | +0.15 % | stiffnesses add up: d = F / (k + 3EI/L^3), with Timoshenko shear (kappa from Cowper 1966) |
|  | spring_N (N) | 61.584 | 61.491 | -0.15 % |  |
|  | root_N (N) | 38.416 | 38.509 | +0.24 % |  |
|  | root_Nmm (N mm) | 7683.3 | 7701.7 | +0.24 % |  |
| `static-bearing-axial`: Pin load along a strip through a hole | sxx_far (MPa) | 20 | 20.006 | +0.03 % | Uniform tension F/A far from the hole (St Venant) |
|  | ux_100 (mm) | 0.01 | 0.0099361 | -0.64 % |  |
| `static-bearing-bending`: Pin load across a strip through a hole | sxx_edge (MPa) | -18 | -18 | +0.00 % | Cantilever with a point load at x=170 (Roark table 8.1 case 1a) plus Cowper shear |
|  | uy_100 (mm) | 0.027155 | 0.026925 | -0.85 % |  |
| `static-block-on-foundation`: Block pressed onto an elastic foundation | uz_base (mm) | -0.004 | -0.004 | -0.00 % | Winkler foundation: settlement = pressure / stiffness per area |
|  | uz_top (mm) | -0.0044 | -0.0044 | +0.00 % |  |
|  | ground_N (N) | 800 | 800 | +0.00 % |  |
| `static-cantilever-tip-force`: Cantilever with a tip force | uz_tip (mm) | -1.6031 | -1.5962 | +0.43 % | Timoshenko beam: PL^3/3EI + PL/(kappa G A), kappa=10(1+nu)/(12+11nu) (Cowper 1966) |
|  | sxx_mid (MPa) | 60 | 59.975 | -0.04 % |  |
| `static-centrifugal-disc`: Rotating annular disc | hoop_bore (MPa) | 65.621 | 65.623 | +0.00 % | Timoshenko & Goodier art. 32 (rotating discs, plane stress) |
|  | ur_rim (mm) | 0.0088926 | 0.0088918 | -0.01 % |  |
| `static-centrifugal-ring`: Thin rotating ring | hoop_mean (MPa) | 78.503 | 78.505 | +0.00 % | Timoshenko, Strength of Materials II, rotating rings and discs; section mean of sigma_theta = rho w^2 (a^2+ab+b^2)/3 (from radial equilibrium) |
|  | ur_inner (mm) | 0.039367 | 0.039366 | -0.00 % |  |
| `static-centrifugal-rod`: Radial rod spinning about an axis outside it | sxx_100 (MPa) | 51.516 | 51.487 | -0.06 % | sigma(x) = rho w^2 (r2^2 - x^2)/2 from equilibrium of the outer part |
|  | ux_tip (mm) | 0.035979 | 0.035873 | -0.29 % |  |
| `static-cyl-support-reactions`: Ring held on its bore in a cylindrical system | push_x (N) | 1000 | 1000 | +0.00 % | statics; Lame: u(b) = 2 p a^2 b / (E (b^2 - a^2)) for a free ring under internal pressure |
|  | turn_z (N mm) | 50000 | 50000 | +0.00 % |  |
|  | umag_out (mm) | 0.0013333 | 0.0013254 | -0.59 % |  |
| `static-gravity-hanging-bars`: Two bars hanging under their own weight | szz_300 (MPa) | 0.012998 | 0.012979 | -0.15 % | sigma(z) = weight below / A, u = integral of sigma / E (bar under its own weight, Timoshenko, Strength of Materials) |
|  | uz_end (mm) | -2.0566e-05 | -2.0522e-05 | +0.21 % |  |
|  | weight (N) | 2.0699 | 2.0699 | +0.00 % |  |
| `static-lame-cylinder`: Thick cylinder under internal pressure (Lame), plane strain quarter | hoop_bore (MPa) | 166.67 | 166.77 | +0.06 % | Lame; Timoshenko & Goodier, Theory of Elasticity, art. 28; Roark table 13.5 |
|  | ur_outer (mm) | 0.012133 | 0.012133 | -0.00 % |  |
| `static-moved-support`: Clamped beam whose far end is moved | settle_N (N) | 124.05 | 125.02 | +0.78 % | support settlement of a clamped beam: F = 12 E I d / L^3 with Timoshenko shear, M = F L / 2; E A s / L for the stretch |
|  | settle_Nmm (N mm) | 12405 | 12502 | +0.78 % |  |
|  | stretch_N (N) | 5000 | 5016.3 | +0.33 % |  |
|  | root_N (N) | 5000 | 5016.3 | +0.33 % |  |
| `static-remote-moment`: Cantilever with a remote end moment | uz_tip (mm) | -1.2 | -1.1966 | +0.28 % | Euler-Bernoulli pure bending: ML^2/2EI and Mc/I (exact away from the ends) |
|  | sxx_mid (MPa) | 60 | 60 | -0.00 % |  |
| `static-remote-offset-force`: Shaft loaded by a force on an offset arm (bending and torsion) | uz_axis (mm) | -0.3616 | -0.35864 | +0.82 % | Bending PL^3/3EI + shear (kappa=6(1+nu)/(7+6nu)); torsion tau = T r/J |
|  | uy_twist (mm) | 0.06207 | 0.062065 | -0.01 % |  |
|  | sxx_top (MPa) | 47.746 | 47.837 | +0.19 % |  |
|  | sxy_top (MPa) | 31.831 | 31.891 | +0.19 % |  |
| `static-tank-wall-depth`: Tank wall under water pressure | ux_top (mm) | 8.4765 | 8.421 | -0.65 % | cantilever with a triangular load: M = q b h^3 / 6, w = q b h^5 / (30 E I) + slope x (H - h) (Roark, Table 8.1), plus shear |
|  | floor_N (N) | 8829 | 8829 | -0.00 % |  |
|  | floor_Nmm (N mm) | 8.829e+05 | 8.8289e+05 | -0.00 % |  |
| `static-thick-sphere`: Thick sphere under internal pressure, one eighth | mises_bore (MPa) | 171.43 | 170.32 | -0.64 % | Timoshenko & Goodier, Theory of Elasticity, art. 136 |
|  | ur_bore (mm) | 0.008 | 0.0079994 | -0.01 % |  |
| `static-two-supports-reactions`: Beam on two supports, reactions by hand | down_left (N) | 750 | 750 | +0.00 % | statics: F (L - a) / L and F a / L |
|  | down_right (N) | 250 | 250 | +0.00 % |  |
|  | pull_left_x (N) | 600 | 600 | +0.00 % |  |
|  | pull_left_z (N) | 15 | 15 | +0.00 % |  |
|  | pull_right_z (N) | 15 | 15 | +0.00 % |  |
|  | weight_left (N) | 804.74 | 804.74 | +0.00 % |  |
|  | weight_right (N) | 781.64 | 781.64 | -0.00 % |  |

## Contact (flat blocks, Hertz)

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `contact-hertz-cylinder`: Cylinder pressed on a flat (Hertz line contact) | p_face (MPa) | 778.36 | 777.26 | -0.14 % | Hertz (1882); Johnson, Contact Mechanics, sec. 4.2 (line contact) |
|  | sy_depth (MPa) | 591.43 | 583.57 | -1.33 % |  |
|  | mises_depth (MPa) | 466.72 | 470.88 | +0.89 % |  |
| `contact-hertz-sphere`: Sphere pressed on a flat (Hertz) | p_face (MPa) | 2705.8 | 2721 | +0.56 % | Hertz, J. reine angew. Math. 92 (1882); Johnson, Contact Mechanics, sec. 4.2 and table 4.1 |
|  | sz_depth (MPa) | 1429.5 | 1407.1 | -1.57 % |  |
|  | mises_depth (MPa) | 1772.5 | 1751.5 | -1.19 % |  |
| `contact-stacked-blocks`: Two blocks pressed together | uz_top (mm) | -0.01 | -0.010089 | -0.89 % | uniaxial compression: uz = p * 2H / E, contact force = p * A |
|  | normal_N (N) | 10000 | 10000 | +0.00 % |  |

## Friction

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `friction-block-holds`: Block under a shear below the friction limit | friction_x_N (N) | 30 | 30 | +0.00 % | Coulomb's law: /T/ <= mu N |
|  | normal_N (N) | 200 | 200 | +0.00 % |  |
|  | ux_front (mm) | 0 | 5.2527e-05 | +5.25e-05 |  |
| `friction-block-slides`: Block that slides until a spring catches it | ux_front (mm) | 0.3 | 0.30009 | +0.03 % | Coulomb's law: u = (T - mu N) / k |
|  | shear_N (N) | 50 | 50 | -0.00 % |  |
| `friction-partial-slip-bar`: Strip pulled out of a friction clamp | ux_end (mm) | 0.009375 | 0.0093269 | -0.51 % | shear lag with rigid plastic friction: slip length F/(mu p b), end movement F^2 / (2 mu p b E A) |

## Preloaded bolts

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `bolt-external-load`: Preloaded joint under a separating load below opening | bolt_N (N) | 2950 | 2951.5 | +0.05 % | joint diagram (VDI 2230 / Shigley ch. 8): load factor kb/(kb+kc), separation at preload/(1-factor) |
|  | clamp_N (N) | 950 | 951.5 | +0.16 % |  |
| `bolt-joint-opens`: Preloaded joint past its opening load | bolt_N (N) | 4000 | 4000 | +0.00 % | joint diagram (VDI 2230 / Shigley ch. 8): load factor kb/(kb+kc), separation at preload/(1-factor) |
|  | clamp_N (N) | 0 | 4.0241e-14 | +4.02e-14 |  |
| `bolt-preload`: Bolt preload alone | bolt_N (N) | 2500 | 2500 | +0.00 % | joint diagram (VDI 2230 / Shigley ch. 8): load factor kb/(kb+kc), separation at preload/(1-factor) |
|  | clamp_N (N) | 2500 | 2500 | +0.00 % |  |

## Natural frequencies

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `modal-cantilever-beam`: Cantilever beam, first bending frequencies | f1 (Hz) | 101.92 | 102.15 | +0.22 % | Blevins, Formulas for Natural Frequency and Mode Shape, table 8-1 |
|  | f2 (Hz) | 203.85 | 203.81 | -0.02 % |  |
|  | f3 (Hz) | 638.74 | 638.35 | -0.06 % |  |
| `modal-fixed-fixed-beam`: Beam clamped at both ends | f1 (Hz) | 648.56 | 649.35 | +0.12 % | Blevins table 8-1 (beta L = 4.73004, 7.85320) |
|  | f2 (Hz) | 1297.1 | 1280.2 | -1.31 % |  |
|  | f3 (Hz) | 1787.8 | 1780.5 | -0.41 % |  |
| `modal-free-free-beam`: Unsupported beam (free-free) | f7 (Hz) | 648.56 | 647.18 | -0.21 % | Blevins table 8-1 (beta L = 4.73004, 7.85320) |
|  | f8 (Hz) | 1297.1 | 1285.7 | -0.88 % |  |
|  | f9 (Hz) | 1787.8 | 1777.1 | -0.60 % |  |
| `modal-mass-on-spring`: One mass on a spring | f1 (Hz) | 50.329 | 50.325 | -0.01 % | f = sqrt(k/m) / (2 pi) |
| `modal-nafems-fv12`: NAFEMS FV12: free thin square plate | f7 (Hz) | 1.622 | 1.6239 | +0.12 % | NAFEMS R0015 test FV12, values as printed on the Altair OptiStruct verification page ([link](https://help.altair.com/hwsolvers/os/topics/solvers/os/free_thin_square_plate_fv12_r.htm)) |
|  | f8 (Hz) | 2.36 | 2.3668 | +0.29 % |  |
|  | f9 (Hz) | 2.922 | 2.9379 | +0.54 % |  |
| `modal-thick-plate-simply-supported`: Thick square plate on simple supports (the NAFEMS FV52 plate) | f1 (Hz) | 45.971 | 45.99 | +0.04 % | Exact 3D elasticity by separation of variables (as Srinivas, Rao and Rao, J. Sound Vib. 12 (1970) 187; paper not opened). The in-plane mode is sqrt(G/rho)/(2a) |
|  | f2 (Hz) | 109.86 | 109.97 | +0.10 % |  |
|  | f4 (Hz) | 155.04 | 155.04 | +0.00 % |  |
|  | f6 (Hz) | 168.82 | 169.09 | +0.16 % |  |

## Frequencies of a preloaded part

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `prestress-compressed-beam`: Compressed beam at half its buckling load: f1 drops | f1 (Hz) | 80.92 | 80.794 | -0.16 % | Blevins table 8-8: f = f0 sqrt(1 + P/(n^2 Pcr)), pinned beam under axial force |
|  | f2 (Hz) | 428.2 | 428.06 | -0.03 % |  |
| `prestress-rotating-cantilever`: Rotating cantilever, flapwise | f1 (Hz) | 55.626 | 55.758 | +0.24 % | Euler-Bernoulli rotating beam equation solved by the Frobenius series; matches the tables of Wright et al., J. Appl. Mech. 49 (1982) 197 (paper not opened) |
| `prestress-spinning-disc`: Spinning thin disc, two-nodal-diameter mode | f2 (Hz) | 130.64 | 130.8 | +0.13 % | Lamb and Southwell (1921): w^2 = w0^2 + (3+nu - ...)W^2, coefficient 2.35 for two nodal diameters at nu=0.3; w0 from the free-plate Bessel equation |
| `prestress-tension-beam`: Stretched beam: frequencies rise | f1 (Hz) | 230.01 | 230.27 | +0.11 % | Blevins table 8-8: f = f0 sqrt(1 + P/(n^2 Pcr)), pinned beam under axial force |
|  | f2 (Hz) | 607.27 | 603.97 | -0.54 % |  |

## Buckling

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `buckle-self-weight`: Column that buckles under its own weight | factor | 2.6503 | 2.6536 | +0.12 % | Greenhill: (q L)cr = 7.8373 E I / L^2 (Timoshenko and Gere, Theory of Elastic Stability, 2.12) |
| `buckle-after-preload`: Pinned column already carrying a dead load | bf1 | 3.1404 | 3.1058 | -1.10 % | lambda = (Pcr - P0) / P |
| `buckle-cantilever-column`: Euler column, clamped-free | bf1 | 1.2851 | 1.288 | +0.22 % | Euler: P = pi^2 E I / (4 L^2) |
| `buckle-pinned-column`: Euler column, pinned-pinned | bf1 | 5.1404 | 5.1064 | -0.66 % | Euler: P = pi^2 E I / L^2 |
| `buckle-plate-uniaxial`: Simply supported square plate in compression | bf1 | 7.2305 | 7.1266 | -1.44 % | Timoshenko & Gere, Theory of Elastic Stability: sigma_cr = 4 pi^2 D / (b^2 t) |

## Harmonic response

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `harmonic-cantilever-base`: Cantilever on a shaker table (sine) | uz_peak (mm) | 0.93633 | 0.9318 | -0.48 % | Euler-Bernoulli modal superposition (Blevins table 8-1 mode shapes) |
|  | az_peak (g) | 39.162 | 39.151 | -0.03 % |  |
| `harmonic-cantilever-tip-force`: Cantilever shaken at the tip | uz_peak (mm) | 3.1069 | 3.0949 | -0.39 % | Euler-Bernoulli modal superposition (Blevins table 8-1 mode shapes) |
| `harmonic-sdof-below-resonance`: One mass on a spring below resonance | ux_25 (mm) | 0.13271 | 0.13276 | +0.04 % | u = (F/k) / sqrt((1-r^2)^2 + (2 z r)^2) |
| `harmonic-sdof-resonance`: One mass on a spring driven through resonance | ux_peak (mm) | 2.5005 | 2.5008 | +0.01 % | u = (F/k) / sqrt((1-r^2)^2 + (2 z r)^2) |
|  | f_peak (Hz) | 50.309 | 50.325 | +0.03 % |  |

## Random vibration

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `random-cantilever-base`: Base-excited cantilever under white noise | az_rms (g) | 21.402 | 21.354 | -0.22 % | Euler-Bernoulli modal superposition (Blevins table 8-1 mode shapes), integrated over the spectrum |
|  | uz_rms (mm) | 0.23646 | 0.23562 | -0.35 % |  |
| `random-sdof-miles`: One mass on a spring under white base noise (Miles) | ax_rms (g) | 4.4457 | 4.4437 | -0.04 % | Miles (1954): grms = sqrt(pi/2 fn Q W) |
|  | ux_rms (mm) | 0.43597 | 0.43551 | -0.11 % |  |
|  | sxx_rms (MPa) | 4.3597 | 4.3539 | -0.13 % |  |
| `random-sdof-navmat`: One mass on a spring under the NAVMAT screening profile | input_grms (g) | 6.0582 | 6.0582 | +0.00 % | NAVMAT P-9492 profile, 6.06 grms (document not opened; the value follows from the breakpoints) |
|  | ax_rms (g) | 6.9973 | 6.9973 | -0.00 % |  |
|  | ux_rms (mm) | 0.68564 | 0.68575 | +0.02 % |  |

## Shock spectrum

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `shock-cantilever-flat`: Cantilever under a flat 10 g spectrum | uz_tip (mm) | 0.3745 | 0.37273 | -0.47 % | Euler-Bernoulli modal superposition (Blevins table 8-1 mode shapes), srss |
|  | sxx_20 (MPa) | 14.214 | 14.205 | -0.06 % |  |
| `shock-pinned-beam`: Simply supported beam against a sloped spectrum | uz_mid (mm) | 0.11056 | 0.1106 | +0.03 % | modes n=1,3,5 of a pinned beam (Blevins), participation times mid-span value 4/(n pi), srss |
|  | sxx_mid (MPa) | 13.757 | 13.748 | -0.07 % |  |
| `shock-remote-coupling`: A mass on a kinematic remote coupling, shaken along the bar | umag (mm) | 2.4678 | 2.4678 | +0.00 % | u = Sa(fn) / wn^2 of the axial mode; the other five modes of the block have no x movement, so all of the mass is in this one |
|  | ax (g) | 25.165 | 25.168 | +0.01 % |  |
|  | mises (MPa) | 24.678 | 24.675 | -0.01 % |  |
|  | effective_mass (%) | 100 | 100 | +0.00 % |  |
| `shock-sdof`: One mass on a spring against a shock spectrum | ux (mm) | 2.4678 | 2.4682 | +0.02 % | u = Sa(fn) / wn^2 |
|  | ax (g) | 25.165 | 25.165 | -0.00 % |  |
|  | sxx (MPa) | 24.678 | 24.676 | -0.01 % |  |

## Heat, steady and over time

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `thermal-hollow-cylinder`: Pipe wall with a film inside and outside | T_in (C) | 172.15 | 172.15 | -0.00 % | Carslaw & Jaeger / Incropera, one-dimensional conduction: film and wall resistances in series |
|  | T_out (C) | 159.27 | 159.27 | +0.00 % |  |
| `thermal-nafems-t4`: NAFEMS T4: two-dimensional conduction with convection | T_E (C) | 18.3 | 18.254 | -0.25 % | NAFEMS T4, target 18.3 C at point E ([link](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t4.htm)) |
| `thermal-pin-fin`: Pin fin with convective tip | T_tip (C) | 82.786 | 82.787 | +0.00 % | Incropera, fin with convection at the tip (table 3.4, case A) |
|  | T_half (C) | 87.152 | 87.153 | +0.00 % |  |
| `thermal-slab-film`: Bar with a fixed temperature on one end and a film on the other | T_end (C) | 77.143 | 77.143 | +0.00 % | Carslaw & Jaeger / Incropera, one-dimensional conduction: q = dT / (L/k + 1/h) |
|  | qx_mid (W/m2) | 11429 | 11428 | -0.00 % |  |
| `thermal-transient-cube-quench`: Cube quenched on all faces (3D, Bi = 1) | T_centre (C) | 379.61 | 381.09 | +0.39 % | Product solution: theta_cube = theta_wall(x) theta_wall(y) theta_wall(z) |
|  | T_corner (C) | 120.17 | 120.66 | +0.41 % |  |
| `thermal-transient-lumped-cube`: Small aluminum cube cooling in air | T_tau (C) | 86.218 | 86.492 | +0.32 % | Lumped capacity, Bi = 0.0025: tau = rho c V / (h A) = 40.5 s |
|  | T_2tau (C) | 44.36 | 44.532 | +0.39 % |  |
| `thermal-transient-nafems-t3`: NAFEMS T3: bar with a sine temperature at one end | T_80 (C) | 36.6 | 36.433 | -0.46 % | NAFEMS T3, target 36.60 C at x = 80 mm, t = 32 s ([link](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t3.htm)) |
| `thermal-transient-plane-wall`: Hot wall quenched on both faces (Bi = 1) | T_mid (C) | 390.81 | 390.96 | +0.04 % | Carslaw & Jaeger, plane wall with convection: series solution |
|  | T_face (C) | 262.17 | 262.31 | +0.05 % |  |

## Thermal stress

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `thermal-stress-bimetal-strip`: Bimetal strip bends when heated | uz_tip (mm) | -0.8 | -0.79813 | +0.23 % | Timoshenko, Analysis of bi-metal thermostats, J. Opt. Soc. Am. 11 (1925) 233 |
| `thermal-stress-constrained-bar`: Bar heated between two walls | sxx (MPa) | -240 | -240 | +0.00 % | sigma = -E alpha dT |
|  | uy_width (mm) | 0.0156 | 0.0156 | +0.00 % |  |
| `thermal-stress-cylinder-gradient`: Thick cylinder, hot inside | hoop_in (MPa) | -209.82 | -209.81 | +0.01 % | Timoshenko & Goodier, Theory of Elasticity, art. 150: thick cylinder with a logarithmic temperature |
|  | hoop_out (MPa) | 133.03 | 133.05 | +0.01 % |  |
|  | T_mid (C) | 61.504 | 61.504 | +0.00 % |  |
| `thermal-stress-free-expansion`: Free body heated uniformly | ux_end (mm) | 0.12 | 0.12 | -0.00 % | u = alpha dT x, sigma = 0 |
|  | mises (MPa) | 0 | 5.7844e-10 | +5.78e-10 |  |

## Properties that change with temperature

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `temperature-conductivity`: Wall whose conductivity rises with temperature | T_mid (C) | 123.61 | 123.6 | -0.00 % | Kirchhoff's transformation (Carslaw and Jaeger, Conduction of Heat in Solids, sec. 1.6) |
|  | qx (W/m2) | -80000 | -80012 | -0.02 % |  |
| `temperature-gradient-bar`: Bar with a temperature gradient pulled | ux_end (mm) | 0.25863 | 0.25858 | -0.02 % | Hooke's law with E(T) and thermal strain (Boley and Weiner, Theory of Thermal Stresses) |
|  | T_mid (C) | 120 | 120 | +0.00 % |  |
| `temperature-hot-bar`: Hot bar pulled: stiffness read at its temperature | ux_end (mm) | 0.44 | 0.44 | +0.00 % | Hooke's law with E(T) and thermal strain (Boley and Weiner, Theory of Thermal Stresses) |
| `temperature-restrained-bar`: Bar with a temperature gradient held between walls | sxx (MPa) | -173.12 | -171.58 | +0.89 % | Hooke's law with E(T) and thermal strain (Boley and Weiner, Theory of Thermal Stresses) |

## Plasticity

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `plasticity-autofrettage`: Residual stress after unloading a yielded cylinder (autofrettage) | hoop_residual (MPa) | -111.33 | -103.73 | +6.82 % | Hill, The Mathematical Theory of Plasticity (1950), ch. 5; Nadai's von Mises plane-strain solution with plastic zone radius c |
|  | ur_residual (mm) | 0.0017935 | 0.001798 | +0.25 % |  |
| `plasticity-bar-unload`: Bar loaded past yield and unloaded | ux1 (mm) | 1.15 | 1.15 | +0.00 % | bilinear rate-independent plasticity (Simo and Hughes, Computational Inelasticity, ch. 1) |
|  | ux2 (mm) | 1 | 1 | +0.00 % |  |
|  | peeq (mm/mm) | 0.01 | 0.01 | -0.00 % |  |
| `plasticity-beam-hinge`: Beam bent past first yield toward a plastic hinge | uz1 (mm) | -0.49411 | -0.48445 | +1.95 % | moment-curvature of a rectangle, perfect plasticity: kappa / kappa_y = 1 / sqrt(3 - 2 M / My) (Timoshenko, Strength of Materials II, sec. 9) |
| `plasticity-thick-cylinder`: Thick cylinder partly yielded by internal pressure | ur_outer (mm) | 0.019994 | 0.019998 | +0.02 % | Hill, The Mathematical Theory of Plasticity (1950), ch. 5; Nadai's von Mises plane-strain solution with plastic zone radius c |
|  | hoop_outer (MPa) | 109.85 | 109.86 | +0.01 % |  |
|  | hoop_inner (MPa) | 138.65 | 141.94 | +2.37 % |  |

## Reversing loads with plasticity

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `cyclic-bar-asymmetric`: Bar pulled to 300 and pushed to -210 MPa (kinematic) | ux1 (mm) | 1.15 | 1.15 | +0.00 % | bilinear rate-independent plasticity (Simo and Hughes, Computational Inelasticity, ch. 1) |
|  | ux2 (mm) | 0.695 | 0.695 | +0.00 % |  |
|  | ux3 (mm) | 0.8 | 0.8 | -0.00 % |  |
| `cyclic-bar-symmetric`: Bar cycled between +300 and -300 MPa (kinematic) | ux1 (mm) | 1.15 | 1.15 | +0.00 % | bilinear rate-independent plasticity (Simo and Hughes, Computational Inelasticity, ch. 1) |
|  | ux2 (mm) | -1.15 | -1.15 | -0.00 % |  |
|  | ux3 (mm) | 1.15 | 1.15 | +0.00 % |  |
| `cyclic-beam-reversal`: Beam bent past yield and back (kinematic) | uz1 (mm) | -0.48637 | -0.47817 | +1.69 % | bilinear moment-curvature with Masing's rule for the reversal (Masing 1926; Simo and Hughes ch. 1) |
|  | uz2 (mm) | 0.21202 | 0.21812 | +2.88 % |  |

## Large deflection

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `large-deflection-clamped-beam`: Clamped beam that stiffens in tension | uz_mid (mm) | -3.0178 | -3.0141 | +0.12 % | von Karman beam: E I w'''' - T w'' = q with T = E A / (2 L) times the integral of w'^2 (Timoshenko, Theory of Plates and Shells, sec. 2) |
| `large-deflection-end-force`: Cantilever with a large end force (elastica) | uz_tip (mm) | -71.379 | -71.561 | -0.25 % | Bisshopp and Drucker, Quart. Appl. Math. 3 (1945) 272; Mattiasson (1981) tables: dv/L = 0.714, dh/L = 0.388 at F L^2/EI = 5 |
|  | ux_tip (mm) | -38.763 | -39.044 | -0.73 % |  |
| `large-deflection-end-moment-180`: Cantilever rolled by an end moment to 180 degrees | uz_tip (mm) | -63.662 | -63.51 | +0.24 % | a constant moment gives a circle of radius E I / M (Bisshopp and Drucker 1945; NAFEMS 3D beam benchmarks) |
|  | ux_tip (mm) | -100 | -100.19 | -0.19 % |  |
| `large-deflection-end-moment-90`: Cantilever rolled by an end moment to 90 degrees | uz_tip (mm) | -63.662 | -63.671 | -0.01 % | a constant moment gives a circle of radius E I / M (Bisshopp and Drucker 1945; NAFEMS 3D beam benchmarks) |
|  | ux_tip (mm) | -36.338 | -36.376 | -0.10 % |  |

## Rubber

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `rubber-mooney-rivlin-biaxial`: mooney-rivlin rubber, biaxial stretch to about 1.5 | ux (mm) | 5.0123 | 5.0123 | +0.00 % | Mooney (1940); Rivlin (1948) |
| `rubber-mooney-rivlin-planar`: mooney-rivlin rubber, planar stretch to about 2 | ux (mm) | 10.024 | 10.024 | +0.00 % | Mooney (1940); Rivlin (1948) |
| `rubber-mooney-rivlin-uniaxial`: mooney-rivlin rubber, uniaxial stretch to about 2 | ux (mm) | 10.012 | 10.012 | -0.00 % | Mooney (1940); Rivlin (1948) |
| `rubber-neo-hookean-biaxial`: neo-hookean rubber, biaxial stretch to about 1.5 | ux (mm) | 5.0112 | 5.0112 | +0.00 % | Treloar (1943); Rivlin (1948) |
| `rubber-neo-hookean-planar`: neo-hookean rubber, planar stretch to about 2 | ux (mm) | 10.019 | 10.019 | -0.00 % | Treloar (1943); Rivlin (1948) |
| `rubber-neo-hookean-uniaxial`: neo-hookean rubber, uniaxial stretch to about 2 | ux (mm) | 10.013 | 10.013 | -0.00 % | Treloar (1943); Rivlin (1948) |
| `rubber-ogden-biaxial`: ogden rubber, biaxial stretch to about 1.5 | ux (mm) | 5.0122 | 5.0122 | -0.00 % | Ogden, Proc. R. Soc. A 326 (1972), fit to Treloar's data |
| `rubber-ogden-planar`: ogden rubber, planar stretch to about 2 | ux (mm) | 10.022 | 10.022 | -0.01 % | Ogden, Proc. R. Soc. A 326 (1972), fit to Treloar's data |
| `rubber-ogden-uniaxial`: ogden rubber, uniaxial stretch to about 2 | ux (mm) | 10.013 | 10.012 | -0.00 % | Ogden, Proc. R. Soc. A 326 (1972), fit to Treloar's data |
| `rubber-yeoh-biaxial`: yeoh rubber, biaxial stretch to about 1.5 | ux (mm) | 5.0113 | 5.0112 | -0.00 % | Yeoh, Rubber Chem. Technol. 66 (1993) |
| `rubber-yeoh-planar`: yeoh rubber, planar stretch to about 2 | ux (mm) | 10.019 | 10.019 | -0.00 % | Yeoh, Rubber Chem. Technol. 66 (1993) |
| `rubber-yeoh-uniaxial`: yeoh rubber, uniaxial stretch to about 2 | ux (mm) | 10.013 | 10.013 | -0.00 % | Yeoh, Rubber Chem. Technol. 66 (1993) |

## Orthotropic material

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `orthotropic-hoop-cylinder`: Hoop-wound thick cylinder under pressure | ur_inner (mm) | 0.031052 | 0.03105 | -0.01 % | Lekhnitskii's cylindrically anisotropic tube: u = C1 r^k + C2 r^-k, k = sqrt(C_tt / C_rr) |
|  | ur_outer (mm) | 0.0137 | 0.013697 | -0.02 % |  |
| `orthotropic-off-axis`: Ply pulled at 30 degrees to its fibres | ux_axial (mm) | 0.047083 | 0.047083 | -0.00 % | Lekhnitskii, Theory of Elasticity of an Anisotropic Body; Jones, Mechanics of Composite Materials, ch. 2 |
|  | ux_shear (mm) | -0.059178 | -0.059178 | +0.00 % |  |
| `orthotropic-plate-modes`: Natural frequencies of a simply supported orthotropic plate | f1 (Hz) | 262.22 | 261.57 | -0.25 % | f = pi/2 sqrt((D11 (m/a)^4 + 2 H (m n / a b)^2 + D22 (n/b)^4) / (rho h)) (Leissa, Vibration of Plates, NASA SP-160) |
|  | f2 (Hz) | 516.44 | 515.38 | -0.21 % |  |
|  | f3 (Hz) | 876.54 | 872.27 | -0.49 % |  |
| `orthotropic-plate-pressure`: Simply supported orthotropic plate under pressure | uz_mid (mm) | -0.1818 | -0.1826 | -0.44 % | Navier's double series for the specially orthotropic plate (Timoshenko and Woinowsky-Krieger, ch. 11) |
| `orthotropic-ply-strength`: Strength of a ply pulled at 30 degrees to its fibres | sf | 1.5068 | 1.5068 | +0.00 % | Abaqus Analysis User's Manual, Plane stress orthotropic failure measures; ply strengths: NCAMP CAM-RP-2010-002 ([link](http://abaqusdocs.eait.uq.edu.au/v6.9ef/books/usb/pt05ch19s02abm04.html)) |
|  | sf_max_stress | 2.1154 | 2.1154 | +0.00 % |  |
|  | s2 (MPa) | 25 | 25 | -0.00 % |  |
|  | t12 (MPa) | -43.301 | -43.301 | +0.00 % |  |
| `orthotropic-shell-modes`: Natural frequencies of a simply supported orthotropic plate, shell elements | f1 (Hz) | 262.22 | 261.34 | -0.33 % | f = pi/2 sqrt((D11 (m/a)^4 + 2 H (m n / a b)^2 + D22 (n/b)^4) / (rho h)) (Leissa, Vibration of Plates, NASA SP-160) |
|  | f2 (Hz) | 516.44 | 514.54 | -0.37 % |  |
|  | f3 (Hz) | 876.54 | 871.79 | -0.54 % |  |

## Motion over time

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `transient-cantilever-step`: Sudden tip load on a cantilever | uz_quarter (mm) | 0.13124 | 0.13099 | -0.19 % | Euler-Bernoulli modal superposition (Blevins table 8-1 mode shapes) |
|  | uz_half (mm) | 0.25003 | 0.24939 | -0.25 % |  |
| `transient-rod-step`: Stress wave in a bar: sudden end force | u_t1 (mm) | 0.05 | 0.049991 | -0.02 % | d'Alembert wave solution: u(L) = 2 F L/(E A) at t = 2 L/c, c = sqrt(E/rho) |
|  | u_t2 (mm) | 0.1 | 0.099231 | -0.77 % |  |
| `transient-sdof-damped`: Sudden force on one mass with damping | u_peak1 (mm) | 0.18545 | 0.18553 | +0.04 % | u(peak) = F/k (1 + exp(-n pi z / sqrt(1-z^2))) |
|  | u_peak2 (mm) | 0.16239 | 0.16246 | +0.04 % |  |
| `transient-sdof-step`: Sudden force on one mass | u_quarter (mm) | 0.099991 | 0.10002 | +0.03 % | u(t) = F/k (1 - cos wn t) |
|  | u_half (mm) | 0.2 | 0.20008 | +0.04 % |  |

## Thin shells

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `shell-cylinder-pressure`: Thin cylinder under internal pressure, shell elements, quarter model | hoop (MPa) | 100 | 100.53 | +0.53 % | Thin-shell membrane theory (hoop stress p R/t, radial growth p R_i R_mid/(E t)); Timoshenko & Woinowsky-Krieger, Theory of Plates and Shells, ch. 15 |
|  | u_radial (mm) | 0.05025 | 0.050325 | +0.15 % |  |
| `shell-plate-clamped-pressure`: Clamped square plate under pressure, shell elements | w_centre (mm) | 0.13817 | 0.13701 | -0.84 % | Timoshenko & Woinowsky-Krieger, Theory of Plates and Shells, art. 44, table 35: w = 0.00126 p a^4/D, edge moment 0.0513 p a^2 |
|  | s_edge (MPa) | 30.8 | 30.975 | +0.57 % |  |
| `shell-plate-ss-modes`: Natural frequencies of a simply supported square plate, shell elements | f1 (Hz) | 239.93 | 238.98 | -0.40 % | Navier: f_mn = (pi/2)(m^2+n^2)/a^2 sqrt(D/(rho t)); Blevins, Formulas for Natural Frequency and Mode Shape, table 11-4 |
|  | f2 (Hz) | 599.83 | 598 | -0.30 % |  |
|  | f4 (Hz) | 959.73 | 955.15 | -0.48 % |  |

## Tube frames

| Case | Value | Textbook | CalculiX | Difference | Source |
|---|---|---|---|---|---|
| `frame-beam-self-weight`: Simply supported beam under its own weight | uz_mid (mm) | -0.60163 | -0.60163 | -0.00 % | Roark table 8.1 / Timoshenko: midspan deflection 5 w L^4 / 384 EI, each reaction w L / 2 |
|  | R_A (N) | 61.607 | 61.607 | -0.00 % |  |
| `frame-l-cantilever`: L-shaped tube cantilever loaded out of its plane: bending and torsion together | uz_C (mm) | -11.128 | -11.128 | -0.00 % | Castigliano: P a^3/3EI + P b^3/3EI + P a b^2/GJ; Roark, Formulas for Stress and Strain, ch. 8 |
|  | torque_A (N mm) | 1.5e+05 | 1.5e+05 | +0.00 % |  |
| `frame-portal-sway`: Portal frame with fixed feet under a side load | ux_B (mm) | 1.0734 | 1.0778 | +0.41 % | Slope-deflection, Kleinlogel Rigid Frame Formulas: sway = H h^3/(12 EI) (3k+2)/(6k+1), base moment H h (3k+1)/(2 (6k+1)) |
|  | M_A (N mm) | -71429 | -71599 | -0.24 % |  |
