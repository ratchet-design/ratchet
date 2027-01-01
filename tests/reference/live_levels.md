# How close the live number is to the full Check

Measured on 2026-12-22 with `tests/live_levels.py` on commit 8dfed2c6. `tests/live_levels_table.py` wrote `live_levels.json`, which holds every number below and more.

- **Parts.** 100 real STEP files were uploaded and given a simple setup by a script: held at one face, pushed at another. 43 parts were also run through the full Check: 31 of the uploads, and 12 shipped examples with their own setup.
- **Levels.** *Live* is the first quick mesh. *Refined* is the finer pass that follows by itself. *Checked* is the full Check with at least two meshes.
- **Setups.** *Plain* judges the highest stress anywhere. *Judged* leaves out the places beside the support and the load, as the page offers. 13 parts have both, so some parts stand in the table twice.
- **Safety factor.** It is yield divided by peak stress, so it is off by the same share as the stress.

## What the rule said at each level

| | Upload's first mesh | After a dimension changed (the mesh aims at 3,500 nodes live and 21,000 refined; small details can force more) |
|---|---|---|
| Refined, "the real peak can be up to 6 % higher" | held on 23 of 24 parts | held on 21 of 22 parts |
| Live, away from supports and with a mesh that is fine enough | no range named; checked peak -7.5 to +26.6 % from it, middle value +2 % | no range named; -7.5 to +26.6 %, middle value +2 % |
| Live, flagged "too coarse at the peak" | checked peak up to 218 % higher | up to 258 % higher |
| Refined, flagged "too coarse at the peak" | up to 91 % higher | up to 67 % higher |
| Mass | the same at every level | the same at every level |
| Movement, live | up to 22 % too small, middle value 2 % | up to 33 % too small, middle value 3 % |
| Movement, refined | up to 10 % too small | up to 6 % too small |

- The range names only how much *higher* the real peak can be. A checked peak that is lower than shown counts as held.
- The one miss is `occt-linkrods`: its checked peak is 10 to 17 % above the refined one. That Check stopped at the node limit before its number settled.
- The rule for "too coarse" and the 6 % were chosen on these same parts. On new parts the 6 % did not hold often enough, see below, and the page no longer names it.
- Beside a support, a joint or a sharp corner the peak rises with every finer mesh. There the page names no range and says that the Check decides.

## The same rule on new parts

The 6 % was chosen on the parts above, so 30 more uploads were picked by a list before anyone had looked at them (11 freeform, 6 sheet metal, 6 turned, 7 other) and measured with the rule unchanged, on commit d029b377. `live_levels_blind.json` holds the numbers. 26 parts have a full Check with a number. One file cannot be meshed and says why. On the other three the Check ran out of memory and said so. Run again since the finished passes are kept, `fc2-wallhungtoilet` ends with a safety factor of 218 (346 s) and `v0-fs-hotend-mount-drop-effect-xg` with 55 (808 s), both not settled and safe by a wide margin; they are not in the counts.

| | Upload's first mesh | After a dimension changed |
|---|---|---|
| Checked peak at most 6 % above the refined one | on 10 of 12 parts (83 %) | on 9 of 12 parts (75 %) |
| The same, only Checks that settled | on 7 of 7 | on 6 of 6 |
| Farthest above | 14 % | 30 % |

**It held on under 90 %, so the page names no range any more, at no level.** It says that the check decides. A part counts as held only when it held for both of its setups. Every miss is a part whose Check had not settled either.

One of these numbers was a fault: the refined mesh of fc2-nema-17-stepper-motor-47mm (judged) had four elements around its 5 mm shaft, and the engine set the edges of inverted elements straight, which took about 40 % of the shaft away. The part moved 54 % too far. Since d0ec3a48 the engine sees an edge that cuts away over a quarter of the thickness of a shaft, pin or tube and makes that mesh again with finer elements there; if that fails, the result carries a warning. The table keeps the number as it was measured. Without that number the rule holds on 10 of 12 parts after a change as well, so the verdict stays.

"Higher" is how far the checked peak lies above the shown one, "more movement" how far the part moved beyond the shown one. The last two columns say what the rule would have said about the refined peak.

| Part | Setup | Peak MPa: live / refined / checked | Checked higher than live / refined, % | Than refined after a change, % | More movement than live / refined, % | Refined | After a change | Check |
|---|---|---|---|---|---|---|---|---|
| brep-127460-0dbc2c47-0 | plain | 39.6 / 40.52 / 40.47 | +2.2 / -0.1 | -0.1 | +0.3 / +0.0 | within 6 % | within 6 % | settled |
| brep-127460-0dbc2c47-0 | judged | 39.6 / 40.51 / 40.47 | +2.2 / -0.1 | -0.1 | +0.3 / +0.0 | within 6 % | within 6 % | settled |
| brep-138756-a39897f4-0 | plain | 126.5 / 124.5 / 158.3 | +25.2 / +27.2 | +27.2 | +1.9 / +1.1 | too coarse | too coarse | not settled |
| brep-138756-a39897f4-0 | judged | 126.5 / 124.5 / 158.3 | +25.2 / +27.2 | +27.2 | +1.9 / +1.1 | too coarse | too coarse | not settled |
| case-sheet-05 | judged | 270.7 / 231.6 / 280.1 | +3.5 / +20.9 | +17.9 | +5.3 / +12.0 | beside a support | beside a support | not settled |
| case-sheet-07 | plain | 23.02 / 27.54 / 41.02 | +78.2 / +49.0 | +49.1 | +13.8 / +4.4 | too coarse | too coarse | not settled |
| case-sheet-07 | judged | 23.02 / 27.59 / 30.26 | +31.4 / +9.7 | +9.8 | +13.8 / +4.6 | too coarse | too coarse | not settled |
| case-sheet-11 | judged | 24.55 / 23.1 / 23.08 | -6.0 / -0.1 | +1.4 | +7.7 / +5.7 | within 6 % | within 6 % | settled |
| case-sheet-13 | judged | 1.779 / - / 1.762 | -0.9 / - | +0.3 | +17.1 / - | - | within 6 % | settled |
| case-sheet-15 | judged | 8.747 / 9.002 / 11.44 | +30.8 / +27.0 | +23.3 | +8.7 / +13.6 | beside a support | beside a support | not settled |
| case-sheet-18 | judged | 2.528 / 2.496 / 2.62 | +3.6 / +4.9 | +4.9 | +0.8 / +0.2 | beside a support | beside a support | settled |
| fc2-futaba3003-horn-bolt-short-version | judged | 15.56 / 14.91 / 14.66 | -5.8 / -1.7 | -0.0 | +4.8 / +0.6 | within 6 % | within 6 % | settled |
| fc2-gt2-16t | plain | 18.39 / 29 / 35.78 | +94.6 / +23.4 | +23.4 | +9.9 / +4.2 | too coarse | too coarse | not settled |
| fc2-gt2-16t | judged | 18.39 / 29 / 35.78 | +94.6 / +23.4 | +23.4 | +9.9 / +4.2 | too coarse | too coarse | not settled |
| fc2-key-ring-18-9mm | plain | 169.4 / 188.8 / 147.7 | -12.8 / -21.8 | -21.8 | +24.6 / +1.3 | too coarse | too coarse | not settled |
| fc2-key-ring-18-9mm | judged | 169.4 / 188.8 / 147.7 | -12.8 / -21.8 | -21.8 | +24.6 / +1.3 | too coarse | too coarse | not settled |
| fc2-nema-17-stepper-motor-47mm | plain | 63.33 / 58.3 / 57.34 | -9.5 / -1.6 | -7.6 | +11.1 / +0.2 | within 6 % | within 6 % | not settled |
| fc2-nema-17-stepper-motor-47mm | judged | 11.7 / 10.65 / 9.816 | -16.1 / -7.8 | +18.5 | +11.1 / -35.3 | too coarse | **over 6 %** | not settled |
| fc2-slab-adjustable-scaffolder | judged | 853.6 / 844.8 / 816.9 | -4.3 / -3.3 | -3.3 | +2.5 / +0.2 | beside a support | beside a support | settled |
| fc2-sm-s4303r-big-rounded-horn | judged | 7.224 / 6.168 / 6.251 | -13.5 / +1.4 | +1.4 | -11.5 / +4.4 | within 6 % | within 6 % | not settled |
| fc2-t-type-square-nut-20s-m5 | judged | 2.749 / 3.372 / 3.364 | +22.4 / -0.2 | +1.8 | +1.8 / +0.9 | beside a support | within 6 % | not settled |
| fc2-xtal-through-hole | plain | 3.822 / 5.408 / 5.511 | +44.2 / +1.9 | +1.9 | +2.6 / +0.3 | within 6 % | within 6 % | settled |
| fc2-xtal-through-hole | judged | 2.54 / 2.586 / 2.588 | +1.9 / +0.1 | +0.1 | +2.6 / +0.4 | within 6 % | within 6 % | settled |
| kcl-68095k348-flange | judged | 1.387 / 1.279 / 1.306 | -5.8 / +2.1 | +2.1 | +2.9 / +0.2 | within 6 % | beside a support | settled |
| kcl-95479a127-hex-nut | judged | 7.376 / 8.309 / 9.501 | +28.8 / +14.3 | +30.4 | +4.2 / +2.3 | **over 6 %** | **over 6 %** | not settled |
| mini-mini-heatsink | judged | 2.561 / 2.974 / 2.932 | +14.5 / -1.4 | -1.4 | +6.1 / +0.4 | too coarse | too coarse | settled |
| mini-mini-steel-sheet | judged | 2.386 / - / 2.322 | -2.7 / - | - | -1.1 / - | - | - | not settled |
| mini-mini-x-carriage | judged | 7.866 / 9.535 / 8.799 | +11.9 / -7.7 | -7.7 | +12.3 / +4.1 | too coarse | too coarse | not settled |
| mini-mini-z-bottom-cable-cover | judged | 7.02 / 7.028 / 6.973 | -0.7 / -0.8 | +1.2 | +3.9 / +0.1 | within 6 % | within 6 % | settled |
| mini-mini-z-bottom-cover | judged | 1.6 / 1.471 / 1.644 | +2.8 / +11.7 | +11.7 | +32.1 / +13.4 | **over 6 %** | **over 6 %** | not settled |
| occwl-example | plain | 10.2 / 5.285 / 4.668 | -54.2 / -11.7 | -13.1 | +4.7 / +3.1 | too coarse | too coarse | not settled |
| odri-motor-antigravity-4004-custom-shaft | judged | 0.8455 / 0.7133 / 0.6606 | -21.9 / -7.4 | -8.7 | -3.5 / -1.6 | within 6 % | beside a support | settled |
| v0-hotend-mount-dragonfly-bmo | plain | 0.9891 / 1.661 / 1.636 | +65.4 / -1.5 | +4.5 | +13.2 / +1.7 | within 6 % | within 6 % | not settled |
| v0-hotend-mount-dragonfly-bmo | judged | 0.6681 / 0.7402 / 0.7511 | +12.4 / +1.5 | +3.0 | +13.2 / +1.4 | within 6 % | within 6 % | not settled |

## Movement

A mesh with one long element through a thin wall cannot bend like the part, so the part moves more than it says. The share of the energy that the mesh holds wrongly shows it (`stiff_pct`, `trust.py`).

- **Live** stays too small on such parts: 21 of 55 parts were more than 5 % short, the worst 32 %. Four times as many nodes did not cure it and cost seconds. So the page and the tools say that the deflection is probably larger. They say it on 33 of the 55 parts: on 20 of those 21 (the other one is 6 % short), and on 4 parts that were right within 2 %.
- **Refined** now puts its elements where the energy is held wrongly. More than 2 % short: 5 of 54 parts, before 14. More than 5 % short: 1 of 54, before 5. That one is 7.9 % short and says so. The middle mesh has 12,057 nodes, before 10,697.
- The tables above were measured before this new sizing. The refined stress has not been compared with the Check on new parts since.

## The uploads

99 of 100 files opened and 88 gave a live number. The first one came after 5 s (middle value) and within 31 s for 9 of 10 parts, in a cloud container with 2 threads. The other 12 end with a message that names the cause:

- 6 files hold several solids that are not joined.
- 2 files hold a loose piece that nothing holds.
- 3 files cannot be meshed: faces that cross, or folded elements.
- 1 file has a face that cannot be triangulated, so it does not open.

## Not run, or taken from another run

- No full Check in this table: `loop-f-clevis-tab-01` and `loop-f-sprocket-carrier-01` (more memory than the test machine had, or stopped to free it).
- `fc-leadscrew-bracket`, `turned-piston` and `fillet-pocket-grid` had none either, because the finished passes were lost when the next one ran out of memory. Since d117d28c they end with a result: safety factor 15.95 (514 s, not settled, the last pass moved the peak by 14.8 %), 17.1 (818 s, settled) and 64.6 (95 s). They are not in the counts above.
- The Check of `conn-bearing-01` (contact) took over 30 minutes and ran again from a coarser mesh. Its first refined pass was stopped after 600 s; repeated, it took 545 s.
- The Checks of `occt-linkrods` and `loop-f-brake-pedal-01` come from the round before, with the same setup. The live and refined numbers of 11 parts were measured again on commit 4b627c39.

## Every part

"Higher" is how far the checked peak lies above the shown one.

| Part | Setup | Safety factor: live / refined / checked | Peak MPa: live / refined / checked | Checked higher than live / refined, % | After a change, % | Movement mm: live / refined / checked | Mass g | Live said | Refined said | Check |
|---|---|---|---|---|---|---|---|---|---|---|
| blade-impeller | judged | 30.5 / 18.3 / 9.57 | 8.205 / 13.67 / 26.11 | +218.2 / +91.0 | +258.2 / +67.2 | 0.00102 / 0.00103 / 0.00103 | 190.6 | too coarse | too coarse | not settled |
| blade-turbine | judged | 2.67 / 2.65 / 2.64 | 93.47 / 94.51 / 94.74 | +1.4 / +0.2 | +3.8 / -0.9 | 0.315 / 0.318 / 0.318 | 214.4 | beside a support | beside a support | settled |
| conn-bearing-01 | example | - / - / - | -9.187 / -9.574 / -9.533 | +3.8 / -0.4 | +3.8 / -0.4 | - / - / - | 222.2 | beside a support | beside a support | settled |
| conn-shaft-01 | example | - / - / - | 113.6 / 112.7 / 111 | -2.3 / -1.5 | -2.3 / -1.5 | - / - / - | 493 | no range | up to 6 %: held | settled |
| fc-corner-bracket | plain | 22.5 / 21.6 / 22 | 11.09 / 11.57 / 11.37 | +2.6 / -1.7 | +1.7 / -2.1 | 0.00117 / 0.00118 / 0.00119 | 17.4 | no range | up to 6 %: held | settled |
| fc-corner-bracket | judged | 22.5 / 21.7 / 22 | 11.09 / 11.5 / 11.37 | +2.6 / -1.1 | +15.7 / -1.4 | 0.00117 / 0.00118 / 0.00119 | 17.4 | no range | up to 6 %: held | settled |
| fc-linear-bearing | plain | 60.6 / 43.6 / 45.8 | 4.126 / 5.736 / 5.458 | +32.3 / -4.8 | +41.8 / +3.5 | 0.000889 / 0.000903 / 0.000911 | 43.53 | too coarse | too coarse | not settled |
| fc-linear-bearing | judged | 63.7 / 55.5 / 58.5 | 3.926 / 4.502 / 4.277 | +8.9 / -5.0 | +14.5 / -5.5 | 0.000889 / 0.000902 / 0.000911 | 43.53 | beside a support | up to 6 %: held | not settled |
| fc-motor-bracket | plain | 28.3 / 19 / 15.3 | 8.822 / 13.18 / 16.33 | +85.1 / +23.9 | +88.0 / +20.9 | 0.00306 / 0.00308 / 0.0031 | 102.9 | too coarse | too coarse | not settled |
| fc-motor-bracket | judged | 28.3 / 22.3 / 22.6 | 8.822 / 11.22 / 11.06 | +25.4 / -1.4 | +27.3 / -5.2 | 0.00306 / 0.00308 / 0.00308 | 102.9 | too coarse | too coarse | settled |
| fc-rect-tube | judged | 8.21 / 6.09 / 5.78 | 30.44 / 41.03 / 43.26 | +42.1 / +5.4 | +44.9 / +5.4 | 0.0066 / 0.00696 / 0.00721 | 331.3 | beside a support | too coarse | not settled |
| fc-servo-horn | judged | 142 / 138 / 147 | 1.756 / 1.81 / 1.701 | -3.1 / -6.0 | -3.1 / -6.0 | 2.76e-05 / 2.9e-05 / 2.95e-05 | 7.573 | too coarse | up to 6 %: held | not settled |
| fc-servo-screw | judged | 4.65 / 4.76 / 4.78 | 53.73 / 52.58 / 52.28 | -2.7 / -0.6 | -2.7 / -0.6 | 0.00352 / 0.00363 / 0.0037 | 0.1268 | no range | up to 6 %: held | settled |
| fc-shaft-support-shf | judged | 41.8 / 35.5 / 34.2 | 5.979 / 7.04 / 7.314 | +22.3 / +3.9 | +21.6 / +4.3 | 0.000342 / 0.000353 / 0.000355 | 45.62 | too coarse | up to 6 %: held | settled |
| fc-tab-washer | judged | 237 / 192 / 177 | 1.055 / 1.299 / 1.416 | +34.1 / +8.9 | +50.5 / +3.5 | 1.47e-05 / 1.63e-05 / 1.79e-05 | 31.33 | too coarse | beside a support | not settled |
| fillet-ribbed-boss | judged | 187 / 191 / 187 | 1.335 / 1.309 / 1.337 | +0.1 / +2.1 | +0.1 / +2.1 | 4.42e-05 / 5.16e-05 / 5.36e-05 | 146.3 | beside a support | beside a support | not settled |
| fillet-rounded-block | judged | 60.6 / 55.3 / 54.8 | 4.126 / 4.522 / 4.563 | +10.6 / +0.9 | +11.0 / +1.8 | 0.000505 / 0.00051 / 0.000512 | 198.5 | beside a support | up to 6 %: held | not settled |
| free-bone | plain | 1.09 / 1.09 / 1.06 | 229.7 / 230.3 / 235.2 | +2.4 / +2.1 | +2.4 / +2.1 | 0.369 / 0.37 / 0.371 | 230.9 | no range | up to 6 %: held | settled |
| free-bone | judged | 1.09 / 1.09 / 1.06 | 229.7 / 230.3 / 235.2 | +2.4 / +2.1 | +2.4 / +2.1 | 0.369 / 0.37 / 0.371 | 230.9 | no range | up to 6 %: held | settled |
| free-ergo-grip | plain | 5.88 / 5.83 / 5.82 | 42.54 / 42.86 / 42.96 | +1.0 / +0.2 | +1.0 / +0.2 | 0.0778 / 0.0779 / 0.0779 | 433.1 | no range | up to 6 %: held | settled |
| free-ergo-grip | judged | 5.88 / 5.82 / 5.82 | 42.54 / 42.97 / 42.96 | +1.0 / -0.0 | +1.0 / -0.0 | 0.0778 / 0.0779 / 0.0779 | 433.1 | no range | up to 6 %: held | settled |
| free-spline-pipe | plain | 7.1 / 6.53 / 6.33 | 35.23 / 38.3 / 39.52 | +12.2 / +3.2 | +13.9 / +0.6 | 0.183 / 0.19 / 0.191 | 99.94 | no range | up to 6 %: held | settled |
| free-spline-pipe | judged | 7.1 / 6.69 / 6.36 | 35.23 / 37.39 / 39.31 | +11.6 / +5.1 | +28.4 / +3.7 | 0.183 / 0.19 / 0.191 | 99.94 | no range | up to 6 %: held | settled |
| free-twisted-lever | plain | 1.51 / 1.64 / 1.63 | 165.3 / 152.4 / 153 | -7.5 / +0.4 | -7.5 / +0.4 | 0.418 / 0.412 / 0.412 | 138.4 | no range | up to 6 %: held | settled |
| free-twisted-lever | judged | 1.51 / 1.62 / 1.63 | 165.3 / 154.1 / 153 | -7.5 / -0.7 | -7.5 / -0.7 | 0.418 / 0.412 / 0.412 | 138.4 | no range | up to 6 %: held | settled |
| free-volute | judged | 1.45 / 1.05 / 0.83 | 172.6 / 238.1 / 301.2 | +74.5 / +26.5 | +74.5 / +26.5 | 0.536 / 0.563 / 0.573 | 311 | too coarse | too coarse | not settled |
| loop-b-clamped-plate-01 | example | - / - / - | 249.4 / 272.7 / 284.7 | +14.2 / +4.4 | +14.2 / +4.4 | - / - / - | 77.06 | beside a support | beside a support | settled |
| loop-b-lame-cylinder-01 | example | - / - / - | 232.1 / 231.7 / 231.7 | -0.2 / +0.0 | -0.2 / +0.0 | - / - / - | 73.98 | beside a support | beside a support | settled |
| loop-b-rotating-ring-01 | example | - / - / - | 90 / 89.79 / 89.84 | -0.2 / +0.1 | -0.2 / +0.1 | - / - / - | 73.98 | beside a support | beside a support | settled |
| loop-b-shaft-torsion-01 | example | - / - / - | 225.7 / 223.1 / 221 | -2.1 / -0.9 | -1.2 / -0.9 | - / - / - | 246.5 | no range | up to 6 %: held | settled |
| loop-f-battery-bracket-01 | example | 4.14 / 4.35 / 4.33 | 66.69 / 63.47 / 63.78 | -4.4 / +0.5 | -4.6 / +0.6 | - / - / - | 145.4 | beside a support | up to 6 %: held | settled |
| loop-f-brake-pedal-01 | example | 6.52 / 6.76 / 6.76 | 77.19 / 74.4 / 74.41 | -3.6 / +0.0 | -3.8 / +0.5 | - / - / - | 178.1 | beside a support | up to 6 %: held | settled |
| loop-f-rocker-arm-01 | example | 1.65 / 1.63 / 1.62 | 262.9 / 266.8 / 267.8 | +1.9 / +0.4 | -0.9 / -0.0 | - / - / - | 224.4 | no range | up to 6 %: held | settled |
| nafems-le10 | example | - / - / - | -5.437 / -5.489 / -5.391 | -0.8 / -1.8 | -0.8 / -1.8 | - / - / - | 2.566e+07 | too coarse | too coarse | settled |
| nasty-knife-edge | judged | 40.9 / 41.1 / 43.5 | 6.109 / 6.076 / 5.743 | -6.0 / -5.5 | -3.1 / -9.0 | 0.000621 / 0.000625 / 0.000628 | 33.68 | beside a support | up to 6 %: held | not settled |
| nasty-sliver-steps | judged | 8.84 / 11.5 / 11.4 | 28.28 / 21.72 / 21.9 | -22.6 / +0.8 | -22.6 / +0.8 | 0.00717 / 0.00725 / 0.00727 | 94.17 | beside a support | up to 6 %: held | settled |
| nist-ctc-05 | plain | 2.98 / 2.88 / 2.35 | 83.88 / 86.72 / 106.2 | +26.6 / +22.5 | +26.6 / +22.5 | 0.21 / 0.224 / 0.231 | 9.965e+04 | no range | too coarse | not settled |
| nist-ctc-05 | judged | 3.11 / 2.89 / 2.95 | 80.37 / 86.44 / 84.64 | +5.3 / -2.1 | +5.3 / -2.1 | 0.21 / 0.224 / 0.231 | 9.965e+04 | no range | too coarse | not settled |
| nist-d2mi-bracket | judged | 144 / 155 / 161 | 1.735 / 1.616 / 1.557 | -10.2 / -3.6 | -10.2 / -3.6 | 2.53e-05 / 2.58e-05 / 2.57e-05 | 179.5 | too coarse | beside a support | settled |
| nist-ftc-06 | plain | 34 / 36.2 / 33.2 | 7.361 / 6.903 / 7.523 | +2.2 / +9.0 | +2.2 / +9.0 | 0.00258 / 0.00287 / 0.00288 | 2.609e+04 | too coarse | too coarse | not settled |
| nist-ftc-06 | judged | 34 / 30.9 / 33.2 | 7.361 / 8.091 / 7.523 | +2.2 / -7.0 | +2.2 / -7.0 | 0.00258 / 0.00287 / 0.00288 | 2.609e+04 | too coarse | too coarse | not settled |
| nist-ftc-09 | judged | 85.5 / - / 86.6 | 2.924 / - / 2.887 | -1.3 / - | -1.3 / - | 6.6e-05 / - / 6.62e-05 | 1071 | beside a support | - | not settled |
| nist-ftc-11 | judged | 142 / 145 / 145 | 1.761 / 1.723 / 1.719 | -2.4 / -0.2 | -3.7 / -0.4 | 2.48e-05 / 2.47e-05 / 2.47e-05 | 40.26 | beside a support | up to 6 %: held | settled |
| occt-linkrods | plain | 1.21 / 1.13 / 1.03 | 206.3 / 220.6 / 243.8 | +18.1 / +10.5 | +14.7 / +16.5 | 0.00922 / 0.00929 / 0.00937 | 0.03019 | no range | up to 6 %: **missed** | not settled |
| occt-linkrods | judged | 1.21 / 1.15 / 1.03 | 206.3 / 217.5 / 243.8 | +18.1 / +12.1 | +14.6 / +15.5 | 0.00922 / 0.00927 / 0.00937 | 0.03019 | no range | up to 6 %: **missed** | not settled |
| plate-hole-01 | example | - / - / - | 241 / 241.5 / 240.6 | -0.2 / -0.4 | +0.1 / -0.4 | - / - / - | 185.3 | no range | up to 6 %: held | settled |
| plate-size-01 | example | 1.43 / 1.43 / 1.43 | 244.1 / 243.9 / 244.5 | +0.2 / +0.2 | +0.2 / -0.2 | - / - / - | 185.3 | no range | up to 6 %: held | settled |
| sheet-l-bracket | judged | 7.33 / 4.82 / 4.82 | 34.12 / 51.85 / 51.88 | +52.1 / +0.1 | +57.7 / +1.2 | 0.00907 / 0.00986 / 0.01 | 32.65 | too coarse | too coarse | settled |
| sheet-u-channel-slots | plain | 1.95 / 1.9 / 1.84 | 128 / 131.6 / 136 | +6.2 / +3.4 | +6.2 / +3.4 | 0.15 / 0.181 / 0.183 | 112.5 | too coarse | too coarse | settled |
| sheet-u-channel-slots | judged | 2.51 / 1.88 / 1.84 | 99.78 / 133.2 / 136 | +36.3 / +2.1 | +36.3 / +2.1 | 0.15 / 0.181 / 0.183 | 112.5 | beside a support | beside a support | settled |
| sheet-z-bracket | plain | 3.04 / 2.84 / 2.45 | 82.24 / 87.88 / 102.2 | +24.2 / +16.2 | +32.4 / +16.4 | 0.138 / 0.14 / 0.142 | 49.45 | beside a support | too coarse | not settled |
| sheet-z-bracket | judged | 3.04 / 2.84 / 2.73 | 82.24 / 87.89 / 91.73 | +11.5 / +4.4 | +18.9 / +3.4 | 0.138 / 0.14 / 0.142 | 49.45 | beside a support | up to 6 %: held | settled |
| thin-enclosure | judged | 20.2 / 20.4 / 20.4 | 12.38 / 12.28 / 12.25 | -1.1 / -0.3 | -1.1 / -0.3 | 0.00172 / 0.00173 / 0.00174 | 213.9 | beside a support | beside a support | settled |
| turned-flange | judged | 250 / 249 / 250 | 1 / 1.003 / 1.002 | +0.2 / -0.1 | -2.2 / -0.7 | 6.66e-05 / 6.75e-05 / 6.73e-05 | 815.5 | no range | up to 6 %: held | settled |
| turned-stepped-shaft | plain | 16.1 / 15.6 / 15.8 | 15.5 / 15.97 / 15.84 | +2.2 / -0.8 | +2.2 / -0.8 | 0.00679 / 0.00694 / 0.00694 | 305.7 | no range | up to 6 %: held | settled |
| turned-stepped-shaft | judged | 16.1 / 15.4 / 15.8 | 15.5 / 16.19 / 15.84 | +2.2 / -2.2 | +2.2 / -2.2 | 0.00679 / 0.00693 / 0.00694 | 305.7 | no range | up to 6 %: held | settled |
