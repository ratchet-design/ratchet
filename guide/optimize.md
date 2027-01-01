# Making a part lighter

**By dimensions: `optimize_size(part_id, optimize)`.** For a part whose `cad/part.py` reads `cad/params.json` (chapter `design`). An uploaded STEP needs dimensions first: `edit_step` or `rebuild_part` gives it some. It finds the lightest set of dimensions that keeps every limit: coarse runs first, then full runs of the best.
```json
{"params": {"t": [3, 8], "w": [30, 50]}, "round": {"t": [3, 4, 5, 6, 8], "w": 0.5}, "objective": "mass", "runs": 12, "confirm": 2, "limits": [{"probe": "tip_uz", "min": -1.5}]}
```
- `params`: name and [lowest, highest] value. `limits`: a probe of the setup with `min` or `max`; `{"setup": "setup-buckle.json", "probe": "bf1", "min": 4}` takes it from another setup file of the part.
- `round`: only sizes one can buy or make: a step (0.5) or a list (plate thicknesses). Leave it out for any size.
- The setup's `criteria` and `fatigue` always count as limits; at least one limit is needed.
- Regions do not move with the dimensions: name faces that stay where they are, or a plane or box that still touches the part at every size. A design whose region finds nothing stops the run.

**By removing material: `optimize_topology(part_id, topology, process)`.** Needs a finished static job on a solid part. One background job: optimisation, a rebuild that can be made, a full solve of the rebuilt part, a DFM check and the CAD files.
```json
{"volume_fraction": 0.4, "keep": ["BOSSES", "PADS"], "extrude": "z"}
```
- `volume_fraction`: the share of the volume to keep. Ask the user; never assume one.
- `keep`: regions of the static setup that must stay solid: bolt bosses, hub, rim, teeth, clamp areas. Without it only the held and loaded faces stay.
- `extrude` (x, y, z): cut-outs straight through, for plates. A cnc_3axis, turning, mill_turn or sheet_metal process needs it.
- `cyclic` {`axis`, `n`, `center`}: n equal sectors, for turning parts. Give their static setup one step per load direction within one sector. `mirror` {`axis`, `at`}: symmetry about a plane.
- `coarse_start: true` (only with the Ratchet Solver): the search starts on larger elements, which saves time on a fine mesh.
- `filter_mm` (thinnest bar, default 2 x the coarse mesh), `max_iter` (default 120), `er`, `penalty`, `xmin`: leave out unless a message asks.
- The model should be the full block the part may fill, not a part that is thin already. Not with gravity or centrifugal loads, supports with a stiffness or that move, or shells.

Poll job_status (it shows the stage), then job_results: tell the user the mass before and after and whether the rebuilt part passed.
