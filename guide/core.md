# Ratchet: finite-element analysis (FEA) of a part

Units: mm, N, MPa, tonne/mm3 (steel density 7.85e-9), s; temperatures in C. This text is enough for a plain static analysis. Every other kind has a chapter with its format, limits and an example: read it with `get_workflow("<chapter>")` BEFORE you write that setup (several at once: `get_workflow("vibration, assembly")`). A key the setup format does not have is refused, so do not guess keys.

| Chapter | Read it when |
|---|---|
| `loads` | more than force, pressure or distributed (remote, bearing, spin, own weight, liquid, a moved support), a support that is not rigid or holds a cylinder, several load cases, combinations |
| `mesh` | small fillets, local refinement, a result that is "Not proven yet", a stress peak at a hole or an edge |
| `modal` | natural frequencies |
| `buckle` | buckling |
| `vibration` | harmonic, random or shock response, damping, preload before a vibration run |
| `nonlinear` | metal that yields, large deflection, rubber, layered or printed (orthotropic) material |
| `transient` | motion over time: a sudden load, a pulse, a drop |
| `heat` | temperatures (thermal) and the stresses they cause (thermal_stress), steady or over time |
| `assembly` | other bodies the part touches: glued, contact, bolts, pins |
| `joints` | whether bolts and fillet welds at the supports hold (size, class, leg), without modelling them |
| `sheet-metal` | thin sheet of constant thickness, solved as shells |
| `frame` | tube frames and trusses (no STEP file) |
| `fatigue` | loads that repeat |
| `print` | 3D-printed (FDM) parts |
| `design` | designing a new part: concepts, DFM rules, hand calculations, parametric CAD, design changes with a quick preview, editing a STEP file |
| `optimize` | making a part lighter (size or topology) |

## Order of steps
1. **Part.** STEP file on this PC: `import_step(path)`; its reply holds step 2 too. Otherwise `create_upload(name)`: give the user the upload_page link, or with a shell run `curl -T part.step <put_url>`; the user drops the file and says "done". If the user's prompt names a part_id made on the Ratchet page: `create_upload(part_id=...)` returns the brief they typed (use it, ask only for what it lacks) and, while it has no STEP file, the links.
2. **`inspect_part(part_id)`**: bounding box, volume, every CAD face (id, type, area, centroid, normal) and a picture with the face ids. See from it which faces are supports and which are loaded. Place a cylinder region on the axis point it gives, not on the area centroid.
3. **Ask** for what you do not know: material, where the part is held, where and how large the loads are, the required safety factor. Never invent loads, supports, film coefficients, damping or test spectra.
   - One decision per Question: `ask_question(part_id, text, options, gate)` with a recommended option and a one-line why; add "change" to the options when the user may want something else. Then ask it in your chat with the same options, wait for the reply, and record it: `record_answer(part_id, question_id, choice, reason)` ("change" needs the user's reason). While the part's Ratchet page is open only the user's click there counts: ask them to click, then call `get_answers`; you do not record that answer again. Small clarifications can stay in the chat.
   - If the user changes their mind, call record_answer with replace=true: it reopens your newest answer (only until you ask the next question or move past the next gate; the part then waits again, so redo the work that used it) and records the new choice.
   - Ask at least at the setup gate (material, supports, loads, safety factor) before the first submit_job, and at the report gate (accept the result or change something) after job_results.
4. **`submit_job(part_id, setup)`.** Quick checks answer at once with errors you can fix. One analysis per part: a static and a modal run are two parts, each with its own upload. A second submit_job on a part replaces its earlier result, and is refused while a job of that part is queued or running. If the user saved a setup on the page, `submit_job(part_id)` without a setup checks it as it is; `get_setup(part_id)` returns it to edit.
5. **`job_status(part_id, wait=50)`** until done or failed (it answers when the run ends, after 50 s at the latest, and then brings the result of step 6 along); tell the user the percent and the step. Runs queue on this PC, one at a time, and take minutes; a run is stopped after 60 min of solving. A failed run (exit 2 or 5) gives error lines: fix the setup and submit again.
6. **The result** (`job_results(part_id)` gives it again). Explain in plain words: pass or fail against the required safety factor; whether it is proven ("Not proven yet" comes first, with the reason: say so, never call it a pass or a fail. Not every reason is the mesh. Bolt not seated: pick the whole face. A body without strength: enter it. Friction close to its limit: put the load on in more steps; "Safe by a wide margin" is a pass whose safety factor is not settled: say both, and give the number as an estimate; "Too weak by a wide margin" is a fail in the same way: the number is not exact, but the part is too weak either way); the supports' forces and moments in every load case (for bolts, welds and the structure behind); any stress peak that sits at a support or a point load, which is not real stress: add that region to `criteria.exclude`, submit again, and tell the user what was left out and the peak inside it. On the Ratchet page the user can look closer: cut the part open and read the force through the cut (Section), or read a whole face or an edge (Probe).
7. After a PASS: `manufacturing_options(part_id)` for the processes, the files to send (absolute paths) and the vendors, and pass on the disclosure it returns.

Throughout:
- `set_status(part_id, gate, msg)` when you move to another gate (setup, analysis, report, done).
- The user can write Notes on the page, also on a face. Call `get_answers` and `get_notes` before each submit_job and after job_results; apply or reject each pending Note and say why with `reply_to_note`. A Note with stop true: stop and read it first.
- `mark_face(part_id, face, note)` pins a short note to a face on the user's model, when words alone do not say which place you mean.
- When loads, supports, material or `criteria` differ from the saved setup, nothing runs until the user agrees; the reply says how.
- Before you design or build CAD: `get_dfm_rules` and `hand_calc` (chapter `design`). A hand calculation also makes a good target for `checks`.
- `list_parts`: all parts and their state. `status`: app version and queue. `export_results`: raw results for other programs. `export_part`: CAD files, and with targets ["drawing"] an overview drawing for an order (PDF, DXF). `check_dfm`: the geometry against a manufacturing process.
- Every result is an estimate to screen a design, not a certified analysis. Say so.

## The setup (static analysis)

```json
{"analysis": "static",
 "material": {"name": "6061-T6"},
 "mesh": {"size_mm": 2.5},
 "regions": {
   "HELD": {"plane": {"axis": "x", "at": 0}},
   "TIP":  {"plane": {"axis": "x", "at": 100}},
   "HOLE": {"cylinder": {"center": [60, 20, 0], "axis": "z", "radius": 5}},
   "PADS": {"faces": [12, 14]}},
 "bcs":   [{"region": "HELD", "dofs": [1, 2, 3]}],
 "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -500]},
           {"type": "pressure", "region": "PADS", "p_MPa": 1.0}],
 "probes": {"tip_uz": {"region": "TIP", "field": "U", "comp": "uz", "reduce": "mean"},
            "vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}},
 "convergence": {"probes": ["tip_uz", "vm_max"], "tol_pct": 5},
 "checks": [{"probe": "tip_uz", "target": -0.5, "tol_pct": 10, "source": "FL^3/3EI"}],
 "criteria": {"stress_probe": "vm_max", "sf_required": 2.0, "exclude": ["HELD"]}}
```

For a plain static check the short form is enough: without `mesh.size_mm`, `probes` and `stress_probe` the usual ones are filled in and the reply names them; `"region": [12, 14]` means those faces.

- **material**: a library name fills every number you leave out, also a curve and values by temperature (`list_materials`; tell the user which are NOT fully verified); a number you give wins. `steel` is such a name, it means A36: for numbers of your own take a name the library does not have, such as `my steel`. Any other material: `{"name", "E_MPa", "nu", "yield_MPa", "density_t_mm3"}`. A safety factor needs `yield_MPa`; a material that breaks without yielding (cast iron, ceramic) takes `"brittle": true`, `Sut_MPa` and `Suc_MPa` (compressive strength) instead, and its largest tension and compression are judged; a fibre material (`orthotropic`) takes `strength_MPa` per direction (chapter `nonlinear`). `save_material` keeps the user's own numbers under a name, with their source. Own weight, spin and vibration need the density.
- **mesh**: `size_mm` is the element size of the coarse mesh, about half the wall thickness, or a third to a quarter where it bends. The part is solved twice, coarse and `refine` (default 1.5) times finer; the difference shows whether the result holds. When it does not, the engine refines by itself (at most 2 more passes). Do NOT refine by hand before the first full check has ended; change the mesh only when its stop reason asks for it.
- **regions**: named places. A region must hold mesh points, or the run stops with "has no nodes".
  - `plane` (`axis` x|y|z, `at`); `cylinder` (`center`, `axis`, `radius`: the curved surface; with `"inside": true` the solid within the radius, for example the zone round a bolt); `box` (any of `x`, `y`, `z` as [min, max]); `faces` (ids from inspect_part); `point` ([x, y, z]: the nearest mesh point, so it must lie on a corner or edge of the part); `ellipse` (`center` 2D, `axis`, `a`, `b`).
  - `{"and": [...]}`, `{"or": [...]}`, `{"not": [...]}` combine names or regions written in place: the top edge at mid length is `{"and": ["TOP", {"box": {"x": [47.5, 52.5]}}]}`. `ALL` is the whole part. `"tol"` sets the distance that still counts as on the surface.
- **bcs** (supports): `dofs` are the held directions, 1 = x, 2 = y, 3 = z. The supports together must stop the part from moving or turning in any direction. A held face takes `[1, 2, 3]`; a symmetry plane only the direction across it. Loads that balance by themselves still need holds, which then carry no force: a corner `point` with [1, 2, 3], a second corner along x with [2, 3], a third along y with [3]. An optional `name` labels it in the results.
- **loads**: `force` (`vector` in N, the total; the region then moves as a rigid block, as if something stiff were screwed to it), `distributed` (`vector` in N, the total, spread by area; the face stays flexible), `pressure` (`p_MPa`, positive pushes into the surface). More kinds: chapter `loads`.
- **probes**: `field` U (`ux`, `uy`, `uz`, `umag`), S (`sxx`, `syy`, `szz`, `sxy`, `syz`, `szx`, `mises`, `s1` largest and `s3` smallest principal); `reduce` is `mean`, `max`, `min`, `maxabs` (the largest size, always positive) or `value` (one mesh point only).
- **convergence**: the probes that must agree between the two meshes within `tol_pct`. Take the deflection and the stress you judge. The `max` of a stress at a sharp inner corner, a held edge or a point load never converges: exclude that place.
- **checks**: `target` (not 0) with `tol_pct` compares a probe with a hand calculation or a measured value. `{"probe": "u_max", "max": 0.5}` is a limit the probe must not pass in any load case, for example the largest deflection (probe `umag`, `max`). A failed check fails the run.
- **criteria**: safety factor = yield / the largest value of `stress_probe` outside `exclude`. `exclude` takes region names, or `{"region": "HELD", "distance_mm": 3}` = the region and 3 mm round it (chapter `mesh`: how far).
- `steps` (several load cases) replaces `loads`; chapter `loads`.
- New `criteria`, `checks`, `probes` or `convergence` alone are judged from the stored stresses: submit the setup again, nothing is solved twice.
