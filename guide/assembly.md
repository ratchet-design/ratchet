# Other bodies the part touches (mating parts, contact, bolts, pins)

**Order.** The main part must be uploaded first. Then for each body: `add_mating_part(part_id, NAME)` (capital letters, digits, underscore, e.g. PLATE) and give the user the link. The user exports each body from the assembly in place, in the same coordinate frame as the part (not re-centred, not turned). `inspect_part(part_id, body=NAME)` lists its faces; compare its bounding box with the part's to see that they touch. Ask the user how each pair of faces is joined.

**Several solids in one STEP file** (an assembly saved as one file): do not upload them again. `inspect_part` lists the solids, says which faces touch with the gap between them, and proposes the setup parts. `"part_solid": 1` picks the main part; `"mating_parts": [{"name": "PLATE", "solid": 2, "material": {...}}]` takes another solid of the same file. Show the user every touching pair and ask which are glued and which can slide or lift off; use the proposal only after that. Face ids are those of the whole file. Without `part_solid` the solids are separate pieces with nothing between them. Not together with `shell` or `topology`.

```json
"mating_parts": [{"name": "PLATE", "material": {"name": "A36"}, "mesh_scale": 2.0}],
"regions": {"PART_FACE": {"plane": {"axis": "z", "at": 0}}, "PLATE_FACE": {"plane": {"axis": "z", "at": 0}, "body": "PLATE"},
            "SEAT_1": {"faces": [12]},
            "TAP_1": {"faces": [5], "body": "PLATE"}},
"connections": [{"name": "JOINT", "type": "contact", "a": "PART_FACE", "b": "PLATE_FACE", "friction": 0.15},
                {"name": "M8_1", "type": "bolt", "head": "SEAT_1", "thread": "TAP_1", "d_mm": 8, "preload_N": 16000, "head_mm": 16, "threaded": true}]
```
Here face 12 is the wall of the bolt hole in the part, face 5 the wall of the tapped hole in PLATE, and the bolt has a 16 mm washer.
- **mating_parts**: `name`, `material` (as for the part), `mesh_scale` (its element size compared with the part's, default 1). Do not set `step`: the server supplies the file. Give every material its strength (`yield_MPa`; the library has it): each body is judged against the setup's `sf_required`, and a Pass is Not proven while one has no strength. `"criteria": {"sf_required": 1.5, "exclude": [...]}` is only for another factor or an excluded place on this body (static and thermal_stress).
- **Regions** mean the main part only. `"body": "PLATE"` picks another body, `"body": "*"` all of them; in an `and`/`or`/`not` put `body` on the outside.
- **bonded** (`a`, `b`): glued, never separates. `tol_mm` (default 0.05; "Gap closed" in messages) is the largest gap that still counts as touching. Faces farther apart than that are refused with their distance: move the part, or set `tol_mm` to at least that distance when the gap is meant to be filled (glue). A result that warns that only part of the area is joined means the same. Works in every analysis.
- **contact** (`a`, `b`, `friction`, 0 = none): presses, can open and slide. Leave `stiffness` out. `"adjust": false` keeps a designed clearance or interference that is smaller than the facets of the mesh.
- In a static run these are judged by themselves against `sf_required`: the pressure under each bolt head and nut, and whether bolted parts slide or come apart. A Fail says which washer or tightening is enough. If the load is larger than friction can hold, the run ends before the solve: tighten more, add bolts, a pin or a stop.
- **bolt** (`head`, `thread`, `d_mm`, `preload_N`, optional `E_MPa`): a tightened bolt. A step called `preload` comes first.
  - `head` and `thread`: pick with `faces` the whole flat face round the hole. If that face has several holes, pick the round wall of the hole instead. The bolt then sits on the ring round its hole. A larger area that is no whole face gives "not seated": a Pass becomes Not proven.
  - `head_mm`, `nut_mm`: outer diameter of the head and the nut, or of the washer under them (default 1.6 x `d_mm`).
  - `"threaded": true`: the thread is in the part, so the wall of the hole holds the bolt. Without it a nut on the flat face is assumed.
- Bolts, continued: The bolt carries axial force only; shear goes through the friction of a contact, or add a pin. A bolt cut by symmetry planes: `preload_N` and `E_MPa` times the share that is left (a quarter: both / 4); the forces in the result are then of that share too.
- **pin** (`a`, `b`, `dofs`): ties the mean movement of two regions in the given directions, e.g. [1, 2] for shear across z. `k_N_per_mm` makes it a bushing.
- Contact, bolt and pin: static, transient (a bolt there needs `"preload": {"loads": []}`), thermal and thermal_stress (no bolts), and modal, harmonic, random or shock with a `preload` step (chapter `vibration`). Not in buckle. With contact or bolts the steps follow each other and `combinations` are refused.
- Every body must be held: by a support, a bonded face, a pin, or contact plus friction under a bolt. A body that nothing holds is refused, and one that can still slide or turn away ends the run with its name and the direction.
- A region of a connection must hold whole faces, and must not share mesh points with a support, a rigid `force` or another coupling. The edge points it shares with a symmetry plane only give a warning and can stay. A `pressure` or `distributed` load may act on the same face as a bolt's `head`.
- Contact makes a run several times longer. Start with bonded when the joint cannot open, and refine the contact zone with a `mesh.local` box (chapter `mesh`).
- The first safety factor is the main part's. The table of bodies gives each one its mass, largest stress, movement and the load case that governs it, and a verdict against its own `sf_required` or the setup's. One that fails, fails the run. Tell the user which bodies were not judged. job_results also gives the force through every connection.
