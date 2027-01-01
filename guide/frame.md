# Tube frames and trusses (solve_frame)

No STEP file and no mesh. Order: `create_upload(name, frame=true)` gives the part_id; ask the setup Questions with it; `solve_frame(name, setup, part_id=part_id)`; then `job_status(part_id, wait=50)`, which answers with the result. It takes seconds.

```json
{"analysis": "frame", "material": {"name": "4130"}, "criteria": {"sf_required": 2, "buckle_required": 3},
 "frame": {"nodes": {"A": [0, 0, 0], "B": [0, 0, 1000], "C": [1000, 0, 1000], "D": [1000, 0, 0]},
           "sections": {"T30": {"tube": {"od_mm": 30, "wall_mm": 2}}},
           "members": [{"name": "left", "a": "A", "b": "B", "section": "T30"}, {"name": "top", "a": "B", "b": "C", "section": "T30"}, {"name": "right", "a": "C", "b": "D", "section": "T30"}],
           "supports": [{"node": "A", "dofs": [1, 2, 3, 4, 5, 6]}, {"node": "D", "dofs": [1, 2, 3, 4, 5, 6]}],
           "loads": [{"node": "B", "force": [500, 0, 0]}], "gravity": [0, 0, -9810]}}
```
- `sections`: `tube` {`od_mm`, `wall_mm`}, `box` {`w_mm`, `h_mm`, `wall_mm`}, `rect` {`w_mm`, `h_mm`}, `circ` {`d_mm`}.
- `members`: `name`, `a`, `b`, `section`. Optional: `up` (the direction `h_mm` of a box or rect points in, default z, or y for an upright), `k` (effective length for buckling, default 1), `pin_a` and `pin_b` (true = that end can turn, a truss joint). Without them the joints are stiff.
- `supports`: `dofs` 1 to 3 = movement, 4 to 6 = rotation. `loads`: `force` [N] and `moment` [N mm] at a node only: split a spread load over nodes, and put a node where a load sits in mid-member. `steps` [{`name`, `loads`}] instead of `loads` for several load cases. `gravity` [mm/s2] adds the own weight.
- Results per member: axial and shear forces, moments, von Mises stress, safety factor, Euler buckling; the buckling factor of the whole frame; reactions; largest displacement. It passes when the lowest safety factor and every buckling factor reach what is required.
- A frame that can move freely (a mechanism) is refused and the message names the node and the direction.
- Limits: linear, small movements, slender members (no shear deformation), no strength of joints or welds, no local dents or buckling of the tube wall. Tell the user the welds need their own check.
