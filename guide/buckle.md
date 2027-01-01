# Buckling (buckle)

```json
{"analysis": "buckle", "buckle": 4, "material": {"name": "6061-T6"}, "mesh": {"size_mm": 4},
 "regions": {"BASE": {"plane": {"axis": "z", "at": 0}}, "TOP": {"plane": {"axis": "z", "at": 500}}},
 "bcs": [{"region": "BASE", "dofs": [1, 2, 3]}], "loads": [{"type": "distributed", "region": "TOP", "vector": [0, 0, -1000]}],
 "convergence": {"probes": ["bf1"], "tol_pct": 2}, "criteria": {"buckle_required": 3}}
```
- `bf1` to `bfN` are load factors: the part buckles at factor x the applied load. Below 1 it buckles before the full load. `criteria` takes `buckle_required` only: the lowest positive factor must reach it.
- A pressure keeps its direction in CalculiX; the real one turns with the wall. A tube under outside pressure then reads up to a third too high. The result says so, and a factor below 4/3 of `buckle_required` is Not proven.
- A negative factor belongs to the reversed load and does not count.
- It is the ideal, elastic buckling load. Real parts with dents, bends or offset loads buckle earlier, so leave a margin, and check the strength with a static run in a part of its own.
- Loads that stay as they are while the others grow go into `"preload": {"loads": [...]}`: the factor then multiplies only `loads`. `buckles_at` in the result is the factor of the preload alone.
- Needs at least one load; no `steps`. Contact, bolts, pins, `remote` loads and `coupling` supports are refused; bonded bodies are allowed.
- Holding only the edge of a face still lets the section turn there (a hinge, not a clamp). A tiny held patch can give a false low mode: look at the picture of the mode before you trust `bf1`.
- hand_calc `euler_pcr`, `euler_johnson` and `plate_buckling` give targets.
