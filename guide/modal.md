# Natural frequencies (modal)

```json
{"analysis": "modal", "modes": 6, "material": {"name": "6061-T6"}, "mesh": {"size_mm": 4},
 "regions": {"HELD": {"plane": {"axis": "x", "at": 0}}}, "bcs": [{"region": "HELD", "dofs": [1, 2, 3]}],
 "convergence": {"probes": ["f1", "f2"], "tol_pct": 2}, "checks": [{"probe": "f1", "target": 210, "tol_pct": 5, "source": "cantilever_f1"}]}
```
- Needs the density (library materials have it) on every body. `loads` are ignored.
- What shakes the part (a motor, a pump, a tooth pass) goes into `"criteria": {"keep_away": [{"hz": 48.33, "pct": 20}]}`: Pass when no frequency of the part lies nearer than `pct` percent to `hz` (speed in rpm / 60 = Hz). Result: `results.json` `keep_away.rows` with `nearest_Hz`, `off_pct`. `needs_modes`: the modes found end too low to say it, ask for more `modes`; that is never a Pass. No other criterion exists here.
- Probes `f1` to `fN` in Hz exist by themselves; `{"field": "F", "mode": 2}` gives one another name. There are no stress or displacement probes: a mode shape has no size.
- Without `bcs` the part floats freely: set `modes` to 7 or more; the first six are then the movement as a rigid body near 0 Hz and `f7` is the first real one.
- Frequencies under load (tension, spin, bolts, contact): `preload`, chapter `vibration`. Only with it are contact, bolts and pins allowed; bonded bodies always are.
- hand_calc `cantilever_f1` gives a target for a beam.
