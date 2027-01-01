# Motion over time (transient)

The part's motion and stress while loads change: a sudden force, a pulse, a drop with a known curve. For a steady sine use harmonic, for a shock given as a spectrum use shock (chapter `vibration`): both are far quicker. For temperatures over time read chapter `heat`.

```json
{"analysis": "transient", "time": {"end_s": 0.02, "dt_s": 0.0002, "outputs": 20}, "damping": {"ratio": 0.02, "f1_Hz": 100, "f2_Hz": 1000},
 "material": {"name": "6061-T6"}, "mesh": {"size_mm": 4},
 "regions": {"HELD": {"plane": {"axis": "x", "at": 0}}, "TIP": {"plane": {"axis": "x", "at": 100}}}, "bcs": [{"region": "HELD", "dofs": [1, 2, 3]}],
 "loads": [{"type": "distributed", "region": "TIP", "vector": [0, 0, -50], "curve": [[0, 0], [0.001, 1], [0.005, 1], [0.006, 0]]}],
 "probes": {"tip": {"region": "TIP", "field": "U", "comp": "uz", "reduce": "mean", "time": "min"}, "vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max", "time": "max"}},
 "convergence": {"probes": ["tip"], "tol_pct": 5}, "criteria": {"stress_probe": "vm", "sf_required": 1.5, "exclude": ["HELD"]}}
```
- **time**: `end_s`; `dt_s` = the longest time step, about 1/20 of the period of the highest frequency that matters (a modal run gives the frequencies) and no smaller: each step costs about 2 s at 34,000 mesh points, so 500 steps take many minutes; `outputs` = the number of result times or a list of seconds; only these are judged and drawn, and a peak between them is said and makes a pass Not proven.
- **loads**: the mechanical loads and `base_accel` (`accel_g`, `direction`: the supports shake), each with an optional `curve` of [seconds, factor] rows, straight between them. Without a curve the full load acts from the first moment.
- **damping**: `{"ratio", "f1_Hz", "f2_Hz"}` = this ratio at both frequencies, or `{"alpha_per_s", "beta_s"}`; left out = none, and the part keeps ringing. Ask the user for it.
- **probes**: `"time"` is a time in seconds, `"max"` or `"min"` over all result times. Fields `U`, `S`, `E`, and `A` (`ax`, `ay`, `az`, `amag`; absolute, in g).
- **preload**: `{"loads": [...]}` is the state the motion starts from. Required with bolts (`"loads": []` is enough). To let go of a load, give it a curve that falls: `[[0, 1], [0.001, 0]]`.
- The density is needed on every body. `nonlinear` works as in a static run (chapter `nonlinear`). The result has no balance of forces: supports and loads do not balance in motion.
- The time step gets finer with the mesh, so the change between the two meshes covers both. Tell the user the largest value and when it happens.
