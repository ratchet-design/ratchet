# Vibration response (harmonic, random, shock) and preload

All three are built from the first `modes` natural frequencies. One analysis per part. They need the density on every body, a support, and damping: `"damping": {"ratio": 0.02}` or the material's `damping_ratio`. Ask the user for the damping, the PSD and the spectrum (they come from the test standard or the contract); never invent them.

**harmonic**: the response to loads that swing as a sine, over a frequency range.
```json
{"analysis": "harmonic", "modes": 12, "harmonic": {"f_min_Hz": 20, "f_max_Hz": 2000, "points": 20}, "damping": {"ratio": 0.02},
 "material": {"name": "6061-T6"}, "mesh": {"size_mm": 4},
 "regions": {"HELD": {"plane": {"axis": "x", "at": 0}}, "TIP": {"plane": {"axis": "x", "at": 100}}}, "bcs": [{"region": "HELD", "dofs": [1, 2, 3]}],
 "loads": [{"type": "base_accel", "accel_g": 1, "direction": [0, 0, 1]}, {"type": "distributed", "region": "TIP", "vector": [0, 10, 0], "phase_deg": 90}],
 "probes": {"tip_u": {"region": "TIP", "field": "U", "comp": "umag", "reduce": "max"}, "tip_a": {"region": "TIP", "field": "A", "comp": "az", "reduce": "mean"},
            "vm": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}},
 "convergence": {"probes": ["tip_u"], "tol_pct": 5}, "criteria": {"stress_probe": "vm", "sf_required": 1.5, "exclude": ["HELD"]}}
```
Loads: `base_accel` (every support shakes with `accel_g` along `direction`), force, distributed, pressure, bearing, remote. Values are amplitudes; `phase_deg` is the lead of a load. `points`: frequencies between two natural frequencies (2 to 500, default 20). A probe is the largest amplitude over the range.

**random**: shaking supports with a PSD. No `loads`.
`"analysis": "random", "modes": 12, "random": {"direction": [0, 0, 1], "psd_g2_Hz": [[20, 0.01], [80, 0.04], [350, 0.04], [2000, 0.007]]}`
Straight lines on a log-log chart between rows, nothing outside. Results are RMS (1 sigma) values. The safety factor uses `criteria.sigma` (default 3) x the RMS von Mises stress.

**shock**: the peak response to a response spectrum. No `loads`.
`"analysis": "shock", "modes": 12, "shock": {"direction": [0, 0, 1], "spectrum_g": [[10, 5], [100, 50], [2000, 50]], "combine": "srss"}`
`spectrum_g` = the peak absolute acceleration of a single oscillator with this damping. `combine`: `srss` (default), `cqc` (frequencies close together), `abs` (upper bound), `nrl`. Only `cqc` uses the damping number; it is still asked for, because the spectrum belongs to one damping: give that one.

- Probes: `U` (relative to the supports), `S`, `A` (`ax`, `ay`, `az`, `amag`; absolute, in g), `f1` to `fN`. random and shock have no `s1` or `s3`.
- A `few_modes` warning: the modes carry under 90 % of the mass. Raise `modes` and solve again.
- `criteria`: `stress_probe`, `sf_required`, `exclude`; random also `sigma`.
- Not available: steps, shells, fatigue, fdm, optimize, topology.

**preload** (modal, harmonic, random, shock): `"preload": {"loads": [...]}` solves a static step first (tension, spin, bolts, contact). It stays on and shifts the frequencies. Loads: force, distributed, pressure, bearing, remote, centrifugal, gravity, move. With bolts and no other load: `"loads": []`. Contact, bolts and pins are allowed only with it, and the contact stays as the preload left it. The criteria stress is then the dynamic stress plus the preload's stress at the same point (an upper bound); probes show the dynamic part alone. A plain modal run ignores `loads`: put them here.
