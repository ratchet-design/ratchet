# Heat (thermal, thermal_stress)

`thermal` gives temperatures and heat flux. `thermal_stress` gives the temperatures and the stresses they cause, together with mechanical loads. Both are steady, or run over time with `time`. Ask the user for film coefficients, fluid temperatures and heat inputs; never invent them.

```json
{"analysis": "thermal", "material": {"name": "6061-T6"}, "mesh": {"size_mm": 3},
 "regions": {"BASE": {"plane": {"axis": "z", "at": 0}}, "FINS": {"faces": [4, 5, 6]}, "CHIP": {"faces": [9]}},
 "bcs": [{"region": "BASE", "temperature_C": 80}],
 "loads": [{"type": "film", "region": "FINS", "h_W_m2K": 25, "sink_C": 20}, {"type": "heat_flux", "region": "CHIP", "q_W_m2": 5000}],
 "probes": {"T_chip": {"region": "CHIP", "field": "T", "comp": "T", "reduce": "max"}},
 "convergence": {"probes": ["T_chip"], "tol_pct": 2}, "criteria": {"T_max_C": 95}}
```
- **bcs**: `temperature_C` (a number); none are needed when a `film` sets the temperature. In thermal_stress a bc takes `dofs`, `temperature_C` or both; a uniform temperature is `temperature_C` on `ALL`.
- **loads**: `film` (heat to a fluid: `h_W_m2K`, `sink_C`), `heat_flux` (`q_W_m2`), `heat_power` (`power_W`, over a `region` or through a `body`: PART or a mating part). Positive heat goes into the part. A face with none of these is insulated. thermal_stress also takes the mechanical loads of chapter `loads` (its `force` is spread by area).
- A steady run needs a `temperature_C` or a `film`, or the temperature has no fixed level.
- **`"thermal": {"initial_C": 20, "reference_C": 20}`**: the start temperature of a run over time, and the temperature at which the part is free of thermal stress.
- **material**: needs `conductivity_W_mK` (thermal needs no `E_MPa`); thermal_stress also `E_MPa`, `nu` and `expansion_per_K` (with one temperature on `ALL` the conductivity has no effect on the answer); over time also `specific_heat_J_kgK` and `density_t_mm3`. Library materials have them, and metals their values by temperature. Own values by temperature: `"by_temperature": [{"T_C": 20, "E_MPa": 200000}, {"T_C": 300, "E_MPa": 183000}]` (rising `T_C`, the same keys in every row; also `nu`, `yield_MPa`, `expansion_per_K`, `conductivity_W_mK`, `specific_heat_J_kgK`, and `plastic_curve` for metal that yields: chapter `nonlinear`). With a library name, `E_MPa` and `yield_MPa` are the values at 20 C and the rows scale with them; for a constant `E_MPa` give the material a name the library does not have (`steel` is in it and means A36).
- **probes**: `T` (`T`, in C), `HFL` (`qx`, `qy`, `qz`, `qmag`, in W/m2); thermal_stress also `U` and `S`.
- **criteria**: `T_max_C` = the limit for the hottest point of the part; thermal_stress also `stress_probe`, `sf_required`, `exclude`.
- **Over time**: `"time": {"end_s": 60, "dt_s": 0.5, "outputs": 20}`. `dt_s` is the longest time step: take about 1/50 of the time in which the temperature changes; halving it halves the time error. `outputs`: the number of result times, or a list of seconds; only these are judged and drawn, and a peak between them is said and makes a pass Not proven. A load takes `"curve": [[s, factor], ...]`; `temperature_C` and `sink_C` take a table `[[s, C], ...]`. A probe takes `"time"`: seconds, `"max"` or `"min"`; default the last time.
- **Other bodies**: bonded ones conduct freely; a contact conducts only with `"conductance_W_m2K"`; bolts and pins conduct nothing. Bolts are refused in thermal_stress (use bonded or contact).
- Radiation is not modelled. Not available: steps, shells, fatigue, fdm, optimize, topology.
- Held at both ends but free to grow sideways: the end faces hold only the direction along the part, one corner `point` of an end also holds both side directions, and a second corner of that end the one side direction that stops the turn.
- A support that holds a hot face in all directions makes stress that a real joint may not: hold only what the real part holds.
