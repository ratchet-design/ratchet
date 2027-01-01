"""Every factor of the units the page shows and reads (console/static/studio/units.js), against values from the definitions: 1 in = 25.4 mm, 1 lbf = 4.4482216152605 N, 1 lb = 0.45359237 kg, 1 Btu = 1055.05585262 J.
Needs node, no server and no solve."""
import json, pathlib, shutil, subprocess, sys
STATIC = pathlib.Path(__file__).resolve().parents[1] / "console/static"
NODE = shutil.which("node") or "C:/Program Files/nodejs/node.exe"
IN, LBF, LB, BTU, FT = 25.4, 4.4482216152605, 0.45359237, 1055.05585262, 0.3048
PSI = LBF / IN ** 2  # in MPa
# kind: one shown US unit in stored units
ONE = {"len": IN, "area": IN ** 2, "vol": IN ** 3, "force": LBF, "moment": LBF * IN, "dens": LB / 1000 / IN ** 3, "mod": 1e6 * PSI, "mass": LB, "stiff": LBF / IN, "stiffA": LBF / IN ** 3,
       "perdepth": PSI / 304.8, "W/m²K": BTU / 3600 / FT ** 2 * 1.8, "W/m²": BTU / 3600 / FT ** 2, "W": BTU / 3600, "W/mK": BTU / 3600 / FT * 1.8, "J/kgK": BTU / LB * 1.8, "1/K": 1.8, "ppm": 1.8e-6, "N·m": LBF * IN / 1000}
RECORD = """Coarse mesh 2.54 mm, 78968 nodes. Safety factor 2.00 = yield 6.8947573 MPa / 3.4473786 MPa, at x, y, z = 25.4, 0, -50.8 mm.
Kerf 25.4-50.8 mm. Held at 100 °C on the point X 25.4, Y -50.8, Z 0 mm; conductivity 50 W/(m K). Take the 16387.064 mm3 away (above 40-50 C).

| Convergence (limit 5%) | Coarse | Fine | Change |
|---|---|---|---|
| Average Y displacement, Y = 25.4 mm (mm) | -25.4 | 50.8 | +2.92% |
| Average temperature (°C) | 0 | 100 | +1.00% |
Density 27679.90 kg/m3; X, 25.4 mm (105 Hz), 3 sigma 76.2.

| Load case | Stress, X = 25.4 mm (MPa) |
|---|---|
| push | 6.8947573 |

| Support | Force X, Y, Z (N) | Residual | Moment (N mm, origin) |
|---|---|---|---|
| S1 X = 25.4 mm | 0, -4.4482216, 4448.2216 | under 0.01% of 4.4482216 N | 112.98483 |

| Body | Largest von Mises stress (MPa) | At x, y, z (mm) |
|---|---|---|
| part | 6.8947573 (brittle rule, tension) | 25.4, 0, -50.8 (Load case 2) |

| Case | Applied force (N) |
|---|---|
| static | [0.0, 0.0, -4.4482216] |

Safety factor 2.00 = yield 6.8947573 / criteria stress vm_max 3.4473786 MPa, 5 w L^4."""
RECORD_US = """Coarse mesh 0.1 in, 78968 nodes. Safety factor 2.00 = yield 1,000 psi / 500 psi, at x, y, z = 1, 0, -2 in.
Kerf 1-2 in. Held at 212 °F on the point X 1, Y -2, Z 0 in; conductivity 28.89 Btu/h·ft·°F. Take the 1 in³ away (above 104-122 °F).

| Convergence (limit 5%) | Coarse | Fine | Change |
|---|---|---|---|
| Average Y displacement, Y = 1 in (in) | -1 | 2 | +2.92% |
| Average temperature (°F) | 32 | 212 | +1.00% |
Density 1.0000 lb/in³; X, 1 in (105 Hz), 3 sigma 3 in.

| Load case | Stress, X = 1 in (psi) |
|---|---|
| push | 1,000 |

| Support | Force X, Y, Z (lbf) | Residual | Moment (lbf·in, origin) |
|---|---|---|---|
| S1 X = 1 in | 0, -1, 1,000 | under 0.01% of 1 lbf | 1 |

| Body | Largest von Mises stress (psi) | At x, y, z (in) |
|---|---|---|
| part | 1,000 (brittle rule, tension) | 1, 0, -2 (Load case 2) |

| Case | Applied force (lbf) |
|---|---|
| static | [0, 0, -1] |

Safety factor 2.00 = yield 1,000 psi / criteria stress vm_max 500 psi, 5 w L^4."""
# Every unit that may be typed, one table for each kind, in plain numbers: what one of it is worth in the first one of its table
GROUPS = [{"kg": 1, "g": 0.001, "lb": 0.45359237, "lbs": 0.45359237}, {"mm": 1, "cm": 10, "m": 1000, "µm": 0.001, "um": 0.001, "in": 25.4, "inch": 25.4, '"': 25.4, "ft": 304.8},
          {"n": 1, "kn": 1000, "lbf": 4.4482216153, "lb": 4.4482216153, "lbs": 4.4482216153, "kip": 4448.2216153, "kgf": 9.80665}, {"mpa": 1, "n/mm2": 1, "pa": 0.000001, "kpa": 0.001, "gpa": 1000, "bar": 0.1, "psi": 0.0068947572932, "ksi": 6.8947572932, "msi": 6894.7572932},
          {"nm": 1, "nmm": 0.001, "knm": 1000, "lbfin": 0.11298482903, "lbin": 0.11298482903, "inlb": 0.11298482903, "lbfft": 1.3558179483, "lbft": 1.3558179483, "ftlb": 1.3558179483}, {"kg/m3": 1, "g/cm3": 1000, "kg/dm3": 1000, "lb/in3": 27679.904710, "lb/ft3": 16.018463374},
          {"s": 1, "min": 60, "h": 3600}, {"n/mm": 1, "n/m": 0.001, "kn/mm": 1000, "lbf/in": 0.17512683525, "lb/in": 0.17512683525}, {"n/mm3": 1, "lbf/in3": 0.00027144713750, "lb/in3": 0.00027144713750}, {"c": 1, "f": 1 / 1.8},
          {"w": 1, "kw": 1000, "btu/h": 0.29307107017}, {"w/m2": 1, "kw/m2": 1000, "btu/hft2": 3.1545907451}, {"w/m2k": 1, "w/m2c": 1, "btu/hft2f": 5.6782633411}, {"w/mk": 1, "w/mc": 1, "btu/hftf": 1.7307346664}, {"j/kgk": 1, "kj/kgk": 1000, "btu/lbf": 4186.8}]
PAIRS = [(i, a, b) for i, G in enumerate(GROUPS) for a in G for b in G if a != b and "f" not in (a, b) and not any(b in H for H in GROUPS[:i])]  # the two temperatures are below: they have another zero. A field in lb is a mass, never a force
def worth(i, a, b):  # 7 a in a field in b; a sign two kinds share belongs to the first table that has it
    return 7 * GROUPS[i][a] / GROUPS[i][b]
# what is typed, the unit of the field, the number in that unit
TYPED = [("1/4 in", "mm", 6.35), ("1/4", "in", 0.25), ("1 1/4", "in", 1.25), ("1-1/4\"", "mm", 31.75), ("-1/2 in", "in", -0.5), ('0.25"', "in", 0.25), ("0.25”", "mm", 6.35), ("0.25 in.", "mm", 6.35), ("2 ft", "in", 24), ("10 mm", "in", 10 / IN),
         ("500 lbf", "N", 500 * LBF), ("500 lb", "lbf", 500), ("1 kip", "lbf", 1000), ("10 kN", "lbf", 1e4 / LBF), ("10 ksi", "MPa", 1e4 * PSI), ("10 ksi", "psi", 1e4), ("250 MPa", "ksi", 250 / PSI / 1000), ("29 Msi", "GPa", 29e3 * PSI),
         ("10 ft·lb", "N·m", 120 * LBF * IN / 1000), ("20 N·m", "lbf·in", 20000 / LBF / IN), ("0.1 lb/in³", "kg/m³", LB / 10 / (IN / 1000) ** 3), ("0.1 lb/in3", "lb/in³", 0.1), ("7850 kg/m³", "lb/in³", 7850 * (IN / 1000) ** 3 / LB), ("62.4 lb/ft³", "kg/m³", 62.4 * LB / FT ** 3), ("2.7 g/cm³", "lb/in³", 2700 * (IN / 1000) ** 3 / LB),
         ("212 °F", "°C", 100), ("212 F", "°C", 100), ("100 °C", "°F", 212), ("100 C", "°F", 212), ("-40 °F", "°C", -40), ("68", "°F", 68), ("68 °F", "°F", 68), ("0 °C", "°F", 32),
         ("100 lbf/in", "N/mm", 100 * LBF / IN), ("1 kW", "Btu/h", 3.6e6 / BTU), ("1 Btu/h", "W", BTU / 3600), ("5 W/m²K", "Btu/h·ft²·°F", 5 / ONE["W/m²K"]), ("1 Btu/h·ft²·°F", "W/m²K", ONE["W/m²K"]), ("1 Btu/h·ft²·°F", "Btu/h·ft²·°F", 1), ("167 W/mK", "Btu/h·ft·°F", 167 / ONE["W/mK"]), ("1 Btu/lb·°F", "J/kgK", ONE["J/kgK"]), ("1 Btu/h·ft²", "W/m²", ONE["W/m²"]),
         ("1/0 in", "in", None), ("2 kg", "in", None), ("5 °F", "in", None)]
SAID = [("The Part gets 200 °C hot", "The Part gets 392 °F hot"), ("it is over the limit of -40 °C.", "it is over the limit of -40 °F."), ("From 25.4 to 50.8 mm works", "From 1 to 2 in works"), ("0 to 100 °C", "32 to 212 °F"), ("a moment of 1 N·m", "a moment of 8.851 lbf·in"), ("held by 10 N", "held by 2.248 lbf"), ("55 mm long; Load case 2, 195 MPa against 200 MPa", "2.165 in long; Load case 2, 28,280 psi against 29,010 psi"), ("at 25.4, 0, -50.8 mm", "at 1, 0, -2 in"), ("element sizes 50.8, 25.4 mm", "element sizes 2, 1 in"), ("50.8 mm long; Lift 2, 195 MPa against 200 MPa", "2 in long; Lift 2, 28,280 psi against 29,010 psi"), ("Step 3, 25.4 mm", "Step 3, 1 in"), ("the part 25.4, 50.8, 25.4 mm", "the part 1, 2, 1 in")]
JS = """
globalThis.localStorage = { getItem: () => null, setItem() {} };
const U = await import(process.argv[1]), q = JSON.parse(process.argv[2]), r = { one: {}, back: {} };
r.si = [U.out(20, '°C'), U.say(20, '°C'), U.unit('W/m²K')[0], U.inUnits('5 mm at 20 °C')];
U.choose('ips_ksi'); for (const k of q.kinds) { r.one[k] = U.out(q.one[k], k); r.back[k] = U.into(1, k); }
r.temp = [U.out(0, '°C'), U.out(100, '°C'), U.out(-40, '°C'), U.into(212, '°C'), U.gap(100, '°C')]; r.ksi = U.into(1, 'stress'); U.choose('ips'); r.psi = U.into(1, 'stress');
r.same = U.SAME.map((G) => Object.keys(G)); r.pairs = q.pairs.map(([, a, b]) => U.typed(`7 ${a}`, b).v);
r.record = U.recordUnits(q.record);
r.typed = q.typed.map(([t, u]) => U.typed(t, u).v); r.said = q.said.map((s) => U.inUnits(s)); console.log(JSON.stringify(r));
"""
bad = []
def ok(name, good, got=""):
    print("ok  " if good else "FAIL", name, "" if good else got); bad.extend([] if good else [name])
near = lambda a, b: a is not None and abs(a - b) <= 2e-8 * max(1e-12, abs(b)) + 1e-12
q = {"kinds": list(ONE), "one": ONE, "typed": [t[:2] for t in TYPED], "said": [a for a, _ in SAID], "pairs": PAIRS, "record": RECORD}
p = subprocess.run([NODE, "--input-type=module", "-e", JS, (STATIC / "studio/units.js").as_uri(), json.dumps(q)], capture_output=True, text=True, encoding="utf-8")
if p.returncode: sys.exit(p.stderr)
r = json.loads(p.stdout)
for k in ONE: ok(f"one US unit of {k}", near(r["one"][k], 1) and near(r["back"][k], ONE[k]), (r["one"][k], r["back"][k], ONE[k]))
ok("the tables here have every unit that may be typed", [sorted(G) for G in r["same"]] == [sorted(G) for G in GROUPS], r["same"])
wrong = [(a, b, got, worth(i, a, b)) for (i, a, b), got in zip(PAIRS, r["pairs"]) if got is None or abs(got / worth(i, a, b) - 1) > 3e-8]; ok(f"{len(PAIRS)} pairs of units, both ways", not wrong, wrong)
for a, b in zip(r["record"].split("\n"), RECORD_US.split("\n")): ok("record: " + b[:60], a == b, a)
ok("ksi and psi", near(r["ksi"], 1000 * PSI) and near(r["psi"], PSI), (r["ksi"], r["psi"]))
ok("a temperature has another zero, a difference has none", all(map(near, r["temp"], (32, 212, -40, 100, 180))), r["temp"])
ok("metric stays as it was", r["si"] == [20, "20 °C", "W/m²K", "5 mm at 20 °C"], r["si"])
for (t, u, want), got in zip(TYPED, r["typed"]): ok(f"{t!r} in a field in {u}", got is None if want is None else near(got, want), (got, want))
for (a, want), got in zip(SAID, r["said"]): ok(a, got == want, got)
# History picks the unit of a value by the end of its name (studio/words.js); the page's own objects stand in as empty ones, so that the module loads without a browser
WORDS = """const box = { getItem: () => null, setItem() {}, removeItem() {} }; Object.assign(globalThis, { localStorage: box, sessionStorage: box, window: globalThis, addEventListener() {}, matchMedia: () => ({ matches: false, addEventListener() {} }), location: { search: '?part=x', href: 'http://x/', pathname: '/', hash: '' } });
const any = new Proxy(function () {}, { get: (t, k) => (k === Symbol.toPrimitive ? () => '' : k === 'length' ? 0 : k === Symbol.iterator ? function* () {} : any), set: () => true, apply: () => any }); globalThis.document = any;
const W = await import(process.argv[1]); console.log(JSON.stringify(JSON.parse(process.argv[2]).map((k) => W.kindOf(k) ?? null))); process.exit(0);"""
ENDS = {"material.hyperelastic.constants.D1_per_MPa": None, "loads[0].depth.MPa_per_mm": None, "connections[0].stiffness_N_per_mm": "stiff", "connections[0].stiffness_N_per_mm3": "stiffA", "material.density_t_mm3": "dens", "mating_parts[0].material.E_MPa": "mod", "material.G_MPa": "stress", "bcs[0].temperature_C": "°C", "loads[0].h_W_m2K": "W/m²K",
        "loads[0].q_W_m2": "W/m²", "loads[0].power_W": "W", "material.expansion_per_K": "1/K", "material.conductivity_W_mK": "W/mK", "shell.thickness_mm": "len", "connections[0].preload_N": "force", "connections[0].friction": None}
p = subprocess.run([NODE, "--input-type=module", "-e", WORDS, (STATIC / "studio/words.js").as_uri(), json.dumps(list(ENDS))], capture_output=True, text=True, encoding="utf-8"); got = json.loads(p.stdout or "null")
ok("history reads the unit of a value from its whole name", got == list(ENDS.values()), got or p.stderr[-400:])
print(f"{len(bad)} failed"); sys.exit(bool(bad))
