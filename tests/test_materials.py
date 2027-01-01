"""Checks materials.py: fill rules and a complete, sourced library. Usage: python tests/test_materials.py"""
import os, sys, tempfile
os.environ["RATCHET_HOME"] = tempfile.mkdtemp()  # not the materials that the user of this PC saved
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the app folder (materials.py)
import materials as M

F = ("name", "E_MPa", "nu", "yield_MPa", "Sut_MPa", "density_t_mm3", "source", "verified")
assert len(M.MATERIALS) >= 20
for k, v in M.MATERIALS.items():
    assert all(f in v for f in F if f != "yield_MPa" or not v.get("brittle")) and v["source"].strip() and v["E_MPa"] > 0 and 0 < v["nu"] < 0.5 and ("yield_MPa" not in v and v["Suc_MPa"] > v["Sut_MPa"] > 0 if v.get("brittle") else v["yield_MPa"] > 0 and v["Sut_MPa"] >= v["yield_MPa"]), k  # a brittle one has no yield: it breaks
    assert (not v["verified"]) == bool(v.get("assumed")), k  # unverified entries say which number
    assert 1e-10 < v["density_t_mm3"] < 2e-8, k
    assert ("z_strength_MPa" in v) == k.endswith("-print"), k  # only printed materials carry a layer strength
m = M.fill("6061 t6"); assert m["E_MPa"] == 68900 and m["yield_MPa"] == 276 and "source" not in m and "verified" not in m
m = M.fill({"name": "6061-T6", "yield_MPa": 100}); assert m["yield_MPa"] == 100 and m["E_MPa"] == 68900 and m["Sut_MPa"] == 310  # user wins, rest filled
old = {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 350, "density_t_mm3": 7.85e-9}
f = M.fill(old)
assert {k: f[k] for k in (*old, "Sut_MPa")} == {**old, "Sut_MPa": 400} and f is not old  # the steel alias fills what is missing (Sut from A36); the user's numbers win
old2 = {"name": "6061-T6", "E_MPa": 1, "nu": .3, "yield_MPa": 2, "density_t_mm3": 3, "Sut_MPa": 4}; f = M.fill(old2); assert {k: f[k] for k in old2} == old2 and "plastic_curve" in f
assert M.fill({"name": "mystery", "E_MPa": 5}) == {"name": "mystery", "E_MPa": 5}  # unknown name with its own E is a custom material
try: M.fill("unobtainium"); raise SystemExit("no ValueError")
except ValueError as e: assert "6061-T6" in str(e) and "PETG-print" in str(e)
assert M.fill("petg print")["z_strength_MPa"] == 19.0
s = M.fill("steel"); assert (s["name"], s["E_MPa"], s["nu"], s["yield_MPa"], s["Sut_MPa"], s["density_t_mm3"]) == ("steel", 200000, 0.26, 250, 400, 7.85e-9)  # alias = A36 values
assert M.fill("Steel")["E_MPa"] == 200000 and M.fill({"name": "steel", "yield_MPa": 300})["yield_MPa"] == 300 and M.fill({"name": "steel"})["nu"] == 0.26
assert "steel" not in M.MATERIALS and "A36" in M.MATERIALS  # the alias is a lookup name only; the library keeps one A36 row
CONSOLE = {"Structural Steel (A36)": "A36", "Aluminum 6061-T6": "6061-T6", "Aluminum 7075-T6": "7075-T6", "Stainless Steel 304": "304", "Steel 4130 (normalized)": "4130", "Titanium Ti-6Al-4V": "Ti-6Al-4V"}  # fea-model.js preset labels -> lib key
for label, key in CONSOLE.items():
    assert M.resolve(label) == key and M.resolve(label.upper()) == key and M.resolve(label.lower()) == key, label
    m = M.fill({"name": label}); assert m["name"] == label and m["E_MPa"] == M.MATERIALS[key]["E_MPa"] and m["yield_MPa"] == M.MATERIALS[key]["yield_MPa"], label
    assert M.fill(label)["density_t_mm3"] == M.MATERIALS[key]["density_t_mm3"] and M.echo(label) == f"{label} -> {key}", label
assert M.fill({"name": "Structural Steel (A36)"})["Sut_MPa"] == 400 and M.fill("structural steel a36")["nu"] == 0.26 and M.resolve("Structural Steel") is None  # a partial label is not an alias
assert M.resolve("  STEEL ") == "A36" and M.resolve("st eel") == "A36" and M.resolve("Steel\t") == "A36" and M.resolve("unobtainium") is None and M.resolve(None) is None
assert M.echo("steel") == "steel -> A36" and M.echo(" Steel") == " Steel -> A36" and M.echo("A36") is None and M.echo("6061 t6") == "6061 t6 -> 6061-T6" and M.echo("mystery") is None
t = M.table().splitlines()
every = {**M.MATERIALS, **M.RUBBERS, **M.ORTHOTROPIC}; n_alias = sum(len(v.get("aliases", ())) for v in every.values())
assert len(t) == len(every) + n_alias and all("http" in l or "datasheet" in l.lower() for l in t[:len(every)])
assert any(l.startswith("steel:") and "A36" in l and "alias" in l for l in t[len(every):]) and not any(l.startswith("steel:") for l in t[:len(every)])
# the thermal, damping, plasticity and hot fields: a source for each, ranges by material class (a factor of 1000 falls outside)
METALS = ("6061-T6", "7075-T6", "5052-H32", "A36", "1018", "4130", "304", "Ti-6Al-4V", "brass-360", "6082-T6", "6063-T6", "S235JR", "S355J2", "C45", "42CrMo4", "316L", "AlSi10Mg")
assert {n: M.resolve(n) for n in ("Ti64", "SS304", "C45", "1045", "PEEK", "S235", "s355", "1.4301", "1.4404", "AISI 304", "1.7225", "EN AW-6082", "AlSi10Mg", "PA12")} == {"Ti64": "Ti-6Al-4V", "SS304": "304", "C45": "C45", "1045": "C45", "PEEK": "PEEK", "S235": "S235JR", "s355": "S355J2", "1.4301": "304", "1.4404": "316L", "AISI 304": "304", "1.7225": "42CrMo4", "EN AW-6082": "6082-T6", "AlSi10Mg": "AlSi10Mg", "PA12": None}  # the names people type; PA12 is two processes
RANGE = {True: {"conductivity_W_mK": (5, 400), "expansion_per_K": (5e-6, 30e-6), "specific_heat_J_kgK": (300, 1100), "damping_ratio": (5e-4, 0.01)},  # metal
         False: {"conductivity_W_mK": (0.1, 0.6), "expansion_per_K": (30e-6, 250e-6), "specific_heat_J_kgK": (900, 2500), "damping_ratio": (0.002, 0.1)}}  # plastic
for k, v in M.MATERIALS.items():
    for fld, (lo, hi) in RANGE[k in METALS or "brittle" in v].items():
        if fld in v: assert lo <= v[fld] <= hi and v["sources"][fld].count("http") >= 1, (k, fld, v[fld])
    assert set(v["sources"]) == {f for f in (*RANGE[True], "plastic_curve", "by_temperature") if f in v}, k
    assert ("plastic_curve" in v) == (k in METALS), k
    if k in METALS: assert all(f in v for f in RANGE[True]), k
for k in METALS:
    for m in (M.fill(k), M.fill({"name": k, "yield_MPa": 150, "E_MPa": 100000})):
        c = m["plastic_curve"]
        assert c[0] == [m["yield_MPa"], 0] and all(b[1] > a[1] and b[0] >= a[0] for a, b in zip(c, c[1:])), (k, c)  # starts at yield, rises
        assert c[-1][0] <= 2 * m["Sut_MPa"] and c[-1][1] < 1, (k, c)
assert M.fill({"name": "A36", "yield_MPa": 400})["plastic_curve"] == [[400, 0]] and "plastic_curve" not in M.fill({"name": "A36", "yield_MPa": 500})
assert M.fill({"name": "A36", "plastic_curve": [[1, 0]]})["plastic_curve"] == [[1, 0]]
for f in ("E_MPa", "yield_MPa", "Sut_MPa"):
    for x in (0, -5, "500", None, [1, 2]):  # a bad number is passed on for the setup check to name; no curve or hot rows are derived from it
        m = M.fill({"name": "steel", f: x}); assert m[f] == x and "plastic_curve" not in m and "by_temperature" not in m, (f, x)
HOT = {"E_MPa": (2e4, 3e5), "yield_MPa": (5, 1500), **{f: RANGE[True][f] for f in ("conductivity_W_mK", "expansion_per_K", "specific_heat_J_kgK")}}
for k, v in M.MATERIALS.items():
    rows = v.get("by_temperature", [])
    assert len({frozenset(r) for r in rows}) <= 1 and all(a["T_C"] < b["T_C"] for a, b in zip(rows, rows[1:])), k
    for r in rows:
        for fld, x in r.items():
            if fld != "T_C": assert (HOT[fld][0] <= x <= HOT[fld][1] if fld != "specific_heat_J_kgK" else 300 <= x <= 1300), (k, r["T_C"], fld, x)
    if rows: assert all(rows[0][f] == v[f] for f in rows[0] if f != "T_C"), k  # the first row is the room value
h = M.fill({"name": "A36", "yield_MPa": 350, "expansion_per_K": 1e-5})["by_temperature"]
assert h[0]["yield_MPa"] == 350 and h[-1]["yield_MPa"] == 105 and not any("expansion_per_K" in r for r in h)  # the user's numbers hold
assert M.fill({"name": "6061-T6", "conductivity_W_mK": 150})["conductivity_W_mK"] == 150
# rubbers and orthotropic materials: not in MATERIALS, filled by name, in the CONTRACT.md formats
for k, v in M.RUBBERS.items():
    assert 8e-10 < v["density_t_mm3"] < 2e-9 and "http" in v["source"] and 0.01 <= v["damping_ratio"] <= 0.2 and (not v["verified"]) == bool(v.get("assumed")), k
    assert 0.005 < sum(v["hyperelastic"]["constants"].values()) < 10 and v["strain_range"][0] < v["strain_range"][1] <= 10, k  # MPa, not kPa or GPa
    m = M.fill(k); assert m["hyperelastic"] == v["hyperelastic"] and set(m) == {"name", "density_t_mm3", "damping_ratio", "hyperelastic"}, k
    m["hyperelastic"]["constants"].clear(); assert v["hyperelastic"]["constants"], k  # a copy
for k, v in M.ORTHOTROPIC.items():
    o = v["orthotropic"]; (E1, E2, E3), (n12, n13, n23) = o["E_MPa"], o["nu"]
    assert all(1000 < x < 3e5 for x in o["E_MPa"]) and all(300 < x < 2e4 for x in o["G_MPa"]) and all(0 < x < 0.5 for x in o["nu"]) and E1 >= E2 >= E3, k
    assert n12 ** 2 * E2 / E1 < 1 and 1 - n12 ** 2 * E2 / E1 - n23 ** 2 * E3 / E2 - n13 ** 2 * E3 / E1 - 2 * n12 * E2 / E1 * n23 * E3 / E2 * n13 > 0, k
    assert 1e-9 < v["density_t_mm3"] < 2e-9 and "http" in v["source"] and (not v["verified"]) == bool(v.get("assumed")), k
    assert M.fill(k)["orthotropic"] == o and M.fill({"name": k, "density_t_mm3": 2e-9})["density_t_mm3"] == 2e-9, k
assert M.fill({"name": "own", "conductivity_W_mK": 200}) == {"name": "own", "conductivity_W_mK": 200}  # heat only: no E
assert M.fill("carbon/epoxy UD ply (AS4/8552)")["orthotropic"]["E_MPa"][0] == 127278 and M.resolve("natural-rubber") is None
# the console's built-in presets (fea-model.js MATERIALS) carry copies of library numbers; each must equal materials.py (the library wins)
import pathlib, re
_JS = (pathlib.Path(__file__).parents[1] / "console" / "static" / "fea-model.js").read_text(encoding="utf-8")
_rows = re.findall(r"^\s*(\w+): \{ name: '[^']*', lib: '([^']+)', E_MPa: ([\d.e+-]+), nu: ([\d.e+-]+), yield_MPa: ([\d.e+-]+), Sut_MPa: ([\d.e+-]+), density_t_mm3: ([\d.e+-]+) ", _JS, re.M)
assert len(_rows) == 6, f"fea-model.js MATERIALS: parsed {len(_rows)} of 6 preset rows"
for key, lib, E, nu, y, sut, rho in _rows:
    lk = M.resolve(lib)
    assert lk is not None, f"fea-model.js preset {key}: lib {lib!r} is not a materials.py name"
    got = {"E_MPa": float(E), "nu": float(nu), "yield_MPa": float(y), "Sut_MPa": float(sut), "density_t_mm3": float(rho)}
    diff = {f: (got[f], M.MATERIALS[lk][f]) for f in got if got[f] != M.MATERIALS[lk][f]}
    assert not diff, f"fea-model.js preset {key} differs from materials.py {lk} (console, library): {diff}"
print("materials OK:", len(M.MATERIALS), "entries,", sum(v["verified"] for v in M.MATERIALS.values()), "verified; console presets match library:", len(_rows))
