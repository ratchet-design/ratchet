"""The calculation record: the engine's part of report.md, from setup.json and results.json alone. `lines` writes all of it, so a stored result can be written again
without a solve. It says everything as an engineer would, with the names the report's front gives (setuppic.py): places, not the keys of the setup; "Bolts tightened", not
"preload"; and no node numbers. The fields of results.json keep their names. Numbers are in mm, N, MPa; round-off reads 0 by one rule (near_zero)."""
import json
import math
import re
from decimal import Decimal

import contract, flags, setuppic, units

step_name = contract.step_name
AXES = "XYZ"


# ---- numbers ----
def near_zero(v, top, over=0.0):
    """Solver round-off beside a large force reads 0. top: the largest of its load case; over: of all of them, so a case without load shows no noise and a small case beside a big one keeps its numbers."""
    return [0.0 if abs(x) < max(1e-4 * top, 1e-9 * over) else x for x in v]


def few(v): return f"{units.num(v, 2)}%" if v >= 0.01 else "under 0.01%"


def num(v, digits=5):
    """5 significant digits without a comma (a program may read the table) and without an exponent from 0.0001 to a billion."""
    if v is None or not math.isfinite(v): return "n/a"
    return "0" if not v else units.num(v, digits).replace(",", "")


def vec(v, digits=5): return ", ".join(num(x, digits) for x in v)
def fixed(t): return re.sub(r"(?<![\w.])\d(?:\.\d+)?e[+-]\d+\b", lambda m: format(Decimal(m[0]), "f") if 1e-7 <= float(m[0]) < 1e15 else m[0], t)  # 1e+06 reads 1000000
def size(v): return math.sqrt(sum(x * x for x in v))
def point(p): return f"x, y, z = {vec([round(x, 3) for x in p], 4)} mm"
def word(ok, R=None, sf=None): return (contract.verdict(ok, R, sf) or "not judged").upper() if ok is not None else "not judged"


# ---- names ----
UNITS = {"S": "MPa", "U": "mm", "T": "°C", "A": "g", "F": "Hz"}
KEYS = (("mesh.size_mm", "the element size"), ("mesh.local", "the element size at one place"), ("mesh.curvature_pts", "the elements around a curve"), ("criteria.exclude", "the zones left out of the verdict"), ("convergence.probes", "the values compared between the meshes"),
        ("time.dt_s", "the time step"), ("reaction_moment", "the support moment"), ("reaction_force", "the support force"), ("u_max", "largest movement"), ("CalculiX does not print", "the solver does not give"))


def rlabel(r):
    """A region of the setup by its own name, or a short text for an inline one ("Face 6", "Faces 2, 3"), never a dict in a sentence. The engine names supports and zones by it."""
    import zones
    if isinstance(r, str): return r
    if isinstance(r, dict):
        import areas
        if a := areas.read({}, r): return f"{'Circle' if a[2] == 'circle' else 'Box'} on Face {a[0]}{areas.on({}, r)}"  # a part of a face
        if zones.entry(r)[0] is not r: return zones.label(r, rlabel)  # a criteria.exclude entry with a distance
        b = f" of {r['body']}" if r.get("body") and r["body"] != "PART" else ""
        if isinstance(r.get("faces"), list): return ("Face " if len(r["faces"]) == 1 else "Faces ") + ", ".join(str(f) for f in r["faces"]) + b
        if r.get("contact_edge"): return f"the sharp contact edge of {r['contact_edge']}"
        k = next((k for k in r if k != "body"), None)
        if k == "plane" and isinstance(r[k], dict) and isinstance(r[k].get("at"), (int, float)): return f"Face at {r[k].get('axis')} = {r[k]['at']:g} mm{b}"  # how the page names a face of an added part
        if k == "cylinder" and isinstance(r[k], dict) and isinstance(r[k].get("radius"), (int, float)): return f"Round face of radius {r[k]['radius']:g} mm{b}"
        return f"inline {k} region{b}" if k else "an inline region"
    return str(r)


class Names:
    """The words for everything a setup names."""
    def __init__(self, SU):
        self.su, self.regions = SU, SU.get("regions") or {}; self.marks = setuppic.marks(SU); self.supports, seen = {}, {}
        for m in self.marks:
            if m["kind"] != "support": continue
            k = m["item"].get("name") or rlabel(m["spec"]); seen[k] = n = seen.get(k, 0) + 1; self.supports[k if n == 1 else f"{k} {n}"] = m  # the names of supports.Supports
        words = {k: self.place(k) for k in self.regions if len(k) > 1 and re.search(r"[A-Z_0-9]", k)} | {k: self.probe(k, False) for k in SU.get("probes") or {} if re.search(r"[A-Z_0-9]", k)}
        for k in [*words]:
            if k in {c.get("name") for c in SU.get("connections") or []} | {p.get("name") for p in SU.get("mating_parts") or []} | {b.get("name") for b in SU.get("bcs") or []}: del words[k]  # a joint, a body or a support has this name too
        self.words = words; self.re = re.compile(r"(?<![\w.])(" + "|".join(map(re.escape, sorted(words, key=len, reverse=True))) + r")(?![\w])") if words else None

    def place(self, spec):
        """The region in words, with the body it is on when that is not the main part."""
        if isinstance(spec, dict) and ("distance_mm" in spec or isinstance(spec.get("region"), (str, dict))): d = spec.get("distance_mm"); return self.place(spec.get("region")) + (f" and {'0.4 wall thicknesses' if d == 'auto' else units.say(d, 'len')} around it" if d else "")
        if isinstance(spec, dict) and spec.get("contact_edge"): return f"the sharp contact edge of {self.connection(spec['contact_edge'])[0]}"
        if isinstance(spec, dict) and not set(spec) - {"body"}: return str(spec.get("body") or "")
        at = setuppic.where(spec, self.regions) or "a marked region"; d = self.regions.get(spec) if isinstance(spec, str) else spec; b = d.get("body") if isinstance(d, dict) else None
        return at + (f" of {b}" if b and b not in ("PART", "*") else "")

    def probe(self, k, unit=True):
        """What a value is, with its unit: "Average Z displacement, face 2 (mm)"."""
        if m := re.fullmatch(r"(b?f)(\d+)", str(k)): return f"Buckling factor {m[2]}" if m[1] == "bf" else f"Natural frequency {m[2]}" + " (Hz)" * unit
        p = (self.su.get("probes") or {}).get(k) or {}; u = UNITS.get(p.get("field")) if unit else None; t = setuppic.measured(k, self.su)
        return t.replace("|", "/") + (f" ({u})" if u else "")

    def value(self, k, v): u = UNITS.get(((self.su.get("probes") or {}).get(k) or {}).get("field")); return f"{self.probe(k, False)}, {v}{' ' + u if u else ''}"
    def support(self, k): m = self.supports.get(k); return f"{m['tag']} {self.place(m['spec'])}" if m else self.plain(k)
    def step(self, k): return contract.case_name(k, self.su) if not str(k).startswith("t=") else f"{str(k)[2:]} s"

    def connection(self, k):
        """(its name, its kind). A remote load has its row here too: it moves with the face it acts on."""
        c = next((c for c in self.su.get("connections") or [] if c.get("name") == k), None)
        if c: return k, setuppic.connection_text(c)
        m = next((m for m in self.marks if m["kind"] == "load" and k in (m["item"].get("name"), m["item"].get("region"))), None)
        return (f"{m['tag']} {m['where']}", "Remote load") if m else (self.support(k), "Support")

    def plain(self, t):
        """A sentence of the engine without the words of the setup file. It may name a key in brackets for the one who edits the setup: that goes."""
        t = re.sub(r"\s*\((?:tol_mm\)|(?:an? )?[^()]*\b(?:mesh|criteria|convergence|material|time)\.\w+[^()]*\))", "", str(t))
        for a, b in KEYS: t = t.replace(a, b)
        t = re.sub(r",? at node \d+|\s*\(node \d+\)", "", t)
        return self.re.sub(lambda m: self.words[m[1]][:1].lower() + self.words[m[1]][1:] if self.words[m[1]][:1].isupper() and self.words[m[1]][1:2].islower() else self.words[m[1]], t) if self.re else t


# ---- what the result rests on ----
def model_lines(SU):
    """Material, supports, loads, connections and mating parts, with the tags of the picture (S1, L1). A key the solver does not read is not said."""
    import mymaterials, nonlinear, strength, thermal
    n, m = Names(SU), SU.get("material") or {}; warm = SU.get("analysis") in thermal.ANALYSES
    extra = f", density {num(m['density_t_mm3'] * 1e12)} kg/m3" if SU.get("analysis") == "modal" and m.get("density_t_mm3") else strength.material_text(m) if strength.ruled(m) else f", yield {m['yield_MPa']:g} MPa" if strength.limit(m) else ""  # natural frequencies rest on the density, not on the yield
    if warm: extra += thermal.material_text(m)
    o = [f"Material: {m.get('name') or 'unnamed'} (" + ((nonlinear.material_text(m, SU) if SU.get("analysis") != "thermal" else "") + extra).removeprefix(", ") + ")." + (f" Own material: {mymaterials.text(m)}." if m.get("own") is True else "")]
    o += nonlinear.run_text(SU) + (thermal.run_text(SU) if warm else [])
    if t := [_support(n, x) for x in n.marks if x["kind"] == "support"]: o.append("Supports: " + "; ".join(t) + ".")
    o += _loads(n)
    if t := [_connection(n, c) for c in SU.get("connections") or []]: o.append("Connections: " + "; ".join(t) + ".")
    if t := [f"{p.get('name')} ({(p.get('material') or {}).get('name') or 'material E ' + str((p.get('material') or {}).get('E_MPa')) + ' MPa'})" for p in SU.get("mating_parts") or []]: o.append("Mating parts: " + ", ".join(t) + ".")
    return o


def _support(n, m):
    b = m["item"]; c = b.get("cyl"); t = m["what"]
    if isinstance(c, dict): t += f" (axis {str(c.get('axis')).upper()} through {vec(c.get('center') or [0, 0, 0])} mm)"
    if isinstance(b.get("temperature_C"), list): t += f" ({_table(b['temperature_C'], '°C')})"
    if b.get("coupling"): t += {"kinematic": ", the face stays rigid", "distributing": ", the face can deform"}.get(b["coupling"], "") + (f", held at {vec(b['at'])} mm" if b.get("at") else "")
    return f"{m['tag']} " + (f"{b['name']}: " if b.get("name") else "") + f"{t} on {n.place(m['spec'])}"


def _table(v, u): return ", ".join(f"{b:g} {u} at {a:g} s".replace("  ", " ") for a, b in v[:4]) + (f", ... {v[-1][1]:g} {u} at {v[-1][0]:g} s".replace("  ", " ") if len(v) > 4 else "")


def _load(n, m, l):
    t = setuppic.load_text(l); tail = ""
    for v, k, d in setuppic.values(l):
        if d and (d.startswith("direction") or setuppic.size(v) and abs(float(units.num(setuppic.size(v)).replace(",", "")) / setuppic.size(v) - 1) > 1e-9) and k in ("force", "moment", "len"): tail += f" ({'moment ' if k == 'moment' else ''}{vec([x * units.unit(k)[1] for x in v], 8)} {units.unit(k)[0]})"  # the exact vector where the words round it
    for k, u in (("sink_C", "°C"), ("p_MPa", "MPa"), ("curve", "times the load")):
        if isinstance(l.get(k), list): tail += f" ({_table(l[k], u)})"
    if l.get("type") == "remote" and l.get("coupling"): tail += {"kinematic": ", the face stays rigid", "distributing": ", the face can deform"}.get(l["coupling"], "")
    on = n.place(l["region"]) if l.get("region") is not None else str(l.get("body") or (n.support(l["support"]) if l.get("support") else "")) or ("all supports" if l.get("type") in ("base_accel", "random", "shock") else "the whole part")
    return f"{m['tag']} " + (f"{l['name']}: " if l.get("name") else "") + f"{t}{tail} on {on}"


def _loads(n):
    ms = [m for m in n.marks if m["kind"] == "load"]; by = {}
    for m in ms:
        for case, l in m["own"].items(): by.setdefault(case, []).append(_load(n, m, l))
    if n.su.get("steps"): return [f"Loads, {step_name(st.get('name'))}: " + ("; ".join(by[st.get("name")]) if by.get(st.get("name")) else "none") + "." for st in n.su["steps"]]
    return [("Loads that stay as they are: " if case == "preload" else "Loads: ") + "; ".join(t) + "." for case, t in by.items()]


def _connection(n, c):
    a, b = c.get("a") or c.get("head"), c.get("b") or c.get("thread")
    return f"{c.get('name') or 'no name'} {setuppic.connection_text(c)}, {' to '.join(dict.fromkeys(n.place(x) for x in (a, b) if x is not None))}"


def local_line(SU, rf, k=1.0):
    """The places with elements of their own size, so two runs that differ only there read apart. k: how much smaller the last pass of a Full check made them."""
    ls = [l for l in (SU.get("mesh") or {}).get("local") or [] if isinstance(l, dict)]; na = sum(1 for l in ls if l.get("auto"))
    lo = [f"{k * l['size_mm']:.4g} mm coarse and {k * l['size_mm'] / rf:.3g} mm fine on {setuppic.where({k: l[k] for k in ('faces', 'box') if k in l}) or 'one place'}" for l in ls if isinstance(l.get("size_mm"), (int, float)) and not l.get("auto")]
    pk = [l for l in ls if l.get("auto") == "peak"]; na -= len(pk)
    if pk: lo.append(f"{k * pk[0]['size_mm'] / rf:.3g} mm fine on {setuppic.where({'faces': pk[0]['faces']}) or 'one face'}, where the stress is highest (chosen by the engine)")
    if na: lo.append(f"smaller elements in {na} place{'s' if na > 1 else ''} the engine chose")
    return " Elements of another size: " + "; ".join(lo) + "." if lo else ""


# ---- the whole record ----
def tops(fi):
    """({load case: its largest force}, {load case: its largest moment}): what round-off is measured against. A moment counts against the forces too: it is nothing when the force makes it over a ten-thousandth of a millimetre."""
    F, M = {}, {}
    def put(d, k, v): d[k] = max(d.get(k, 0.0), float(v))
    for at in (fi.get("connections") or {}).values():
        for k, r in at.items():
            for q in ("axial_N", "normal_N", "shear_N"): put(F, k, abs(r.get(q) or 0))
            put(F, k, size(r.get("force") or [0])); put(M, k, size(r.get("moment") or [0]))
    for at in (fi.get("reactions") or {}).values():
        for k, r in at.items(): put(F, k, size(r["force"])); put(M, k, size(r.get("moment") or [0]))
    for k, e in (fi.get("equilibrium") or {}).items(): put(F, k, max(size(e["applied_force"]), e.get("gross_force_N") or 0)); put(M, k, size(e.get("applied_moment") or [0]))
    return F, {k: max(M.get(k, 0), f) for k, f in F.items()}


def lines(SU, R, pics=()):
    """The lines of the record. R: results.json. pics: the picture files, already drawn."""
    import meshers, nonlinear, solvers, strength, vibration
    why = lambda b: "" if b.get("why") in (None, solvers.NONE, solvers.OFF, meshers.NONE, meshers.OFF) else f" ({b['why']})"  # why this program ran, only where an external one is in use
    n = Names(SU); lv = R["levels"]; co, fi = lv.get("coarse") or lv["fine"], lv["fine"]; ch = R.get("change_pct") or {}; at = R.get("change_at") or {}
    ms, rf = R["mesh"]["size_mm"], R["mesh"]["refine"]; tol = (SU.get("convergence") or {}).get("tol_pct", 2); sf, wide = R.get("sf"), R.get("wide_margin")
    said = lambda l: f"{l['solver']['name']} {l['solver'].get('version') or ''}".strip(); mk = [l.get("mesher") for l in (fi, co)]; ps_ = (R.get("mesh_passes") or {}).get("passes")
    over = "**%s** (%s)" % contract.unjudged(R) if contract.unlimited(R) else f"**NOT PROVEN** ({contract.open_why(R)})" if contract.not_proven(R) else f"**{word(bool(R.get('pass')) and not contract.fails(R))}**"
    t = ["## Analysis (engine)", "", f"{contract.ANALYSIS_NAMES.get(R.get('analysis'), 'Static stress')}, {'thin shell elements with 6 nodes' if SU.get('shell') else 'tetrahedra with 10 nodes'}. Coarse mesh {ps_[-1]['coarse_mm'] if ps_ else ms:.4g} mm, {co['nodes']} nodes; fine mesh {ms / rf:.3g} mm, {fi['nodes']} nodes.{local_line(SU, rf, ps_[-1]['fine_mm'] / ps_[0]['fine_mm'] if ps_ else 1.0)} Overall: {over}.", "",
         "Solver: " + (f"{said(fi)} on the fine mesh, {said(co)} on the coarse mesh" if (R.get("solver") or {}).get("mixed") else said(fi) + why(fi["solver"])) + ".", ""]
    if mk[0]: t[-1:] = ["Mesher: " + (f"{said({'solver': mk[0]})} on the fine mesh, {said({'solver': mk[1]})} on the coarse mesh" if mk[1] and said({"solver": mk[0]}) != said({"solver": mk[1]}) else said({"solver": mk[0]}) + why(mk[0])) + ".", ""]
    t += [*model_lines(SU), ""]
    for w in dict.fromkeys(filter(None, (contract.unbalanced(R), contract.near_limit(R), *contract.side_notes(R)))): t += [n.plain(w), ""]
    if (R.get("solids") or {}).get("note"): t += [n.plain(R["solids"]["note"]) + ".", ""]
    if auto := [a for a in R.get("auto_refine") or [] if a["auto"] not in ("peak", "bolt")]: t += [f"The engine made the mesh finer where a contact was too coarse to be right: {', '.join(sorted({n.plain(a['auto']) for a in auto}))}.", ""]
    if peak := [a for a in R.get("auto_refine") or [] if a["auto"] == "peak"]: t += [f"The peak stress sits on a rounded face, so the last mesh had smaller elements there: {', '.join(dict.fromkeys(f'{a_:g} mm on face {f_}' for a in peak for a_, f_ in [(a['size_mm'], ', '.join(map(str, a['faces'])))]))}.", ""]
    if ring := [q["local_mm"] for q in ps_ or [] if "local_points" in q]: t += [f"The peak stress sits under a bolt head or nut, so the last mesh had smaller elements there: {ring[-1]:.3g} mm.", ""]
    t += _checks(n, R) + _values(n, SU, R, co, fi, ch, at, tol) + _mesh(n, R, wide)
    if sf: t += _factor(n, R, sf)
    if strength.words(sf): t += [strength.words(sf), ""]
    if ps := R.get("parts"): t += _bodies(n, R, ps)
    if R.get("reused"): t += ["Made from the solve of the run before: nothing that the solver works with changed.", ""]
    if fi.get("temperature"): t += _heat(n, fi, R)
    t += _history(n, fi) if SU.get("analysis") == "transient" else []
    t += _nonlinear(n, fi, R, nonlinear.CURVE_MIN)
    if b := R.get("buckling"): t += [f"Buckling factor {num(b['value'], 4) if b.get('value') is not None else 'n/a (no positive factor)'}{' (mode %s)' % b['mode'] if b.get('mode') else ''}, required {b['required']:g}: {'NOT PROVEN' if b['pass'] is None else word(b['pass'], R)}.", ""]
    if w := contract.pressure_note(SU, R): t += [w, ""]
    if b := R.get("keep_away"): t += ["Frequencies to stay away from: " + "; ".join(f"{x['hz']:g} Hz by {x['pct']:g} %, " + (f"the nearest one is {num(x['nearest_Hz'], 4)} Hz (mode {x['mode']}), {num(x['off_pct'], 3)} % away" if x.get("nearest_Hz") is not None else "none found") + f": {word(x['pass'], R) if x['pass'] is not None else 'not proven'}" for x in b["rows"]) + ".", ""]
    if f := R.get("fdm"):
        t += [f"Layer strength (build direction {str(f['build_dir']).upper()}, {f['z_strength_MPa']:g} MPa across the layers, {f['shear_strength_MPa']:g} MPa in shear): lowest safety factor {f['n_min']:.3f} at {point(f['xyz'])} (pull {num(f['sn_MPa'])} MPa, shear {num(f['tau_MPa'])} MPa), required {f['required']:g}: {word(f['pass'], R)}. Built along X it would be {f['by_axis']['x']:.3f}, along Y {f['by_axis']['y']:.3f}, along Z {f['by_axis']['z']:.3f}.", ""]
    t += _doubts(n, co, fi)
    if f := R.get("fatigue"):
        t += [f"Fatigue (stress history over {', '.join(map(n.step, f['steps']))}; Goodman; endurance limit {f['Sf_MPa']:g} MPa, tensile strength {f['Sut_MPa']:g} MPa): lowest safety factor {f['n_min']:.3f} at {point(f['xyz'])} (alternating stress {num(f['sa_MPa'])} MPa, mean stress {num(f['sm_MPa'])} MPa), required {f['required']:g}: {word(f['pass'], R)}.", "",
              "| Spot | At x, y, z (mm) | Safety factor | Alternating stress (MPa) | Mean stress (MPa) |", "|---|---|---|---|---|"] + [f"| {k} | {vec(s['xyz'])} | {s['n']:.3f} | {num(s['sa_MPa'])} | {num(s['sm_MPa'])} |" for k, s in enumerate(f["spots"], 1)] + [""]
    t += [f"![{p[:-4]}](pics/{p})" for p in pics] + ([""] if pics else [])
    if v := vibration.summary(fi, n.value): t += [x for l in v for x in (l, "")]
    if fi.get("modes"): t += ["| Mode | Frequency (Hz) | Share of the mass moving along X (%) | along Y (%) | along Z (%) |", "|---|---|---|---|---|"] + [f"| {m['mode']} | {m['f_Hz']:.8g} | " + " | ".join(num(x, 3) for x in near_zero(m["effective_mass_pct"][:3], 100)) + " |" for m in fi["modes"]] + [""]
    t += _forces(n, SU, R, fi)
    while t and not t[-1]: t.pop()
    return [fixed(l) for l in t]


def _case(n, k): return n.step(k).replace("|", "/")


def columns(n, ks, over):
    """[(probe, heading)] of a table with one line per time or load case (over: "time" or "step"). The one a probe is read at does not belong in its heading, and two that differ only in it are one column."""
    P, by = n.su.get("probes") or {}, {}
    for k in ks: p = {a: b for a, b in (P.get(k) or {"name": k}).items() if a != over}; by.setdefault(json.dumps(p, sort_keys=True), (k, p))
    m = Names({**n.su, "probes": dict(by.values())}); return [(k, m.probe(k)) for k, _ in by.values()]


def _checks(n, R):
    cs = R.get("checks") or []
    if not cs: return []
    return ["| Check | FEA | Target | Error | Limit | Source | Result |", "|---|---|---|---|---|---|---|"] + [
        f"| {n.probe(c['probe'])}{', ' + _case(n, c['step']) if c.get('step') else ''} | {c['fea']:.5g} | {c['target']:.5g} | {'n/a' if c['err_pct'] is None else format(c['err_pct'], '+.2f') + '%'} | {'at most' if 'max' in c else str(c['tol_pct']) + '%'} | {n.plain(c['source'])}{' (' + n.plain(c['note']) + ')' if c.get('note') else ''} | {'NOT COMPARABLE' if c['pass'] is None else word(c['pass'], R)} |" for c in cs] + [""]


def judged(lv, k, step=None):
    """The value of a name in convergence.probes at one level: "verdict" is the stress the safety factor uses, "lowest_bf" the lowest positive buckling factor."""
    if k == "verdict": return (lv.get("stress_steps") or {}).get(step, lv.get("stress")) if step else lv.get("stress")
    if k == "lowest_bf": return (lv.get("buckle") or {}).get("factor")
    return ((lv.get("steps") or {}).get(step) or lv.get("probes") or {}).get(k) if step else (lv.get("probes") or {}).get(k)


def _values(n, SU, R, co, fi, ch, at, tol):
    """Every value on both meshes in one table: first those compared against the limit, then the others. With several load cases a second table has the fine value in each."""
    pr, cr, rigid = fi.get("probes") or {}, SU.get("criteria") or {}, set(fi.get("rigid_modes") or []); many = "steps" in fi
    P = lambda k: (SU.get("probes") or {}).get(k) or {}; big = {}
    for v in (pr, *(fi.get("steps") or {}).values()):
        for k, x in v.items(): big[P(k).get("field")] = max(big.get(P(k).get("field"), 0), abs(x))
    val = lambda k, x: "n/a" if x is None else f"{near_zero([x], 0, 0 if P(k).get('field') in (None, 'T') else big.get(P(k).get('field'), 0))[0]:.8g}"  # full digits: the reader rounds once
    def name(k):
        if k == "verdict": return "Verdict stress (MPa)" + (f", outside {', '.join(map(n.place, cr['exclude']))}" if cr.get("exclude") else f", by the rule for {r} materials" if (r := (R.get("sf") or {}).get("rule")) in ("brittle", "fibre") else "")
        if k == "lowest_bf": return "Lowest positive buckling factor"
        if k == "plastic_strain": return "Largest plastic strain"
        m = re.fullmatch(r"f(\d+)", k); mode = P(k).get("mode") if P(k).get("field") == "F" else int(m[1]) if m else None
        return n.probe(k) + (" (moves as a rigid body)" if mode in rigid else "")
    top = lambda l: (l.get("nonlinear") or {}).get("plastic_strain_max")
    twin = lambda k: "plastic_strain" in ch and P(k).get("field") == "PE" and all(math.isclose((l.get("probes") or {}).get(k) or 0, top(l) or 0, rel_tol=1e-6) for l in (co, fi))  # a probe that reads the strain the limit judges: one line says it
    rows = []; import edges
    for k, c in ch.items():
        a, b = (judged(l, k, at.get(k)) for l in (co, fi)); step = at.get(k) or (fi.get("probe_at") or {}).get(k)
        if twin(k): continue
        if k == "plastic_strain": a, b = top(co), top(fi)
        rows.append((name(k), step, val(k, a), val(k, b), f"{c:+.2f}%", "Unconverged" if abs(c) >= tol or R.get("mesh_sensitive") else edges.OPEN if (R.get("edge_open") or {}).get("body") == "PART" and (k == "verdict" or P(k).get("field") == "S") else "Converged"))
    for k, b in pr.items():
        if k in ch or twin(k): continue
        a = (co.get("probes") or {}).get(k); x, y = val(k, a), val(k, b)
        c = "" if P(k).get("field") in ("T", "PE") or a is None else "+0.00%" if x == y else f"{100 * (b / a - 1):+.2f}%" if float(x) and a else "n/a"
        rows.append((name(k), (fi.get("probe_at") or {}).get(k), x, y, c, "Shown, not compared with this limit"))
    if not rows: return []
    case = lambda s: f" | {_case(n, s) if s else 'all'}" if many else ""; head = " | Load case" if many else ""
    if ch: t = [f"| Convergence (limit {tol}%){head} | Coarse | Fine | Change | Result |", "|---" * (5 + many) + "|"] + [f"| {k}{case(s)} | {a} | {b} | {c or 'n/a'} | {w} |" for k, s, a, b, c, w in rows] + [""]
    else: t = [f"| Probe{head} | Coarse | Fine |", "|---" * (3 + many) + "|"] + [f"| {k}{case(s)} | {a} | {b} |" for k, s, a, b, *_ in rows] + [""]
    if many and pr:
        t += ["These are separate load cases: a value stands for the load case that governs it." if fi.get("load_cases") == "separate" else "Each load case starts from the state the one before it left. A value without a load case is the one at the end.", ""]
        cs = columns(n, pr, "step")
        t += ["| Load case, fine mesh | " + " | ".join(h for _, h in cs) + " |", "|---" * (len(cs) + 1) + "|"] + [f"| {_case(n, s)} | " + " | ".join(val(k, v.get(k)) for k, _ in cs) + " |" for s, v in fi["steps"].items()] + [""]
    return t


def _mesh(n, R, wide):
    import edges, margin
    t, mp = [], R.get("mesh_passes") or {}; ps, stop = mp.get("passes") or [], mp.get("stop_reason"); no = "Not settled" if wide else "Not proven"
    if R.get("mesh_sensitive"): t += [f"Convergence failed: {n.plain(R['mesh_sensitive'])}.", ""]
    if len(ps) > 1: t += [f"Mesh refined by the engine: {len(ps)} passes, element size {ps[0]['fine_mm']:.3g} mm, then " + ", ".join(f"{q['local_mm']:.3g} mm where the stress is highest" if q.get("local_mm") else f"{q['fine_mm']:.3g} mm" for q in ps[1:]) + (f": {edges.OPEN.lower()}." if R.get("edge_open") else ": converged." if R.get("converged") else f". {no}: {n.plain(stop)}." if stop else "."), ""]
    elif stop: t += [f"{no}: {n.plain(stop)}.", ""]
    if wide: t += [f"{margin.HEAD[wide['pass']]} {wide['words']}", ""]
    return t


def _factor(n, R, sf):
    import strength, zones
    at = sf.get("at") or {}; step = sf.get("step") or at.get("step"); probe = (n.su.get("probes") or {}).get(sf.get("probe")); what = f"the stress by the rule for {sf['rule']} materials" if sf.get("rule") in ("brittle", "fibre") else n.probe(sf["probe"], False) if probe else "the peak stress"
    s = f"Safety factor {units.factor(sf['value'], sf.get('required')) if sf['value'] else 'n/a'}{' of the main part' if 'of' in contract.lowest(R.get('parts'), sf['value'], sf.get('required')) else ''} = {strength.name(sf)} {sf['yield_MPa']:g} MPa / {sf['stress_MPa']:.1f} MPa, {what[:1].lower() + what[1:]}{', outside the zones left out' if sf.get('zones') or sf.get('exclude') else ''}" + (f", {_case(n, step)}" if step and step != "static" else "") + (f", at {point(at['xyz'])}" if at.get("xyz") else "") + f". Required {sf['required']:g}: {word(sf['pass'], R, sf['value'])}."
    if at.get("thread"): s += f" The point lies on the wall of the hole that {n.connection(at['thread'])[0]} holds on to. The model has no thread or nut there, so that stress is not real: leave the zone out and judge the thread or nut seat by hand." + (f" {R['rim_only']}" if R.get("rim_only") else "")
    elif at.get("connection"): s += f" The point lies in the joint {n.connection(at['connection'])[0]}, where a calculated stress is often higher than the real one."
    elif at.get("support"): s += f" The point lies on the held {n.place(at['support'])}, where a calculated stress is often higher than the real one."
    if not sf.get("convergence_probe", True): s += " This stress was not compared between the two meshes, so a finer mesh may change it."
    if edge := R.get("contact_edge"): s = (s if sf.get("by") != "pressure" else f"Safety factor {units.factor(sf['value'])}, from the mean contact pressure at the sharp contact edge. Required {sf['required']:g}: {word(sf['pass'], R, sf['value'])}.") + " " + edge["sentence"]
    t = [s, ""] + _left_out(n, sf)
    if zones.advice(R):
        g = at["suggest"]; c = R["change_pct"]; c = c.get("verdict", c.get(sf.get("probe")))
        t += [f"This peak sits {'on' if g['gap_mm'] <= 0 else format(g['gap_mm'], 'g') + ' mm from'} the {({'held': 'held', 'joined': 'joined', 'excluded': 'left out'})[g['kind']]} {n.place(g['region'])} and grew {c:.3g} % on the finer mesh. So close to such an edge, stress can grow with every finer mesh and is then not real. "
              f"The zone up to {g['distance_mm']:g} mm around it ({g['why']}) can be left out: the part is then judged again without a new solve, and the zone stays named in the result.", ""]
    return t


def _left_out(n, sf):  # the zones the verdict of the part, or of one body, leaves out
    t = []
    for z in sf.get("zones") or []:
        t.append(f"Left out of the verdict: {n.place(({'region': z['region'], 'distance_mm': z.get('distance_mm')} if z.get('distance_mm') else z['region']))}, " + (f"{num(z['volume_mm3'], 4)} mm3 ({num(z['volume_pct'], 3)} % of the part), " if z.get("volume_mm3") else "")
                 + (f"peak inside {z['peak_MPa']:.4g} MPa at {point(z['xyz'])}" + (f", {_case(n, z['step'])}" if z.get("step") and z["step"] != "static" else "") if z.get("peak_MPa") is not None else "and the stress judged is not read in it") + (f". The distance is {z['auto']}" if z.get("auto") else "") + ".")
    import zones; at = sf.get("at") or {}
    if at.get("root"): t += [zones.ROOT, ""]
    if at.get("bare"): t += [zones.bare(at), ""]
    if sf.get("zones"): t += ([f"With nothing left out: stress {sf['stress_all_MPa']:.4g} MPa, safety factor {sf['value_all']:.2f}."] if sf.get("value_all") else []) + [""]
    return t


def _bodies(n, R, ps):
    import strength
    held = contract.held(R, ps); ps = {k: {**r, "required": held[k][0], "pass": held[k][1]} for k, r in ps.items()}
    f = lambda v, s: "-" if v is None else format(v, s); many = any("steps" in r for r in ps.values()); case = lambda r: f" ({_case(n, r['at']['step'])})" if many or str(r["at"].get("step")).startswith("t=") else ""
    t = ["| Body | Material | Mass (kg) | Largest von Mises stress (MPa) | At x, y, z (mm) | Displacement (mm) | Safety factor | Required | Result |", "|---" * 9 + "|"] + [
        f"| {k} | {r['material'] or '-'} | {f(r['mass_kg'], '.4g')} | {f(r['stress_max_MPa'], '.4g')}{' (brittle rule, ' + r['governs'] + ')' if r.get('rule') == 'brittle' else ' (fibre rule, ' + strength.says(r) + ')' if r.get('rule') == 'fibre' else ''} | {vec([round(x, 2) for x in r['at']['xyz']])}{case(r)} | {f(r['umag_max_mm'], '.4g')} | {f(r['sf'], '.2f')} | {f(r['required'], 'g') if r['required'] is not None else 'nothing'} | {word(r['pass'], R, r['sf'])} |" for k, r in ps.items()] + [""]
    if w := contract.not_required(ps): t += [w, ""]
    for w in contract.edge_words(R)[bool(R.get("contact_edge")):]: t += [w, ""]
    if many: t += ["| Body | Load case | Largest von Mises stress (MPa) | Displacement (mm) | Safety factor |", "|---" * 5 + "|"] + [f"| {k} | {_case(n, s)}{' (governs)' if s == r['at']['step'] else ''} | {f(v['stress_max_MPa'], '.4g')} | {f(v['umag_max_mm'], '.4g')} | {f(v['sf'], '.2f')} |" for k, r in ps.items() for s, v in r["steps"].items()] + [""]
    for k, r in ps.items():
        if strength.words(r): t += [f"{k}: {strength.words(r)}", ""]
        if r.get("zones"): t += [f"{k}:", ""] + _left_out(n, r)
    return t


def _history(n, fi, more=()):
    """The values over time. more: further columns, [(heading, values)]."""
    import thermal
    h = fi.get("history")
    if not h: return []
    ts = h["times_s"]; cols = [(t, h["probes"][k]) for k, t in columns(n, h["probes"], "time")] + list(more); N = len(ts) - 1
    ks = sorted({round(i * N / min(thermal.SHOWN - 1, max(N, 1))) for i in range(min(thermal.SHOWN, len(ts)))})
    row = lambda v: near_zero(v, 0, max((abs(x) for x in v if x is not None), default=0)) if None not in v else v
    cols = [(k, row(v)) for k, v in cols]
    return ["| Time (s) | " + " | ".join(k for k, _ in cols) + " |", "|---" * (len(cols) + 1) + "|"] + [f"| {num(ts[k], 6)} | " + " | ".join(num(v[k], 6) for _, v in cols) + " |" for k in ks] + [""] + ([f"{len(ks)} of the {len(ts)} moments the run kept.", ""] if len(ks) < len(ts) else [])


def _heat(n, fi, R):
    lim = R.get("temperature"); t, h = fi["temperature"], fi.get("history"); at = t["at"]
    return [f"Hottest point of the part {num(t['value'])} °C at {point(at['xyz'])}" + (f", after {num(at['time_s'], 6)} s" if "time_s" in at else "") + (f", limit {lim['limit']:g} °C: {word(lim['pass'], R)}" if lim and lim.get("limit") is not None else "") + ".", ""] + (_history(n, fi, [("Coldest (°C)", h["T_min_C"]), ("Hottest (°C)", h["T_max_C"])]) if h else [])


def _nonlinear(n, fi, R, least):
    q, lim = fi.get("nonlinear"), R.get("plastic"); t = []
    if not q: return t
    if q.get("steps"): t += ["| Load case, solved in small steps | Load reached | Steps | Iterations | Steps made smaller |", "|---|---|---|---|---|"] + [f"| {_case(n, k)} | {num(100 * v['load_factor'], 4)}% | {v['increments']} | {v['iterations']} | {v['cutbacks']} |" for k, v in q["steps"].items()] + [""]
    if "plastic_strain_max" in q:
        a, v = q.get("plastic_strain_at") or {}, q["plastic_strain_max"]
        t += [("The part does not yield" if v < least else f"Largest plastic strain of {a.get('body') or 'the part'} {num(v, 4)} at {point(a['xyz'])}, {_case(n, a['step'])}") + (f", limit {lim['limit']:g}: {word(lim['pass'], R) if lim['pass'] is not None else 'NOT PROVEN'}" if lim and lim.get("limit") is not None else "") + ".", ""]
    return t + [x for m in q.get("notes") or [] for x in ("Note: " + n.plain(m), "")]


def _doubts(n, co, fi):
    """What the engine doubts about its own result, in the words of the page (flags.py)."""
    rows = [(k, f) for k, l in (("fine", fi), ("coarse", co)) for f in flags.of(l)]; fine = {f["text"] for k, f in rows if k == "fine"}
    rows = [(k, f) for k, f in rows if k == "fine" or f["text"] not in fine]
    return ["What the solver doubts about this result:", ""] + [f"- {'Fails the result' if k == 'fine' and f['code'] not in (*contract.WARN_ONLY, 'tie', 'bolt_loose') else 'Warning'}, {k} mesh: {n.plain(flags.words(f))}" for k, f in rows] + [""] if rows else []


def _ref(s):
    """What a residual is a share of, with the round-off in it as 0."""
    s = str(s or ""); v = [float(x) for x in re.findall(r"(\d[\d.]*(?:e[+-]?\d+)?) N\b", s)]; top = max(v, default=0)
    return re.sub(r"(\d[\d.]*(?:e[+-]?\d+)?) (N\b|mm\b)", lambda m: f"{num(near_zero([float(m[1])], top)[0] if m[2] == 'N' else float(m[1]), 4)} {m[2]}", s).replace("|", "/")


def _forces(n, SU, R, fi):
    import combine, joints
    F, M = tops(fi); f_, m_ = max(F.values(), default=0), max(M.values(), default=0); t = []
    zf = lambda k, v: vec(near_zero(v, F.get(k, 0), f_)); zm = lambda k, v: vec(near_zero(v, M.get(k, 0), m_))
    if cn := fi.get("connections"):
        cols = [("Along its axis (N)", lambda k, r: zf(k, [r["axial_N"] if "axial_N" in r else r["normal_N"]]) if "axial_N" in r or "normal_N" in r else ""), ("Across (N)", lambda k, r: zf(k, [r["shear_N"]]) if "shear_N" in r else ""),
                ("Force X, Y, Z (N)", lambda k, r: zf(k, r["force"]) + (f" on {r['on_body']}" if r.get("on_body") else "") if r.get("force") else ""), ("Moment X, Y, Z (N mm)", lambda k, r: zm(k, r["moment"]) if r.get("moment") else ""),
                ("Movement X, Y, Z (mm)", lambda k, r: vec(near_zero(r["u"], 0, size(r["u"])), 4) if r.get("u") else ""), ("Rotation X, Y, Z (rad)", lambda k, r: vec(near_zero(r["rot"], 0, size(r["rot"])), 4) if r.get("rot") else "")]
        rows = [(*n.connection(c), k, [g(k, r) for _, g in cols]) for c, ss in cn.items() for k, r in ss.items()]; keep = [i for i in range(len(cols)) if any(r[3][i] for r in rows)]
        t += ["| Connection | Kind | Load case | " + " | ".join(cols[i][0] for i in keep) + " |", "|---" * (3 + len(keep)) + "|"] + [f"| {a} | {b} | {_case(n, k)} | " + " | ".join(v[i] or "-" for i in keep) + " |" for a, b, k, v in rows] + [""]
    if bh := fi.get("bolts_held"): t += [*bh.values(), ""]
    if eq := fi.get("equilibrium"):
        pc = lambda v, ref: "n/a" if v is None else f"{few(v)} {_ref(ref)}".strip()
        t += ["| Equilibrium (fine mesh) | Applied force (N) | Support forces + applied force (N) | Residual | Applied moment about the origin (N mm) | Support moments + applied moment (N mm) | Residual |", "|---|---|---|---|---|---|---|"]
        t += [f"| {_case(n, k)} | {zf(k, e['applied_force'])} | {zf(k, e['force_residual'])} | {pc(e['force_residual_pct'], e.get('force_residual_ref'))} | {zm(k, e['applied_moment']) if e.get('applied_moment') else 'n/a'} | {zm(k, e['moment_residual']) if e.get('moment_residual') else 'n/a'} | {pc(e.get('moment_residual_pct'), e.get('moment_residual_ref'))} |" for k, e in eq.items()] + [""]
        for k, e in eq.items():
            if bad := [f"{AXES[i]} {c:.1f}%" for i, c in enumerate(e.get("moment_component_pct") or []) if c is not None and c > 5]: t += [f"WARNING: {_case(n, k)}: about single axes the support moments differ from the applied moment by more than 5% ({', '.join(bad)}), although all together they differ by {few(e['moment_residual_pct'])}.", ""]
        if fi.get("equilibrium_note"): t += [f"Note: {n.plain(fi['equilibrium_note'])}.", ""]
    elif fi.get("equilibrium_note"): t += [f"Equilibrium: {n.plain(fi['equilibrium_note'])}.", ""]
    if combine.of(SU):
        st = fi.get("stress_steps") or {}; v = lambda k: num(st[k]) if k in st else "n/a"
        t += ["## Load cases and combinations", "", "The combinations are added up from the solved load cases; nothing is solved for them.", "", "| Load case | Made of | Stress judged (MPa) |", "|---|---|---|",
              *[f"| {_case(n, k)} | solved | {v(k)} |" for k in combine.step_names(SU)], *[f"| {c['name']} | {combine.text(c)} | {v(c['name'])} |" for c in combine.of(SU)], ""]
    if re_ := fi.get("reactions"):
        rows = [(n.support(s), k, r) for s, ss in re_.items() for k, r in ss.items()]; shell = "held rotation of a shell" in (fi.get("equilibrium_note") or "")  # the solver does not give the moment a held shell edge takes
        t += ["## Support forces", "", "Force and moment of each support on the part, the moment about the centre of the support." if not shell else "Force of each support on the part. A held edge of a thin wall also takes a moment, which is not shown.", "",
              "| Support | Load case | Force X, Y, Z (N) | Size (N) |" + ("" if shell else " Moment X, Y, Z (N mm) | About x, y, z (mm) |"), "|---" * (4 if shell else 6) + "|"]
        t += [f"| {s} | {_case(n, k)} | {zf(k, r['force'])} | {zf(k, [size(r['force'])])} |" + ("" if shell else f" {zm(k, r['moment'])} | {vec(r['at'])} |") for s, k, r in rows] + [""]
    return t + joints.report_lines(R.get("joints"), lambda k: _case(n, k))
