"""A change of a part in the words of its page: "Force on Face 6 500 N -> 600 N", "Load case 2 added", "Support on Face 3 removed" (events.words).

Every value that differs is told: supports, loads, load cases, connections and the other lists row by row, everything else by the name of its field. A field
without a name of its own in FIELD gets one from its key, and a value that has no short form is told as added, removed or changed, so a key that is new in
contract.py never shows as raw data. `->` stands between an old and a new value only: the page puts those into its own units."""
import math, re
import contract, dims, materials

ANALYSIS = contract.ANALYSIS_NAMES
BLOCK = {"mesh": "Mesh", "shell": "Thin sheet", "fatigue": "Fatigue", "fdm": "Print layers", "optimize": "Size search", "topology": "Material removal", "frame": "Frame", "part_solid": "Solid part", "thermal": "Heat", "time": "Time",
         "preload": "Preload", "nonlinear": "Beyond yield", "harmonic": "Steady shaking", "random": "Random shaking", "shock": "Shock", "damping": "Damping", "criteria": "Requirements", "convergence": "Mesh comparison"}
ALONE = ("mesh", "criteria", "nonlinear")  # their fields are named without the block
FIELD = {"material": "Material", "yield_MPa": "Yield strength", "Sut_MPa": "Tensile strength", "Suc_MPa": "Compressive strength", "Sf_MPa": "Fatigue strength", "E_MPa": "Stiffness", "G_MPa": "Shear stiffness", "nu": "Poisson's ratio", "density_t_mm3": "Density",
         "z_strength_MPa": "Strength between layers", "shear_strength_MPa": "Shear strength between layers", "expansion_per_K": "Thermal expansion", "conductivity_W_mK": "Heat conductivity", "specific_heat_J_kgK": "Specific heat", "plastic_curve": "Stress curve beyond yield",
         "hyperelastic": "Rubber values", "orthotropic": "Values per direction", "strength_MPa": "Strength per direction", "by_temperature": "Values per temperature", "source": "Source of the material values", "source_date": "Date of the material values", "saved_by": "Who saved the material", "own": "Own material",
         "size_mm": "Element size", "refine": "Finer mesh factor", "curvature_pts": "Elements around a circle", "split_planes": "Mesh cut planes", "local": "Finer mesh", "auto_refine": "Finer mesh where bodies touch", "auto_passes": "Extra passes with a finer mesh", "mesh_scale": "Element size factor",
         "sf_required": "Needed safety factor", "buckle_required": "Needed buckling factor", "exclude": "Left out of the verdict", "stress_probe": "Stress that is judged", "T_max_C": "Highest temperature allowed", "keep_away": "Frequencies to stay away from", "plastic_strain_max": "Largest lasting strain allowed", "sigma": "Multiple of the RMS value",
         "tol_pct": "Allowed difference", "max": "At most", "plasticity": "Material yields", "large_deflection": "Large deflection", "max_increments": "Increments allowed", "modes": "Number of frequencies", "buckle": "Number of buckling factors", "initial_C": "start temperature", "reference_C": "stress-free temperature", "end_s": "length", "dt_s": "longest step",
         "f_min_Hz": "lowest frequency", "f_max_Hz": "highest frequency", "f1_Hz": "first frequency", "f2_Hz": "second frequency", "psd_g2_Hz": "spectrum", "spectrum_g": "spectrum", "combine": "way of adding the modes", "alpha_per_s": "part that grows with mass", "beta_s": "part that grows with stiffness",
         "build_dir": "layer direction", "h_W_m2K": "heat transfer", "sink_C": "air temperature", "q_W_m2": "heat per area", "power_W": "heat", "accel_g": "acceleration", "phase_deg": "phase", "p_MPa": "pressure", "at": "position", "cyl": "axis", "dofs": "held directions", "disp": "movement", "values": "movement", "temperature_C": "temperature",
         "stiffness_N_per_mm": "stiffness", "stiffness_N_per_mm3": "stiffness per area", "omega_rad_s": "speed", "rpm": "speed", "d_mm": "diameter", "od_mm": "outer diameter", "w_mm": "width", "h_mm": "height", "wall_mm": "wall thickness", "comp": "component", "reduce": "kind", "a": "first side", "b": "second side", "head": "head side", "thread": "thread side", "nut": "nut end held on", "head_mm": "head or washer diameter", "nut_mm": "nut or washer diameter",
         "tol_mm": "largest gap", "preload_N": "preload", "friction": "friction", "coupling": "way of holding", "support": "support", "electrode_MPa": "weld metal strength", "leg_mm": "leg", "throat_mm": "throat", "class": "strength class", "vector": "size and direction", "force": "force", "moment": "moment",
         "criteria": "requirements", "step": "load case", "curve": "curve over time", "basis": "loads it was worked out for", "volume_fraction": "share that stays", "keep": "areas that stay", "extrude": "direction of the cut-outs", "cyclic": "equal sectors", "mirror": "symmetry", "filter_mm": "thinnest bar", "max_iter": "most steps",
         "params": "dimensions", "objective": "goal", "pin_a": "first end turns", "pin_b": "second end turns", "gravity": "own weight", "tensile_MPa": "tensile strength", "proof_MPa": "proof load"}
UNIT = [("_per_mm3", "/mm³"), ("_N_per_mm", " N/mm"), ("_t_mm3", " t/mm³"), ("_W_m2K", " W/m²K"), ("_W_mK", " W/mK"), ("_J_kgK", " J/kgK"), ("_W_m2", " W/m²"), ("_g2_Hz", " g²/Hz"), ("_per_K", " per K"), ("_per_s", " per s"), ("_per_MPa", " per MPa"), ("_rad_s", " rad/s"), ("_MPa", " MPa"), ("_mm", " mm"),
        ("_Hz", " Hz"), ("_deg", "°"), ("_pct", " %"), ("_C", " °C"), ("_N", " N"), ("_W", " W"), ("_s", " s"), ("_g", " g"), ("rpm", " rpm")]  # the unit a value has, by the end of its key
KIND = {"force": "Force", "distributed": "Force", "pressure": "Pressure", "bearing": "Bearing load", "centrifugal": "Rotational velocity", "gravity": "Weight", "move": "Moved support", "film": "Air cooling", "heat_flux": "Heat per area", "heat_power": "Heat", "base_accel": "Shaking", "joint": "Force from the assembly",
        "bonded": "Bonded", "contact": "Contact", "bolt": "Bolt", "pin": "Pin"}
LISTS = {"bcs": "Support", "loads": "Load", "connections": "Connection", "mating_parts": "Mating part", "combinations": "Combination", "checks": "Known value", "bolts": "Bolt check", "welds": "Weld check", "members": "Bar", "supports": "Support", "limits": "Limit", "split_planes": "Mesh cut plane"}
NAMED = {"regions": "Area", "probes": "Probe", "nodes": "Joint", "sections": "Section"}  # {name: value} blocks: what one of them is called
QUIET = {"source", "source_date", "saved_by", "own"}  # come with a material and say nothing new
AUTO = re.compile(r"^(faces?|ns|sel|region|selection|all|f|[a-z_]*(support|force|load|pressure|displacement|moment|fixed))[_ ]?\d*$", re.I)  # a name made by a program says nothing (items.js)


num, fmt = dims.num, dims.fmt
def cap(t): return t[:1].upper() + t[1:]
def obj(v): return v if isinstance(v, dict) else {}
def rows(v): return [x if isinstance(x, dict) else {"name": str(x)} for x in v] if isinstance(v, list) else []


def pretty(n):  # ROOT_LEFT -> Root left; a short name of capitals and digits (T30, A) stays; SOLID_2, the app's own name for a body without one, reads as on the page
    t = " ".join(re.sub(r"[_\[\]{}\"]+", " ", str(n if n is not None else "")).split()); t = re.sub(r"^SOLID(?= \d+$)", "Solid", t); return cap(t.lower()) if t == t.upper() and len(t) > 2 and not re.search(r"\d", t) else cap(t)


def cut(t, n=48): return t if len(t) <= n else t[:n - 1].rstrip() + "…"
def unit(k): return next((u for e, u in UNIT if k.endswith(e)), "")


def field(k):  # the name of a key
    if k in FIELD: return FIELD[k]
    for e, _ in UNIT:
        if k.endswith(e) and len(k) > len(e): k = k[:-len(e)]; break
    return pretty(k).lower() if k != k.upper() else k


def direct(v):  # +X, or the direction in numbers
    n = math.hypot(*v)
    for i, x in enumerate(v):
        if n and abs(x) > 0.999 * n: return ("-" if x < 0 else "+") + "XYZ"[i % 3]
    return "(" + ", ".join(fmt(round(x / n, 3) + 0.0) for x in v) + ")" if n else ""


def size(v, mo=False):  # a force or a moment
    n = math.hypot(*v); return (f"{fmt(n / 1000)} N·m" if n >= 1000 else f"{fmt(n)} N·mm") if mo else f"{fmt(n)} N"


def vec(v): return isinstance(v, list) and len(v) == 3 and all(num(x) for x in v)


def place(r, R, n=0):  # a region for people
    if isinstance(r, str):
        if r.upper() == "ALL": return "the whole part"
        if n < 9 and AUTO.match(r) and r in R and isinstance(R[r], dict): return place(R[r], R, n + 1)
        return pretty(r)
    if not isinstance(r, dict): return "a chosen area"
    of = f" of {r['body']}" if r.get("body") and r["body"] not in ("PART", "*") else ""
    if "region" in r: return place(r["region"], R, n + 1) + (f" and {fmt(r['distance_mm'])} mm around it" if num(r.get("distance_mm")) else " and what is close to it" if "distance_mm" in r else "")
    import areas  # numpy: not for a job that only waits (jobs.py)
    if a := areas.read({"regions": R}, r): return (f"a circle of {fmt(2 * a[4][0])} mm" if a[2] == "circle" else f"a box of {fmt(2 * a[4][0])} x {fmt(2 * a[4][1])} mm") + f" on Face {a[0]}" + areas.on({"regions": R}, r)
    f = r.get("faces")
    if isinstance(f, list): return (f"{len(f)} faces" if len(f) > 4 else f"Face{'s' * (len(f) > 1)} {', '.join(map(str, f))}" if f else "no face") + of
    p, c = obj(r.get("plane")), obj(r.get("cylinder"))
    if p: return f"the plane {p.get('axis')} = {fmt(p['at'])}" + of if num(p.get("at")) and p.get("axis") else "a plane" + of
    if c: return "a round face" + (f" of {fmt(2 * c['radius'])} mm diameter" if num(c.get("radius")) else "") + of
    return {"box": "a box", "point": "a point", "ellipse": "an oval face"}.get(next(iter(r), ""), "a chosen area") + of


def value(k, v, R={}):  # a value in short; None: it has no short form
    if v is None: return "none"
    if isinstance(v, bool): return "on" if v else "off"
    if num(v): return fmt(v) + unit(k)
    if isinstance(v, str): return ANALYSIS.get(v, v) if k == "analysis" else place(v, R) if k in ("region", "a", "b", "head", "thread") else cut(pretty(v) if "_" in v else re.sub(r"[\[\]{}\"]", "", v))
    if k in ("exclude", "keep") and isinstance(v, list): return cut(", ".join(place(x, R) for x in v), 90) or "none"
    if k == "keep_away" and isinstance(v, list): return cut(", ".join(f"{fmt(round(x['hz'], 2))} Hz by {fmt(x['pct'])} %" for x in rows(v) if num(x.get("hz")) and num(x.get("pct"))), 90) or "none"
    if k == "local" and isinstance(v, list): return cut(", ".join(f"{value('size_mm', x.get('size_mm'))} {'in a box' if x.get('box') else 'on ' + place({'faces': x.get('faces') or []}, R)}" for x in rows(v)), 90) or "none"
    if k == "dofs" and isinstance(v, list): return " ".join(["", "X", "Y", "Z", "turning about X", "turning about Y", "turning about Z"][d] if d in range(1, 7) else str(d) for d in v) or "none"
    if k in ("direction", "build_dir", "axis") and vec(v) and any(v): return direct(v)
    if isinstance(v, list) and len(v) <= 6 and all(num(x) or isinstance(x, str) for x in v): return cut(", ".join(value("", x) for x in v)) + (unit(k) if v and all(num(x) for x in v) else "") or "none"
    if isinstance(v, dict) and (k in ("region", "a", "b", "head", "thread")): return place(v, R)
    if isinstance(v, dict) and isinstance(v.get("name"), str): return cut(v["name"])
    if isinstance(v, dict) and v and all(num(x) for x in v.values()) and len(v) <= 4: return cut(", ".join(f"{field(n)} {value(n, x)}" for n, x in v.items()))
    return None


def one(label, k, a, b, RA, RB):  # one field, as a list of lines
    p, q = value(k, a, RA), value(k, b, RB)
    if a is None and q is not None: return [f"{label} set to {q}"]
    if a is None or b is None: return [f"{label} {'added' if a is None else 'removed'}"]
    return [f"{label} changed" if p is None or q is None or p == q else f"{label} {p} -> {q}"]


def fields(who, a, b, RA, RB, skip=()):  # two objects, field by field; who: whose they are ("" = nobody's), a word before each name
    out = []
    for k in {**a, **b}:
        p, q = a.get(k), b.get(k)
        if p == q or k in skip: continue
        name = field(k); label = f"{who} {name[:1].lower() + name[1:] if name[1:2].islower() and name[:7] != "Poisson" else name}" if who else cap(name)
        if k == "step" and isinstance(p or q, str) and "/" in (p or q): out.append(f"{who} has another shape")
        elif k == "material" and (isinstance(p, dict) or isinstance(q, dict)): out += material(f"{who} " if who else "", p, q)
        elif k in LISTS and isinstance(p or q, list) and all(isinstance(x, dict) for x in (p or []) + (q or [])): out += listed(k, p or [], q or [], RA, RB)
        elif k in NAMED and isinstance(p or q, dict): out += named(k, p or {}, q or {}, RA, RB)
        elif isinstance(p, dict) and isinstance(q, dict) and value(k, p, RA) is None: out += fields(label, p, q, RA, RB)
        else: out += one(label, k, p, q, RA, RB)
    return out


# ---------------------------------------------------------------- rows
def bc_kind(b):
    d = sorted(x for x in b.get("dofs") or [] if num(x) and x < 4)
    if "temperature_C" in b and not d: return "Fixed temperature"
    return "Remote displacement" if b.get("coupling") else "Cylindrical support" if b.get("cyl") else "Spring support" if any(k.startswith("stiffness") for k in b) else "Fixed support" if d == [1, 2, 3] and not any(obj(b.get("disp")).values()) else "Displacement"


def load_kind(l): return KIND.get(l.get("type")) or ("Moment" if any(l.get("moment") or [0]) and not any(l.get("force") or [0]) else "Remote force" if l.get("type") == "remote" or "node" not in l else "Force")


def load_size(l):  # "500 N", "" where a load has no size that is one number
    v, mo = l.get("vector") or l.get("force"), l.get("moment")
    if l.get("type") == "gravity" and vec(v): return f"{fmt(math.hypot(*v) / 9810)} g"
    if l.get("type") == "move": return ""
    if vec(v) and any(v): return size(v) + (f" and {size(mo, True)}" if vec(mo) and any(mo) else "")
    if vec(mo) and any(mo): return size(mo, True)
    return next((value(k, l[k]) for k in ("p_MPa", "rpm", "omega_rad_s", "h_W_m2K", "q_W_m2", "power_W", "accel_g") if num(l.get(k))), "")


def title(key, x, R, i, sized=False):  # what one row is called
    n = x.get("name"); own = n if isinstance(n, str) and n.strip() and not AUTO.match(n) else ""
    if key in ("bcs", "loads", "supports"):
        k = load_kind(x) if key == "loads" else bc_kind({**x, "coupling": None} if "node" in x else x); at = f"Joint {x['node']}" if "node" in x else place(x["region"], R) if x.get("region") else str(x["body"]) if x.get("body") and x["body"] != "PART" else ""; s = load_size(x) if key == "loads" and sized else ""
        return (pretty(own) + (f" of {s}" if s else "")) if own else k + (f" {s}" if s else "") + (f" on {at}" if at else "")
    if key == "connections":
        k = KIND.get(x.get("type"), "Bonded"); return f"{pretty(own)}{'' if re.search('connection|contact|bolt|pin|bond', own, re.I) else ' connection' if k in ('Bonded', 'Contact') else ' ' + k.lower()}" if own else f"{k} connection" if k in ("Bonded", "Contact") else k
    if key == "mating_parts": return pretty(n) if n else f"Mating part {i + 1}"
    if key == "checks": return ("How far it may move" if x.get("probe") == "umax" else f"Limit for {pretty(x.get('probe'))}") if "max" in x else f"Known value for {pretty(x.get('probe'))}"
    if key == "limits": return f"Limit for {pretty(x.get('probe'))}"
    return f"{LISTS[key]} {pretty(n) if n else i + 1}"


def pairs(X, Y, same):
    """[(row before, row after, their places)]: None where a row came or went. Rows that are equal belong together, then those `same` says are the same thing, best rule first."""
    P, x, y = [], list(range(len(X))), list(range(len(Y)))
    def take(rule):
        for i in x[:]:
            if (j := next((j for j in y if rule(X[i], Y[j], i, j)), None)) is not None: P.append((i, j)); x.remove(i); y.remove(j)
    take(lambda p, q, i, j: p == q and i == j); take(lambda p, q, i, j: p == q)
    for r in same: take(r)
    return sorted([(X[i], Y[j], j, i) for i, j in P] + [(X[i], None, i, i) for i in x] + [(None, Y[j], j, j) for j in y], key=lambda t: t[2])


def rules(key):
    kind = bc_kind if key in ("bcs", "supports") else load_kind if key == "loads" else lambda x: x.get("type"); where = lambda x: x.get("region") or x.get("node") or x.get("probe") or x.get("body")
    return [lambda p, q, i, j: bool(p.get("name")) and p.get("name") == q.get("name"), lambda p, q, i, j: kind(p) == kind(q) and where(p) == where(q), lambda p, q, i, j: where(p) is not None and where(p) == where(q),
            lambda p, q, i, j: i == j and kind(p) == kind(q) and not (p.get("name") and q.get("name") and key == "mating_parts"), lambda p, q, i, j: kind(p) == kind(q) and key not in ("mating_parts", "combinations", "checks", "limits")]


def row(key, p, q, RA, RB, i, tail=""):  # one row that came, went or changed
    if p is None or q is None: return [f"{title(key, p or q, RA if q is None else RB, i, True)}{tail} {'added' if p is None else 'removed'}"]
    A, B = title(key, p, RA, i) + tail, title(key, q, RB, i) + tail; out, skip = [], {"name", *(("basis", "scales") if key == "checks" else ())}; loc = lambda x: place(x["region"], RB if x is q else RA) if x.get("region") else "no face"
    if key in ("bcs", "supports", "loads") and (bc_kind if key != "loads" else load_kind)(p) != (bc_kind if key != "loads" else load_kind)(q):
        k = bc_kind if key != "loads" else load_kind; return [f"{A} removed", f"{title(key, q, RB, i, True)}{tail} added"] if key == "loads" else [f"{A} is now a {k(q).lower()}"] + fields(B, p, q, RA, RB, {"name", "region", "coupling", "cyl"}) + ([f"{B} moved to {loc(q)}"] if p.get("region") != q.get("region") else [])
    if key == "checks" and "basis" in p and p["basis"] != q.get("basis") and "max" not in q and p.get("target") == q.get("target"): out.append(f"{B} holds for the loads of now")
    if (p.get("name") or "") != (q.get("name") or ""): out.append(f"{A} is now called {pretty(q['name'])}" if q.get("name") else f"{A} has no name of its own any more")
    if p.get("region") != q.get("region") and key in ("bcs", "loads"): skip.add("region"); out.append(f"{A.split(' on ')[0] if not p.get('name') else A}{'' if p.get('name') else tail if tail not in A.split(' on ')[0] else ''} {loc(p)} -> {loc(q)}" if loc(p) != loc(q) else f"{A} has other faces")
    for k, mo in (("vector", False), ("force", False), ("moment", True)):
        a, b = p.get(k), q.get(k)
        if key != "loads" or a == b or not (vec(a or [0, 0, 0]) and vec(b or [0, 0, 0])): continue
        a, b = a or [0, 0, 0], b or [0, 0, 0]; skip.add(k); s, t, u, v = size(a, mo), size(b, mo), direct(a), direct(b)
        if p.get("type") == "gravity": s, t = f"{fmt(math.hypot(*a) / 9810)} g", f"{fmt(math.hypot(*b) / 9810)} g"
        if p.get("type") == "move": s, t = (", ".join(fmt(x) for x in w) + " mm" for w in (a, b)); u = v = ""
        w = " moment" if mo and any(p.get("force") or []) else ""; out.append(f"{B}{w} {s} -> {t}" + (f", now in {v}" if u and v and u != v else "") if s != t else f"{B}{w} direction {u} -> {v}" if u != v else f"{B}{w} changed")
    for k in ("p_MPa", "rpm", "power_W", "accel_g", "preload_N") if key in ("loads", "connections") else ():
        if num(p.get(k)) and num(q.get(k)) and p[k] != q[k]: skip.add(k); out.append(f"{B} {value(k, p[k])} -> {value(k, q[k])}")
    if key == "combinations" and isinstance(p.get("factors"), dict) and isinstance(q.get("factors"), dict): skip.add("factors"); out += [f"{B} {pretty(k)} times {fmt(p['factors'].get(k) or 0)} -> {fmt(q['factors'].get(k) or 0)}" for k in {**p["factors"], **q["factors"]} if p["factors"].get(k) != q["factors"].get(k)]
    return out + fields(B, p, q, RA, RB, skip)


def listed(key, X, Y, RA, RB, tail=""):
    X, Y = rows(X), rows(Y); out = [t for p, q, i, _ in pairs(X, Y, rules(key)) if p != q for t in row(key, p, q, RA, RB, i, tail)]
    return out or ([f"{LISTS[key]}s in another order"] if X != Y and (key != "checks" or [x.get("probe") for x in X] != [x.get("probe") for x in Y]) else [])


def renamed(a, b):
    """The setup before, with the new name of a renamed part wherever the setup after says it: its areas and joints only follow, so they are no change of their own."""
    X, Y = rows(a.get("mating_parts")), rows(b.get("mating_parts")); new = {(p.get("name"), q.get("name")) for p, q in zip(X, Y) if p.get("name") and p.get("name") != q.get("name") and {**p, "name": 0} == {**q, "name": 0}} if len(X) == len(Y) else ()
    def walk(p, q):
        if isinstance(p, dict) and isinstance(q, dict): return {k: walk(v, q[k]) if k in q else v for k, v in p.items()}
        if isinstance(p, list) and isinstance(q, list) and len(p) == len(q): return [walk(x, y) for x, y in zip(p, q)]
        return q if isinstance(p, str) and isinstance(q, str) and (p, q) in new else p
    return {k: v if k == "mating_parts" else walk(v, b.get(k)) for k, v in a.items()} if new else a


def named(key, X, Y, RA, RB):  # {name: value}
    out = []
    for n in {**X, **Y}:
        p, q = X.get(n), Y.get(n); w = f"{NAMED[key]} {pretty(n)}"
        if p == q: continue
        if p is None or q is None: out.append(f"{w} {'added' if p is None else 'removed'}")
        elif key == "regions": a, b = place(p, RA), place(q, RB); out.append(f"{w} {a} -> {b}" if a != b else f"{w} changed")
        elif isinstance(p, dict) and isinstance(q, dict): out += fields(w, p, q, RA, RB)
        else: out.append(f"{w} moved" if key == "nodes" else f"{w} changed")
    return out


def usual(p, q):
    """The names of the probes that came and are the ones a setup starts with: the largest value over the whole part."""
    return {n for n, v in q.items() if n not in p and re.fullmatch(r"vm_?max|u_?max", n, re.I) and obj(v).get("region") == "ALL" and obj(v).get("reduce") == "max"}


def cases(a, b, RA, RB):
    """The loads and the load cases together: loads that go into a first case as they are did not change."""
    def of(S, k, wrap=True): return [{"name": s.get("name"), "loads": rows(s.get("loads"))} for s in rows(S.get("steps"))] if S.get("steps") else [{"loads": rows(S.get("loads"))}] if S.get("loads") and wrap else []
    X, Y = of(a, "steps"), of(b, "steps"); call = lambda s, i: f"Load case {i + 1}" if not s.get("name") else pretty(s["name"]) if re.match(r"load ?case", str(s["name"]), re.I) else f"Load case {pretty(s['name'])}"
    many = max(len(X), len(Y)) > 1; out = []
    P = pairs(X, Y, [lambda p, q, i, j: bool(p.get("name")) and p.get("name") == q.get("name"), lambda p, q, i, j: p["loads"] == q["loads"] and bool(p["loads"]), lambda p, q, i, j: i == j and not (p.get("name") in [s.get("name") for s in Y if s.get("name")] or q.get("name") in [s.get("name") for s in X if s.get("name")])])
    for p, q, i, j in P:
        if p is None or q is None:
            if not (p or q).get("name") and not (a if q is None else b).get("steps"): out += listed("loads", p["loads"] if p else [], q["loads"] if q else [], RA, RB); continue  # loads without a load case came or went
            out.append(f"{call(p or q, i)} {'added' if p is None else 'removed'}"); continue
        if p.get("name") and q.get("name") and p["name"] != q["name"]: out.append(f"{call(p, j)} is now called {pretty(q['name'])}")
        out += listed("loads", p["loads"], q["loads"], RA, RB, f" in {call(q, i)}" if many else "")
    if not out and X != Y: out.append(f"The loads are now {call(Y[0], 0)}" if Y and not X[0].get("name") else "The loads are in no load case any more" if Y and not Y[0].get("name") else "Load cases in another order")
    return out


def derived(m):  # the keys whose values come from the library: its own, or worked out there from a number that was typed (the curve beyond another yield strength)
    def lib(x):
        try: return materials.fill(x)
        except (ValueError, TypeError, KeyError): return {}
    if not m.get("name"): return set()
    L = lib({"name": m["name"]}); typed = {k: v for k, v in m.items() if num(v) and v != L.get(k)}; L = {**L, **lib({"name": m["name"], **typed})}
    return {k for k in {**L, **m} if k not in typed and m.get(k) == L.get(k)} if L else set()


def material(who, a, b):
    """who: "" or the body's name and a space."""
    A, B = ({"name": m} if isinstance(m, str) else obj(m) for m in (a, b)); n = f"{who}material " if who else "Material "
    if not B or not A: return [f"{n}{'removed' if not B else 'set to ' + cut(str(B.get('name') or 'own values'))}"]
    skip = {"name"} | QUIET; out = []
    dA, dB = derived(A), derived(B); new = A.get("name") != B.get("name"); skip |= dB if new else dA & dB  # what a new material brings goes without saying, a number typed for it does not
    if new:
        out = [f"{n}{cut(str(A.get('name') or 'own values'))} -> {cut(str(B.get('name') or 'own values'))}"]
    out += fields(who.strip(), A, B, {}, {}, skip)
    return out or [f"{cap(who)}{'source' if who else 'Source'} of the material values changed"]


# ---------------------------------------------------------------- the whole setup
def printed(p, q, setup):
    """How it is printed (events.py, section "print"). A direction that only moved into the setup's own block is said there."""
    p, q = p.get("dfm") or {}, q.get("dfm") or {}; a, b = p.get("build_dir"), q.get("build_dir"); out = []
    if a != b and not (b is None and "fdm" in setup): out.append(f"Layers stack along {direct(b)}" if b is not None and a is None else f"Layers stack along: {direct(a)} -> {direct(b) if b is not None else 'not chosen'}")
    if bool(p.get("supports")) != bool(q.get("supports")): out.append(f"Printed {'with' if q.get('supports') else 'without'} supports")
    return out + [f"Rule {pretty(k)}: {p.get(k, 'as usual')} -> {q.get(k, 'as usual')}" for k in {**p, **q} if k not in ("build_dir", "supports") and p.get(k) != q.get(k)]


def setup(a, b, R=None, kept=False):
    """The lines of a change between two halves of an event ({key: value} of the setup keys that differ). R: the part's regions, to name the faces of one that did not change. kept: the page made it, which keeps the loads another analysis does not use."""
    a, b = obj(a), obj(b); a = renamed(a, b); RA, RB = {**(R or {}), **obj(a.get("regions"))}, {**(R or {}), **obj(b.get("regions"))}; first = not a; out = []; told = set(); extra = []
    def say(k, L):
        if kept and "analysis" in told and k in ("loads", "criteria"): L = [t for t in L if not t.endswith(" removed")]   # still there on the way back, so not told as removed; what an AI drops is gone
        told.add(k); out.extend(L)
    if a.get("analysis") != b.get("analysis") and not (first and b.get("analysis", "static") == "static"): say("analysis", one("Analysis", "analysis", a.get("analysis") or "static", b.get("analysis") or "static", RA, RB) if (a.get("analysis") or "static") != (b.get("analysis") or "static") else ["Analysis is still Static stress"])
    if not first and (p := bool(a.get("shell"))) != bool(b.get("shell")): say("shell", [f"{BLOCK['shell']} {'removed' if p else 'added'}"])   # before the supports, which change along with it
    if a.get("material") != b.get("material"): say("material", material("", a.get("material"), b.get("material")))
    if a.get("bcs") != b.get("bcs"): say("bcs", listed("bcs", a.get("bcs"), b.get("bcs"), RA, RB))
    if any(a.get(k) != b.get(k) for k in ("loads", "steps")): say("loads", cases(a, b, RA, RB)); told.add("steps")
    for k in ("connections", "mating_parts"):
        if a.get(k) != b.get(k): say(k, listed(k, a.get(k), b.get(k), RA, RB))
    if first and out: return out  # what a first setup starts with goes without saying
    for k in {**a, **b}:
        p, q = a.get(k), b.get(k)
        if k == "probes" and (own := usual(obj(p), obj(q))):  # the two values every stress run measures come with it, nobody asked for them
            p, q = ({n: v for n, v in obj(x).items() if n not in own} for x in (p, q)); told_ = "The highest stress and the largest movement are measured"
            if p == q: extra.append(told_); continue
        if k in told or p == q or k == "regions" or k in ("convergence", "probes") and "analysis" in told: continue   # another analysis measures and compares its own numbers, nobody changed that by hand
        if k in LISTS and isinstance(p or q, list): say(k, listed(k, p, q, RA, RB))
        elif k in NAMED and isinstance(p or q, dict): say(k, named(k, obj(p), obj(q), RA, RB))
        elif isinstance(p, dict) and isinstance(q, dict) or k in ALONE and isinstance(p or q, dict): say(k, fields("" if k in ALONE else BLOCK.get(k, pretty(k)), obj(p), obj(q), RA, RB))
        elif k == "time" and isinstance(p or q, dict): say(k, [f"Followed over {value('end_s', q.get('end_s'))} in steps of {value('dt_s', q.get('dt_s'))}" if q else "No longer followed over time"])
        elif k == "thermal" and isinstance(p or q, dict): say(k, [f"{cap(field(n))} {value(n, q[n])}" for n in q] if q else ["Start temperature removed"])   # where the heat starts from; what heats the part is a load or a support
        elif isinstance(p or q, dict) and p in (None, {}): say(k, [f"{BLOCK.get(k, pretty(k))} added"])
        elif isinstance(p or q, dict) and q in (None, {}): say(k, [f"{BLOCK.get(k, pretty(k))} removed"])
        else: say(k, one(cap(field(k)), k, p, q, RA, RB))
    out = out or extra
    p, q = obj(a.get("regions")), obj(b.get("regions")); L = named("regions", {n: v for n, v in p.items() if n in q or not out}, {n: v for n, v in q.items() if n in p or not out}, RA, RB) if p != q else []  # an area that came or went with its support or load goes without saying
    return [re.sub(r"\b([A-Za-z]{3,}) \1\b", r"\1", t, flags=re.I) for t in dict.fromkeys(out + L)]  # "Heat heat", where a field is called like its block


def params(D, a, b):
    """The lines of changed dimensions. D: dims.read of the part, for their labels, units and defaults."""
    D = {d["name"]: d for d in D}; out = []
    for k in {**a, **b}:
        d = D.get(k, {}); p, q = a.get(k, d.get("default")), b.get(k, d.get("default")); say = lambda v: fmt(v) if num(v) else "none" if v is None else value("", v) or "a table"
        if p != q: out.append(f"{d.get('label') or k} {say(p)} -> {say(q)}" if say(p) != say(q) else f"{d.get('label') or k} changed")
    return out
