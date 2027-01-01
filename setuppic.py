"""The picture of what holds and what loads a part, and the words for it. `marks` reads supports, loads and connections out of setup.json (S1.., L1.., C1..);
the report lists them and the picture shows them on the part of viz/fine.json. A region is found on that surface by the engine's own rules (engine.level_regions)."""
import collections
import json
import math
import os
import re

import contract, units

LOOK = "Ratchet pictures 2"  # stands in every picture of a result: a stored one without it is from before the colours or the scales changed, and the report draws it again

AX = {"x": 0, "y": 1, "z": 2}
G = 9806.65
BLUE, RED, VIOLET = "#3451B2", "#C8321E", "#7A3FA0"


def where(spec, regions=None, s="mm"):
    """The region in words: its faces, plane, zone or point. A key of the setup ("TIP") is a name for the engine and never text for a person; one the setup does not define stays."""
    if isinstance(spec, str): return "the whole part" if spec == "ALL" else where(regions[spec], {k: v for k, v in regions.items() if k != spec}, s) or "a marked region" if spec in (regions or {}) else spec
    if not isinstance(spec, dict): return ""
    k = next((k for k in spec if k not in ("tol", "body")), None); v = spec.get(k)
    if k == "plane": return f"{v['axis'].upper()} = {units.say(v['at'], 'len', s)}" if isinstance(v.get("at"), (int, float)) else f"a {v['axis'].upper()} plane"
    if k == "faces": return f"face{'s' if len(v) > 1 else ''} " + ", ".join(map(str, v))
    if k in ("and", "or"): return f" {'within' if k == 'and' else 'and'} ".join(where(x, regions, s) for x in v)
    if k == "box" and isinstance(v, dict) and v: return "the zone " + " and ".join(f"{a.upper()} {units.show(lo, 'len', s)} to {units.say(hi, 'len', s)}" for a, (lo, hi) in v.items())
    if k == "point": return "the point " + ", ".join(f"{a} {units.show(x, 'len', s)}" for a, x in zip("XYZ", v)) + f" {units.unit('len', s)[0]}"
    return {"cylinder": "a round face", "ellipse": "an oval face", "not": "the rest"}.get(k, "")


AUTO = re.compile(r"(?:fixed|force|pressure|moment|bearing|bolt|pin|contact|faces?|ns|sel|region|selection|all|[a-z_ ]*(?:support|force|load|pressure|displacement|moment))[_ ]?\d*", re.I)  # a name the program made says nothing (studio/items.js `auto`)


def place(spec, regions=None, s="mm", name=None):
    """`where`, with the name a person gave to it when the words are only a face number or a round face: "Pivot (face 12)"."""
    w = where(spec, regions, s); n = next((x for x in (name, spec if isinstance(spec, str) and spec in (regions or {}) else None) if isinstance(x, str) and re.search("[A-Za-z]{3}", x) and not AUTO.fullmatch(x)), None)
    return f"{contract.body_title(n)} ({w.removeprefix('a ').removeprefix('an ')})" if n and re.match("faces? |an? ", w) else w


REDUCED = {"max": "highest", "min": "lowest", "mean": "average", "maxabs": "largest"}
MEASURED = {"mises": "von Mises stress", "s1": "largest principal stress", "s3": "smallest principal stress", "umag": "displacement", "amag": "acceleration", "T": "temperature", "peeq": "plastic strain"}


def measured(name, setup, s="mm"):
    """What a probe measures, in words: "Average Z displacement, face 2". Two with the same words are told apart by their load case, or else by their names; one with unknown words keeps its name."""
    def words(p):
        c = str(p.get("comp") or p.get("field") or ""); w = MEASURED.get(c) or (f"{c[1:].upper()} {({'u': 'displacement', 's': 'stress', 'a': 'acceleration'})[c[0]]}" if re.fullmatch(r"[ua][xyz]|s[xyz]{2}", c) else "")
        t = f"{REDUCED.get(p.get('reduce'), '')} {w}".strip() if w else ""; at = place(p.get("region"), setup.get("regions"), s)
        return t[:1].upper() + t[1:] + (f", {at}" if at else "") + (f", at {units.say(p['time'], 'time', s)}" if isinstance(p.get("time"), (int, float)) else "") if t else ""
    ps = {k: v for k, v in (setup.get("probes") or {}).items() if isinstance(v, dict)}; mine = words(ps[name]) if name in ps else ""
    same = [v for v in ps.values() if words(v) == mine]
    if not mine or len(same) < 2: return mine or name
    return f"{mine}, in {contract.step_name(ps[name]['step'])}" if ps[name].get("step") and sum(v.get("step") == ps[name]["step"] for v in same) == 1 else f"{mine} ({name})"


def direction(v):
    """-Z, or the unit vector when it is along no axis."""
    n = math.sqrt(sum(x * x for x in v))
    if not n: return ""
    for i, c in enumerate(v):
        if abs(abs(c) / n - 1) < 1e-4: return ("+" if c > 0 else "-") + "XYZ"[i]
    return "direction (" + ", ".join(units.num(c / n, 2) for c in v) + ")"


def size(v):
    return math.sqrt(sum(x * x for x in v)) if isinstance(v, (list, tuple)) and all(isinstance(x, (int, float)) for x in v) else v if isinstance(v, (int, float)) else 0


def span(v, kind, s):  # a number, or a table over time [[seconds, value], ...]
    if isinstance(v, list) and v and all(isinstance(r, list) and len(r) == 2 for r in v):
        lo, hi = min(r[1] for r in v), max(r[1] for r in v)
        return units.say(lo, kind, s) if lo == hi else f"{units.show(lo, kind, s)} to {units.say(hi, kind, s)} over time"
    return units.say(v, kind, s) if isinstance(v, (int, float)) else str(v)


# load type -> (name, [(key of its value, kind of unit)], has a direction)
LOADS = {"force": ("Force", [("vector", "force")], True), "distributed": ("Spread force", [("vector", "force")], True), "bearing": ("Bearing force", [("force", "force")], True),
         "remote": ("Remote", [("force", "force"), ("moment", "moment")], True), "joint": ("Force from the assembly", [("force", "force")], True), "pressure": ("Pressure", [("p_MPa", "stress")], False), "film": ("Heat to a fluid", [("h_W_m2K", "film")], False),
         "heat_flux": ("Heat flux", [("q_W_m2", "flux")], False), "heat_power": ("Heat", [("power_W", "power")], False), "gravity": ("Own weight", [("vector", "accel")], True),
         "base_accel": ("Shaking of the supports", [("accel_g", "accel")], False), "random": ("Random shaking of the supports", [("rms_g", "accel")], False), "shock": ("Shock at the supports, up to", [("peak_g", "accel")], False), "centrifugal": ("Rotation", [("rpm", "speed")], False), "move": ("Support moved", [("vector", "len")], True)}


def values(ld):
    """[(value, kind of unit, direction)] of a load."""
    name, keys, _ = LOADS.get(ld.get("type"), ("", [], False)); out = []
    for key, kind in keys:
        v = ld.get(key)
        if ld["type"] == "centrifugal" and v is None: v = float(ld.get("omega_rad_s") or 0) * 30 / math.pi
        if ld["type"] == "gravity": v = [x / G for x in v]
        if v is not None and (size(v) or len(keys) == 1): out.append((v, kind, direction(v) if isinstance(v, list) and len(v) == 3 and not isinstance(v[0], list) else ""))
    return out


def acts(ld):  # a load of 0 stands for "nothing in this case"
    return ld.get("type") not in LOADS or bool(ld.get("depth") or any(size(v) or isinstance(v, list) and isinstance(v[0], list) for v, _, _ in values(ld)))


def short(ld, s="mm"):
    """The value alone, for the picture."""
    return ", ".join(units.say(size(v), k, s) if d or not isinstance(v, list) else span(v, k, s) for v, k, d in values(ld))


def load_text(ld, s="mm", up_to=False):
    """A load in one phrase, without its place: "Force 500 N, -Z"."""
    t = ld.get("type"); name = LOADS.get(t, (str(t).replace("_", " ").capitalize(),))[0]; to = "up to " if up_to else ""
    if t == "remote":
        said = " and ".join(("force " if k == "force" else "moment ") + to + units.say(size(v), k, s) + ", " + d for v, k, d in values(ld)) or "no force"
        said = said[0].upper() + said[1:]
        if ld.get("at") and size(ld.get("force") or 0): said += " at (" + ", ".join(units.show(c, "len", s) for c in ld["at"]) + ") " + units.unit("len", s)[0]
    else: said = f"{name} {to}{short(ld, s)}".rstrip() + "".join(f", {d}" for _, _, d in values(ld) if d)
    if t == "pressure" and ld.get("depth"): said += f"{',' if ld.get('p_MPa') else ''} rising by {units.say(ld['depth'].get('MPa_per_mm'), 'grad', s)} of depth"
    if t == "pressure" and size(ld.get("p_MPa")) and ld["p_MPa"] < 0: said += " (pulls outwards)"
    if t == "film": said += f", fluid at {span(ld.get('sink_C'), 'temp', s)}"
    if t == "random": said += " RMS"
    if t in ("centrifugal", "base_accel", "random", "shock"): said += (" about " if t == "centrifugal" else ", ") + direction(ld.get("axis") or ld.get("direction") or [0, 0, 1]).lstrip("+")
    if ld.get("phase_deg"): said += f", {units.num(ld['phase_deg'])}° ahead"
    if ld.get("curve"): said += ", changing over time"
    return said


def support_text(b, s="mm"):
    dofs, out = sorted(b.get("dofs") or []), []
    names = ("radially", "around", "along the axis") if b.get("cyl") else ("X", "Y", "Z")
    if dofs:
        k = [names[d - 1] for d in dofs if d < 4]; r = ["XYZ"[d - 4] for d in dofs if d > 3]
        out.append("Fixed" if len(k) == 3 and not b.get("cyl") and len(r) in (0, 3) else "Held " + ("in " if not b.get("cyl") else "") + ", ".join(k))
        if r: out[0] += ", no rotation" if len(r) == 3 else ", turns about " + " and ".join(x for x in "XYZ" if x not in r)
    k_ = b.get("stiffness_N_per_mm") or b.get("stiffness_N_per_mm3")
    if k_ is not None and b.get("stiffness_N_per_mm") is not None: out.append("on springs of " + (units.say(k_, "stiff", s) if not isinstance(k_, list) else ", ".join(units.show(x, "stiff", s) for x in k_) + " " + units.unit("stiff", s)[0]))
    elif k_ is not None: out.append("on an elastic bed")
    if b.get("temperature_C") is not None: out.append(("held at " if out else "Held at ") + span(b["temperature_C"], "temp", s))
    return ", ".join(out) or "Support"


def connection_text(c, s="mm"):
    t = c.get("type")
    if t == "bolt": return f"Bolt, {units.say(c.get('d_mm'), 'len', s)}" + (f", clamped with {units.say(c['preload_N'], 'force', s)}" if c.get("preload_N") else "")
    if t == "contact": return "Contact" + (f", friction {units.num(c['friction'])}" if c.get("friction") else ", no friction")
    return {"bonded": "Bonded", "pin": "Pin"}.get(t, str(t).capitalize())


def as_part(setup):
    """A frame's supports and loads written as a solid part's, its nodes as the places."""
    fr = setup["frame"]; at = lambda x: f"node {x.get('node')}"; own = [{"type": "gravity", "vector": fr["gravity"]}] if size(fr.get("gravity") or 0) else []
    loads = lambda ls: [{"type": "remote", "region": at(x), "force": x.get("force") or [0, 0, 0], "moment": x.get("moment") or [0, 0, 0]} for x in ls or []] + own
    return {"analysis": "frame", "bcs": [{"region": at(b), "dofs": b.get("dofs")} for b in fr.get("supports") or []],
            **({"steps": [{"name": st.get("name"), "loads": loads(st.get("loads"))} for st in fr["steps"]]} if fr.get("steps") else {"loads": loads(fr.get("loads"))})}


def cases(setup):
    """[(name or None, its loads)] of a setup: one per load step, else the one list."""
    if setup.get("steps"): return [(st.get("name"), st.get("loads") or []) for st in setup["steps"]]
    if r := setup.get("random") if setup.get("analysis") == "random" else None:
        import vibration  # loads numpy and the solver's names, which no other setup needs
        return [(None, [{"type": "random", "rms_g": vibration.grms(r.get("psd_g2_Hz") or []), "direction": r.get("direction")}])]
    if r := setup.get("shock") if setup.get("analysis") == "shock" else None: return [(None, [{"type": "shock", "peak_g": max(g for _, g in r["spectrum_g"]), "direction": r.get("direction")}])]
    return [(None, setup.get("loads") or [])] if setup.get("analysis") != "modal" else []


def same(ld):
    """What makes a load of two load cases one and the same but for its size."""
    return json.dumps([ld.get("type"), ld.get("region"), ld.get("body"), ld.get("support"), [(k, d) for _, k, d in values(ld)]], sort_keys=True)


def marks(setup, s="mm"):
    """[{tag, kind, what, where, cases, short, spec}] in the order the report lists them. The same kind of load at the same place in
    several load cases is one mark with its largest value (two of them in one case are two marks); its `own` is the load of each case."""
    if setup.get("frame"): setup = as_part(setup)
    out, regs = [], setup.get("regions") or {}
    for i, b in enumerate(setup.get("bcs") or [], 1):
        only_t = b.get("temperature_C") is not None and not b.get("dofs")
        out.append({"tag": f"S{i}", "kind": "support", "what": support_text(b, s), "where": place(b.get("region"), regs, s, b.get("name")), "cases": [], "short": span(b["temperature_C"], "temp", s) if only_t else "", "spec": b.get("region"), "item": b})
    steps, found = [(n, [ld for ld in ls if acts(ld)]) for n, ls in cases(setup)], {}
    for name, ls in steps + [("preload", (setup.get("preload") or {}).get("loads") or [])]:
        seen = collections.Counter()  # the second load of a kind at a place in one case is matched with the second of another case, never with the first
        for ld in ls:
            key = same(ld); seen[key] += 1
            found.setdefault((key, seen[key], name == "preload" and not setup.get("steps")), []).append((name, ld))
    for i, rows in enumerate(found.values(), 1):
        top = max((ld for _, ld in rows), key=lambda ld: max([abs(size(v)) for v, _, _ in values(ld)] or [0]))
        names = [n for n, _ in rows if n]; differ = len({short(ld, s) for _, ld in rows}) > 1
        at = place(top["region"], regs, s, top.get("name")) if top.get("region") is not None else str(top.get("body") or top.get("support") or "the whole part")
        out.append({"tag": f"L{i}", "kind": "load", "what": load_text(top, s, differ), "where": "" if top.get("type") in ("base_accel", "random", "shock") else at, "cases": names, "short": short(top, s), "spec": top.get("region"), "item": top, "own": dict(rows)})
    for i, c in enumerate(setup.get("connections") or [], 1):
        a, b = c.get("a") or c.get("head"), c.get("b") or c.get("thread")
        out.append({"tag": c.get("name") or f"C{i}", "kind": "connection", "what": connection_text(c, s), "where": " to ".join(dict.fromkeys(place(x, regs, s) for x in (a, b) if x is not None)), "cases": [], "short": {"bonded": "bonded", "contact": "contact"}.get(c.get("type"), ""), "spec": {"or": [x for x in (a, b) if x is not None]}, "item": c})
    return out


# ---- the picture ----

def region_mask(setup, vz, spec):
    """The vertices of the drawn surface in a region (engine.level_regions `rm`), or None when this surface cannot say."""
    import numpy as np
    V = np.asarray(vz["vertices"], float).reshape(-1, 3); T = np.asarray(vz["triangles"], int).reshape(-1, 3)
    fid = np.asarray(vz.get("face_ids", np.full(len(T), -1)), int); names = vz.get("bodies") or ["PART"]
    vb = np.zeros(len(V), int); vb[T.ravel()] = np.repeat(np.asarray(vz.get("tri_body", np.zeros(len(T))), int), 3)
    diag = float(np.linalg.norm(np.ptp(V, axis=0))); tol0 = 2e-5 * diag  # the drawn corners are rounded

    def rm(spec, body=None):
        if isinstance(spec, dict): body = spec.get("body", body)
        m = rg(spec, body)
        return m if body == "*" or (isinstance(spec, str) and spec != "ALL") or len(names) == 1 else m & (vb == names.index(body or "PART"))

    def rg(spec, body):
        if isinstance(spec, str): return np.ones(len(V), bool) if spec == "ALL" else rm(setup["regions"][spec], body)
        k = next(k for k in spec if k not in ("tol", "body")); v = spec[k]; t = spec.get("tol"); tl = max(tol0, t or 0)
        if k == "plane": return abs(V[:, AX[v["axis"]]] - v["at"]) <= tl
        if k in ("cylinder", "ellipse"):
            u, w = [i for i in range(3) if i != AX[v["axis"]]]; c = v["center"]; cu, cw = (c[u], c[w]) if k == "cylinder" else (c[0], c[1])
            du, dw = V[:, u] - cu, V[:, w] - cw
            if k == "ellipse": return abs((du / v["a"]) ** 2 + (dw / v["b"]) ** 2 - 1) <= (1e-3 if t is None else max(t, 1e-3))
            return np.hypot(du, dw) <= v["radius"] + tl if v.get("inside") else abs(np.hypot(du, dw) - v["radius"]) <= max(tl, 2e-3 * v["radius"] if t is None else t)
        if k == "point":
            d = np.linalg.norm(V - np.asarray(v, float), axis=1); d[vb != names.index(body if body in names else "PART")] = np.inf
            m = np.zeros(len(V), bool); m[int(d.argmin())] = True; return m
        if k == "box":
            m = np.ones(len(V), bool)
            for a, (lo, hi) in v.items(): m &= (V[:, AX[a]] >= lo - tl) & (V[:, AX[a]] <= hi + tl)
            return m
        if k == "faces":
            m = np.zeros(len(V), bool)
            if body in (None, "PART"): m[T[np.isin(fid, v)].ravel()] = True
            return m
        ms = [rm(x, body) for x in v]
        return np.logical_and.reduce(ms) if k == "and" else np.logical_or.reduce(ms) if k == "or" else ~np.logical_or.reduce(ms)
    try: return rm(spec)
    except (KeyError, ValueError, TypeError, StopIteration): return None  # an expression string, an unknown body: the list still names it


def spread_points(P, n):
    """n points of P far from each other, the first nearest the middle."""
    import numpy as np
    out = [int(np.argmin(np.linalg.norm(P - P.mean(0), axis=1)))]; d = np.linalg.norm(P - P[out[0]], axis=1)
    while len(out) < min(n, len(P)):
        i = int(d.argmax())
        if d[i] <= 0: break
        out.append(i); d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))
    return out


def named(tags, tag_only):
    """The names of one view: marks on the same region share a name, and a long row of loads (a chain on its teeth) is one "L1 to L14"."""
    out = {}
    for p, m, tone, vis in tags: out.setdefault(json.dumps(m["spec"], sort_keys=True) + tone, []).append((p, m, tone, vis))
    out = list(out.values())
    if len(out) > 8:
        many = [t for g in out if g[0][1]["kind"] == "load" for t in g]
        if len(many) > 4: out = [g for g in out if g[0][1]["kind"] != "load"] + [[many[len(many) // 2]]]; many = many[0][1]["tag"] + " to " + many[-1][1]["tag"]
        else: many = None
    else: many = None
    said = []
    for g in out:
        bare = tag_only or len(g) > 2
        text = ", ".join(m["tag"] + ("" if bare or not m["short"] else "  " + m["short"]) for _, m, _, _ in g)
        said.append((g[0][0], many if many and g[0][1]["kind"] == "load" else text, g[0][2], g[0][3]))
    return said


def creases(V, T, n):
    """Edges (vertex index pairs) where two triangles meet at more than 30 degrees."""
    import numpy as np
    import pics
    first, same = pics.weld(V)
    E = np.sort(same[T][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1); o = np.lexsort(E.T[::-1]); E, t = E[o], np.repeat(np.arange(len(T)), 3)[o]
    k = np.nonzero((E[1:] == E[:-1]).all(1))[0]; k = k[np.einsum("ij,ij->i", n[t[k]], n[t[k + 1]]) < 0.866]
    return first[E[k]]


def draw(setup, vz, out, s="mm"):
    """Writes the picture. Two views of the part: supports blue, loads red with arrows along the force, connections violet; each mark is named once, in the view that shows more of it."""
    import numpy as np
    import pics
    from matplotlib.collections import LineCollection
    plt = pics.plt
    V = np.asarray(vz["vertices"], float).reshape(-1, 3); T = np.asarray(vz["triangles"], int).reshape(-1, 3)
    fid = np.asarray(vz.get("face_ids", np.full(len(T), -1)), np.int64); tb = np.asarray(vz.get("tri_body", np.zeros(len(T))), np.int64)
    P = V[T]; n_ = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); area = np.linalg.norm(n_, axis=1); n_ /= np.maximum(area, 1e-30)[:, None]
    for b in np.unique(tb):  # outward normals
        i = tb == b; c = P[i] - P[i].mean((0, 1))
        if np.einsum("ij,ij->i", c[:, 0], np.cross(c[:, 1], c[:, 2])).sum() < 0: n_[i] *= -1
    normals = pics.smooth_normals(V, T, fid, tb); lines = pics.face_outlines(V, T, fid)
    if (fid < 0).any(): lines = np.vstack([lines, creases(V, T[fid < 0], n_[fid < 0])])  # a mating body has no face ids: its sharp edges
    tones = {"support": BLUE, "load": RED, "connection": VIOLET}; todo, notes = [], []
    col = np.where((tb == (vz["bodies"].index("PART") if "PART" in (vz.get("bodies") or []) else 0))[:, None], 0.80, 0.90) * np.ones((len(T), 3))
    every = marks(setup, s)
    for m in sorted(every, key=lambda m: ("connection", "support", "load").index(m["kind"])):
        m["mask"] = None if m["spec"] in (None, "ALL") else region_mask(setup, vz, m["spec"])
        if m["mask"] is None or not m["mask"].any():
            if m["kind"] != "connection": notes.append(f"{m['tag']}  {m['what']}")
            continue
        m["tris"] = m["mask"][T].all(1); todo.append(m); rgb = np.array(pics.matplotlib.colors.to_rgb(tones[m["kind"]]))
        col[m["tris"]] = 0.45 * rgb + 0.55 * np.array([0.93, 0.93, 0.93])

    def look(az, el=35.264):
        xy, order, facing, z, basis = pics.view(V, T, az, normals, el); near, pix, z0, zs, buf = pics._depth_map(V, xy, order, z, basis[2])
        px, py = pix(xy.mean(1)); return {"xy": xy, "order": order, "facing": facing, "basis": basis, "seen": ((z - z0) / zs >= buf[py, px] - 0.014) & (n_ @ basis[2] > 0.02), "z": z, "depth": (near, pix, z0, zs)}

    def shown(m, v):  # how much of a mark a view shows, as projected area; a point or an edge counts when it is in front
        if m["tris"].any(): return float((area * v["facing"])[m["tris"] & v["seen"]].sum())
        q = V[m["mask"]]; near, pix, z0, zs = v["depth"]; px, py = pix(np.stack([q @ v["basis"][0], q @ v["basis"][1]], -1))
        return 1e-6 * float(((q @ v["basis"][2] - z0) / zs >= near[py, px] - 0.014).sum())
    views = [look(-50), look(130)]
    lost = [m for m in todo if not any(shown(m, v) > 0 for v in views)]
    if lost:  # turn the second view to where most of what is hidden, and of what only it showed, can be seen
        only = lost + [m for m in todo if m not in lost and not shown(m, views[0]) > 0]; best = (len(only) - len(lost), views[1])
        for az, el in pics.ALT_VIEWS[:6]:
            if best[0] == len(only): break
            v = look(az, el); k = sum(shown(m, v) > 0 for m in only)
            if k > best[0]: best = (k, v)
        views[1] = best[1]
    fig, axes = plt.subplots(1, 2, figsize=pics.FIG_IN, dpi=pics.DPI); tag_only = len(todo) > 9
    for i, (ax, v) in enumerate(zip(axes, views)):
        r, u, d = v["basis"]; o = v["order"]; c = col * (0.62 + 0.38 * v["facing"])[:, None]
        img, frame = pics.flat_picture(v["xy"], P @ d, np.clip(c, 0, 1)); ax.imshow(img, extent=frame, interpolation="antialiased", zorder=0)
        ax.add_collection(LineCollection(pics.visible_wire_segments(V, v["xy"], o, v["z"], v["basis"], V, lines), colors="#4a4f57", linewidths=0.6))
        q = v["xy"].reshape(-1, 2); (x0, y0), (x1, y1) = q.min(0), q.max(0); L = max(x1 - x0, y1 - y0); flat = lambda p: np.array([p @ r, p @ u])
        box = [x0, x1, y0, y1]; tags = []
        for m in todo:
            tone, ld = tones[m["kind"]], m["item"]; own = m["tris"] & v["seen"]; vis = shown(m, v)
            mid = np.average(P[m["tris"]].mean(1), axis=0, weights=area[m["tris"]] + 1e-30) if m["tris"].any() else V[m["mask"]].mean(0)
            pts = P[own].mean(1) if own.any() else V[m["mask"]]; at = pts[int(np.argmin(np.linalg.norm(pts - mid, axis=1)))]
            if not m["tris"].any(): ax.plot(*(V[m["mask"]] @ np.array([r, u]).T).T, ls="none", marker="o", ms=4 if m["mask"].sum() == 1 else 1.6, color=tone, zorder=5, alpha=1 if vis else 0.4)
            if m["kind"] == "load" and (vis or not any(shown(m, w) > 0 for w in views)):
                arrows = []
                for value, kind, way in values(ld):
                    if way and kind != "len":
                        w = np.asarray(value, float); w /= np.linalg.norm(w)
                        if ld["type"] == "remote" and ld.get("at"):
                            hub = np.asarray(ld["at"], float); arrows.append((hub, w, kind == "moment")); a_, b_ = flat(hub), flat(mid)
                            ax.plot([a_[0], b_[0]], [a_[1], b_[1]], color=tone, lw=0.8, ls=(0, (4, 3)), zorder=5)
                        elif ld["type"] in ("force", "bearing") or not own.any(): arrows.append((mid, w, False))
                        else: arrows += [(p, w, False) for p in pts[spread_points(pts, 4 if np.ptp(pts, axis=0).max() > 0.1 * L else 1)]]
                    elif own.any() and ld["type"] in ("pressure", "film", "heat_flux", "heat_power"):
                        nn = n_[own]; push = 1 if ld["type"] == "film" or (isinstance(value, (int, float)) and value < 0) else -1
                        arrows += [(pts[j], push * nn[j], False) for j in spread_points(pts, 7)]
                out_ = n_[own][int(np.argmin(np.linalg.norm(pts - mid, axis=1)))] if own.any() else None
                for p, w, twice in arrows:
                    small = len(arrows) > 2 or len(todo) > 14; tip = flat(w) * L * (0.13 if small else 0.22); a_ = flat(p)
                    if np.linalg.norm(tip) < 0.03 * L: tip *= 0.03 * L / max(np.linalg.norm(tip), 1e-9)  # straight at the eye or away: a short arrow
                    into = out_ is not None and ld["type"] in ("force", "distributed") and float(w @ out_) < -0.05 or ld["type"] == "pressure" and w @ d < 0; a_, b_ = (a_ - tip, a_) if into else (a_, a_ + tip)
                    for end in ((a_, b_), (a_, a_ + 0.8 * (b_ - a_)))[:2 if twice else 1]:  # two heads: a moment about the arrow, right-hand rule
                        ax.annotate("", end[1], end[0], arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18" if small else "-|>,head_length=0.5,head_width=0.25", color=tone, lw=1.0 if small else 1.8, shrinkA=0, shrinkB=0), zorder=6)
                    box = [min(box[0], a_[0], b_[0]), max(box[1], a_[0], b_[0]), min(box[2], a_[1], b_[1]), max(box[3], a_[1], b_[1])]
            if i == int(np.argmax([shown(m, w) for w in views])): tags.append((flat(at), m, tone, vis > 0))
        tags = named(tags, tag_only)
        half_way = (box[2] + box[3]) / 2; x0, x1, y0, y1 = box; W = max(x1 - x0, 0.9 * (y1 - y0)); em = W / 300 * 6.6; row = W / 300 * 23  # a view is about 300 CSS px wide
        for up in (True, False):  # names in rows above and below the part, each over its mark as far as the others leave room
            here = sorted([t for t in tags if (t[0][1] > half_way) == up], key=lambda t: t[0][0]); rows = []
            for p, text, tone, vis in here:
                half = (len(text) * em + 2.4 * em) / 2; x = min(max(p[0], (x0 + x1) / 2 - W / 2 + half), (x0 + x1) / 2 + W / 2 - half)
                k = next((k for k, e in enumerate(rows) if x - half > e), None)
                if k is None:
                    k = min(range(len(rows)), key=lambda k: rows[k], default=None)
                    if k is not None and rows[k] + 2 * half <= (x0 + x1) / 2 + W / 2: x = rows[k] + half
                    else: k = len(rows); rows.append(0)
                rows[k] = x + half + 0.6 * em; y = (y1 + row * (0.8 + k)) if up else (y0 - row * (0.8 + k))
                ax.annotate(text, p, xytext=(x, y), ha="center", va="center", fontsize=pics.FIG_PT, color=tone, zorder=8, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=tone, lw=0.8),
                            arrowprops=dict(arrowstyle="-", color=tone, lw=0.8, ls="-" if vis else (0, (3, 3)), shrinkA=0, shrinkB=0))
            if up: y1 += row * (len(rows) + 0.5) * bool(rows)
            else: y0 -= row * (len(rows) + 0.5) * bool(rows)
        cx = (x0 + x1) / 2; ax.set_xlim(cx - W * 0.53, cx + W * 0.53); y0 -= row * 3; ax.set_ylim(y0, y1 + 0.02 * W)
        k0, o_ = row * 1.0, np.array([cx - W * 0.53 + row * 1.6, y0 + row * 1.1])
        for name, e in zip("XYZ", np.eye(3)):  # which way the axes point
            t = flat(e) * k0; ax.plot([o_[0], o_[0] + t[0]], [o_[1], o_[1] + t[1]], color="#4a4f57", lw=1.1, zorder=7)
            ax.text(*(o_ + t * 1.55 if np.linalg.norm(t) > 0.2 * k0 else o_ - row * 0.5), name, fontsize=pics.CAP_PT, color="#4a4f57", ha="center", va="center", zorder=7)
        ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1, wspace=0.03)
    tall = max(abs(np.subtract(*ax.get_ylim())) / abs(np.subtract(*ax.get_xlim())) for ax in axes) * pics.FIG_IN[0] / 2.03; fig.set_size_inches(pics.FIG_IN[0], min(max(tall, 1.6), 4.4))
    if notes: fig.text(0.5, 0, "\n".join(notes), ha="center", va="top", fontsize=pics.CAP_PT, color="#3a3f47", linespacing=1.4)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08); plt.close(fig)


def draw_frame(setup, out, s="mm"):
    """The bars of a frame seen from the front right and above, with its supports, loads and the lengths of its bars."""
    import numpy as np
    import pics
    fr = setup["frame"]; X = {f"node {n}": np.array(v, float) for n, v in fr["nodes"].items()}; az, el = np.radians(-60), np.radians(25)
    r = np.array([-np.sin(az), np.cos(az), 0]); d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]); u = np.cross(d, r); flat = lambda p: np.array([p @ r, p @ u])
    Q = np.array([flat(p) for p in X.values()]); (x0, y0), (x1, y1) = Q.min(0), Q.max(0); L = max(x1 - x0, 1.6 * (y1 - y0), 1e-9); mid = Q.mean(0)
    fig, ax = pics.plt.subplots(figsize=(pics.FIG_IN[0], 4), dpi=pics.DPI); say = dict(ha="center", va="center", zorder=8)
    for m in fr["members"]:
        a, b = flat(X["node " + m["a"]]), flat(X["node " + m["b"]]); ax.plot(*np.array([a, b]).T, color="#8a8f97", lw=3.2, solid_capstyle="round", zorder=2)
        ax.text(*(a + b) / 2, m["name"], fontsize=pics.CAP_PT, color="#3a3f47", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), **say)
    here = {}
    for m in marks(setup, s): here.setdefault(m["where"], []).append(m)
    for place, ms in here.items():
        if place not in X: continue  # its own weight
        p = flat(X[place]); away = p - mid; away = away / max(np.linalg.norm(away), 1e-9) if np.linalg.norm(away) > 1e-6 * L else np.array([0, 1.0])
        for k, m in enumerate(ms):
            tone = BLUE if m["kind"] == "support" else RED
            if m["kind"] == "support": ax.plot(*p, marker="s", ms=8, color=tone, zorder=5)
            for v, kind, _ in values(m["item"]) if m["kind"] == "load" else []:
                w = flat(np.array(v, float) / size(v)) * 0.13 * L
                for end in (w, 0.8 * w)[:2 if kind == "moment" else 1]: ax.annotate("", p + end, p, arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color=tone, lw=1.8, shrinkA=0, shrinkB=0), zorder=6)
            ax.annotate(m["tag"] + ("  " + m["short"] if m["short"] else ""), p, xytext=p + np.array([0.11 * away[0] + 0.14 * k, (0.07 if away[1] >= 0 else -0.07) * (1 + k)]) * L, fontsize=pics.FIG_PT, color=tone,
                        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=tone, lw=0.8), arrowprops=dict(arrowstyle="-", color=tone, lw=0.8, shrinkA=0, shrinkB=0), **say)
    o = np.array([x0 - 0.2 * L, y0 - 0.12 * L])
    for name, e in zip("XYZ", np.eye(3)): t = flat(e) * 0.06 * L; ax.plot(*np.array([o, o + t]).T, color="#4a4f57", lw=1.1); ax.text(*(o + 1.5 * t), name, fontsize=pics.CAP_PT, color="#4a4f57", ha="center", va="center")
    ax.set_xlim(x0 - 0.28 * L, x1 + 0.28 * L); ax.set_ylim(y0 - 0.2 * L, y1 + 0.2 * L); ax.set_aspect("equal"); ax.axis("off"); fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.08); pics.plt.close(fig)


def run(pd, s="mm", out=None):
    """pics/setup.png of a solved part. False when there is no surface to draw it on."""
    with open(os.path.join(pd, "setup.json"), encoding="utf-8") as f: setup = json.load(f)
    out = out or os.path.join(pd, "pics", "setup.png")
    if setup.get("frame"):
        os.makedirs(os.path.dirname(out), exist_ok=True); draw_frame(setup, out + ".tmp.png", s); os.replace(out + ".tmp.png", out); return True
    src = os.path.join(pd, "viz", "fine.json")
    if not os.path.exists(src): return False
    with open(src, encoding="utf-8") as f: vz = json.load(f)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    draw(setup, vz, out + ".tmp.png", s); os.replace(out + ".tmp.png", out); return True


if __name__ == "__main__":  # python setuppic.py <part_dir> [units]: in units other than mm the picture goes to pics/<units>/, as pics.py does
    import sys
    s_ = sys.argv[2] if len(sys.argv) > 2 else "mm"
    sys.exit(0 if run(sys.argv[1], s_, os.path.join(sys.argv[1], "pics", *([s_] if s_ != "mm" else []), "setup.png")) else 1)
