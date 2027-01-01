"""Several solids in one model (CONTRACT.md "Several bodies in one STEP"): each picked solid becomes a file of its own that keeps the face ids of the
whole file, so meshing, regions, connections and pictures treat it as they treat a mating part; a survey finds which solids touch and on which faces, and
turns that into connections the user confirms; and every body gets its own stress, safety factor and verdict."""
import hashlib, json, math, os, re, subprocess, sys, time

import numpy as np

import connections, contract, oskit, strength, thermal, viz, zones

TOUCH = 0.05  # mm: faces at most this far apart touch (the default tol_mm of a bonded connection)
NEAR = 1.0  # mm: facing faces up to this far apart are listed with their gap; farther ones only as the distance between the solids
N = 24  # samples per direction on a face of the survey
SLIGHT = 1e-5  # a smaller share is rounding
THREAD = 0.4  # share of the smaller of two solids that may lie inside the other when a thread is drawn at its full size: a screw of plain bar in its core hole gives at most 0.37 (M2), a stud 0.30 (M6). More is a fault in the drawing
LIMIT_S = 60  # the survey of one assembly stops looking at more face pairs after this time, and says so


class AssemblyError(ValueError):
    """The setup names a solid that the STEP file does not have, or two bodies take the same one."""


def _write(f, v): oskit.save(f, json.dumps(v, separators=(",", ":")))


def picks(SU):
    """[(body name, its own step or None for the Part's file, solid number)] of every body that is one solid of a file."""
    out = [("PART", None, SU["part_solid"])] if SU.get("part_solid") else []
    return out + [(m.get("name"), m.get("step"), m.get("solid", 1)) for m in SU.get("mating_parts") or [] if m.get("solid") or not m.get("step")]


def bodies(P, SU):
    """{body name: the file it is meshed from}; "PART" is None when the Part is all of cad/part.step. A picked solid is written once (as BREP: exact, and quiet) to
    fea/bodies, with its face ids beside it (viz.face_map reads them). gmsh is started for a solid that is not written yet, so the engine calls this
    once, alone, before the levels start."""
    out = {"PART": None, **{m["name"]: os.path.join(P, m["step"]) for m in SU.get("mating_parts") or [] if m.get("step")}}
    ask = {}
    for name, step, k in picks(SU): ask.setdefault(os.path.join(P, step) if step else os.path.join(P, "cad", "part.step"), []).append((k, name))
    for f, L in ask.items(): out.update(_solids(P, f, L))
    return out


def _solids(P, step, L):
    """{body name: its file} of the picked solids L = [(solid number, body name)] of one file. The STEP is read once; from there on every solid is taken from a copy as
    BREP, which reads many times faster."""
    whole = viz.face_map(step) or {}
    key = hashlib.sha1((viz.step_key(step) + json.dumps(sorted(whole.items()))).encode()).hexdigest()[:16]
    d = os.path.join(P, "fea", "bodies"); of = {k: os.path.join(d, f"{key}-{k}.brep") for k, _ in L}
    todo = {k: name for k, name in L if not (os.path.exists(of[k]) and os.path.exists(of[k] + ".faces.json"))}
    if not todo: return {name: of[k] for k, name in L}
    import gmsh
    what = "cad/part.step" if os.path.basename(step) == "part.step" else os.path.basename(step); m, occ = gmsh.model, gmsh.model.occ; tmp = os.path.join(d, f"{key}.{os.getpid()}.brep"); copy = tmp[:-5] + ".all.brep"
    def read(f): gmsh.clear(); occ.importShapes(os.path.abspath(f)); occ.synchronize(); return [t for _, t in m.getEntities(3)]
    def table(fs): return [(m.getType(2, t), occ.getMass(2, t), np.array(occ.getCenterOfMass(2, t))) for t in fs]
    def cut(vols, k):  # writes solid k of the file that is open to tmp: {face there: its id}, or None when a face cannot be told
        faces = sorted(int(t) for t in m.getAdjacencies(3, vols[k - 1])[1]); was = table(faces)
        drop = [(3, t) for t in vols if t != vols[k - 1]]
        if drop: occ.remove(drop, True); occ.synchronize()
        loose = [(2, t) for _, t in m.getEntities(2) if t not in set(faces)]  # sheets of the file that belong to no solid
        if loose: occ.remove(loose, True); occ.synchronize()
        gmsh.write(tmp); read(tmp); new = [t for _, t in m.getEntities(2)]; now = table(new); fm = {}
        size = max([math.sqrt(a) for _, a, _ in was] + [1.0]); same = lambda a, b: a[0] == b[0] and abs(a[1] - b[1]) <= 1e-5 * max(a[1], b[1]) and np.linalg.norm(a[2] - b[2]) <= 1e-4 * size
        for j, t in enumerate(new):  # the writer keeps the order of the faces; the check by shape proves it for each one, or finds the face elsewhere
            hit = [j] if j < len(was) and same(was[j], now[j]) else [i for i in range(len(was)) if same(was[i], now[j])]
            if len(hit) == 1: fm[t] = whole.get(faces[hit[0]], faces[hit[0]])
        return fm if len(new) == len(faces) == len(set(fm.values())) else None
    gmsh.initialize(interruptible=False); gmsh.option.setNumber("General.Terminal", 0)
    try:
        vols = read(step); os.makedirs(d, exist_ok=True); src = step
        for k, name in todo.items():
            if not 1 <= k <= len(vols): raise AssemblyError(f"{name}: solid {k} does not exist: {what} has {len(vols)} solid(s) (inspect_part lists them)")
        if len(todo) > 1:  # only a copy with the same numbers and shapes will do
            of_ = lambda: [(t, sorted(int(f) for f in m.getAdjacencies(3, t)[1])) for t in vols]; box = lambda: np.array([m.getBoundingBox(2, t) for _, t in m.getEntities(2)]); n, b = of_(), box(); gmsh.write(copy); vols = read(copy)
            if of_() == n and (c := box()).shape == b.shape and abs(c - b).max() < 1e-5: src = copy
            else: vols = read(step)
        for i, (k, name) in enumerate(todo.items()):
            fm = cut(read(src) if i else vols, k)
            if fm is None and src != step: fm = cut(read(step), k)
            if fm is None: raise AssemblyError(f"{name}: solid {k} of {what} could not be taken out with its face ids; save that solid as its own STEP file and add it as a mating part")
            _write(of[k] + ".faces.json", {"key": viz.step_key(tmp), "map": {str(a): b for a, b in fm.items()}}); os.replace(tmp, of[k])
    finally:
        gmsh.finalize()
        for f in (tmp, copy):
            if os.path.exists(f): os.remove(f)
    return {name: of[k] for k, name in L}


def volume(step):
    """The volume (mm3) of the solid in a file of bodies()."""
    import gmsh
    gmsh.initialize(interruptible=False); gmsh.option.setNumber("General.Terminal", 0)
    try: gmsh.model.occ.importShapes(os.path.abspath(step)); gmsh.model.occ.synchronize(); return sum(gmsh.model.occ.getMass(3, t) for _, t in gmsh.model.getEntities(3))
    finally: gmsh.finalize()


def face_ids(step):
    """The face ids of a body written by bodies(), or None for a file of its own numbering (every face is its own)."""
    return set((viz.face_map(step) or {}).values()) if step and os.path.basename(os.path.dirname(step)) == "bodies" else None


def local_for(loc, step, part):
    """The mesh.local entries of one body: a box holds for every body; listed faces are the Part's, or belong to the solid of its file that has them."""
    ids = face_ids(step); out = []
    for where, s in loc:
        if isinstance(where, dict) or (part and ids is None): out.append((where, s))
        elif ids is not None and (mine := [f for f in where if f in ids]): out.append((mine, s))
    return out


def check(SU, P):
    """What is wrong with the solids a setup picks, as far as the files known now can tell (validate; bodies() proves the rest)."""
    e, seen, own = [], {}, {}
    mates = [m for m in SU.get("mating_parts") or [] if isinstance(m, dict)]; inner = [m for m in mates if m.get("solid") and not m.get("step")]
    if inner and not SU.get("part_solid"): e.append(f"mating part {inner[0].get('name')} is solid {inner[0]['solid']} of the part's own STEP, so the setup must say which solid is the Part: add \"part_solid\" (inspect_part lists the solids)")
    if SU.get("part_solid") and SU.get("topology"): e.append("topology cannot shape one solid of a STEP with several: save that solid as its own part and add the others as mating parts")
    for name, step, k in picks(SU):
        if (o := seen.setdefault((step, k), name)) != name: e.append(f"solid {k} of {step or 'the part STEP'} is both {o} and {name}")
        if step is None: own[name] = k
    A = load(P) if own else None
    if not A: return e
    tab = {s["solid"]: set(s["faces"]) for s in A["solids"] if s["file"] == "PART"}
    for name, k in own.items():
        if k not in tab: e.append(f"{name}: solid {k} does not exist: the part STEP has {len(tab)} solid(s) (inspect_part lists them)")
    R = SU.get("regions") or {}
    def walk(spec, body, where, deep=0):
        if isinstance(spec, str): return walk(R[spec], body, f"region {spec}", deep + 1) if spec in R and deep < 20 else None
        if not isinstance(spec, dict): return
        body = spec.get("body", body)
        for k_ in ("and", "or", "not"):
            for x in spec.get(k_) or []: walk(x, body, where, deep + 1)
        b = body or "PART"
        if isinstance(spec.get("faces"), list) and own.get(b) in tab:
            bad = [f for f in spec["faces"] if f not in tab[own[b]]]
            for f in bad[:1]:
                k_ = next((k for k, fs in tab.items() if f in fs), None); n_ = next((n for n, k in own.items() if k == k_), None)
                e.append(f"{where}: face {f} is not on {b} (solid {own[b]})" + (f": it is on solid {k_}" + (f", so add \"body\": \"{n_}\"" if n_ else ", which no body of the setup uses") if k_ else ""))
    for n in R: walk(R[n], None, f"region {n}")
    if isinstance(SU.get("shell"), dict): walk({"faces": SU["shell"].get("faces")}, None, "shell")
    for kind in ("bcs", "loads"):
        for i, x in enumerate(SU.get(kind) or []):
            if isinstance(x, dict) and isinstance(x.get("region"), dict): walk(x["region"], None, f"{kind}[{i}]")
    for c in SU.get("connections") or []:
        for k_ in ("a", "b", "head", "thread"):
            if isinstance(c, dict) and isinstance(c.get(k_), dict): walk(c[k_], None, f"connection {c.get('name')} {k_}")
    return list(dict.fromkeys(e))


# --- bonded faces that do not touch, and bodies nothing holds: both are said from the setup, before any mesh
GAP_S = 15  # the distances of one setup are given up after this time: the mesh then says it (connections.tie)


def _sides(S, spec, body=None, deep=0):
    """The CAD faces a region can lie on, as [(body, "faces" or "plane" or None = every face, its value)]: never fewer than it has, so the distance
    between two regions is never less than what is measured between these. None: all bodies, or not known."""
    if isinstance(spec, str): return _sides(S, (S.get("regions") or {}).get(spec), body, deep + 1) if deep < 20 else None
    if not isinstance(spec, dict): return None
    body = spec.get("body", body); b = body or "PART"
    if b == "*": return None
    for k in ("faces", "plane"):
        if k in spec: return [(b, k, spec[k])]
    in_ = [_sides(S, x, body, deep + 1) for k in ("and", "or") for x in spec.get(k) or []]
    if "or" in spec: return None if None in in_ else sum(in_, [])
    if "and" in spec: return next((x for want in ("faces", "plane") for x in in_ if x and all(k == want for _, k, _ in x)), [(b, None, None)])
    return [(b, None, None)]


def whole(S, spec, body=None, deep=0):
    """(body, face ids) of a region that is nothing but picked faces, else None."""
    if isinstance(spec, str): return whole(S, (S.get("regions") or {}).get(spec), body, deep + 1) if deep < 20 else None
    return (spec.get("body", body) or "PART", spec["faces"]) if isinstance(spec, dict) and "faces" in spec else None


def clicked(S, spec, body=None, deep=0):
    """whole(), or for a region the page writes when a face of an added part is clicked (mateFaceOf in fea-model.js: a plane or a round wall, cut to the box around the face; several of them: "or"): (body, those patches). covered() finds their faces."""
    if (w := whole(S, spec, body)): return w
    if isinstance(spec, str): return clicked(S, (S.get("regions") or {}).get(spec), body, deep + 1) if deep < 20 else None
    if not isinstance(spec, dict): return None
    ps = []
    for p in spec.get("or") or [spec]:
        a, b = (p.get("and") if isinstance(p, dict) else None) or [{}], None
        if len(a) != 2 or not all(isinstance(x, dict) for x in a) or "box" not in a[1] or not ("plane" in a[0] or "cylinder" in a[0] and not a[0]["cylinder"].get("inside")): return None
        ps.append({**{k: a[0][k] for k in ("plane", "cylinder") if k in a[0]}, "box": a[1]["box"]})
    return spec.get("body", body) or "PART", ps


def covered(patches, pts):
    """The faces that patches of clicked() were written for. pts: {face: points on its edges that lie on the CAD}. Numbers (faces already): as they are. None: a patch is not the box of whole faces, or a flat one is that of several.
    The box was measured on the triangles of the picture, a little inside a round edge: 36 chords to the circle, 0.19 % of its width, so 0.3 % is let pass and a box drawn smaller than that stays a box; a few points around a circle reach at least 70 % of its width."""
    if not all(isinstance(p, dict) for p in patches): return patches
    out = []
    for p in patches:
        lo, hi = (np.array([p["box"].get(a, [s * math.inf] * 2)[j] for a in "xyz"], float) for j, s in ((0, -1), (1, 1))); wide = hi - lo; tol = 2e-3 + 0.003 * np.where(np.isfinite(wide), wide, 0)
        def on(P):
            if not len(P) or (P < lo - tol).any() or (P > hi + tol).any(): return False
            if "plane" in p: return np.abs(P[:, "xyz".index(p["plane"]["axis"])] - p["plane"]["at"]).max() < 2e-3
            c = p["cylinder"]; k = "xyz".index(c["axis"]); return np.abs(np.linalg.norm(np.delete(P - np.array(c["center"], float), k, 1), axis=1) - c["radius"]).max() < 2e-3 + 0.01 * c["radius"]
        if not (fs := [f for f, P in pts.items() if on(np.asarray(P, float).reshape(-1, 3))]) or "plane" in p and len(fs) > 1: return None
        got = np.ptp(np.concatenate([np.asarray(pts[f], float).reshape(-1, 3) for f in fs]), axis=0); w = np.isfinite(wide)
        if (got[w] < 0.7 * wide[w] - 2e-3).any(): return None
        out += [f for f in fs if f not in out]
    return out


def apart(S, P):
    """The bonded connections of a setup whose faces do not touch, and the bolts whose picked faces share several holes or stand beside each other, one message each: measured on the CAD faces, so it is known before a mesh is made.
    In a process of its own (Gmsh may print, hang or crash), and kept in cad/gaps.json until a file or a region changes."""
    ties, bolts, G, _ = _measured(S, P)
    return [gap_words(n, G[n]) for n, tol, _, _ in ties if G.get(n) is not None and G[n] > tol + 1e-3] + [connections.hole_words(n, G[n]) if G[n] else connections.askew_words(n) for n, *_ in bolts if G.get(n) is not None]


def bolt_rings(S, P, finer=1, known=False):
    """mesh.local boxes for the rings under the head and the nut of each bolt, for the element size of the setup: 2.4 elements across the ring from the edge of the hole to where the head ends, at most 48 around the hole, one layer deep.
    finer: elements so many times smaller, still one layer deep. "mm3": the solid in one such layer, for the count of its points. known: only from what was measured before, nothing is started. The clamping stress peaks there. With the size of the plates the ring was one element wide: the stress fell from 274 to 195 MPa between two meshes, or stood still 20 % too high, by how many nodes happened to lie under the head."""
    out = []; own = {c.get("name"): c for c in S.get("connections") or []}
    for name, d, *_ in (M := _measured(S, P, known))[1]:
        if not (q := M[3].get(name)): continue
        at, a, r, ends = np.array(q[0]), np.array(q[1]), q[2], q[3]; mid = np.mean(ends)
        for h, R in zip(ends, seat_radii(own[name], r)):  # one end: the head, the other one is a thread
            R = max(R, 1.05 * r); s = max((min(R, head_radius(d, r)) - r) / 2.4, 2 * math.pi * r / 48) / finer; side = R * np.sqrt(np.clip(1 - a * a, 0, 1)) + s / 4  # under a washer the elements stay as small as under the head
            c = at + (h - at @ a) * a; b = c + 1.25 * s * np.sign(mid - h) * a; c = c if len(ends) > 1 else c - 1.25 * s * a; b = b if len(ends) > 1 else c + 2.5 * s * a; lo, hi = np.minimum(c, b) - side, np.maximum(c, b) + side  # one flat end: which side the plate is on is not known
            out.append(({**{k: [float(x), float(y)] for k, x, y in zip("xyz", lo, hi)}, "thick": 1.9 * s, "mm3": math.pi * (R * R - r * r) * 1.25 * s, "circle": [at.round(6).tolist(), a.round(9).tolist(), round(float(h), 6), R]}, s))
    return out


def bolt_at(S, P, xyz):
    """The name of the bolt whose ring under the head or the nut (bolt_rings) holds this point, or None: "Not proven" says that place then."""
    own = {c.get("name"): c for c in S.get("connections") or []}
    for name, d, *_ in (M := _measured(S, P))[1] if xyz else []:
        if not (q := M[3].get(name)): continue
        at, a, r, ends = np.array(q[0]), np.array(q[1]), q[2], q[3]; v = np.array(xyz, float) - at; h = np.array(xyz, float) @ a
        if np.linalg.norm(v - (v @ a) * a) < 1.1 * max(seat_radii(own[name], r)) and min(abs(h - e) for e in ends) < r / 2: return name


def head_radius(d, r): return max(0.8 * d, 1.2 * r)  # of a bolt of diameter d over a hole of radius r: the head of a hexagon bolt, 1.6 d wide, or what still reaches past the hole
def seat_radii(c, r): return [c[k] / 2 if c.get(k) else head_radius(c["d_mm"], r) for k in ("head_mm", "nut_mm")]  # under the head and under the nut of a bolt over a hole of radius r: its own diameters (the washer when there is one), else head_radius


def _measured(S, P, known=False):  # (bonded connections, bolts, {name: gap or number of holes} as _gaps gives it, {bolt: (point on the axis of its hole, axis, radius of the hole, heights of its flat ends along the axis)})
    ties, bolts, ask, key = _asked(S, P)
    if not ask: return ties, bolts, {}, {}
    G = _kept_gaps(P, key)
    if G is None and not known and _wait(P, lambda: _kept_gaps(P, key), GAP_S): G = _kept_gaps(P, key)
    if G is None:
        if known: return ties, bolts, {}, {}
        try: r = subprocess.run([sys.executable, os.path.abspath(__file__), "gaps"], input=ask, capture_output=True, text=True, encoding="utf-8", timeout=GAP_S); G = json.loads(r.stdout.rsplit("@@GAPS@@", 1)[1])
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired): return ties, bolts, {}, {}
        try: _write(os.path.join(P, "cad", "gaps.json"), {"key": key, "gaps": G[0], "seats": G[1]})
        except OSError: pass
    return ties, bolts, *G


def _asked(S, P):  # (bonded connections, bolts, what _gaps is asked as JSON, the key of its answer); None, None when there is nothing to measure
    ties = [(c["name"], c.get("tol_mm", TOUCH), _sides(S, c["a"]), _sides(S, c["b"])) for c in S.get("connections") or [] if c.get("type") == "bonded"]
    ties = [t for t in ties if t[2] and t[3]]
    bolts = [(c["name"], c["d_mm"], w, bool(c.get("threaded")), connections.nut_on_wall(c)) for c in S.get("connections") or [] if c.get("type") == "bolt" and all(w := [clicked(S, c[k]) for k in ("head", "thread")])]
    if not (ties or bolts) or S.get("shell"): return ties, bolts, None, None
    f0 = os.path.join(P, "cad", "part.step"); at = {"PART": (f0, S.get("part_solid"))}
    for m in S.get("mating_parts") or []: at[m["name"]] = (os.path.join(P, m["step"]) if m.get("step") else f0, m.get("solid"))
    try: at = {b: [os.path.abspath(f), viz.step_key(f), sorted((viz.face_map(f) or {}).items()), k] for b, (f, k) in at.items() if any(b == x[0] for x in [x for t in ties for x in t[2] + t[3]] + [x for _, _, w, *_ in bolts for x in w])}
    except (OSError, viz.FaceMapError): return ties, bolts, None, None
    ask = json.dumps([at, ties, bolts]); key = hashlib.sha1(json.dumps([[(b, v[1:]) for b, v in at.items()], ties, bolts]).encode()).hexdigest()
    return ties, bolts, ask, key


def _kept_gaps(P, key):
    try: G = json.load(open(os.path.join(P, "cad", "gaps.json"), encoding="utf-8")); return (G["gaps"], G["seats"]) if G["key"] == key else None
    except (OSError, ValueError, KeyError, TypeError): return None


def gap_words(name, gap, only=None):
    """only: the share of the faces (%) that does touch."""
    g = f"{math.ceil(round(gap, 6) * 1000) / 1000:g}"
    return f"The two faces of '{name}' " + (f"are {g} mm apart" if only is None else f"touch on only {only:.2g} % of their area, and the rest is up to {g} mm apart") + f". Move the part so that they touch, or set 'Gap closed' (tol_mm) to at least {g} mm."


def _gaps(at, ties, bolts):  # the last two of _measured: {bonded connection: smallest distance (mm) between its two sides, 0 as soon as they are within its tolerance; bolt that cannot be placed: the number of holes it could sit in, 0 = none and it stands askew}
    import gmsh
    gmsh.initialize(interruptible=False); gmsh.option.setNumber("General.Terminal", 0)
    try:
        m, occ, of, out, seats = gmsh.model, gmsh.model.occ, {}, {}, {}
        for f, _, fm, _ in at.values():
            if f in of: continue
            had2, had3 = {t for _, t in m.getEntities(2)}, {t for _, t in m.getEntities(3)}; occ.importShapes(f); occ.synchronize(); fm = dict(fm)
            new = sorted(t for _, t in m.getEntities(2) if t not in had2); of[f] = {t: fm.get(i, i) for i, t in enumerate(new, 1)}, [t for _, t in m.getEntities(3) if t not in had3]
        box = {}; bb = lambda t: box.setdefault(t, np.array(m.getBoundingBox(2, t)))
        def faces(b, kind, v):
            f, _, _, k = at[b]; ids, vols = of[f]; fs = list(ids) if not k or k > len(vols) else [int(t) for t in m.getAdjacencies(3, vols[k - 1])[1]]
            if kind == "faces": return [t for t in fs if ids[t] in v]
            if kind == "plane": i = "xyz".index(v["axis"]); return [t for t in fs if max(abs(bb(t)[i] - v["at"]), abs(bb(t)[i + 3] - v["at"])) < 1e-2] or fs
            return fs
        for name, tol, a, b in ties:
            A, B = [sorted({t for x in s for t in faces(*x)}) for s in (a, b)]
            if not A or not B: continue
            far = sorted((float(np.linalg.norm(np.maximum(0, np.maximum(bb(s)[:3] - bb(t)[3:], bb(t)[:3] - bb(s)[3:])))), s, t) for s in A for t in B); g = math.inf
            for d, s, t in far:
                if d >= g or g <= tol: break
                g = min(g, 0.0 if s == t else occ.getDistance(2, s, 2, t)[0])
            out[name] = g
        def edge(t):  # points along the edges of a face
            P = []
            for _, c in m.getBoundary([(2, t)], oriented=False, combined=False): a, b = m.getParametrizationBounds(1, c); P.append(np.array(m.getValue(1, c, np.linspace(a[0], b[0], 25))).reshape(-1, 3))
            return np.concatenate(P) if P else np.zeros((0, 3))
        for name, d, ends, threaded, on_wall in bolts:
            E = []
            for b, ids in ends: F = [set(covered(ids, {t: edge(t) for t in faces(b, None, None)}) or () if ids and isinstance(ids[0], dict) else faces(b, "faces", ids)), set(faces(b, None, None))]; E.append([F[0], F[1] - F[0]])
            if not all(e[0] for e in E): continue
            P = [edge(t) for e in E for s in e for t in s]; X = np.concatenate(P); at_ = iter(np.split(np.arange(len(X)), np.cumsum([len(p) for p in P])[:-1])); E2 = [[[next(at_) for _ in s] for s in e] for e in E]
            for e, (seat, walls), (other, _) in zip(E2, list(map(tuple, E2)), E2[::-1]):  # the wall of a plain hole: the bolt sits on the flat ring where that hole ends
                if (k := connections.ring_of(X, seat, [w if len(w) else other[0] for w in walls], np.concatenate(other), d, on_wall and e is E2[1])) is not None: k = k[0]; e[0] = [*seat, walls[k]]; e[1] = [w for i, w in enumerate(walls) if i != k]
            n = len(fit := connections.shared_holes(X, *([seat, [w for w in walls if len(w)]] for seat, walls in E2), d))
            if n == 1: p_, a_, r_ = fit[0]; seats[name] = [p_, a_, r_, [float((X[np.concatenate(on)] @ a_).mean()) for j, s in enumerate(E2) if not (threaded and j) and (on := [f for f in s[0] if connections.flat(X[f]) is not None])]]
            if n > 1: out[name] = n
            elif not n:
                mid = [np.average([occ.getCenterOfMass(2, t) for t in e[0]], axis=0, weights=[occ.getMass(2, t) for t in e[0]]) for e in E]
                if connections.askew(*mid, [k for s in E2 if (k := connections.flat(X[np.concatenate(s[0])])) is not None], d): out[name] = 0
        return out, seats
    finally: gmsh.finalize()


def adrift(names, links, held):
    """The bodies that no support reaches through any connection. links: sets of bodies that one connection joins."""
    on = set(held)
    while (more := on.union(*(l for l in links if l & on))) != on: on = more
    return [n for n in names if n not in on]


def called(name): return "the Part" if name == "PART" else name


def drift_words(*names):
    """Why the run cannot start, once for all of them: the first three by name."""
    if len(names) == 1: return f"Nothing holds {called(names[0])}{contract.ADRIFT}"
    return f"Nothing holds {_and([called(n) for n in names[:3]] + ([f'{len(names) - 3} more'] if len(names) > 3 else []))}{contract.ADRIFT_MORE}"


def loose(S, but=()):
    """Bodies that nothing holds, by the bodies the setup names alone (engine.level_held looks at the mesh). but: types of connections that do not count.
    The page has the same rule for the setup on its screen (static/studio/model.js loose; tests/test_studio_draft.py holds the two against each other)."""
    if not S.get("mating_parts"): return []
    all_, of = _named(S); held = set().union(*(of(b["region"]) for b in S.get("bcs") or [] if "dofs" in b))
    return adrift(all_, [set().union(*(of(c[k]) for k in ("a", "b", "head", "thread") if k in c)) for c in S.get("connections") or [] if c.get("type") not in but], held or {"PART"})


def _named(S):
    """(all bodies, the function that says which of them a region of the setup lies on)"""
    all_ = ["PART", *(m["name"] for m in S.get("mating_parts") or [])]
    def of(spec, body=None, deep=0):
        if isinstance(spec, str): return set(all_) if spec == "ALL" or deep > 20 else of((S.get("regions") or {}).get(spec), body, deep + 1)
        if not isinstance(spec, dict): return set(all_)
        body = spec.get("body", body); in_ = [of(x, body, deep + 1) for k in ("and", "or", "not") for x in spec.get(k) or []]
        return set().union(*in_) if in_ else set(all_) if body == "*" else {body or "PART"}
    return all_, of


def floating(S): L = loose(S); return [drift_words(*L)] if L else []


def no_way_out(S):
    """The bodies of a steady heat run that can give their heat to nothing, as one sentence, from the setup alone (thermal.check_bodies looks at the mesh, after it is made)."""
    if thermal.times(S) or not S.get("mating_parts"): return []
    all_, of = _named(S); has = [of(b["region"]) for b in S.get("bcs") or [] if "temperature_C" in b] + [of(l["region"]) for l in S.get("loads") or [] if l["type"] == "film"]
    L = adrift(all_, [of(c["a"]) | of(c["b"]) for c in S.get("connections") or [] if thermal.conducts(c)], set().union(*has))
    return [thermal.shut_in([called(n) for n in L])] if L else []


def gone(X, brow, U, diag):
    """(body, how far (mm), "move along x" or "turn about x") of the body that moves furthest as a whole, over more than diag and without a shape of its own
    (under 1 % of the way): nothing holds it. None when every body bends. U: the displacements of each step."""
    best = None
    for name, (a, b) in brow.items():
        r = X[a:b] - X[a:b].mean(0); s = np.linalg.norm(r, axis=1).max() or 1.0; r = r / s; A = np.zeros((3 * len(r), 6))
        for i in range(3): A[i::3, i] = 1; A[i::3, 3 + (i + 1) % 3] = r[:, (i + 2) % 3]; A[i::3, 3 + (i + 2) % 3] = -r[:, (i + 1) % 3]  # u = t + w x r
        for u in U:
            u = u[a:b]; far = float(np.linalg.norm(u, axis=1).max())
            if far <= diag or best and far <= best[1]: continue
            q = np.linalg.lstsq(A, u.ravel(), rcond=None)[0]
            if np.linalg.norm(u - (A @ q).reshape(-1, 3), axis=1).max() > 0.01 * far: continue
            turn = np.linalg.norm(q[3:]) > np.linalg.norm(q[:3]); v = q[3:] if turn else q[:3]; v = v / np.linalg.norm(v); i = int(np.argmax(abs(v)))
            best = name, far, ("turn about " if turn else "move along ") + ("xyz"[i] if abs(v[i]) > 0.95 else "(" + ", ".join(f"{x + 0.0:.2g}" for x in v) + ")")
    return best


# --- the survey: solids, and the faces that touch
def files(P, SU):
    """[(file name in the survey, path)]: the part's STEP, then the mating parts that have a file of their own (from the setup, else what lies in inputs/)."""
    out = [("PART", os.path.join(P, "cad", "part.step"))]; taken = set()
    for m in SU.get("mating_parts") or []:
        if isinstance(m, dict) and isinstance(m.get("step"), str) and os.path.exists(f := os.path.join(P, m["step"])) and os.path.abspath(f) not in taken: taken.add(os.path.abspath(f)); out.append((m.get("name"), f))
    d = os.path.join(P, "inputs")
    for n in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if n.lower().endswith((".step", ".stp")) and n.lower() != "part.step" and os.path.abspath(os.path.join(d, n)) not in taken: out.append((os.path.splitext(n)[0], os.path.join(d, n)))
    return out


def _key(fl): return hashlib.sha1(json.dumps([[n, viz.step_key(f), sorted((viz.face_map(f) or {}).items())] for n, f in fl]).encode()).hexdigest()


def load(P):
    """cad/assembly.json when it describes the part's STEP as it stands, else None."""
    try:
        A = json.load(open(os.path.join(P, "cad", "assembly.json"), encoding="utf-8"))
        return A if A["part"] == _key([("PART", os.path.join(P, "cad", "part.step"))]) else None
    except (OSError, ValueError, KeyError, TypeError, viz.FaceMapError): return None


def survey(P, SU):
    """The solids of the part's STEP and of the mating parts' files, and where they touch; kept in cad/assembly.json until a file changes."""
    fl = files(P, SU); key = _key(fl)
    if A := _kept(P, key): return A
    if _wait(P, lambda: _kept(P, key), LIMIT_S + GAP_S) and (A := _kept(P, key)): return A
    A = {"key": key, "part": _key(fl[:1]), **_look(fl)}
    _write(os.path.join(P, "cad", "assembly.json"), A)
    return A


def _kept(P, key): A = load(P); return A if A and A.get("key") == key else None


# --- both measurements beside the mesh, once for one geometry
_BESIDE = {}  # {part folder: the process that measures it}


def beside(P, SU):
    """Has the gaps of the bonded faces and the survey measured in a process of its own, when one of them is not kept for this geometry: at the end of a live update, so that the check finds them, or at the start of a check, beside the mesh.
    Whoever needs an answer before it is there waits for it (_wait) and does not measure it a second time. Never fatal."""
    try:
        if not SU.get("part_solid") and not SU.get("mating_parts"): return  # one body
        _, _, ask, gk = _asked(SU, P); key = _key(files(P, SU)); gaps = bool(ask) and _kept_gaps(P, gk) is None
        if not gaps and _kept(P, key): return
        p = _BESIDE[os.path.abspath(P)] = subprocess.Popen([sys.executable, os.path.abspath(__file__), "beside"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        p.stdin.write(json.dumps([os.path.abspath(P), SU, ask if gaps else None, gk, key])); p.stdin.close()
    except (OSError, ValueError, TypeError, viz.FaceMapError): pass


def arrived(P): _wait(P, lambda: False, LIMIT_S + GAP_S)  # returns once the process of beside() has ended


def running(P): p = _BESIDE.get(os.path.abspath(P)); return p is not None and p.poll() is None


def _wait(P, there, limit):
    """Waits for the process of beside(): True when it brought the answer, False when there is none, it ended without one or took too long."""
    end = time.monotonic() + limit
    while running(P) and time.monotonic() < end:
        if there(): return True
        time.sleep(0.004)
    return bool(os.path.abspath(P) in _BESIDE and there())


def _beside():
    import threading
    P, SU, ask, gk, key = json.loads(sys.stdin.read()); t = threading.Timer(LIMIT_S + 2 * GAP_S, lambda: os._exit(1)); t.daemon = True; t.start()  # Gmsh can hang
    os.makedirs(os.path.join(P, ".mcp"), exist_ok=True); f = oskit.open_lock(os.path.join(P, ".mcp", "solids.lock")); oskit.lock(f, 0.01)  # a live update's process may still measure the same geometry
    now = lambda: _key(files(P, SU)) == key
    if not now(): return  # the shape has changed since: a later process measures that one
    if ask and _kept_gaps(P, gk) is None:
        G = _gaps(*json.loads(ask))
        if now(): _write(os.path.join(P, "cad", "gaps.json"), {"key": gk, "gaps": G[0], "seats": G[1]})
    if not _kept(P, key):
        fl = files(P, SU); A = {"key": key, "part": _key(fl[:1]), **_look(fl)}
        if now(): _write(os.path.join(P, "cad", "assembly.json"), A)


def _title(raw):
    """The name the CAD gave a solid, from its path in the STEP ("Shapes/Clamp/M5 screw"); "" for the ones a program writes when nobody named it."""
    t = re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f<>\"&]", " ", str(raw or "").rsplit("/", 1)[-1])).strip()[:40]
    return "" if not re.search(r"[A-Za-z]", t) or re.fullmatch(r"(?i)(open cascade.*|(solid|body|part|shape|compound|manifold_solid_brep|brep|none|noname|unnamed|untitled)[ _]*[\d.:]*)", t) else t


def named(S, taken=()):
    """{solid: (the name of its body in the setup, the name the page shows)}: as the CAD calls it, SOLID_2 where it does not. Two of one name are numbered."""
    word = {s["solid"]: re.sub(r"[^A-Z0-9]+", "_", s.get("name", "").upper())[:24].strip("_") for s in S}; n = list(word.values()); used = {"PART", *taken}; out = {}
    for s in sorted(S, key=lambda s: n.count(word[s["solid"]])):
        k, w = s["solid"], word[s["solid"]]; ok = re.match(r"[A-Z]", w); base, show, i = (w, s["name"], 1) if ok else ("SOLID", "Solid", k); name = base if ok and n.count(w) == 1 else f"{base}_{i}"
        while name in used: i += 1; name = f"{base}_{i}"
        used.add(name); out[k] = (name, show if name == base else f"{show} {i}")
    return out


def _look(fl):
    import gmsh
    t0 = time.perf_counter(); sol, faces, partial = [], {}, False
    gmsh.initialize(interruptible=False); gmsh.option.setNumber("General.Terminal", 0)
    try:
        m, occ = gmsh.model, gmsh.model.occ; had2, had3 = set(), set()
        for name, f in fl:
            occ.importShapes(os.path.abspath(f)); occ.synchronize(); fm = viz.face_map(f) or {}
            t2, t3 = [t for _, t in m.getEntities(2) if t not in had2], [t for _, t in m.getEntities(3) if t not in had3]
            ids = {t: fm.get(i, i) for i, t in enumerate(sorted(t2), 1)}; had2 |= set(t2); had3 |= set(t3)  # inspect_part's ids: the number of the face in its own file, or its carried id
            for i, v in enumerate(t3, 1):
                fs = sorted(int(t) for t in m.getAdjacencies(3, v)[1]); bb = m.getBoundingBox(3, v)
                sol.append({"file": name, "solid": i, **({"name": t} if (t := _title(m.getEntityName(3, v))) else {}), "volume_mm3": occ.getMass(3, v), "bbox": [round(x, 6) + 0.0 for x in bb], "faces": sorted(ids[t] for t in fs), "_v": v, "_f": fs, "_id": ids})
        def box(t):  # measured once: a file with many solids asks for the same face a hundred times
            if t not in faces: faces[t] = {"bb": np.array(m.getBoundingBox(2, t)), "area": occ.getMass(2, t)}
            return faces[t]
        def close(fs, b): L = np.array([box(t)["bb"] for t in fs]).reshape(-1, 6); return [fs[i] for i in np.nonzero(np.maximum(L[:, :3] - b[3:], b[:3] - L[:, 3:]).max(1) <= NEAR)[0]]
        apart = lambda a, b: float(np.maximum(0, np.maximum(a[:3] - b[3:], b[:3] - a[3:])).max())
        touch, far, mem = [], [], {}; deep = lambda a, b: bool((np.minimum(a[3:], b[3:]) - np.maximum(a[:3], b[:3]) > TOUCH).all())
        def over(A, B):  # share of the smaller solid that lies inside the other one
            if time.perf_counter() - t0 > LIMIT_S: return {}
            try: out = occ.intersect([(3, A["_v"])], [(3, B["_v"])], removeObject=False, removeTool=False)[0]
            except Exception: return {}  # not known is said as a fault in the drawing
            v = sum(occ.getMass(*t) for t in out if t[0] == 3); occ.remove(out, recursive=True); return {"over": float(f"{v / min(A['volume_mm3'], B['volume_mm3']):.4g}")}
        for i in range(len(sol)):
            for j in range(i + 1, len(sol)):
                A, B = sol[i], sol[j]; ba, bb = np.array(A["bbox"]), np.array(B["bbox"]); rows = []
                if apart(ba, bb) <= NEAR:
                    fa, fb = close(A["_f"], bb), close(B["_f"], ba)
                    for s in fa:
                        for t in close(fb, box(s)["bb"]):
                            if s == t: rows.append({"a": A["_id"][s], "b": B["_id"][t], "gap_mm": 0.0, "gap_max_mm": 0.0, "area_mm2": box(s)["area"], "type": m.getType(2, s)}); continue  # one face shared by both solids
                            if time.perf_counter() - t0 > LIMIT_S: partial = True; break
                            if box(s)["area"] <= box(t)["area"]: r = _facing(m, s, t, A["_v"], B["_v"], box(t)["bb"], mem)
                            else: r = _facing(m, t, s, B["_v"], A["_v"], box(s)["bb"], mem)
                            if r: rows.append({"a": A["_id"][s], "b": B["_id"][t], **r, "type": m.getType(2, s) if m.getType(2, s) == m.getType(2, t) else f"{m.getType(2, s)} / {m.getType(2, t)}"})
                if rows:
                    on = [r for r in rows if abs(r["gap_mm"]) <= TOUCH]
                    touch.append({"a": i, "b": j, "touch": bool(on), "gap_mm": min((r["gap_mm"] for r in rows), key=abs), "area_mm2": sum(r["area_mm2"] for r in on), "faces": sorted(rows, key=lambda r: (abs(r["gap_mm"]) > TOUCH, -r["area_mm2"])), **({} if on or not deep(ba, bb) else over(A, B))})
                elif deep(ba, bb) and (o := over(A, B)).get("over", 0) > SLIGHT: far.append({"a": i, "b": j, "gap_mm": 0.0, **o})
                elif len(sol) <= 12 and time.perf_counter() - t0 < LIMIT_S: far.append({"a": i, "b": j, "gap_mm": float(occ.getDistance(3, A["_v"], 3, B["_v"])[0])})
        rd = lambda v: float(f"{v:.6g}") + 0.0
        for t in touch:
            t["gap_mm"], t["area_mm2"] = round(t["gap_mm"], 4) + 0.0, rd(t["area_mm2"])
            for r in t["faces"]: r.update(gap_mm=round(r["gap_mm"], 4) + 0.0, gap_max_mm=round(r["gap_max_mm"], 4) + 0.0, area_mm2=rd(r["area_mm2"]))
        for f in far: f["gap_mm"] = round(f["gap_mm"], 4) + 0.0
        return {"solids": [{k: v for k, v in s.items() if k[0] != "_"} for s in sol], "touch": touch, "apart": far, **({"partial": True} if partial else {})}
    finally: gmsh.finalize()


def _facing(m, s, t, vs, vt, bt, mem):
    """Face s (the smaller one) of solid vs against face t of solid vt: where their outward normals oppose each other within NEAR, the smallest gap
    (+ clearance, - interference), the largest, and the area of s that lies within TOUCH of t (within NEAR when nothing touches); None when they do not face.
    mem: what is known of the faces so far (_inside, _out)."""
    if (e := _shape(m, s, mem)) and (g := _shape(m, t, mem)) and _never(e, g, mem.get((vs, s), 0) * mem.get((vt, t), 0)): return None
    if ("range", s) not in mem: mem["range", s] = [np.array(x) for x in m.getParametrizationBounds(2, s)]
    lo, hi = mem["range", s]
    def grid(a, b, n):
        c = (np.arange(n) + 0.5) / n; return np.stack(np.meshgrid(a[0] + c * (b[0] - a[0]), a[1] + c * (b[1] - a[1]), indexing="ij"), -1).reshape(-1, 2)
    near = lambda p: (np.maximum(0, np.maximum(bt[:3] - p, p - bt[3:])).max(1) <= NEAR)
    kept = mem.setdefault("grids", {})  # the points of the faces used last: one face is held against many
    if s not in kept:
        if len(kept) >= 200: del kept[next(iter(kept))]
        uv = grid(lo, hi, 2 * N); kept[s] = uv, np.array(m.getValue(2, s, uv.ravel())).reshape(-1, 3)
    uv, p = kept[s]; k = near(p)
    if not k.any(): k = np.linalg.norm(p - np.clip(p, bt[:3], bt[3:]), axis=1); k = k <= k.min() + 1e-9  # smaller than a cell of the grid: look around the nearest one
    d = (hi - lo) / (2 * N); a, b = np.maximum(lo, uv[k].min(0) - 1.5 * d), np.minimum(hi, uv[k].max(0) + 1.5 * d)  # the share of the face near the other one, sampled again
    uv = grid(a, b, N); p = np.array(m.getValue(2, s, uv.ravel())).reshape(-1, 3); k = near(p); uv, p = uv[k], p[k]
    if not len(p): return None
    q, w = _onto(m, t, p, mem)
    gap = np.linalg.norm(q - p, axis=1); k = np.nonzero(gap <= NEAR)[0]
    if len(k): k = k[abs((np.array(m.getNormal(s, uv[k].ravel())).reshape(-1, 3) * np.array(m.getNormal(t, w[k].ravel())).reshape(-1, 3)).sum(1)) > 0.8]  # quick, and most pairs of a file with many solids end here
    k = _inside(m, t, w, _inside(m, s, uv, k, mem), mem)
    if not len(k): return None
    uv, p, q, w = uv[k], p[k], q[k], w[k]
    ns, nt = np.array(m.getNormal(s, uv.ravel())).reshape(-1, 3), np.array(m.getNormal(t, w.ravel())).reshape(-1, 3)
    ns *= _out(m, vs, s, p[0], ns[0], mem); nt *= _out(m, vt, t, q[0], nt[0], mem)
    k = (ns * nt).sum(1) < -0.8
    if not k.any(): return None
    dv = np.array(m.getDerivative(2, s, uv[k].ravel())).reshape(-1, 2, 3); da = np.linalg.norm(np.cross(dv[:, 0], dv[:, 1]), axis=1) * float(np.prod((b - a) / N))
    g = ((q - p) * ns).sum(1)[k]; on = abs(g) <= TOUCH; use = on if on.any() else np.ones(len(g), bool)
    return {"gap_mm": float(g[np.argmin(abs(g))]), "gap_max_mm": float(g[use][np.argmax(abs(g[use]))]), "area_mm2": float(da[use].sum())}


def _never(e, g, out=0):
    """True when no point of face e can face one of face g within NEAR: flat or round faces at an angle, or side by side and further apart, or flat ones that look the same way.
    e, g: their _shape; out: 1 when both normals point out of their solids or both into them, -1 when one does, 0 when that is not known yet."""
    (x, r), (y, q) = [(h[4], h[6][0] if h[0] == "Cylinder" else 0) for h in (e, g)]; n = [h[7] if not k else h[5][1] for h, k in ((e, r), (g, q))]; c = abs(cc := float(n[0] @ n[1])); d = y - x
    if bool(r) != bool(q): return c > 0.7  # a flat face across the axis of a round one
    if not r: return c < 0.79 or cc * out > 0.8 or c > 1 - 1e-10 and abs(float(d @ n[0])) > 1.1 * NEAR
    far = float(np.linalg.norm(d - (d @ n[0]) * n[0])); return c > 1 - 1e-10 and max(far - r - q, abs(r - q) - far) > 1.1 * NEAR


def _shape(m, f, mem):  # (kind, from, to, middle in its parameters, a point on it or on its axis, its two directions, their scales, its normal or the way from the axis to its middle) of a flat or a round face, else None
    if ("shape", f) not in mem:
        g = None; kind = m.getType(2, f)
        if kind in ("Plane", "Cylinder"):
            lo, hi = (np.array(x) for x in m.getParametrizationBounds(2, f)); c = (lo + hi) / 2; x = np.array(m.getValue(2, f, list(c))); D = np.array(m.getDerivative(2, f, list(c))).reshape(2, 3); L = np.linalg.norm(D, axis=1); D = D / L[:, None]
            if abs(D[0] @ D[1]) < 1e-9: g = (kind, lo, hi, c, x, D, L, np.cross(D[0], D[1]))
            if g and kind == "Cylinder":  # L[0] is its radius; a second point tells on which side the axis lies
                e = np.cross(D[0], D[1]); u = 0.25 * (hi[0] - lo[0]); y = np.array(m.getValue(2, f, [c[0] + u, c[1]]))
                ok = [s for s in (1, -1) if np.linalg.norm(x + L[0] * (s * e * (math.cos(u) - 1) + D[0] * math.sin(u)) - y) < 1e-7 * max(1.0, L[0])]; g = (kind, lo, hi, c, x - L[0] * ok[0] * e, D, L, ok[0] * e) if len(ok) == 1 else None
        mem["shape", f] = g
    return mem["shape", f]


def _onto(m, f, p, mem):
    """The points of face f closest to the points p, and their parameters. A plane and a cylinder have a formula; Gmsh searches for each point, which takes most of the time of a file with many solids."""
    if (g := _shape(m, f, mem)) is None: q, w = m.getClosestPoint(2, f, p.ravel()); return np.array(q).reshape(-1, 3), np.array(w).reshape(-1, 2)
    kind, _, _, c, x, D, L = g[:7]; d = p - x; v = d @ D[1]
    if kind == "Plane": u = d @ D[0]; return x + np.outer(u, D[0]) + np.outer(v, D[1]), np.stack([c[0] + u / L[0], c[1] + v / L[1]], 1)
    a = np.arctan2(d @ D[0], d @ g[7])  # within half a turn of the middle, so within the face's own range when it lies on the face
    return x + np.outer(v, D[1]) + L[0] * (np.outer(np.cos(a), g[7]) + np.outer(np.sin(a), D[0])), np.stack([c[0] + a, c[1] + v / L[1]], 1)


def _outline(m, f):
    """The edges of face f in its parameter plane, scaled to 1 x 1: (corner, size, starts, ends, how far the edge may lie from each chord), or None when Gmsh cannot give them."""
    lo, hi = (np.array(x) for x in m.getParametrizationBounds(2, f)); size = hi - lo; A, B, D = [], [], []
    if not (size > 0).all(): return None
    C = sorted({abs(int(c)) for _, c in m.getBoundary([(2, f)], combined=False, oriented=False)}); flat = m.getType(2, f) == "Plane"
    try:
        for c in C:
            a, b = m.getParametrizationBounds(1, c); u = np.linspace(a[0], b[0], 3 if flat and m.getType(1, c) == "Line" else 33 if len(C) <= 40 else 17); had = None
            for side in (0, 1):  # the two sides of a seam are two lines there, any other edge is the same one
                x = (np.array(m.reparametrizeOnSurface(1, c, u, f, side)).reshape(-1, 2) - lo) / size
                if had is not None and abs(x - had).max() < 1e-6: break
                had = x; A.append(x[:-1]); B.append(x[1:]); D.append(np.repeat(np.linalg.norm(x[1:-1:2] - (x[:-2:2] + x[2::2]) / 2, axis=1), 2))
        A, B, D = np.concatenate(A), np.concatenate(B), np.concatenate(D)
    except Exception: return None  # no edge (a whole sphere), or no line for one
    return (lo, size, A, B, D) if np.isfinite(A).all() and np.isfinite(B).all() else None


def _inside(m, f, uv, k, mem):
    """Those of the points k (rows of uv) that lie on face f: counted from its outline, how many edges a line through the point crosses. Gmsh is asked only for a point
    close to an edge, or where the outline is not closed, and once for one point on the face and one beside it: another answer there, and it is asked for all."""
    if not len(k): return k
    ask = lambda p: bool(m.isInside(2, f, p, True)); g = mem.setdefault(f, {"line": _outline(m, f), "seen": set()})
    if g["line"] is not None:
        lo, size, A, B, D = g["line"]; on, sure, far = [], [], []
        for x in np.array_split((uv[k] - lo) / size, max(1, len(k) * len(A) // 200000)):
            x, y = x[:, :1], x[:, 1:]; d = B - A; up = (A[:, 1] > y) != (B[:, 1] > y); at = A[:, 0] + (y - A[:, 1]) * d[:, 0] / np.where(d[:, 1] == 0, 1, d[:, 1]); right, left = (up & (at > x)).sum(1), (up & (at <= x)).sum(1)
            t = np.clip(((x - A[:, 0]) * d[:, 0] + (y - A[:, 1]) * d[:, 1]) / np.maximum((d * d).sum(1), 1e-30), 0, 1); r = (np.hypot(x - A[:, 0] - t * d[:, 0], y - A[:, 1] - t * d[:, 1]) - D).min(1)
            on.append(right % 2 == 1); sure.append((r > 1e-4) & ((right + left) % 2 == 0)); far.append(r)
        on, sure, far = map(np.concatenate, (on, sure, far))
        for v in {True, False} - g["seen"]:
            if (c := np.nonzero(sure & (on == v))[0]).size:
                g["seen"].add(v)
                if ask(uv[k[c[np.argmax(far[c])]]]) != v: g["line"] = None
        if g["line"] is not None:
            for i in np.nonzero(~sure)[0]: on[i] = ask(uv[k[i]])
            return k[on]
    n = m.isInside(2, f, uv[k].ravel(), True)  # Gmsh counts a whole list in one call; when only some of it is inside, each point is asked once
    return k if n == len(k) else k[:0] if not n else k[[ask(p) for p in uv[k]]]


def _out(m, v, f, p, n, mem):  # +1 when n, the normal Gmsh gives face f, points out of solid v at its point p: the same all over the face
    if (v, f) in mem: return mem[v, f]
    for e in (1e-3, 1e-2, 1e-4):
        a, b = m.isInside(3, v, list(p - e * n)), m.isInside(3, v, list(p + e * n))
        if bool(a) != bool(b): mem[v, f] = 1.0 if a else -1.0; return mem[v, f]
    return 1.0


# --- what the survey says, and the setup it proposes
def _name(A, i):
    s = A["solids"][i]
    if s["file"] != "PART": return s["file"] + (f" solid {s['solid']}" if sum(x["file"] == s["file"] for x in A["solids"]) > 1 else "")
    return f"solid {s['solid']}" if sum(x["file"] == "PART" for x in A["solids"]) > 1 else "PART"


def say(A):
    """The survey in plain lines: the solids, the pairs that touch (faces, area, gap), and the ones that do not."""
    out = []
    for i, s in enumerate(A["solids"]):
        b = s["bbox"]; f = s["faces"]; r = f"{f[0]}..{f[-1]}" if len(f) > 1 and f == list(range(f[0], f[-1] + 1)) else ", ".join(map(str, f))
        out.append(f"{_name(A, i)}: {s['volume_mm3']:.6g} mm3, faces {r}, " + " ".join(f"{a} {b[k]:g} to {b[k + 3]:g}" for k, a in enumerate("xyz")))
    for t in A["touch"]:
        a, b = _name(A, t["a"]), _name(A, t["b"])
        for f in t["faces"][:8]:
            g = f["gap_mm"]; how = f"touches, {f['area_mm2']:.4g} mm2" if abs(g) <= TOUCH else f"does not touch, gap {g:g} mm" if g > 0 else f"overlaps by {-g:g} mm"
            out.append(f"{a} face {f['a']} and {b} face {f['b']} ({f['type']}): {how}" + (f" (gap {g:g} mm)" if abs(g) <= TOUCH else ""))
        if len(t["faces"]) > 8: out.append(f"{a} and {b}: {len(t['faces']) - 8} more face pairs in cad/assembly.json")
    out += [f"{_name(A, t['a'])} and {_name(A, t['b'])}: " + (f"do not touch, {t['gap_mm']:g} mm apart" if t["gap_mm"] > 0 else "run into each other or meet at an edge or point: no faces that lie on each other") for t in A["apart"]]
    if A.get("partial"): out.append(f"The search for touching faces stopped after {LIMIT_S} s: pairs may be missing")
    return out


def propose(A, SU=None, kind="bonded", taken=()):  # kind: or a function of the pair; taken: names of bodies that are in use
    """The part of a setup that treats every solid as a body and joins the ones that touch: to be checked, and changed to "contact" where parts can slide or
    lift. Materials are the setup's own where it has them, else left to fill in."""
    SU = SU or {}; body = {}; mates = []; many = sum(s["file"] == "PART" for s in A["solids"]) > 1; n_ = {}
    known = {(m.get("step"), m.get("solid")): m for m in SU.get("mating_parts") or [] if isinstance(m, dict)}
    p0 = SU.get("part_solid") or 1; mat = lambda m: (m or {}).get("material") or "SET ITS MATERIAL"
    own, used = [s for s in A["solids"] if s["file"] == "PART"], {*taken, *(s["file"] for s in A["solids"])}; first = named(own, used)
    call = named(own, {*used, *(m.get("name") for m in known.values() if m.get("step") or first.get(m.get("solid"), ("",))[0] != m.get("name"))})  # a part that has its own name already keeps it from nobody but the others
    for i, s in enumerate(A["solids"]):
        if s["file"] == "PART":
            if s["solid"] == p0: body[i] = "PART"; continue
            m = known.get((None, s["solid"])); body[i] = m["name"] if m else call[s["solid"]][0]
            mates.append(m or {"name": body[i], "solid": s["solid"], "material": mat(None)})
        else:
            two = sum(x["file"] == s["file"] for x in A["solids"]) > 1
            m = next((m for m in known.values() if m.get("name") == s["file"] and m.get("solid", 1) == s["solid"]), None); body[i] = s["file"] + (f"_{s['solid']}" if two and s["solid"] > 1 else "")
            mates.append(m or {"name": body[i], **({"step": f"inputs/{s['file']}.step", "solid": s["solid"]} if two else {}), "material": mat(None)})
    reg, con = {}, []
    for t in A["touch"]:
        if not t["touch"]: continue
        a, b = body[t["a"]], body[t["b"]]; as_ = kind(t) if callable(kind) else kind; on = [f for f in t["faces"] if abs(f["gap_mm"]) <= TOUCH]
        for x, y, side in ((a, b, "a"), (b, a, "b")): reg[f"{x}_TO_{y}"] = {"faces": sorted({f[side] for f in on}), **({"body": x} if x != "PART" else {})}
        con.append({"name": f"{a}_{b}", "type": as_, "a": f"{a}_TO_{b}", "b": f"{b}_TO_{a}", **({"friction": 0.15} if as_ == "contact" else {})})
    return {**({"part_solid": p0} if many else {}), "mating_parts": mates, "regions": reg, "connections": con}


def _joined(SU):  # the pairs of bodies that some connection joins
    R = SU.get("regions") or {}
    return {frozenset(connections.body_of(R, c[k]) for k in ("a", "b", "head", "thread") if c.get(k)) for c in SU.get("connections") or [] if isinstance(c, dict)}


def notice(P, SU, count):
    """What a run or an import must say about the solids of the files: {"count", "touch", "treated", "unused"?, "note"?}, or None when there is one solid and
    every body that touches another is connected to it. count: the solids of the part's STEP. treated: the setup picks the Part's solid."""
    mates = [m for m in SU.get("mating_parts") or [] if isinstance(m, dict)]
    if not count or count < 2 and not mates: return None
    try: A = survey(P, SU)
    except Exception as ex: A = {"solids": [], "touch": [], "error": f"{type(ex).__name__}: {ex}"}
    S, on, said, left = A["solids"], [t for t in A["touch"] if t["touch"]], [], []
    who = {("PART", k): "PART" for k in range(1, count + 1)} if not SU.get("part_solid") else {("PART", SU["part_solid"]): "PART"}
    for m in mates: who[(m.get("name"), m.get("solid", 1)) if m.get("step") else ("PART", m.get("solid"))] = m.get("name")
    pair = lambda t: [S[t[k]] for k in "ab"]; mine = [t for t in on if _own(A, t)]
    if count > 1 and SU.get("part_solid"):
        used = [k for f, k in who if f == "PART"]; left = [k for k in range(1, count + 1) if k not in used]
        if left: said.append(f"The STEP has {count} solids, and the model has {count - len(left)} of them. " + left_words(A, SU).rstrip("."))
    elif count > 1:
        where = "whether they touch could not be found out" if A.get("error") else "none of them touch" if not mine else (f"{'they touch' if count == 2 else 'solids ' + ', '.join(' and '.join(str(s['solid']) for s in pair(t)) for t in mine[:6]) + ' touch'}" + (f" and {len(mine) - 6} more pairs" if len(mine) > 6 else ""))
        said.append(f"The STEP has {count} solids and {where}. The setup does not say how to treat them: they are meshed as separate pieces of one part and nothing joins them, so no force passes from one to the other. Pick the Part with \"part_solid\", make the others mating parts with \"solid\", and connect them (inspect_part proposes the connections)")
    for m in mates:
        if m.get("step") and not m.get("solid") and (n := sum(s["file"] == m.get("name") for s in S)) > 1: said.append(f"The STEP of mating part {m['name']} has {n} solids and the setup picks none of them: they are meshed as separate pieces of one body and nothing joins them. Pick one with \"solid\", and add the others as mating parts of their own")
    firm = sum(v == "bonded" and b <= set(_with(SU).values()) for b, v in _how(SU).items()) if count > 1 else 0; firm = f"{firm} pair{'s' if firm > 1 else ''} of parts {'are' if firm > 1 else 'is'} joined firmly. They cannot slide or open here, so their screws or welds are not checked" if firm else ""
    if firm: said.append(firm)
    tied = _joined(SU); loose = list(dict.fromkeys(tuple(p) for t in on if None not in (p := [who.get((s["file"], s["solid"])) for s in pair(t)]) and p[0] != p[1] and frozenset(p) not in tied))
    if loose: said.append("No connection joins " + ", ".join(" and ".join(p) for p in loose[:6]) + (f" and {len(loose) - 6} more pairs" if len(loose) > 6 else "") + ", though they touch: no force passes between them there")
    return {"count": count, "touch": None if A.get("error") else bool(mine) if count > 1 else bool(on), "treated": count < 2 or bool(SU.get("part_solid")), **({"firm": firm + "."} if firm else {}), **({"unused": left, "left": left_words(A, SU)} if left else {}), **({"note": ". ".join(said)} if said else {})} if said or count > 1 else None


def words(P, SU):
    """The lines inspect_part and import_step answer with, from the survey kept in cad/assembly.json; [] when there is one solid and no other body."""
    A = survey(P, SU)
    if len(A["solids"]) < 2: return []
    n = notice(P, SU, sum(s["file"] == "PART" for s in A["solids"])); L = ([n["note"] + "."] if n and n.get("note") else []) + say(A)
    if any(t["touch"] for t in A["touch"]) or sum(s["file"] == "PART" for s in A["solids"]) > 1:
        L += ["Proposed setup parts, for the user to confirm: every touching pair bonded (glued, never separates). Where two parts can slide or lift off, change \"type\" to \"contact\" and add \"friction\" (static runs, and vibration runs with a \"preload\" step); a bolt or a pin is a connection of its own. Give every body its material, and \"criteria\": {\"sf_required\": ...} where it must be judged:", json.dumps(propose(A, SU))]
    return L


# --- the choice on the page: every solid a part of its own, or only one of them
MANY = 20  # from here the page says what joining all of them takes


def _pieces(A):
    """The solids of the part's STEP that hang together already, as lists of their numbers: two solids that share a face are meshed as one piece."""
    n = [s["solid"] for s in A["solids"] if s["file"] == "PART"]; of = {k: k for k in n}
    for t in A["touch"]:
        a, b = A["solids"][t["a"]], A["solids"][t["b"]]
        if a["file"] == b["file"] == "PART" and set(a["faces"]) & set(b["faces"]): x, y = of[a["solid"]], of[b["solid"]]; of = {k: x if v == y else v for k, v in of.items()}
    return [[k for k in n if of[k] == v] for v in dict.fromkeys(of.values())]


def _and(L): return " and ".join([", ".join(L[:-1]), L[-1]] if len(L) > 1 else L)


def lies(SU):
    """How two solids can meet when nobody said they were joined: "yes", they lie on each other; "can", they may, but bonded is the start, because heat passes a contact only with a number for it; "no", this analysis takes bonds only."""
    an = SU.get("analysis") or "static"; return "yes" if an in ("static", "transient") or SU.get("preload") is not None and an != "buckle" else "can" if an in ("thermal", "thermal_stress") else "no"


def _held(A, SU, leave=()):
    """[{"pair": two solids of the part's STEP that touch, "as": "contact" or "bonded" when nobody says otherwise}]. Only what a screw presses together lies on each other, as long as the model has the screw: the rest starts
    bonded, because nothing would hold it there. Two solids that share a face were made as one piece in the CAD: bonded."""
    screwed = {frozenset(p) for k, L in _holds(A).items() if k not in leave for p in L if _through(A, k, *p)}
    S = A["solids"]; own = [(S[t["a"]], S[t["b"]]) for t in A["touch"] if t["touch"] and S[t["a"]]["file"] == S[t["b"]]["file"] == "PART"]
    return [{"pair": [a["solid"], b["solid"]], "as": "contact" if lies(SU) == "yes" and frozenset((a["solid"], b["solid"])) in screwed and not set(a["faces"]) & set(b["faces"]) else "bonded"} for a, b in own]


def _own(A, t): return all(A["solids"][t[k]]["file"] == "PART" for k in "ab")


def _into(A):
    """[[solid, solid, share of the smaller one inside the other, None when it is not known]]: pairs of the part's STEP that run into each other and have no faces that lie on each other."""
    S = A["solids"]; deep = lambda t: all(min(S[t["a"]]["bbox"][i + 3], S[t["b"]]["bbox"][i + 3]) - max(S[t["a"]]["bbox"][i], S[t["b"]]["bbox"][i]) > TOUCH for i in range(3))  # else they meet at an edge or a point
    hit = lambda t, far: t["over"] > SLIGHT if "over" in t else t["gap_mm"] <= 0 and deep(t) if far else not t["touch"] and t["gap_mm"] < 0
    return [[S[t["a"]]["solid"], S[t["b"]]["solid"], t.get("over")] for far, L in ((True, A["apart"]), (False, A["touch"])) for t in L if _own(A, t) and (far or not t["touch"]) and hit(t, far)]


def _through(A, k, a, b):
    """Solid k goes through a and b, and is smaller than both: a screw or a pin in two plates, not an axle that carries a bushing and a collar."""
    S = {s["solid"]: s for s in A["solids"] if s["file"] == "PART"}
    return all(S[k]["volume_mm3"] < S[s]["volume_mm3"] and all(min(S[k]["bbox"][i + 3], S[s]["bbox"][i + 3]) - max(S[k]["bbox"][i], S[s]["bbox"][i]) > TOUCH for i in range(3)) for s in (a, b))


def _holds(A):
    """{solid: [[a, b]]}: the pairs that touch each other at the place where that solid is, with the solid at both of them, or at one and through the other with air around it. It may be what holds them together: a screw, a pin, a rivet."""
    S = {s["solid"]: s for s in A["solids"] if s["file"] == "PART"}; on = [sorted(A["solids"][t[k]]["solid"] for k in "ab") for t in A["touch"] if t["touch"] and _own(A, t)]; near = {k: set() for k in S}; out = {}
    for a, b in on + [p[:2] for p in _into(A)]: near[a].add(b); near[b].add(a)
    meet = lambda *L: all(min(S[k]["bbox"][i + 3] for k in L) - max(S[k]["bbox"][i] for k in L) > -TOUCH for i in range(3))
    for k in S:
        if L := [p for p in on if k not in p and meet(k, *p) and (set(p) <= near[k] or set(p) & near[k] and _through(A, k, *p))]: out[k] = L
    return out


FASTENER = re.compile(r"(?i)\b(screw|bolt|nut|washer|rivet|stud|dowel|circlip|fastener|shcs)s?\b|^(din|iso) ?\d|^m\d+( ?x ?\d+)?\b")


def _screws(A, holds):
    """The solids that look like screws, nuts, washers and pins: small, and by their name or because they go through two parts and are as wide as deep. Only offered together, never left out by themselves."""
    S = [s for s in A["solids"] if s["file"] == "PART"]; small = 0.05 * sum(s["volume_mm3"] for s in S); out = []
    for s in S:
        if s["volume_mm3"] > small: continue
        d = sorted(s["bbox"][i + 3] - s["bbox"][i] for i in range(3)); two = d[1] <= 1.16 * d[0] and d[2] > 1.16 * d[1]  # a hexagon is 1.155 times as wide over its corners
        if FASTENER.search(re.sub(r"[_\-.]+", " ", s.get("name", ""))) or two and any(_through(A, s["solid"], *p) for p in holds.get(s["solid"], [])): out.append(s["solid"])
    return out if len(out) < len(S) else []


def _with(SU):  # {solid of the part's STEP: its body} once the setup says what they are
    return {SU["part_solid"]: "PART", **{m["solid"]: m.get("name") for m in SU.get("mating_parts") or [] if isinstance(m, dict) and m.get("solid") and not m.get("step")}} if SU.get("part_solid") else {}


def shown(P, SU):  # {body: the name the page shows} of the solids of the part's STEP; {} when the file was not looked at
    if not (on := _with(SU)): return {}
    try: call = named([s for s in (_kept(P, _key(files(P, SU))) or {"solids": _names(os.path.join(P, "cad", "part.step"))})["solids"] if s["file"] == "PART"])
    except Exception: return {}
    return {b: call[k][1] for k, b in on.items() if k in call}


def _names(step):  # the solids of the part's STEP by number and name alone, as in _look: a live update needs no more, and where they touch takes twenty times longer
    import gmsh
    gmsh.initialize(interruptible=False); gmsh.option.setNumber("General.Terminal", 0)
    try: gmsh.model.occ.importShapes(os.path.abspath(step)); gmsh.model.occ.synchronize(); return [{"file": "PART", "solid": i, "name": _title(gmsh.model.getEntityName(3, v))} for i, (_, v) in enumerate(gmsh.model.getEntities(3), 1)]
    finally: gmsh.finalize()


def _how(SU):  # {two bodies: "contact" or "bonded"}, as the setup joins them
    return {b: c["type"] for c in SU.get("connections") or [] if isinstance(c, dict) and c.get("type") in ("contact", "bonded") for b in _joined({**SU, "connections": [c]})}


PULLS = 0.05  # a bond pulls when this share of what goes through it pulls its parts apart; below it is the unevenness at the edge of a pressed joint


def pulled(bonds, SU, call=None):
    """The firm pairs that are pulled apart, by the load or a tightened bolt, by name with the force: there a gap would open that the bond hides. bonds: Connections.bond_forces.
    call: {body: the name the page shows}, or a function that gives it, asked only when a pair is pulled apart. "" when every pair is only pressed or sheared."""
    most, worst = {}, {}
    for o in bonds.values():
        for st, f in o.items(): most[st] = max(most.get(st, 0.0), f["through_N"])
    for c in SU.get("connections") or []:
        for st, f in bonds.get(c.get("name"), {}).items():
            if f["pull_N"] <= PULLS * f["through_N"] or f["pull_N"] <= 0.01 * most[st]: continue  # a joint that carries next to nothing beside the others
            for b in _joined({**SU, "connections": [c]}):
                if f["pull_N"] > worst.get(b, (0, 0))[0]: worst[b] = f["pull_N"], f["press_N"]
    if not worst: return ""
    call = (call() if callable(call) else call) or {}; say = lambda b: call.get(b) or ("the part" if b == "PART" else str(b).replace("_", " ").capitalize()); L = sorted(worst.items(), key=lambda x: -x[1][0])
    more = f"{len(L) - 6} more pairs" if len(L) > 6 else ""; one = [(" and ".join(sorted(map(say, b))), f" ({float(f'{p:.2g}'):.10g} N{'' if p > q else ' in part of the joint'})") for b, (p, q) in L[:6]]
    said = " are pulled apart".join(one[0]) if len(one) == 1 else f"Pulled apart: {', '.join(map(''.join, one))}{' and ' + more if more else ''}"
    return f"{said[0].upper()}{said[1:]}. Parts joined firmly cannot slide or open here, and what their screws or welds carry is not checked. To see a gap, use a contact."


def joint_words(L):  # ["bonded", "contact", ...], one for each pair: how many are held in which way
    n, m = L.count("bonded"), L.count("contact"); w = lambda k: f"{k} pair{'' if k == 1 else 's'}"
    return (f"{w(n)} joined firmly, {m} {'lies' if m == 1 else 'lie'} on each other." if n and m else f"{w(n)} joined firmly." if n else f"{w(m)} {'lies' if m == 1 else 'lie'} on each other.")


def left_words(A, SU):
    """What the model leaves out of the part's STEP, and how the parts that were held by it are joined now; "" when nothing is left out."""
    of = _with(SU); S = [s for s in A["solids"] if s["file"] == "PART"]; out = [s for s in S if s["solid"] not in of]
    if not of or not out: return ""
    n = {}; call = named(S); how = _how(SU)
    for s in out: n.setdefault(s.get("name") or call[s["solid"]][1], []).append(s)
    L = [f"{len(v)} × {k}" if len(v) > 1 else call[v[0]["solid"]][1] for k, v in n.items()]; held = {tuple(p) for k, v in _holds(A).items() if k not in of for p in v if set(p) <= set(of)}; bolted = _joined({**SU, "connections": [c for c in SU.get("connections") or [] if isinstance(c, dict) and c.get("type") in ("bolt", "pin")]}); held = {p for p in held if frozenset(of[k] for k in p) not in bolted}; firm = sum(how.get(frozenset(of[k] for k in p)) == "bonded" for p in held); it = "it" if len(out) == 1 else "they"
    return f"Left out: {_and(L[:6] + ([f'{len(L) - 6} more'] if len(L) > 6 else []))}." + ("" if not held else f" The parts {it} held are joined firmly." if firm == len(held) else f" The parts {it} held lie on each other, and nothing presses them together." if not firm else f" Of the {len(held)} pairs {it} held, {firm} {'is' if firm == 1 else 'are'} joined firmly.")


def choice(A, SU=None):
    """What the page says about a STEP with several solids: {"count", "solids": [{solid, name, bbox, volume_mm3, faces}], "several": they are separate pieces, whatever the setup says, "open": nobody has said yet what they are,
    "loose": with this setup a piece is held by nothing, "pairs", "lies": what touches and how it is held together once each is a part ("free": the setup joins those two by nothing), "text", "used": the solids the model has}. None for one solid."""
    S = [s for s in A["solids"] if s["file"] == "PART"]; SU = SU if isinstance(SU, dict) else {}; n = len(S)
    if n < 2: return None
    call = named(S); pieces = _pieces(A); mates = [m for m in SU.get("mating_parts") or [] if isinstance(m, dict)]; open_ = len(pieces) > 1 and not SU.get("part_solid") and not any(SU.get(k) for k in ("shell", "topology", "frame"))
    used = [SU["part_solid"], *(m["solid"] for m in mates if m.get("solid") and not m.get("step"))] if SU.get("part_solid") else [s["solid"] for s in S]
    pair = lambda t: tuple(A["solids"][t[k]] for k in "ab"); num = lambda t: tuple(s["solid"] for s in pair(t))
    on = [num(t) for t in A["touch"] if t["touch"] and _own(A, t)]
    into = _into(A); vol = {s["solid"]: s["volume_mm3"] for s in S}; bad = [p for p in into if p[2] is None or p[2] > THREAD]; out = set()
    for a, b, _ in into if n > 2 and not bad else []:  # where a thread is drawn at its full size the smaller of the two starts left out
        if not {a, b} & out: out.add(min((a, b), key=lambda k: (vol[k], -k)))
    alone = [s["solid"] for s in S if not any(s["solid"] in p for p in on)]
    text = f"This file has {n} solids. "
    if into:
        p = (bad or into)[0]; more = len(bad or into) - 1; two = f"{call[p[0]][1]} and {call[p[1]][1]} run into each other" + (f", and {more} more pair{'s' if more > 1 else ''} do{'' if more > 1 else 'es'}" if more else "")
        if out: text += f"{two}, as a screw does in its thread. So the smaller one starts left out, and what it held starts joined firmly."
        else: text += two + (f": {100 * p[2]:.0f} % of the smaller one lies inside the other. A thread takes at most {100 * THREAD:.0f} %, so this looks like a fault in the drawing" if p[2] and p[2] > THREAD else ", so they cannot be joined where they touch") + (". Correct that in the CAD, or use only one." if n < 3 else ". Correct that in the CAD, or leave one of the two out.")
    elif not on: text += "None of them touch. Use only one, or make each a part and join them yourself."
    elif alone: text += f"{'Solid' if len(alone) == 1 else 'Solids'} {_and([str(k) for k in alone[:6]] + ([f'{len(alone) - 6} more'] if len(alone) > 6 else []))} touch{'es' if len(alone) == 1 else ''} no other one, and nothing joins the rest yet."
    else: text += "They touch, but nothing joins them yet."
    if n >= MANY and not into: text += f" A check of {n} parts takes long. Leave out what carries nothing, such as screws and pins."
    if A.get("partial"): text += f" The search for touching faces stopped after {LIMIT_S} s, so some joints may be missing."
    def hit(spec, deep=0):  # the solids a region can lie on; None: all of them
        if isinstance(spec, str): return hit((SU.get("regions") or {}).get(spec), deep + 1) if deep < 20 else None
        if not isinstance(spec, dict): return None
        if isinstance(spec.get("faces"), list): return {s["solid"] for s in S if set(s["faces"]) & set(spec["faces"])}
        in_ = [hit(x, deep + 1) for k in ("and", "or") for x in spec.get(k) or []]
        return None if not in_ or "or" in spec and None in in_ else set().union(*in_) if "or" in spec else next((x for x in in_ if x is not None), None)
    held = [hit(b.get("region")) for b in SU.get("bcs") or [] if isinstance(b, dict)]
    loose_ = [p for p in pieces if not any(h is None or h & set(p) for h in held)] if open_ and held else []
    of = _with(SU); how = _how(SU); gone = [s["solid"] for s in S if s["solid"] not in of] if of else ()
    held_ = [{**h, "as": now or h["as"], **({"free": True} if of and not now else {})} for h in _held(A, SU, gone) for now in [how.get(frozenset(of.get(k) for k in h["pair"]))]]
    return {"count": n, "into": [p[:2] for p in into], "out": sorted(out), "holds": (H := _holds(A)), "screws": _screws(A, H), "left": left_words(A, SU), "solids": [{"name": call[s["solid"]][1], **{k: s[k] for k in ("solid", "bbox", "volume_mm3", "faces")}} for s in S], "several": len(pieces) > 1, "open": open_, "loose": sum(loose_, []), "touch": bool(on), "overlap": bool(into), "pairs": held_, "lies": lies(SU), "text": text, "used": used}


def undecided(P, SU):
    """The sentence a check of a setup is refused with while a piece of its STEP is held by nothing and nobody has said what the solids are; "" when it can run."""
    c = choice(A, SU) if SU.get("analysis") not in ("thermal", "frame") and (A := load(P)) else None
    return CHOOSE.format(n=c["count"]) if c and c["open"] and c["loose"] else ""


CHOOSE = "This file has {n} solids and nothing joins them, so a load on one does not reach the others. Say what they are."


def settle(SU, A, only=None, joins=None, leave=()):
    """The whole setup after the choice, and what is said about it: every solid of the part's STEP a body, or solid `only` alone. Where two touch they lie on each other or are bonded: joins {"1-2": "bonded"}, else as the setup has it, or as _held says. leave: solids the model does without. The Part is
    the largest solid. A setup that was settled before is settled again: a part that stays keeps its name, its material and its limits, and a joint that stays the same is kept as it is. What was set on faces before stays on the same faces (their ids are the file's) and gets the body they are on."""
    SU = json.loads(json.dumps(SU)); S = [s for s in A["solids"] if s["file"] == "PART"]; has = {s["solid"]: set(s["faces"]) for s in S}; n_all = len(S)
    if odd := [k for k in [*([] if only is None else [only]), *leave] if k not in has]: raise AssemblyError(f"The file has no solid {odd[0]}: it has 1 to {n_all}")
    S = [s for s in S if s["solid"] not in leave]; old = _with(SU); was = {b: k for k, b in old.items()}; inner = [m for m in SU.get("mating_parts") or [] if isinstance(m, dict) and m.get("solid") and not m.get("step")]
    if not S: raise AssemblyError("Keep at least one part")
    p0 = only or (SU["part_solid"] if SU.get("part_solid") in [s["solid"] for s in S] else max(S, key=lambda s: float(f"{s['volume_mm3']:.6g}"))["solid"]); gone_ = []; mates = [m for m in SU.get("mating_parts") or [] if isinstance(m, dict) and m.get("step")]
    if old and p0 != SU["part_solid"] and (m := next((m for m in inner if m["solid"] == p0), {})).get("material"): SU["material"] = m["material"]
    if only: new = {"part_solid": only, "mating_parts": mates, "regions": {}, "connections": []}
    else:
        ix = [i for i, s in enumerate(A["solids"]) if s["file"] == "PART" and s["solid"] not in leave]; at = {i: j for j, i in enumerate(ix)}; pairs = lambda L: [{**t, "a": at[t["a"]], "b": at[t["b"]]} for t in L if t["a"] in at and t["b"] in at]
        kept = _how(SU); full = [h["as"] for h in _held(A, SU)]  # nobody says: as the setup has it, unless the screw of that pair is left out now
        how = {tuple(h["pair"]): (joins or {}).get("-".join(map(str, h["pair"]))) or h["as"] == f and kept.get(frozenset(old.get(k) for k in h["pair"])) or h["as"] for h, f in zip(_held(A, SU, leave), full)}
        new = propose({**A, "solids": S, "touch": pairs(A["touch"]), "apart": []}, {"part_solid": p0, "mating_parts": inner}, lambda t: how[S[t["a"]]["solid"], S[t["b"]]["solid"]], {m["name"] for m in mates})
        for m in new["mating_parts"]:
            if any(m is x for x in inner): continue
            m.pop("material")
            if SU.get("material"): m["material"] = json.loads(json.dumps(SU["material"]))
            if req := (SU.get("criteria") or {}).get("sf_required"): m["criteria"] = {"sf_required": req}
        new["mating_parts"] = mates + new["mating_parts"]
    name = {p0: "PART", **{m["solid"]: m["name"] for m in new["mating_parts"] if not m.get("step")}}; own = {m["name"] for m in mates}
    # the joints of a setup that was settled before: one between two solids that touch is made again, or kept where its kind stays; one of a part that is gone goes with it
    fresh = {frozenset(b): c for c in new["connections"] for b in _joined({**new, "connections": [c]})}; stay = []
    for c in SU.get("connections") or []:
        ends = [b for b in _joined({**SU, "connections": [c]})] if isinstance(c, dict) and old else []; ks = [was[b] for b in (ends[0] if ends else ()) if b in was]; to = frozenset(name.get(was[b], "") if b in was else b for b in (ends[0] if ends else ()))
        if ks and "" in to: gone_.append(str(c.get("name") or "a connection")) if c.get("type") not in ("contact", "bonded") else None; dead = True
        elif c.get("type") in ("contact", "bonded") and to in fresh: dead = c["type"] != fresh[to]["type"]; dead or new["connections"].remove(fresh[to])
        else: dead = False
        if not dead: stay.append(c); continue
        for k in "ab":
            if isinstance(r := c.get(k), str) and "_TO_" in r and json.dumps(SU).count(json.dumps(r)) == 2: (SU.get("regions") or {}).pop(r, None)
    if SU.get("connections"): SU["connections"] = stay
    def bare(y): return {k: v for k, v in y.items() if (k, v) != ("body", "PART")}
    def join(ys, k="or"):  # several regions as one: with one body it is said once, with more every one says its own
        bs = {y.get("body", "*") for y in ys if isinstance(y, dict)}; one = bs - {"*"} if k == "and" else bs
        if len(one) != 1 or one == {"*"} or len(bs) < len(ys) and any(isinstance(y, str) for y in ys): return {k: ys, "body": "*"}
        return {k: [{a: b for a, b in y.items() if a != "body"} for y in ys], "body": next(iter(one))}
    def now(b): return name.get(was[b]) if b in was else b  # what the body b is called now, None when it is gone
    def spec(x, b=None):  # -> the region with its body said, "PART" too; None when nothing of it is left. A region that is no list of faces took in every solid
        if not isinstance(x, dict) or x.get("body") in own: return x
        b = x.get("body", b); rest = {k: v for k, v in x.items() if k not in ("faces", "body", "and", "or", "not")}
        if isinstance(x.get("faces"), list):
            on = {}
            for f in x["faces"]: on.setdefault(name.get(next((k for k in (p0, *has) if f in has[k]), p0)), []).append(f)
            on.pop(None, None); L = [{"faces": fs, **rest, "body": b} for b, fs in on.items()]; return None if not L else L[0] if len(L) == 1 else join(L)
        k = next((k for k in ("and", "or", "not") if k in x), None)
        whole = now(b or ("PART" if only or old else "*"))
        if whole is None: return None
        if not k: return {**x, "body": whole}
        L = [spec(y, b) for y in x[k]]
        if k == "and" and None in L or not (L := [y for y in L if y is not None]): return None
        return {**rest, **join(L, k)} if k != "not" else {**rest, k: L, "body": whole}
    def region(x): y = spec(x); return bare(y) if isinstance(y, dict) else y
    R = {n: region(r) for n, r in (SU.get("regions") or {}).items()}; lost = {n for n, r in R.items() if r is None}; SU["regions"] = {n: r for n, r in R.items() if r is not None}
    moved = {l.get("support") for l in [*(SU.get("loads") or []), *(l for t in SU.get("steps") or [] if isinstance(t, dict) for l in t.get("loads") or [])] if isinstance(l, dict) and l.get("type") == "move"}
    def rows(L, kind):
        out = []
        for i, x in enumerate(L or []):
            r = x.get("region") if isinstance(x, dict) else None
            if r is None: out.append(x); continue
            y = None if isinstance(r, str) and r in lost else region(r)
            if y is None: gone_.append(str(x.get("name") or f"{'support' if kind == 'bcs' else 'load'} {i + 1}")); continue
            split = kind == "bcs" and isinstance(r, dict) and "faces" in r and "or" in y and not any(k in x for k in ("coupling", "cyl")) and x.get("name") not in moved
            out += [{**x, **({"name": f"{x['name']} {j + 1}"} if j and x.get("name") else {}), "region": bare(z)} for j, z in enumerate(y["or"])] if split else [{**x, "region": y}]
        return out
    for k in ("bcs", "loads"):
        if k in SU: SU[k] = rows(SU[k], k)
    for c in SU.get("connections") or []:
        for k in ("a", "b", "head", "thread"):
            if old and isinstance(c, dict) and isinstance(c.get(k), dict): c[k] = region(c[k])
    for t in SU.get("steps") or []:
        if isinstance(t, dict) and "loads" in t: t["loads"] = rows(t["loads"], "loads")
    if isinstance(SU.get("preload"), list): SU["preload"] = rows(SU["preload"], "loads")
    for n, p in list((SU.get("probes") or {}).items()):
        if isinstance(p, dict) and isinstance(p.get("region"), dict):
            y = region(p["region"])
            if y is None: del SU["probes"][n]; gone_.append(n)
            else: p["region"] = y
        elif isinstance(p, dict) and p.get("region") in lost: del SU["probes"][n]; gone_.append(n)
    cr = SU.get("criteria") if isinstance(SU.get("criteria"), dict) else {}
    if isinstance(cr.get("exclude"), list):  # each body leaves out its own zones
        keep = []
        for x in cr["exclude"]:
            wrap = isinstance(x, dict) and ("region" in x or "distance_mm" in x); r = x.get("region") if wrap else x; y = spec(r)
            for z in [] if y is None else y["or"] if isinstance(r, dict) and "faces" in r and "or" in y else [y]:
                m = next((m for m in new["mating_parts"] if isinstance(z, dict) and m["name"] == z.get("body")), None); z = {k: v for k, v in z.items() if k != "body"} if isinstance(z, dict) else z
                (m.setdefault("criteria", {}).setdefault("exclude", []) if m else keep).append({**x, "region": z} if wrap else z)
        cr["exclude"] = keep
        if not keep: del cr["exclude"]
    SU["part_solid"] = p0
    if new["mating_parts"]: SU["mating_parts"] = new["mating_parts"]
    else: SU.pop("mating_parts", None)
    SU["regions"] = {**SU["regions"], **new["regions"]}
    if new["connections"] or SU.get("connections"): SU["connections"] = [*(SU.get("connections") or []), *new["connections"]]
    if not SU["regions"]: del SU["regions"]
    if only: said = f"Only solid {only} is used now. The other {n_all - 1} {'is' if n_all == 2 else 'are'} left out."
    else:
        on = {A["solids"][t[k]]["solid"] for t in A["touch"] if t["touch"] and t["a"] in at and t["b"] in at for k in "ab"}; apart_ = [k for k in has if k not in on and k not in leave]; call = named([s for s in A["solids"] if s["file"] == "PART"])
        how = list(_how({**SU, "connections": [c for c in SU.get("connections") or [] if isinstance(c, dict)]}).values()); said = f"{len(S)} parts now." + (f" {joint_words(how)}" if how else "") + (f" Nothing touches {_and([call[k][1] for k in apart_[:6]] + ([f'{len(apart_) - 6} more'] if len(apart_) > 6 else []))}: join {'it' if len(apart_) == 1 else 'them'} yourself, or remove {'it' if len(apart_) == 1 else 'them'}." if apart_ else "") + (" " + w if (w := left_words(A, SU)) else "")
    return SU, said + (f" Removed, because it sat on a solid that is left out: {', '.join(gone_)}." if gone_ else "")


# --- each body's own result
def results(SU, Z, SA, names, out_of, skipped=None, multi=False, T=None, rlabel=str):
    """results.json `parts`: for the Part and every mating part its material, mass, largest von Mises stress over the steps, largest displacement, and the
    safety factor against its own strength (strength.py: yield, or the rule of a brittle or a fibre material, whose equivalent stress then stands in `stress_max_MPa`). SA: per step (stress per node, displacement per node); names: the steps.
    out_of: per body the mask of the nodes its criteria.exclude leaves out.
    skipped: the file for the nodes of each mating part that its own criteria leave out (viz.py reads it). multi: the numbers of every step too (`steps`);
    `at.step` is the load case that governs the body. T: per step the temperature of each node (thermal_stress); a yield strength by temperature is then read
    at each node, and the governing node is the one nearest to its own (`yield_MPa`). What a mating part leaves out stays in its entry (`zones`), named by rlabel."""
    out, left = {}, {}
    for name, mat in Z.mats:
        m = next((x for x in SU["mating_parts"] if x["name"] == name), None) if name != "PART" else None
        cr = ((m or {}).get("criteria") if m else SU.get("criteria")) or {}; k = Z.bmask(name) & ~out_of[name]; a, b = Z.brow[name]
        if not k.any(): raise AssemblyError(f"{name}: criteria.exclude leaves no node of it")
        if m and cr.get("exclude"): left[name] = [int(n) for n in Z.used[Z.bmask(name) & ~k]]
        y0 = strength.of(SU, mat); soft = strength.yields(SU, mat); br = not soft and (strength.brittle(mat) or strength.fibre(mat) and bool(y0)); at = strength.axes(mat, Z.X) if br else None; yt = [thermal.at_temperature(mat, "yield_MPa", t) for t in T] if T and not soft and not strength.ruled(mat) and "yield_MPa" in (mat.get("by_temperature") or [{}])[0] else None
        if br and not y0: raise AssemblyError(f"{name}: a brittle material needs Sut_MPa, its tensile strength")
        def own(s): v = np.zeros(len(s)); v[a:b] = viz.mises(s[a:b]); return v  # its own nodes alone: an assembly has twenty other bodies
        full = [(strength.equivalent(s, mat, at) if br else own(s)) * (y0 / yt[j] if yt else 1) for j, (s, _) in enumerate(SA)]; vm = [np.where(k, f, -1.0) for f in full]; top = [float(v.max()) for v in vm]; um = [float(np.linalg.norm(u[a:b], axis=1).max()) for _, u in SA]; sf_ = lambda s: y0 / s if y0 and s > 0 else None
        w = contract.first_top(top) if multi and not T else int(np.argmax(top)); i = int(np.argmax(vm[w])); sf = sf_(max(top)); y = float(yt[w][i]) if yt else y0; s_ = max(top) * y / y0 if yt else max(top)
        e0, e1 = Z.bel[name]; X = Z.X[Z.row(Z.conn[e0:e1])]; rho = mat.get("density_t_mm3"); req = None if soft else cr.get("sf_required")  # soft: nonlinear.level_result judges it by its plastic strain
        if m and not soft and req is None and strength.yields(SU, SU["material"]): req = (SU.get("criteria") or {}).get("sf_required")  # the Part has no safety factor of its own then, so what the setup needs is said here
        out[name] = {"material": mat.get("name"), "mass_kg": rho * thermal.volume(X) * 1000 if rho else None, "stress_max_MPa": s_, "at": {"node": int(Z.used[i]), "xyz": [round(float(c), 3) + 0.0 for c in Z.X[i]], "step": names[w]},
                     "umag_max_mm": max(um), **({"yield_MPa": y} if yt else {}), **({"strength_MPa": y0, **strength.verdict(mat, strength.detail(SA, k, w, i, mat, at))} if br and y0 else {}), "sf": sf, "required": req, "pass": None if not req or not y else sf is None or sf >= req,
                     **({"steps": {n: {"stress_max_MPa": s, "umag_max_mm": u, "sf": sf_(s)} for n, s, u in zip(names, top, um)}} if multi else {})}
        if m and cr.get("exclude"): v = max(float(f[a:b].max()) for f in full); out[name].update(zones=zones.report(Z, cr["exclude"], Z.bmask(name), full, names, rlabel, name), stress_all_MPa=v, value_all=sf_(v))
    if skipped: _write(skipped, left)
    return out


if __name__ == "__main__" and sys.argv[1:] == ["gaps"]: print("@@GAPS@@" + json.dumps(_gaps(*json.loads(sys.stdin.read()))))
elif __name__ == "__main__" and sys.argv[1:] == ["beside"]: _beside()
elif __name__ == "__main__":  # python assembly.py <part_dir>: the survey alone, for a part whose STEP is built
    P_ = os.path.abspath(sys.argv[1]); f_ = os.path.join(P_, "setup.json")
    print("\n".join(words(P_, json.load(open(f_, encoding="utf-8")) if os.path.exists(f_) else {})))
