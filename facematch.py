"""Carry CAD face ids across a geometry change.

A setup names faces by id (regions, mesh.local, shell, connections). An id is the number gmsh gave the face in one STEP import, so the
same physical face can get another number when the part is exported again with one dimension changed. match() pairs the faces of the
last known geometry (rows of cad/faces.json) with the faces of the new geometry by what they are, not by their number, and keeps an id
only where the pairing is proven. An id it cannot prove is reported as lost with the reason; it is never given to another face.

Tolerances (TOL), lengths stated against the part's bounding box diagonal:
  type       the surface type must be the same (Plane, Cylinder, ...)
  angle_deg  a plane's normal and a cylinder's axis may turn by at most 5 degrees. A plane's normal counts with its sign: gmsh gives
             the outward one, so the two sides of a plate are never the same face. An axis has no sign
  round      a cylinder that goes all the way round and one that does not (sweep_deg) are not the same face: a cut through a hole
             or a boss splits its wall in two, and filling the cut makes one wall of two. Not asked where the table does not tell
  shift      the centroid may move by at most 15 % of the diagonal, measured either in mm or in bounding-box fractions (the smaller
             one counts, so a face that only follows a stretched part does not count as moved)
  ratio      area and radius may change by at most a factor of 3; the area by a factor of 10 for a face that stays in place (centroid
             within 5 % of the diagonal, in its plane or on its axis line, with its radius): the floor a wide pocket was cut into
  margin     sending this face anywhere else must cost at least 0.5 x (a cylinder: 0.25 x, its radius and axis tell more) what its
             own pair costs on top of the best pairing (cost units, see _costs), so a face that did not move keeps its id however
             close its neighbours are, and a face that moved about as far as the distance to a face like it does not
A pair is also refused when a face of the same kind (same type and direction, area and radius within `ratio`) is left without a partner
on either side: a face like it appeared, disappeared or moved out of tolerance, so the two cannot be told apart. The pair stands all
the same when that face cannot be the one meant:
  still      the centroid moved by at most 0.05 % of the diagonal (in mm) and area and radius changed by at most 2 %: the face did not
             move, and a new hole beside it does not make it another face
  line       the face stayed in its plane or on its axis line (0.1 % of the diagonal), and the one without a partner is not there: a
             hole that got deeper or wider, a flat face that a new hole or a longer part gave another centre. Not when the two are
             of one size (area to 2 %): a row of ribs or holes that got another count, where one may stand where another one stood
"""
import math
import numpy as np

TOL = {"angle_deg": 5.0, "round_deg": 359.0, "shift": 0.15, "ratio": 3.0, "ratio_in_place": 10.0, "in_place": 0.05, "margin": 0.5, "margin_cylinder": 0.25, "still_shift": 5e-4, "still_ratio": 1.02, "line": 1e-3, "line_other": 0.02}
UNMATCHED = 1.0  # cost of leaving a face without a partner: above any allowed pair (see _costs), so a possible pair is always taken
BIG = 1e6


class FaceMatchError(Exception):
    """A face a setup uses could not be matched to exactly one face of the new geometry."""


def _box(rows):
    lo = np.min([f["bbox"][:3] for f in rows], axis=0); hi = np.max([f["bbox"][3:] for f in rows], axis=0)
    return lo, hi, float(np.linalg.norm(hi - lo))


def _table(rows):
    """The rows as arrays; nan where a row does not have the value (an older faces.json has no axis_point and no sweep_deg)."""
    num = lambda k: np.array([f[k] if f.get(k) and f[k] > 0 else np.nan for f in rows], float)
    vec = lambda get: np.array([get(f) or [np.nan] * 3 for f in rows], float).reshape(-1, 3)
    d = vec(lambda f: f.get("normal") if f["type"] == "Plane" else f.get("axis_dir")); n = np.linalg.norm(d, axis=1, keepdims=True)
    return {"type": np.array([f["type"] for f in rows]), "dir": np.where(n > 1e-12, d / np.where(n > 1e-12, n, 1.0), np.nan), "at": vec(lambda f: f["centroid"]), "axis": vec(lambda f: f.get("axis_point")),
            "area": np.log(num("area_mm2")), "radius": np.log(num("radius")), "sweep": num("sweep_deg")}


def _ln(a, b, k):  # |ln(a / b)| of every pair, 0 where either has no such value
    return np.nan_to_num(np.abs(a[k][:, None] - b[k][None]), nan=0.0)


def _kind(a, b, area=TOL["ratio"]):
    """Which faces of table a and table b a pairing could confuse: same type, direction within angle_deg, area (within `area`) and radius within ratio."""
    plane = (a["type"] == "Plane")[:, None]; dot = a["dir"] @ b["dir"].T
    turned = np.where(plane, dot, np.abs(dot)) < math.cos(math.radians(TOL["angle_deg"]))  # False where a face has no direction
    return (a["type"][:, None] == b["type"][None]) & ~turned & (_ln(a, b, "area") <= np.log(area) + 1e-12) & (_ln(a, b, "radius") <= math.log(TOL["ratio"]) + 1e-12)


def _off(a, b, diag):
    """How far each face of b lies off the plane or the axis line of each face of a, fraction of the diagonal (inf for a face that has neither)."""
    n = a["dir"]; along = n @ b["at"].T - np.sum(n * a["at"], axis=1)[:, None]
    no_axis = np.isnan(a["axis"][:, 0])[:, None] | np.isnan(b["axis"][:, 0])[None]  # then the centroid stands for the axis: it moves along the line too
    up = np.where(no_axis, along, n @ b["axis"].T - np.sum(n * a["axis"], axis=1)[:, None]); side = 0.0
    for k in range(3):
        d = np.where(no_axis, b["at"][None, :, k] - a["at"][:, None, k], b["axis"][None, :, k] - a["axis"][:, None, k])
        side = side + (d - up * n[:, None, k]) ** 2
    off = np.where((a["type"] == "Plane")[:, None], np.abs(along), np.where((a["type"] == "Cylinder")[:, None], np.sqrt(side), np.nan))
    return np.nan_to_num(off / diag, nan=np.inf)


def _costs(a, b, bo, bn):
    """(cost, mm, off) of pairing every old face (table a) with every new one (table b). cost, BIG where a tolerance forbids the pair:
    centroid shift + 0.02 * |ln(area ratio)| + 0.2 * |ln(radius ratio)|. mm: how far the centroid moved, fraction of the diagonal; off: _off.
    The shift is the mean of mm and of the shift the part itself does not explain: along each axis the least of the move as it is, the
    move seen from the low side, from the high side and in fractions of the box (a wall that follows a longer part did not move)."""
    diag = max(bo[2], bn[2], 1e-9); mm = own = fr = 0.0
    for k in range(3):
        d = b["at"][None, :, k] - a["at"][:, None, k]; eo, en = bo[1][k] - bo[0][k], bn[1][k] - bn[0][k]
        frac = lambda c, lo, ext: (c - lo) / ext if ext > 1e-9 * diag else np.full(len(c), 0.5)  # an axis with no extent counts as 0.5
        f = frac(b["at"][:, k], bn[0][k], en)[None] - frac(a["at"][:, k], bo[0][k], eo)[:, None]
        least = np.minimum(np.minimum(np.abs(d), np.abs(f) * max(eo, en)), np.minimum(np.abs(d - (bn[0][k] - bo[0][k])), np.abs(d - (bn[1][k] - bo[1][k]))))
        mm, own, fr = mm + d ** 2, own + least ** 2, fr + f ** 2
    mm, own, fr = np.sqrt(mm) / diag, np.sqrt(own) / diag, np.sqrt(fr / 3); off = _off(a, b, diag)
    stays = (mm <= TOL["in_place"]) & (off <= TOL["line"]) & (_ln(a, b, "radius") <= math.log(TOL["still_ratio"]))
    full = lambda t: np.where(np.isnan(t["sweep"]), np.nan, t["sweep"] > TOL["round_deg"])
    ok = _kind(a, b, np.where(stays, TOL["ratio_in_place"], TOL["ratio"])) & ~(np.abs(full(a)[:, None] - full(b)[None]) == 1) & (np.minimum(mm, fr) <= TOL["shift"])
    return np.where(ok, (mm + own) / 2 + 0.02 * _ln(a, b, "area") + 0.2 * _ln(a, b, "radius"), BIG), mm, off


def _assign(C):
    """Best one-to-one pairing of a cost matrix (BIG = forbidden) where any face may stay without a partner at UNMATCHED each.
    Returns (total cost, {row: column})."""
    from scipy.optimize import linear_sum_assignment
    no, nn = C.shape
    M = np.full((no + nn, no + nn), BIG)
    M[:no, :nn] = C
    M[:no, nn:][np.arange(no), np.arange(no)] = UNMATCHED  # row i without a partner
    M[no:, :nn][np.arange(nn), np.arange(nn)] = UNMATCHED  # column j without a partner
    M[no:, nn:] = 0.0
    r, c = linear_sum_assignment(M)
    return float(M[r, c].sum()), {int(i): int(j) for i, j in zip(r, c) if i < no and j < nn and C[i, j] < BIG}


def describe(f):
    """One face in words for an error message."""
    return f"{f['type']} at {[round(float(v), 2) for v in f['centroid']]} mm, area {f['area_mm2']:.4g} mm2"


def match(old, new, next_id=None):
    """old: rows of cad/faces.json (ids as the setup uses them). new: rows of the new geometry (id = its gmsh face number).
    Returns {"map": {new number: id}, "kept": {id: new number}, "lost": {id: reason}, "next": first id never used}.
    Every new face gets an id: the old one when the pairing is proven, else a new id above every id used before."""
    old, new = list(old), list(new)
    nxt = max([next_id or 1] + [f["id"] + 1 for f in old])
    if not new: raise FaceMatchError("the new geometry has no faces")
    if not old: return {"map": {f["id"]: f["id"] for f in new}, "kept": {}, "lost": {}, "next": max([nxt] + [f["id"] + 1 for f in new])}
    bo, bn = _box(old), _box(new); a, b = _table(old), _table(new)
    C, mm, off = _costs(a, b, bo, bn)
    # faces that can pair at all form groups; each group is solved on its own (a face nothing else competes for is a group of two)
    par = list(range(len(old) + len(new)))
    def root(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for i, j in zip(*np.nonzero(C < BIG)): par[root(int(i))] = root(len(old) + int(j))
    groups = {}
    for x in range(len(par)): groups.setdefault(root(x), []).append(x)
    pair, why = {}, {}
    for g in groups.values():
        ro, co = [x for x in g if x < len(old)], [x - len(old) for x in g if x >= len(old)]
        if not ro or not co: continue
        sub = C[np.ix_(ro, co)]
        best, asg = _assign(sub)
        for r, c in asg.items():
            if len(ro) > 1 or len(co) > 1:  # would another pairing of the group do nearly as well with this face sent elsewhere?
                alt = sub.copy(); alt[r, c] = BIG
                if _assign(alt)[0] - best < max(1e-9, TOL["margin_cylinder" if old[ro[r]]["type"] == "Cylinder" else "margin"] * sub[r, c]):
                    why[ro[r]] = "another face fits it about as well (faces of the same kind moved, or changed places)"; continue
            pair[ro[r]] = co[c]
    free_o = [i for i in range(len(old)) if i not in pair]
    free_n = [j for j in range(len(new)) if j not in set(pair.values())]
    # a face like this one has no partner: it appeared, disappeared or moved out of tolerance
    like_o, like_n = _kind(a, a), _kind(b, b); size_o, size_n = _ln(a, a, "area"), _ln(b, b, "area")
    la, lr = _ln(a, b, "area"), _ln(a, b, "radius"); small = math.log(TOL["still_ratio"])
    for i, j in list(pair.items()):
        ko, kn = [k for k in free_o if like_o[k, i]], [k for k in free_n if like_n[k, j]]
        if not ko and not kn or mm[i, j] <= TOL["still_shift"] and la[i, j] <= small and lr[i, j] <= small: continue
        twin = any(size_o[k, i] <= small for k in ko) or any(size_n[k, j] <= small for k in kn)
        if off[i, j] <= TOL["line"] and not twin:  # it stayed in its plane or on its axis line: are the others off it?
            if old[i]["type"] == "Plane" and min([off[k, j] for k in ko] + [off[i, k] for k in kn]) > TOL["line"]: continue
            if old[i]["type"] == "Cylinder" and min([off[k, j] + lr[k, j] for k in ko] + [off[i, k] + lr[i, k] for k in kn]) > TOL["line_other"]: continue
        del pair[i]; why[i] = f"a face of the same kind has no partner ({describe(old[ko[0]] if ko else new[kn[0]])}), so the two cannot be told apart"
    out = {"map": {}, "kept": {}, "lost": {}, "next": nxt}
    for i, j in pair.items(): out["map"][new[j]["id"]] = old[i]["id"]; out["kept"][old[i]["id"]] = new[j]["id"]
    for i, o in enumerate(old):
        if i not in pair: out["lost"][o["id"]] = f"face {o['id']} ({describe(o)}): " + why.get(i, "no face of the new geometry is like it within tolerance (type, direction, position, size)")
    for f in new:
        if f["id"] not in out["map"]: out["map"][f["id"]] = out["next"]; out["next"] += 1
    return out


def unchanged(old, new, m):
    """True when `new` is the geometry `old` was listed from: m (match) keeps every face, nothing is added, and each pair has the same
    type, radius, centroid and bounding box (to 1e-6 of the part's diagonal) and area (to 1e-6 of it): a hole cut inside a flat face keeps its box, not
    its area. The old rows then still describe the part as they are."""
    if m["lost"] or len(old) != len(new) or len(m["kept"]) != len(old): return False
    tol = 1e-6 * max(_box(old)[2], 1e-9); by = {f["id"]: f for f in new}
    for o in old:
        n = by[m["kept"][o["id"]]]
        if o["type"] != n["type"] or max(abs(a - b) for a, b in zip(o["bbox"], n["bbox"])) > tol or abs((o.get("radius") or 0.0) - (n.get("radius") or 0.0)) > tol: return False
        if (o.get("centroid") is None) != (n.get("centroid") is None) or o.get("centroid") is not None and max(abs(a - b) for a, b in zip(o["centroid"], n["centroid"])) > tol: return False
        a0, a1 = o.get("area_mm2"), n.get("area_mm2")
        if (a0 is None) != (a1 is None) or a0 is not None and abs(a0 - a1) > 1e-6 * max(abs(a0), abs(a1), 1e-12): return False
    return True


def face_refs(setup):
    """The face ids of the part's STEP a setup uses: every "faces" list of integers in it, except in an object that names a body with a STEP file of its own."""
    ids = set(); here = {None, "PART"} | {m.get("name") for m in setup.get("mating_parts") or [] if isinstance(m, dict) and not m.get("step")}  # a mating part that is another solid of the same file uses its ids
    def walk(v, body=None):
        if isinstance(v, dict):
            body = v.get("body", body) if isinstance(v.get("body", body), (str, type(None))) else body
            if isinstance(v.get("and"), list):  # {"and": [{"faces": [5]}, {"body": "X"}]}: the body beside the faces is theirs
                sib = [x["body"] for x in v["and"] if isinstance(x, dict) and set(x) == {"body"} and isinstance(x["body"], str)]
                if sib: body = sib[0]
            for k, x in v.items():
                if k == "faces" and isinstance(x, list) and body in here: ids.update(i for i in x if isinstance(i, int) and not isinstance(i, bool))
                elif k == "mating_parts": [walk(m.get("criteria"), m.get("name")) for m in x or [] if isinstance(m, dict) and not m.get("step")]
                else: walk(x, body)
        elif isinstance(v, list):
            for x in v: walk(x, body)
    walk(setup)
    return ids


def require(lost, ids):
    """Raise FaceMatchError when the setup uses a lost face id."""
    bad = sorted(i for i in ids if i in lost)
    if bad:
        raise FaceMatchError("the geometry changed and " + ("these faces of the setup" if len(bad) > 1 else "this face of the setup") + " could not be matched to exactly one face of the new geometry: "
                             + "; ".join(lost[i] for i in bad) + ". Nothing was solved. Call inspect_part and pick the face again, or use a plane, box or cylinder region.")
