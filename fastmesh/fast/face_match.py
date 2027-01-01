"""Pair the CAD faces of two versions of a part by what they are, not by their number.

The mesher's own copy of the matching in the app's face id tool, made by the owner of both. match() pairs the faces of the last geometry
(rows with id, type, area_mm2, centroid, normal or axis_dir, radius, bbox) with the faces of the new one and keeps an id only where the
pairing is proven. A face it cannot prove is reported as lost with the reason; it is never given to another face.

Tolerances (TOL), all stated against the part's bounding box diagonal:
  type       the surface type must be the same (Plane, Cylinder, ...)
  angle_deg  a plane's outward normal and a cylinder's axis may turn by at most 5 degrees (the sign counts for a normal, so the two
             sides of a thin wall are faces of different kinds; it does not for an axis)
  shift      the centroid may move by at most 15 % of the diagonal, measured either in mm or in bounding-box fractions (the smaller
             one counts, so a face that only follows a stretched part does not count as moved)
  ratio      area and radius may change by at most a factor of 3
  margin     sending this face anywhere else must cost at least 0.5 x what its own pair costs on top of the best pairing (cost
             units, see _cost), so a face that did not move keeps its id however close its neighbours are, and a face that moved
             about as far as the distance to a face like it does not
  still      a face whose centroid moved by at most 0.5 % of the diagonal (in mm) and whose area and radius changed by at most 2 % did
             not move: it is the same face whatever happened to the faces around it
A pair is also refused when a face of the same kind (same type and direction, area and radius within `ratio`) is left without a partner
on either side: a face like it appeared, disappeared or moved out of tolerance, so the two cannot be told apart. A face that did not
move (`still`) is exempt: a new hole beside it does not make it another face.
"""
import math
import numpy as np

TOL = {"angle_deg": 5.0, "shift": 0.15, "ratio": 3.0, "margin": 0.5, "still_shift": 0.005, "still_ratio": 1.02}
UNMATCHED = 1.0  # cost of leaving a face without a partner: above any allowed pair (0.15 + 2 * 0.1 * ln 3 = 0.37), so a possible pair is always taken
BIG = 1e6


def _dir(f):  # the direction a face is known by: plane normal or cylinder axis (None when it has none)
    d = f.get("normal") if f.get("type") == "Plane" else f.get("axis_dir")
    if not d: return None
    n = math.sqrt(sum(x * x for x in d))
    return None if n < 1e-12 else [x / n for x in d]


def _box(rows):
    lo = np.min([f["bbox"][:3] for f in rows], axis=0); hi = np.max([f["bbox"][3:] for f in rows], axis=0)
    return lo, hi, float(np.linalg.norm(hi - lo))


def _frac(c, lo, hi, diag):  # centroid in bounding-box fractions; an axis with no extent counts as 0.5
    ext = hi - lo
    return np.where(ext > 1e-9 * max(diag, 1e-9), (np.asarray(c, float) - lo) / np.where(ext > 0, ext, 1.0), 0.5)


def _lnr(a, b):  # |ln(a / b)|, None when either is missing or not positive
    return abs(math.log(a / b)) if a and b and a > 0 and b > 0 else None


def same_kind(a, b):
    """Same type, direction within angle_deg, area and radius within ratio: faces a pairing could confuse."""
    if a["type"] != b["type"]: return False
    da, db = _dir(a), _dir(b)
    if da and db:
        dot = sum(x * y for x, y in zip(da, db))
        if (dot if a["type"] == "Plane" else abs(dot)) < math.cos(math.radians(TOL["angle_deg"])): return False
    lr = math.log(TOL["ratio"])
    for k in ("area_mm2", "radius"):
        r = _lnr(a.get(k), b.get(k))
        if r is not None and r > lr + 1e-12: return False
    return True


def _cost(o, n, bo, bn):
    """Cost of pairing old face o with new face n, or None when a tolerance forbids it:
    centroid shift (fraction of the diagonal) + 0.1 * |ln(area ratio)| + 0.1 * |ln(radius ratio)|."""
    if not same_kind(o, n): return None
    diag = max(bo[2], bn[2], 1e-9)
    d_mm = float(np.linalg.norm(np.asarray(n["centroid"], float) - np.asarray(o["centroid"], float))) / diag
    d_fr = float(np.linalg.norm(_frac(n["centroid"], *bn) - _frac(o["centroid"], *bo))) / math.sqrt(3)
    shift = min(d_mm, d_fr)
    if shift > TOL["shift"]: return None
    return shift + 0.1 * (_lnr(o.get("area_mm2"), n.get("area_mm2")) or 0.0) + 0.1 * (_lnr(o.get("radius"), n.get("radius")) or 0.0)


def _still(o, n, diag):  # the face is where it was, as large as it was
    if float(np.linalg.norm(np.asarray(n["centroid"], float) - np.asarray(o["centroid"], float))) > TOL["still_shift"] * diag: return False
    return all((_lnr(o.get(k), n.get(k)) or 0.0) <= math.log(TOL["still_ratio"]) for k in ("area_mm2", "radius"))


def _assign(C):
    """Best one-to-one pairing of a cost matrix (BIG = forbidden) where any face may stay without a partner at UNMATCHED each.
    Returns (total cost, {row: column})."""
    from .csr import pairs
    no, nn = C.shape
    M = np.full((no + nn, no + nn), BIG)
    M[:no, :nn] = C
    M[:no, nn:][np.arange(no), np.arange(no)] = UNMATCHED  # row i without a partner
    M[no:, :nn][np.arange(nn), np.arange(nn)] = UNMATCHED  # column j without a partner
    M[no:, nn:] = 0.0
    r, c = pairs(M)
    return float(M[r, c].sum()), {int(i): int(j) for i, j in zip(r, c) if i < no and j < nn and C[i, j] < BIG}


def describe(f):
    """One face in words for an error message."""
    return f"{f['type']} at {[round(float(v), 2) for v in f['centroid']]} mm, area {f['area_mm2']:.4g} mm2"


def match(old, new, next_id=None):
    """old, new: rows of the last and of the new geometry (id = face number).
    Returns {"map": {new number: id}, "kept": {id: new number}, "lost": {id: reason}, "next": first id never used}.
    Every new face gets an id: the old one when the pairing is proven, else a new id above every id used before."""
    old, new = list(old), list(new)
    nxt = max([next_id or 1] + [f["id"] + 1 for f in old])
    if not new: raise ValueError("the new geometry has no faces")
    if not old: return {"map": {f["id"]: f["id"] for f in new}, "kept": {}, "lost": {}, "next": max([nxt] + [f["id"] + 1 for f in new])}
    bo, bn = _box(old), _box(new)
    C = np.full((len(old), len(new)), BIG)
    for i, o in enumerate(old):
        for j, n in enumerate(new):
            c = _cost(o, n, bo, bn)
            if c is not None: C[i, j] = c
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
        for a, b in asg.items():
            if len(ro) > 1 or len(co) > 1:  # would another pairing of the group do nearly as well with this face sent elsewhere?
                alt = sub.copy(); alt[a, b] = BIG
                if _assign(alt)[0] - best < max(1e-9, TOL["margin"] * sub[a, b]):
                    why[ro[a]] = "another face fits it about as well (faces of the same kind moved, or changed places)"; continue
            pair[ro[a]] = co[b]
    free_o = [i for i in range(len(old)) if i not in pair]
    free_n = [j for j in range(len(new)) if j not in set(pair.values())]
    for i, j in list(pair.items()):  # a face like this one has no partner: it appeared, disappeared or moved out of tolerance
        if _still(old[i], new[j], max(bo[2], bn[2], 1e-9)): continue
        x = next((old[k] for k in free_o if same_kind(old[k], old[i])), None) or next((new[k] for k in free_n if same_kind(new[k], new[j])), None)
        if x is not None:
            del pair[i]; why[i] = f"a face of the same kind has no partner ({describe(x)}), so the two cannot be told apart"
    out = {"map": {}, "kept": {}, "lost": {}, "next": nxt}
    for i, j in pair.items(): out["map"][new[j]["id"]] = old[i]["id"]; out["kept"][old[i]["id"]] = new[j]["id"]
    for i, o in enumerate(old):
        if i not in pair: out["lost"][o["id"]] = f"face {o['id']} ({describe(o)}): " + why.get(i, "no face of the new geometry is like it within tolerance (type, direction, position, size)")
    for f in new:
        if f["id"] not in out["map"]: out["map"][f["id"]] = out["next"]; out["next"] += 1
    return out
