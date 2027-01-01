"""A circle or a box on one face: the regions of a part of a face that the Studio page writes (static/studio/area.js reads and writes the same).

    {"and": [{"faces": [f]}, {"cylinder": {"center": [..], "axis": "z", "radius": r, "inside": true}}]}
    {"and": [{"faces": [f]}, {"box": {"x": [a, b], "y": [c, d]}}]}
    {"and": [{"faces": [f]}, {"cylinder": as above}, {"box": {"z": [lo, hi]}}]}

The third is a circle on a curved face. A cylinder goes on through the part, and a tube has its far side in the same face, so the range along the axis says which layer of the face is meant. The page takes it from the face: half way to the next layer inside the circle.
On a further solid of the part's own STEP the region also has "body": its name, and the face is that solid's. A mating part from a file of its own has no numbered faces, so there is no such area on it.
The region itself is made by engine.py (rg). Here is what a part of a face needs on top: elements small enough to hold it on a live mesh, its exact size, and the words when no element fits into it.

Its numbers are fixed points in space, and a dimension can move the face. So cad/facemap.json keeps for each area, from the first change of the shape after it was placed, what its face was then
("areas": {the region as text: stamp}), and `carry` says from that where the area belongs on the face of now. setup.json keeps the numbers as they were typed.
"""
import json, os
import numpy as np
import contract

AX = "xyz"
KEEP = 60  # so many stamps of areas the setup has no more stay, for a step back in History


def numbered(SU, b): return b is None or isinstance(b, str) and b != "*" and not any(isinstance(m, dict) and m.get("name") == b and m.get("step") for m in (SU or {}).get("mating_parts") or [])  # the faces of this body have numbers
def body(SU, spec):  # the solid an area lies on, None for the Part
    for _ in range(9):
        if isinstance(spec, str): spec = (SU.get("regions") or {}).get(spec)
    b = spec.get("body") if isinstance(spec, dict) else None; return None if b == "PART" else b
def on(SU, spec): b = body(SU, spec); return f" of {b}" if b else ""  # for a sentence


def read(SU, spec):
    """(face, normal axis, kind, middle, half sizes, range along the axis or None) of a region of exactly these forms, else None."""
    for _ in range(9):
        if isinstance(spec, str): spec = (SU.get("regions") or {}).get(spec)
    v = spec["and"] if isinstance(spec, dict) and set(spec) - {"body"} == {"and"} and numbered(SU, spec.get("body")) else None
    if not isinstance(v, list) or len(v) not in (2, 3) or not all(isinstance(x, dict) and len(x) == 1 for x in v): return None
    try:
        (f,), = [x["faces"] for x in v if "faces" in x]; z = None
        if len(v) == 3:  # a circle on a curved face
            q, = [x["box"] for x in v if "box" in x]; o, = [x for x in v if "cylinder" in x]; (k, z), = q.items(); z = float(z[0]), float(z[1])
            if k != o["cylinder"]["axis"] or not z[0] < z[1]: return None
        else: o, = [x for x in v if "faces" not in x]
        if (c := o.get("cylinder")) and c.get("inside") is True and "body" not in c:
            n = AX.index(c["axis"]); r = float(c["radius"])
            if not (np.isfinite(r) and r > 0): return None  # a circle needs a radius above 0
            return f, n, "circle", np.array([c["center"][i] for i in range(3) if i != n], float), np.array([r] * 2, float), z
        if (b := o.get("box")) and len(b) == 2:
            r = np.array([b[a] for a in AX if a in b], float)
            if r.shape != (2, 2) or not (np.isfinite(r).all() and (r[:, 1] > r[:, 0]).all()): return None  # a box needs each range low to high
            return f, next(i for i in range(3) if AX[i] not in b), "box", r.mean(1), (r[:, 1] - r[:, 0]) / 2, None
    except (AttributeError, IndexError, KeyError, TypeError, ValueError): pass  # half written: contract.py says what is wrong with it
    return None


def rows(SU):  # every support and load, with those of the steps
    return [r for r in [*(SU.get("bcs") or []), *(SU.get("loads") or []), *(l for s in SU.get("steps") or [] for l in s.get("loads") or [])] if isinstance(r, dict) and "region" in r]


def local(SU, size):
    """Local sizes for a live mesh, which follows a node count and can be coarser than mesh.size_mm: three elements across each area (never under a sixth of the mesh around it)."""
    out = []
    for r in rows(SU):
        if (a := read(SU, r["region"])) is None: continue
        _, n, _, c, h, z = a; s = max(2 * float(h.min()) / 3, size / 6); u = [i for i in range(3) if i != n]
        e = ({AX[i]: [float(c[k] - h[k]), float(c[k] + h[k])] for k, i in enumerate(u)} | ({AX[n]: list(z)} if z else {}), s)
        if s < size and e not in out: out.append(e)
    return out


def _circle(P, r):  # signed area of flat triangles (n, 3, 2) inside a circle of radius r around the origin
    A, B = P, np.roll(P, -1, 1); d = B - A; x = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]; dot = lambda p, q: (p * q).sum(-1)
    a, b, c = np.maximum(dot(d, d), 1e-300), dot(A, d), dot(A, A) - r * r; q = b * b - a * c; w = np.sqrt(np.maximum(q, 0))
    t0, t1 = (np.where(q > 0, np.clip((-b + s * w) / a, 0, 1), 0)[..., None] for s in (-1, 1)); p, q_ = A + t0 * d, A + t1 * d
    arc = lambda m, k: r * r / 2 * np.arctan2(x(m, k), dot(m, k))
    return (arc(A, p) + x(p, q_) / 2 + arc(q_, B)).sum(1)


def _box(P, h):  # the same inside a box of half sizes h
    out = []
    for T in P:
        S = [np.array(p) for p in T]
        for i in (0, 1):
            for s in (-1, 1):
                N = []
                for p, q in zip(S, S[1:] + S[:1]):
                    a, b = h[i] - s * p[i], h[i] - s * q[i]
                    if a >= 0: N.append(p)
                    if a * b < 0: N.append(p + (q - p) * a / (a - b))
                S = N
        out.append(sum(p[0] * q[1] - p[1] * q[0] for p, q in zip(S, S[1:] + S[:1])) / 2 if S else 0.0)
    return np.array(out)


def _inside(a, faces):  # (area across the axis that lies inside `a`, area vectors) of the element faces it cuts
    _, n, kind, c, h, z = a; u = [i for i in range(3) if i != n]
    for _k, _abc, sel, p0, p1, p2, v in faces:
        if not len(sel): continue
        P = np.stack([p0, p1, p2], 1); d = P[:, :, n].mean(1); P = P[:, :, u] - c; on = ((P.min(1) < h) & (P.max(1) > -h)).all(1) & ((d > z[0]) & (d < z[1]) if z else True)
        if on.any(): yield np.abs(_circle(P[on], h[0]) if kind == "circle" else _box(P[on], h)), v[on]


def fits(a, faces):
    """Whether the area cuts straight through its face, as on the page: a flat face, across the axis, and square to it for a box. On any other face the region is what it always was. faces: as in scale.
    A circle with a range lies on a curved face: all of it has to look the same way along the axis, and none of it may be steeper than 80 degrees. The far side of a tube looks the other way."""
    if a[5]:
        q = [v[s > 1e-9 * a[4][0] ** 2] for s, v in _inside(a, faces)]; w = np.concatenate([x[:, a[1]] / np.maximum(np.linalg.norm(x, axis=1), 1e-300) for x in q]) if q else np.zeros(0)
        return bool(len(w)) and bool((w > 0.17).all() or (w < -0.17).all())
    v = [f[-1] for f in faces if len(f[2])]
    if not v: return False
    v = np.concatenate(v); L = np.linalg.norm(v, axis=1); v = v[L > 0]
    if not len(v): return False  # only faces of no area
    u = v / L[L > 0][:, None]; m = u.mean(0)
    return bool(np.abs(u - m).max() < 1e-4 and np.argmax(np.abs(m)) == a[1] and (a[2] == "circle" or abs(m[a[1]]) > 1 - 1e-6))


# --- any other region that ends inside a face: a plane cut by a circle or a box, several of them, "everything except" ---------------------------------
def cuts(R, spec):
    """Whether a region has a border of its own (a box or a full cylinder), so that it can end inside an element face. R: the named regions."""
    if isinstance(spec, str): return spec != "ALL" and cuts(R, R[spec])
    return "box" in spec or bool((spec.get("cylinder") or {}).get("inside")) or any(cuts(R, x) for k in ("and", "or", "not") for x in spec.get(k) or [])


def depth_in(spec, tol):
    """How deep points lie inside a box or a full cylinder, in mm, below 0 outside. e: half the size of a piece around each point along x, y and z: no place in the piece lies less deep than that; and with -e, none deeper."""
    tol = spec.get("tol", tol); O = np.zeros(3)
    if b := spec.get("box"): return lambda p, e=O: np.min([d - e[..., i] for i, (lo, hi) in ((AX.index(a), v) for a, v in b.items()) for d in (p[..., i] - lo + tol, hi + tol - p[..., i])], axis=0)
    c = spec["cylinder"]; u, w = [i for i in range(3) if AX[i] != c["axis"]]; return lambda p, e=O: c["radius"] + tol - np.hypot(p[..., u] - c["center"][u], p[..., w] - c["center"][w]) - np.hypot(e[..., u], e[..., w]) * np.sign(e[..., u] + e[..., w])


def cover(P, deep, levels=6, points=None):
    """The share of each curved element face (n, 6 nodes, 3) that lies in a region. deep(points, rows, e): how deep they lie inside it (depth_in). A piece the border cannot reach counts whole or not at all, any other is cut in four, and in the last ones the border is a straight line.
    points: a list that takes (face rows, places on them (m, 3), shares of the face) to integrate over just that part (supports.part_forces)."""
    out = np.zeros(len(P)); at = np.arange(len(P)); L = np.broadcast_to(np.eye(3), (len(P), 3, 3))
    def place(L, at): N = np.concatenate([L * (2 * L - 1), 4 * L[..., [0, 1, 0]] * L[..., [1, 2, 2]]], -1); return np.einsum("...k,...kj->...j", N, P[at] if L.ndim == 2 else P[at][:, None])
    for i in range(levels + 1):
        c = place(L.mean(1), at); q = place(L, at); e = 1.05 * np.abs(q - c[:, None]).max(1); w = deep(c, at, e) > 0; np.add.at(out, at[w], 0.25 ** i); on = ~w & (deep(c, at, -e) > 0)
        if points is not None: points += [(at[w], (L[w][:, k] + L[w][:, (k + 1) % 3]) / 2, np.full(int(w.sum()), 0.25 ** i / 3)) for k in range(3)]
        L, at, q = L[on], at[on], q[on]
        if not len(at): return out
        if i < levels: m = (L + np.roll(L, -1, 1)) / 2; L = np.stack([np.stack([L[:, 0], m[:, 0], m[:, 2]], 1), np.stack([L[:, 1], m[:, 1], m[:, 0]], 1), np.stack([L[:, 2], m[:, 2], m[:, 1]], 1), m], 1).reshape(-1, 3, 3); at = np.repeat(at, 4)
    d = np.stack([deep(q[:, k], at, np.zeros(3)) for k in range(3)], 1); up = d > 0; n = up.sum(1); lone = np.where(n == 1, up.argmax(1), (~up).argmax(1)); r = np.arange(len(at)); a, b, c = (d[r, (lone + k) % 3] for k in range(3))
    with np.errstate(all="ignore"): s = a / (a - b) * (a / (a - c))
    s = np.where(np.isfinite(s), np.clip(s, 0, 1), 0); s = 0.25 ** levels * np.where(n == 3, 1, np.where(n == 0, 0, np.where(n == 1, s, 1 - s))); np.add.at(out, at, s)
    if points is not None: points.append((at, L.mean(1), s))
    return out


def share(share_, V, cad, on):
    """What a load that goes by area is multiplied with on each element face it was given to, so that every CAD face takes it on the area the region has there, and the part of it that is still wrong.
    share_: how much of each outer element face lies in the region; V: their area vectors; cad: their CAD faces; on: the ones that take the load, all that have their three corners in the region."""
    A = np.linalg.norm(V, axis=1); _, g = np.unique(cad, return_inverse=True); want = np.bincount(g, share_ * A); got = np.bincount(g[on], A[on], len(want))
    k = want / np.maximum(got, 1e-300); k[np.abs(k - 1) <= 5e-3] = 1.0; k[got == 0] = 0.0  # below that it is the round-off of a border along the edge of a face
    if not want.sum() > 0: return np.ones(int(on.sum())), 1.0
    q = k[g] * on; return q[on], max(float(want[got == 0].sum()), float(np.linalg.norm(((share_ - q)[:, None] * V).sum(0)))) / float(want.sum())  # a face without a whole element, and the direction on a round one


def called(spec, label):  # a region for a sentence: by its name, or by the first face in it
    x = next((x for x in spec["and"] if isinstance(x, dict) and ("faces" in x or "plane" in x or "cylinder" in x and not x["cylinder"].get("inside"))), None) if isinstance(spec, dict) and "and" in spec else None
    return f"an area on {label({**x, **({'body': spec['body']} if spec.get('body') else {})})}" if x else "an area" if isinstance(spec, dict) and not {"faces", "plane"} & set(spec) else label(spec)


def rough(kind, where, area, off): return f"The {kind} on {where} acts on {area:.{0 if area >= 100 else 1}f} mm², about {max(100 * off, 1):.0f} % off the drawn area. Set a finer mesh there, or pick whole faces."


def other(v): return isinstance(v.get("step"), str) and "name" in v and "region" not in v  # a mating part from a file of its own: its faces are not in the part's table
def key(spec): return json.dumps(spec, sort_keys=True)


def specs(S):
    """{text: (region, read)} of every circle and box in a setup, wherever it stands. One written with formulas follows the dimensions by itself, and is none of these."""
    out = {}
    def walk(v):
        if isinstance(v, dict):
            if other(v): return
            if (a := read(S, v)) is not None: out[key(v)] = (v, a); return
            v = v.values()
        elif not isinstance(v, list): return
        for x in v: walk(x)
    walk(S or {}); return out


def _tol(rows): b = np.array([r["bbox"] for r in rows if len(r.get("bbox") or ()) == 6]); return max(1e-6 * float(np.linalg.norm(b[:, 3:].max(0) - b[:, :3].min(0))), 1e-4) if len(b) else 1e-4
def _flat(r, n): return bool(r) and bool(r.get("normal")) and len(r.get("bbox") or ()) == 6 and int(np.argmax(np.abs(r["normal"]))) == n


def _axis(r, n):  # where the axis of a round face crosses a plane across `n`, None for one that runs another way
    d, p = r.get("axis_dir"), r.get("axis_point"); return [p[i] for i in range(3) if i != n] if d and p and abs(d[n]) > 1 - 1e-6 else None


def stamp(a, rows):
    """What the face of the area `a` (read) is in the face table `rows`, and the round faces through it around the same middle. None when the area is no circle or box on such a face there."""
    f, n, _, c, _, z = a; F = next((r for r in rows if r["id"] == f), None)
    if not (F and len(F.get("bbox") or ()) == 6 if z else _flat(F, n)): return None
    t, B = _tol(rows), F["bbox"]; H = [[r["id"], *p] for r in rows if (p := _axis(r, n)) and np.hypot(*(np.array(p) - c)) <= max(t, 2e-3) and r["bbox"][n] - t <= B[n + 3] and r["bbox"][n + 3] + t >= B[n]]
    return {"box": list(B), "normal": F.get("axis_dir") if z else F["normal"], "holes": H, **({"type": F.get("type")} if z else {})}


def _along(p, q): return p == q if not p or not q else abs(np.dot(p, q)) >= (1 - 1e-6) * np.linalg.norm(p) * np.linalg.norm(q)


def _layer(z, st, F, n, t):
    """The range `z` of a circle on a curved face, on the face of now: an end outside the face goes with that side of it, one half way through it (the axis of a tube) stays half way. None when the face changed in another way."""
    lo, hi = st["box"][n], st["box"][n + 3]; d, e = F["bbox"][n] - lo, F["bbox"][n + 3] - hi; near = 0.01 * (hi - lo)
    out = [x + (d + e) / 2 if abs(d - e) <= t or abs(x - (lo + hi) / 2) <= near else x + d if x < lo else x + e if x > hi else None for x in z]; return None if None in out else tuple(out)


def carry(a, st, rows):
    """(middle, half sizes, range, why) of the area `a` on the face of now, from its stamp. why: a few words when that cannot be told for certain, else None."""
    f, n, kind, c, h, z = a; c, h = c.copy(), h.copy(); t = _tol(rows); F = next((r for r in rows if r["id"] == f), None)
    if F is None: return c, h, z, None  # the face itself is gone: facematch says so
    if z and F.get("type") != st.get("type"): return c, h, z, "the face has another form now"
    if not _along(F.get("axis_dir"), st["normal"]) if z else not _flat(F, n) or not _along(F["normal"], st["normal"]): return c, h, z, "the face has turned"
    if z and not (z := _layer(z, st, F, n, t)): return c, h, a[5], "the face has another form now"
    by = {r["id"]: r for r in rows}; mv = [np.array(p) - H[1:] for H in st["holes"] if (r := by.get(H[0])) and (p := _axis(r, n))]
    if mv and max(np.abs(m - mv[0]).max() for m in mv) <= t: return c + mv[0], h, z, None  # it lies around a hole, or is as round as its face: it goes with that
    if st["holes"]: return c, h, z, "the hole it lies around is another one now"
    for k, i in enumerate(i for i in range(3) if i != n):
        lo, hi = st["box"][i], st["box"][i + 3]; d, e = F["bbox"][i] - lo, F["bbox"][i + 3] - hi; at0, at1 = (kind == "box" and x for x in (c[k] - h[k] <= lo + t, c[k] + h[k] >= hi - t))
        if abs(d - e) <= t: c[k] += (d + e) / 2 if abs(d) > t else 0  # the whole face moved, or neither edge did
        elif at0 and at1: c[k], h[k] = c[k] + (d + e) / 2, h[k] + (e - d) / 2  # it covers the face from edge to edge, and goes on doing so
        elif at0 or at1: c[k] += d if at0 else e  # it lies at one edge
        elif abs(c[k] - (lo + hi) / 2) <= max(t, 2e-3): c[k] += (d + e) / 2  # it lies in the middle of the face
        else: return a[3].copy(), a[4].copy(), a[5], "one edge of the face moved and the other did not"
    return (c, h, z, None) if (h > t).all() else (a[3].copy(), a[4].copy(), a[5], "the face is too small for it now")


def made(spec, c, h, z=None):  # the region `spec` with another middle, other half sizes and another range
    r6 = lambda x: round(float(x), 6) + 0.0; _, n, kind, _, _, was = read({}, spec); up = max((q - p for p, q in zip(was, z)), key=abs) if z else 0.0; u = [i for i in range(3) if i != n]
    def one(x):
        if "faces" in x: return x
        if z and "box" in x: return {"box": {AX[n]: [r6(z[0]), r6(z[1])]}}
        if kind == "box": return {"box": {AX[i]: [r6(c[k] - h[k]), r6(c[k] + h[k])] for k, i in enumerate(u)}}
        p = list(x["cylinder"]["center"]); p[u[0]], p[u[1]] = r6(c[0]), r6(c[1]); p[n] = r6(p[n] + up) if z else p[n]; return {"cylinder": {**x["cylinder"], "center": p}}
    return {**spec, "and": [one(x) for x in spec["and"]]}


def places(S, fm, rows):
    """Every area of the setup `S` that a change of the shape moved: [{"was": the region as written, "now": the region where it belongs, or None, "why"}]. fm, rows: cad/facemap.json, cad/faces.json."""
    out = []; A = (fm or {}).get("areas") or {}
    for k, (spec, a) in specs(S).items() if A and rows else ():
        if not isinstance(st := A.get(k), dict): continue
        c, h, z, why = carry(a, st, rows)
        if why: out.append({"was": spec, "now": None, "why": why})
        elif max(np.abs(c - a[3]).max(), np.abs(h - a[4]).max(), np.abs(np.subtract(z, a[5])).max() if z else 0) > _tol(rows): out.append({"was": spec, "now": made(spec, c, h, z), "why": None})
    return out


def moved(S, L):
    """The setup with every area of `L` (places) where it belongs now."""
    by = {key(x["was"]): x["now"] for x in L if x["now"]}
    def walk(v): return v if isinstance(v, dict) and other(v) else by[key(v)] if isinstance(v, dict) and "and" in v and key(v) in by else {k: walk(x) for k, x in v.items()} if isinstance(v, dict) else [walk(x) for x in v] if isinstance(v, list) else v
    return walk(S) if by else S


def lost(x): a = read({}, x["was"]); return f"The {a[2]} on Face {a[0]} cannot follow the new shape: {x['why']}. Say where it belongs; checks wait until then."


def of(pd, S=None): return places(contract.rj(os.path.join(pd, "setup.json")) if S is None else S, contract.rj(os.path.join(pd, "cad", "facemap.json")), contract.rj(os.path.join(pd, "cad", "faces.json")))


def stamps(S, fm, old):
    """The stamps for the face table that follows `old`: an area that has one keeps it, one without was placed on the shape of `old`. old None: the shape is the same."""
    A = dict(fm.get("areas") or {}); have = specs(S)
    if old is None: return {k: v for k, v in A.items() if v != "new"}
    for k, (_, a) in have.items():
        if k not in A and (st := stamp(a, old)): A[k] = st
        elif A.get(k) == "new": del A[k]
    rest = [k for k in A if k not in have]; return {k: v for k, v in A.items() if v != "new" and (k in have or k in rest[-KEEP:])}


def placed(pd, new, old=None, shape=False):
    """The areas of the setup `new` that `old` does not have were placed just now, so they lie where they say on the shape of now. shape: that shape changed in the same step, and its face table is still to come."""
    import oskit
    f = os.path.join(pd, "cad", "facemap.json"); had = specs(old)
    with oskit.cad_lock(pd):
        fm = contract.rj(f)
        if not isinstance(fm, dict): return
        A = dict(fm.get("areas") or {}); was = dict(A)
        for k in specs(new):
            if k in had: continue
            A.pop(k, None)
            if shape: A[k] = "new"
        if A != was: oskit.save(f, json.dumps({**fm, "areas": A}))


def words(a, rim=False, steep=False):  # why nothing can act there, for people
    it = f"The {a[2]} on Face {a[0]}"
    if rim: return f"{it} lies on a cut edge of the thin sheet, which is only a line there. Use the whole face."
    if steep: return f"{it} reaches round to the steep side of the face, seen along {AX[a[1]].upper()}. Make it smaller, or move it."
    return f"{it} covers no whole element of the mesh, so nothing can act there. Make it bigger, move it onto the face, or set a finer mesh there."
