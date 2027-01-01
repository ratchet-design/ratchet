"""What criteria.exclude leaves out of the verdict, and the new verdict from stored stresses (CONTRACT.md "criteria.exclude").
An entry is a region, or {"region": <region>, "distance_mm": <mm> | "auto"}: the region and everything of the Part within that distance.
Nothing left out is hidden: every entry reports its size and the peak inside it.
The second half keeps a solved level: a run whose deck and mesh are the ones already solved reads those stresses again."""
import hashlib, json, math, os
import numpy as np
import arrays, contract, oskit, solvers, strength

AUTO_T = 0.4  # "auto" = 0.4 t from the region, t the wall thickness: beyond 0.4 t from a weld toe the notch part of the stress is practically gone, what is left is the structural stress (IIW Recommendations for Fatigue Design of Welded Joints and Components, 2.2.3.3)
AUTO_WHY = "0.4 x the mean wall thickness (2 x volume / surface area): the distance from a notch at which its local stress peak has practically gone (IIW fatigue recommendations, 2.2.3.3)"
STAMP = "solved.json"
ROOT = "From the force and moment at the held face (N / A + M y / I), as by hand. It is not in the picture: the stress at the edge of that face is left out."
bare = lambda at: f"The held edge is left out at {' and '.join(at['bare'])}: the stress right at it is not judged." if (at or {}).get("bare") else ""


# --- the entries -------------------------------------------------------------------------------------------------------------------
def entry(x):  # (region, distance: mm, "auto" or 0) of one criteria.exclude entry
    return (x.get("region"), x.get("distance_mm", 0)) if isinstance(x, dict) and ("distance_mm" in x or "region" in x) else (x, 0)

def label(x, rlabel):  # "HOLE and 3 mm around it"
    r, d = entry(x)
    return rlabel(r) if not d else f"{rlabel(r)} and {'0.4 wall thicknesses' if d == 'auto' else f'{d:g} mm'} around it"

def default_mm(P, SU):  # the distance "auto" stands for on this part, or None when the CAD files do not say
    try:
        if SU.get("shell"): return round(AUTO_T * float(SU["shell"]["thickness_mm"]), 2)
        v = float(json.load(open(os.path.join(P, "cad", "props.json"), encoding="utf-8"))["volume_mm3"]); a = sum(float(f["area_mm2"]) for f in json.load(open(os.path.join(P, "cad", "faces.json"), encoding="utf-8")))
        return float(f"{AUTO_T * 2 * v / a:.2g}")
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError): return None

def _volumes(X, c):  # of the tetrahedra with the corner rows c (n, 4), some at a time
    out = np.empty(len(c))
    for i in range(0, len(c), 1 << 14): P = X[c[i:i + (1 << 14)]]; out[i:i + (1 << 14)] = np.abs(np.einsum("ni,ni->n", P[:, 1] - P[:, 0], np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]))) / 6
    return out

def body_mm(Z, name):  # the same distance on a mating part, whose thickness is read from its mesh
    a, b = Z.bel[name]; F = Z.conn[a:b, :4][:, [[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]]].reshape(-1, 3); S = Z.X[Z.row(F[arrays.singles(arrays.triples(F, int(F.max()) + 1))])]
    v = _volumes(Z.X, Z.row(Z.conn[a:b, :4])).sum(); return float(f"{AUTO_T * 2 * v / (np.linalg.norm(np.cross(S[:, 1] - S[:, 0], S[:, 2] - S[:, 0]), axis=1).sum() / 2):.2g}")

def resolve(P, SU):  # "auto" -> mm in the setup in memory; an error sentence when the part's thickness is not known
    for cr in [SU.get("criteria"), *[mp.get("criteria") for mp in SU.get("mating_parts") or []]]:
        for x in (cr or {}).get("exclude") or []:
            if entry(x)[1] != "auto": continue
            if not (d := default_mm(P, SU)): return "criteria.exclude: distance_mm \"auto\" needs the part's volume and faces (cad/props.json, cad/faces.json); give the distance in mm"
            x.update(distance_mm=d, auto=True)
    return None

_TF = np.array([[0, 1, 2, 4, 5, 6], [0, 1, 3, 4, 9, 7], [1, 2, 3, 5, 8, 9], [0, 2, 3, 6, 8, 7]])  # the faces of a ten-node element of Z.conn (Gmsh's order: 8 lies between 2 and 3, 9 between 1 and 3): corners, then the mid nodes of edges 1-2, 2-3, 3-1
_HE = np.array([[0, 4], [4, 1], [1, 5], [5, 2], [2, 6], [6, 0], [0, 7], [7, 3], [1, 9], [9, 3], [2, 8], [8, 3]])  # its half edges, corner to mid node
_HS = np.array([[0, 3], [3, 1], [1, 4], [4, 2], [2, 5], [5, 0]])  # and those of an S6, whose mid nodes come right after its three corners
_AB = np.array([(i / 6, j / 6) for i in range(7) for j in range(7 - i)])
_N6 = (lambda a, b, c: np.stack([a * (2 * a - 1), b * (2 * b - 1), c * (2 * c - 1), 4 * a * b, 4 * b * c, 4 * c * a], 1))(1 - _AB.sum(1), _AB[:, 0], _AB[:, 1])

def _surface(Z, r, body):  # (the region's nodes, points all over its curved surface, the nodes of its body): kept with the mesh
    k = json.dumps([r, body], sort_keys=True); C = Z.__dict__.setdefault("zone_surface", {})
    if k in C: return C[k]
    if isinstance(r, dict) and "contact_edge" in r: import edges; C[k] = np.zeros(len(Z.X), bool), edges.CURVES[r["contact_edge"]], Z.bmask(body or "PART"); return C[k]  # a line on the surface, on no node of its own
    m, F = _faces(Z, r, body); P = b = None
    if F is not None:
        P = Z.X[m]
        if len(F) and len(F) < 40000: P = np.vstack([P, np.einsum("pn,fnk->fpk", _N6, Z.X[F]).reshape(-1, 3)])
        b = Z.bmask(Z.bodyof(m))
    C[k] = m, P, b; return C[k]

def _faces(Z, r, body):  # (the region's nodes, the element faces all of whose nodes are among them or None without a node): kept with the mesh
    k = json.dumps([r, body], sort_keys=True); C = Z.__dict__.setdefault("zone_faces", {})
    if k in C: return C[k]
    m = Z.rm(r, body); F = None
    if m.any():
        w = np.flatnonzero(m); own = [Z.bel[n] for n, (r0, r1) in Z.brow.items() if r0 <= w[-1] and r1 > w[0]]; E = Z.row(Z.conn[min(e for e, _ in own):max(e for _, e in own)]); E = E[m[E].any(1)]  # the elements of its body alone: an assembly has twenty others
        F = E if Z.sh else E[:, _TF].reshape(-1, 6); F = F[m[F].all(1)]; F = F[np.unique(np.sort(F, 1), axis=0, return_index=True)[1]]
    C[k] = m, F; return C[k]

def dist(Z, r, body=None):  # distance of every node of the region's body to the region (inf on the other bodies). Measured to its curved surface, not to its nodes: those are a whole element apart, and the zone would change with the mesh
    from scipy.spatial import cKDTree
    k = json.dumps([r, body], sort_keys=True); C = Z.__dict__.setdefault("zone_dist", {})
    if k in C: return C[k]
    m, P, b = _surface(Z, r, body); D = np.full(len(Z.X), np.inf)
    if P is not None: D[b] = cKDTree(P).query(Z.X[b])[0]; D[m] = 0
    C[k] = D; return D

def _rows(Z, r, body=None):  # the rows of the region's nodes, kept: the verdict of every body asks for the region of every joint
    k = json.dumps([r, body], sort_keys=True); C = Z.__dict__.setdefault("zone_rows", {})
    if k not in C: C[k] = np.flatnonzero(Z.rm(r, body))
    return C[k]

def gap(Z, r, i, body=None):  # the same distance of one node: the distances of all the others are a large part of a live answer
    if isinstance(r, dict) and "contact_edge" in r: _, P, b = _surface(Z, r, body); return float(np.sqrt(((P - Z.X[i]) ** 2).sum(1).min())) if b[i] else float("inf")
    k = json.dumps([r, body], sort_keys=True); C = Z.__dict__.setdefault("zone_near", {})
    if k not in C:
        w = _rows(Z, r, body); f = Z.X[F] if len(w) and 0 < len(F := _faces(Z, r, body)[1]) < 40000 else np.zeros((0, 6, 3)); c = f.mean(1)
        C[k] = w, Z.X[w], next((b for b in Z.brow.values() if b[0] <= w[0] < b[1]), (0, 0)) if len(w) else (0, 0), f, c, 5 / 3 * np.sqrt(((f - c[:, None]) ** 2).sum(2).max(1)) if len(f) else 0.0
    w, P, (r0, r1), f, c, far = C[k]; x = Z.X[i]
    if not r0 <= i < r1: return float("inf")  # on another body
    j = np.searchsorted(w, i)
    if j < len(w) and w[j] == i: return 0.0
    d = math.sqrt(((P - x) ** 2).sum(1).min())
    if len(f): f = f[np.sqrt(((c - x) ** 2).sum(1)) - far <= d]  # only these faces can come closer than the nearest node: the six shape functions of a face add up to at most 5/3 in size
    return min(d, math.sqrt(((np.einsum("pn,fnk->fpk", _N6, f) - x) ** 2).sum(2).min())) if len(f) else d

def mask(Z, x, body=None):  # the nodes one entry leaves out: its region, and with a distance every node of the same body that close to it. body: the mating part whose criteria name it
    r, d = entry(x)
    return dist(Z, r, body) <= d if d else Z.rm(r, body)

def rim(Z, excl, probe, body=None):  # where the mesh crosses the edge of the distance zones: (nodes inside, nodes outside, share of the way from the outer to the inner one), or None
    h = np.full(len(Z.X), np.inf); ex = np.zeros(len(Z.X), bool)
    for x in excl:
        if entry(x)[1]: h = np.minimum(h, dist(Z, entry(x)[0], body) - entry(x)[1])
        ex |= mask(Z, x, body)
    C = Z.row(Z.conn); C = C[(h[C] <= 0).any(1) & ~ex[C].all(1)]; S = C[:, _HS if Z.sh else _HE].reshape(-1, 2); S = np.vstack([S, S[:, ::-1]])  # the elements that edge goes through
    S = S[(h[S[:, 0]] <= 0) & ~ex[S[:, 1]] & probe[S].all(1)]  # from a node inside to one outside
    if not len(S): return None
    a, b = S.T; return a, b, np.where(np.isfinite(h[b]), h[b] / np.maximum(h[b] - h[a], 1e-12), 0)

def edge(Z, excl, probe, f, body=None):  # the largest f exactly on the edge of the distance zones: (value, xyz, the node outside), or None. The nodes outside alone lie anywhere up to an element from that edge, and next to a peak that would make the verdict jump with the mesh
    if not (r := rim(Z, excl, probe, body)): return None
    a, b, t = r; v = f[b] + t * (f[a] - f[b]); i = int(np.argmax(v))
    return float(v[i]), Z.X[b[i]] + t[i] * (Z.X[a[i]] - Z.X[b[i]]), int(b[i])

def report(Z, excl, probe, fields, steps, rlabel, body="PART"):  # one row per entry: how much of the body it leaves out and the worst criteria stress inside it. fields: that stress at every node, per step; probe: the nodes the criteria probe reads
    if not excl: return []
    c = Z.row(Z.conn[:, :4]); vol = None
    if not Z.sh: vol = _volumes(Z.X, c); b0, b1 = Z.bel[body]
    out = []
    for x in excl:
        r, d = entry(x); m = mask(Z, x, body); o = {"region": r, "name": label(x, rlabel), "distance_mm": d or None, **({"auto": AUTO_WHY} if isinstance(x, dict) and x.get("auto") else {}), "nodes": int(m.sum())}
        if vol is not None:  # an element counts by the share of its corners inside (a face alone has no volume)
            s = m[c].mean(1) if d else m[c].all(1).astype(float); s[:b0] = 0; s[b1:] = 0
            o.update(volume_mm3=float(f"{(s * vol).sum():.4g}"), volume_pct=float(f"{100 * (s * vol).sum() / max(vol[b0:b1].sum(), 1e-300):.3g}"))
        k = m & probe
        if k.any():
            j = contract.first_top([f[k].max() for f in fields]); i = int(np.argmax(np.where(k, fields[j], -np.inf)))
            o.update(peak_MPa=float(f"{fields[j][i]:.6g}"), node=int(Z.used[i]), xyz=[round(float(v), 3) + 0.0 for v in Z.X[i]], step=steps[j])
        out.append(o)
    return out

def suggest(Z, SU, i, auto_mm, rlabel, body="PART"):  # the entry that leaves out the zone at the verdict's node i, when it sits on or just outside a held, joined or excluded region: {"region", "name", "gap_mm", "distance_mm", "why"}. None when it lies farther away than the default distance: then it is the part's own stress and counts. body: a mating part, whose own criteria take the entry
    if not auto_mm: return None
    cr = SU if body == "PART" else next((m for m in SU.get("mating_parts") or [] if m.get("name") == body), None)
    if cr is None: return None  # a body the setup no longer names
    c = [(entry(x)[0], "excluded", entry(x)[1] or 0) for x in (cr.get("criteria") or {}).get("exclude") or []] + [(b["region"], "held", 0) for b in SU.get("bcs") or [] if b.get("region") is not None and not b.get("balance") and (b.get("dofs") or "coupling" in b)] + [(k[s], "joined", 0) for k in SU.get("connections") or [] for s in ("a", "b", "head", "thread") if s in k]
    best = None
    for r, kind, had in c:
        o = (body,) if kind == "excluded" and body != "PART" else (); w = _rows(Z, r, *o); n = int(np.subtract(*np.searchsorted(w, Z.brow[body])[::-1]))  # how many of them are on this body
        if not n or n == len(Z.X): continue
        g = gap(Z, r, i, *o)
        if g <= auto_mm and had < auto_mm and (best is None or g < best[0] - 1e-9): best = (g, r, kind)
    if best is None: return None
    return {"region": best[1], "name": rlabel(best[1]), "kind": best[2], "gap_mm": round(best[0], 3), "distance_mm": auto_mm, "why": AUTO_WHY}


MID = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9}  # C3D10: the midside node between two corners
_FC = np.array(((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)))  # the corners of the four faces of a C3D10 element, in the order of the face numbers
_FE = np.array([[(c[0], c[1], c[2]), (c[1], c[2], c[0]), (c[2], c[0], c[1])] for c in _FC.tolist()])  # its three edges: from a to b, and the corner w beside them
_FM = np.array([[[MID[min(p), max(p)] for p in ((a, b), (b, w), (w, a))] for a, b, w in e] for e in _FE.tolist()])  # the midside nodes of a-b, b-w and w-a
_dot = lambda a, b: a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]

def _corners(X, R, ek, k_, T, fid, nodes, least, rounds):
    """inside_corner at each of `nodes`, from the faces given: [the angle or None]. All edges of all faces at once."""
    if not len(ek): return [None] * len(nodes)
    e = R[ek]; at = np.arange(len(ek))[:, None]; F = e[at, _FC[k_]]; c, m = _FE[k_], _FM[k_]; at = at[:, :, None]; en, P, M = e[at, c], X[e[at, c]], X[e[at, m]]  # (face, edge, 3 points, xyz)
    face = fid.of(T) if hasattr(fid, "of") else np.array([fid.get(t, -1) for t in map(tuple, np.sort(T, axis=1).tolist())], np.int64)
    A, B, W = P[:, :, 0], P[:, :, 1], P[:, :, 2]; u = B - A; lu = np.sqrt(_dot(u, u))
    with np.errstate(all="ignore"):  # two corners on one point: no edge, no direction; `good` leaves them out
        u = u / lu[..., None]; d = 2 * (M[:, :, 1] + M[:, :, 2] - M[:, :, 0]) - W - (A + B) / 2; d = d - _dot(d, u)[..., None] * u; L = np.sqrt(_dot(d, d)); good = (lu > 0) & (L > 0)  # d: along the face, away from this edge, at its middle
        off = np.zeros(L.shape); r = [rounds.get(f) for f in face.tolist()] if rounds else []
        if any(r):
            on = np.array([bool(q) for q in r]); rad = np.array([q[0] if q else 1.0 for q in r], float)[:, None]; ax = np.array([q[1] if q else (0.0, 0.0, 0.0) for q in r], float)[:, None]
            h = W - (A + B) / 2; h = h - _dot(h, u)[..., None] * u; g = h - _dot(h, ax)[..., None] * ax
            off = np.where(on[:, None] & (_dot(h, d) > 0.9999 * L * np.sqrt(_dot(h, h))), np.degrees(np.arcsin(np.minimum(np.sqrt(_dot(g, g)) / (2 * rad), 1))), 0.0)
        n = np.stack([u[..., (i + 1) % 3] * d[..., (i + 2) % 3] - u[..., (i + 2) % 3] * d[..., (i + 1) % 3] for i in range(3)], axis=-1)
        o = X[e[np.arange(len(ek)), 6 - _FC[k_].sum(1)]][:, None]; n = n / L[..., None] * np.where(_dot(n, o - A) > 0, -1.0, 1.0)[..., None]; d = d / L[..., None]
    q = np.nonzero(good.ravel())[0]; t = q // 3; ab = np.sort(en[:, :, :2], axis=2).reshape(-1, 2)[q].astype(np.int64); d, n, off = d.reshape(-1, 3)[q], n.reshape(-1, 3)[q], off.ravel()[q]
    key = ab[:, 0] * len(X) + ab[:, 1]; s = np.argsort(key, kind="stable"); ks = key[s]; first = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]) if len(ks) else np.zeros(0, int)
    p = first[np.diff(np.r_[first, len(ks)]) == 2]; i, j = s[p], s[p + 1]  # the edges with a face on either side
    ok = (_dot(d[j], n[i]) > 0) & ~((face[t[i]] == face[t[j]]) & (face[t[j]] != -1)); i, j = i[ok], j[ok]  # inside one CAD face there is no corner
    a = np.degrees(np.arccos(np.clip(-_dot(d[i], d[j]), -1, 1))) - off[i] - off[j]; best = np.zeros(len(X))
    np.maximum.at(best, np.concatenate([F[t[i]], F[t[j]]], axis=1).ravel(), np.repeat(a, 6))  # an edge counts for every corner of its two faces
    return [round(180 - b, 1) if b > least else None for b in best[nodes].tolist()]

def inside_corner(X, R, bf, fid, i, least=20.0, rounds=None):
    """The angle of the empty space (degrees) in the sharpest inside corner of the solid at node i, or None on a smooth, flat or outside place. X: node positions, R: the C3D10 elements as rows of X,
    bf: (element, face number, corner ids) of the boundary faces, fid: sorted corner ids -> CAD face. The surface direction comes from the curved (six node) faces, so a fillet of one element is still smooth.
    rounds: {CAD face: (radius, axis)}. A coarse live mesh can have flat faces there: each one leaves the true surface by half the arc it spans, which is no corner (a 3 mm fillet in two elements read as a corner of 158 degrees)."""
    ek, k_, T = bf[:3]; F = R[ek[:, None], _FC[k_]]; mine = (F == i).any(1)
    if not mine.any(): return None
    m = np.isin(F, F[mine]).sum(1) >= 2; return _corners(X, R, ek[m], k_[m], T[m], fid, [i], least, rounds)[0]  # the faces around, those that share an edge among them

def corner_near(X, R, bf, fid, i, rounds=None):
    """(angle, node) of the sharpest inside corner at node i or, when i is on none, at a point of the elements that hold i: on a fine mesh the highest point is often the one beside the edge. (None, i): no corner there."""
    near = np.unique(R[(R == i).any(1)])
    if not len(near): return None, i
    ek, k_, T = bf[:3]; in_ = np.zeros(len(X), bool); in_[near] = True; m = in_[R[ek]].any(1); near = near.tolist()  # m: the faces around
    a = dict(zip(near, _corners(X, R, ek[m], k_[m], T[m], fid, near, 20.0, rounds)))
    if a[i]: return a[i], i
    return max(((v, j) for j, v in a.items() if v), default=(None, i), key=lambda q: -q[0])

def lines(sf):  # the zones in words, for the report and the MCP reply
    o = [f"Left out of the verdict: {z['name']}, " + (f"{z['volume_mm3']:g} mm3 ({z['volume_pct']:g} % of the part), " if z.get("volume_mm3") else f"{z['nodes']} mesh points, ")
         + (f"peak inside {z['peak_MPa']:.4g} MPa at {z['xyz']}" + (f" @ step {z['step']}" if z.get("step") else "") if z.get("peak_MPa") is not None else "no point of the stress probe inside") + (f". The distance is {z['auto']}" if z.get("auto") else "") + "." for z in sf.get("zones") or []]
    if o and (sf.get("at") or {}).get("root"): o.append(ROOT)
    if o and (b := bare(sf.get("at"))): o.append(b)
    if o and sf.get("value_all"): o.append(f"With nothing left out: stress {sf['stress_all_MPa']:.4g} MPa, safety factor {sf['value_all']:.2f}.")
    return o

def advice(R):  # stress_at.suggest in words, only for a stress that grew and is not converged: a converged one, one that fell, or one the part is safe from by a wide margin is no reason to leave anything out
    sf = R.get("sf") or {}; s = (sf.get("at") or {}).get("suggest"); c = R.get("change_pct") or {}; c = c.get("verdict", c.get(sf.get("probe")))
    if not s or R.get("converged") is not False or (R.get("wide_margin") or {}).get("pass") or not (isinstance(c, (int, float)) and c > 0): return None
    g = s["gap_mm"]; on = {"held": "held region", "joined": "joined region", "excluded": "excluded region"}[s["kind"]]
    return (f"The governing peak sits {'on' if g <= 0 else f'{g:g} mm from'} the {on} {s['name']} and grew {c:.3g} % from coarse to fine. So close to a held or excluded edge, stress can grow with every finer mesh and is then not real. To leave the zone out, "
            f"add {json.dumps({'region': s['region'], 'distance_mm': s['distance_mm']})} to criteria.exclude ({s['distance_mm']:g} mm = {s['why']}). A setup that changes only criteria is judged from the stored stresses without a new solve; the zone stays in the result.")


# --- a new verdict from the stored stresses ----------------------------------------------------------------------------------------
_JUDGE = ("combinations", "criteria", "checks", "convergence", "probes", "fatigue", "fdm", "bolts", "welds", "regions")  # what is read from the stresses after the solve
REUSE = [None]  # the stamp of the last run while this run may read its stresses (start), else None

def _sha(o): return hashlib.sha1(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()

def _made_by():  # what solves here, as far as it is known before a solve: the app's version, the CalculiX program (stock or MKL, a new build has another size or time) and the external solver
    exe = contract.ccx_exe(); ext = solvers.external()[0]
    try: s = os.stat(exe); at = [s.st_size, s.st_mtime_ns]
    except OSError: at = None
    return [contract.version(), exe, at, ext and ext.title]

def _hashes(SU, geom):  # (hash of what decides the stresses, hash of the whole setup)
    an = SU.get("analysis", "static"); shaken = an in strength.VIBRATION  # the solver gives only their natural frequencies and shapes: the shaking (the block named like the analysis) and the damping come in after the solve (vibration.post)
    S = {k: v for k, v in SU.items() if k not in _JUDGE and not (shaken and k in (an, "damping"))}; R = SU.get("regions") or {}; used = {}
    S["analysis"] = an; S["mesh"] = {"refine": 1.5, **{k: v for k, v in (SU.get("mesh") or {}).items() if k != "auto_passes"}}  # what is usual counts the same written out or left out
    S["material"] = {k: v for k, v in SU["material"].items() if k not in strength.KEYS and not (shaken and k == "damping_ratio")}
    if SU.get("mating_parts"): S["mating_parts"] = [{k: {q: w for q, w in v.items() if q not in strength.KEYS} if k == "material" and isinstance(v, dict) else v for k, v in m.items() if k != "criteria"} for m in SU["mating_parts"]]  # an added part has its own rule for the verdict, and its own strengths
    def walk(o):  # the named regions the model itself uses
        if isinstance(o, str) and o in R and o not in used: used[o] = R[o]; walk(R[o])
        elif isinstance(o, dict): [walk(v) for v in o.values()]
        elif isinstance(o, list): [walk(v) for v in o]
    walk(S)
    return _sha([S, used, geom, _made_by()]), _sha([SU, geom])

def start(P, SU, geom, more=False):  # the stamp of the last full run when only the judging part of the setup changed since, else None (the same setup sent again is solved again, except when the caller asks for the solved levels: more, for one finer mesh or for the frequencies beside a full check). Read before the run touches fea/
    REUSE[0] = None; f = os.path.join(P, "fea", STAMP); h = _hashes(SU, geom)
    try: st = json.load(open(f, encoding="utf-8")); os.remove(f)  # a run that ends early leaves no stamp of levels it may have replaced
    except (OSError, ValueError): st = None
    if st and st.get("solve") == h[0] and (more or st.get("setup") != h[1]) and all(os.path.isfile(os.path.join(P, "fea", t, STAMP)) for t in ("coarse", "fine")): REUSE[0] = st
    return h, REUSE[0]

def finish(P, h, **more):  # after results.json is written
    with open(os.path.join(P, "fea", STAMP), "w", encoding="utf-8") as f: json.dump({"solve": h[0], "setup": h[1], **more}, f)

def deck_key(deck, mesh_file):  # what a level solves, its job text and its mesh file, and what solves it
    s = hashlib.sha1((deck + json.dumps(_made_by())).encode()); [s.update(b) for b in oskit.pieces(mesh_file)]; return s.hexdigest()

def kept(d, key, ask=False):  # ask: the caller wants the stored stresses whatever the last full run was (the live update). the stamp of fea/<tag> when this run may read it and its stresses belong to this very deck and are all there, else None
    if not ((REUSE[0] or ask) and key): return None
    try: st = oskit.load(os.path.join(d, STAMP))
    except (OSError, ValueError): return None
    return st if st.get("deck") == key and st.get("sizes") and st["sizes"] == _sizes(d) else None  # no sizes: a stamp from before they were written

def _sizes(d): return {f: os.path.getsize(p) for f in solvers.RUN_FILES if os.path.isfile(p := os.path.join(d, f))}  # Free up space takes these files, a full disk or a stopped copy cuts them

def forget(d):
    try: os.remove(os.path.join(d, STAMP))
    except FileNotFoundError: pass

def moved(d, key):  # the level went to another folder (engine.hand_down), its job text names the mesh file there
    f = os.path.join(d, STAMP)
    if os.path.isfile(f):
        with open(f, encoding="utf-8") as h: st = json.load(h)
        tmp = f"{f}.{os.getpid()}.tmp"  # the file may have a second name in the folder of the pass before: a new file in its place leaves that one as it is
        with open(tmp, "w", encoding="utf-8") as h: json.dump({**st, "deck": key}, h)
        oskit.patient(os.replace, tmp, f)

def keep(d, key, sv, held=None):  # after a good solve; held: the note of a run that kept a loaded region in its plane (nonlinear.hold_plane)
    oskit.write(os.path.join(d, STAMP), json.dumps({"deck": key, "solver": {k: getattr(sv, k, None) for k in ("ran", "name", "short", "version", "why", "log", "backend", "device_mb", "gpu_note")}, "held": held, "sizes": _sizes(d)}))
