"""An assembly taken apart: every body becomes a part of its own that carries the forces the assembly put on it, so it can be optimized alone.

engine.py calls save() after a solve: the force at every node of a joint is what the elements of the body hold there (stiffness x movement) minus the
loads that sit on the node itself. That needs no more output from the solver and holds for every kind of joint. apart() makes the new parts: the solid,
its own supports and loads, and one "joint" load per joint, whose pattern lies in inputs/joints.npz (spread() puts it on any mesh). A body that hangs only on
its joints gets a support with "balance": hold() turns it into as few single directions at single points as stop the body, and even() makes the loads add
up to nothing, so these points carry no force. Units mm, N, MPa."""
import json, os, sys, subprocess
import numpy as np

_A, _B = (5 + 3 * 5 ** .5) / 20, (5 - 5 ** .5) / 20
_G4 = [[_A if i == j else _B for i in range(4)] for j in range(4)]  # the 4 points of a C3D10, each with 1/24 of the unit tet
MIDS = ((0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3))  # engine.MID


def _slopes(L):  # dN/d(L1, L2, L3) of the 10 shape functions, (10, 3)
    d = np.zeros((10, 4))
    for i in range(4): d[i, i] = 4 * L[i] - 1
    for n, (i, j) in enumerate(MIDS, 4): d[n, i], d[n, j] = 4 * L[j], 4 * L[i]
    return d[:, 1:] - d[:, :1]


def inner(X, R, U, E, nu):
    """The nodal forces (n, 3) that hold the elements R (rows, 10) in the shape U: outer forces of every kind added up, 0 at a node nothing pulls on."""
    P, u = X[R], U[R] - U[R].mean((0, 1)); f = np.zeros(P.shape); mu, la = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
    for L in _G4:
        J = np.einsum("ka,nkj->naj", D := _slopes(L), P); G = np.einsum("nja,ka->nkj", np.linalg.inv(J), D)  # G: dN/dx
        H = np.einsum("nki,nkj->nij", u, G); S = mu * (H + H.transpose(0, 2, 1)); S[:, range(3), range(3)] += la * np.trace(H, axis1=1, axis2=2)[:, None]
        f += np.einsum("nkj,nij,n->nki", G, S, np.linalg.det(J) / 24)
    out = np.zeros(X.shape); np.add.at(out, R, f); return out


# --- after a solve of the assembly -------------------------------------------------------------------------------------------------------
FILE = "joints.npz"  # in fea/<mesh>/ of a solved assembly, in inputs/ of a part made from it
_ENDS = ("a", "b", "head", "thread")


def rigid(X, L):  # (n, 3, 6): how every node moves in the 6 rigid motions (3 shifts, 3 turns about the origin, a turn in units of 1/L)
    A = np.zeros((len(X), 3, 6)); A[:, range(3), range(3)] = 1.0
    for d in range(3): A[:, d, 3:] = np.cross(X, np.eye(3)[d]) / L
    return A


def loose(SU, Z, at):  # the rigid motions (6, k) of the nodes in mask `at` that the supports leave free; a "balance" support counts as none
    A = rigid(Z.X, Z.diag); H = np.zeros((6, 6)); AX = "xyz"
    for b in SU["bcs"]:
        if b.get("balance") or not (b.get("dofs") or "coupling" in b): continue
        m = Z.rm(b["region"]) & at; Am = A[m]; ds = [d for d in b.get("dofs") or [1, 2, 3, 4, 5, 6]]
        if not len(Am): continue
        if "cyl" in b:  # radial, tangential, axial
            e = np.eye(3)[AX.index(b["cyl"]["axis"])]; r = Z.X[m] - np.array(b["cyl"]["center"], float); r -= (r @ e)[:, None] * e; r /= np.maximum(np.linalg.norm(r, axis=1), 1e-12)[:, None]
            Am = np.stack([np.einsum("ni,nij->nj", r, Am), np.einsum("ni,nij->nj", np.cross(e, r), Am), np.einsum("i,nij->nj", e, Am)], 1)
        for d in ds:
            if d <= 3: H += Am[:, d - 1].T @ Am[:, d - 1] / len(Am)
            else: H[d - 1, d - 1] += 1.0
    w, V = np.linalg.eigh(H); return V[:, w < 1e-7 * max(w.max(), 1e-30)] if w.max() > 0 else np.eye(6)


def why_not(SU):  # what an assembly cannot have when its parts are to stand alone, or None
    mats = [SU.get("material") or {}, *(m.get("material") or {} for m in SU.get("mating_parts") or [])]; nl = SU.get("nonlinear") or {}
    if SU.get("analysis", "static") != "static": return "it is not a static stress analysis"
    if SU.get("shell"): return "it is a thin sheet"
    if nl.get("large_deflection"): return "it uses large deflection"
    if nl.get("plasticity") or any(k in m for m in mats for k in ("hyperelastic", "orthotropic")): return "a material is not plain linear"
    return None


def outer(R):
    """The outer faces of the elements R as tri6: corners, then the points between them."""
    mid = {frozenset(m): n for n, m in enumerate(MIDS, 4)}; ring = lambda *c: [*c, *(mid[frozenset((c[i], c[(i + 1) % 3]))] for i in range(3))]
    A = np.concatenate([R[:, ring(*c)] for c in ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3))])
    _, i, n = np.unique(np.sort(A[:, :3], axis=1), axis=0, return_index=True, return_counts=True); return A[i[n == 1]]


def points(T):
    """The integration points of the tri6 faces T (n, 6, 3): [(shape functions, places, areas)]."""
    import supports
    for w, q in supports._T7:
        N, D = supports._tri(*q); yield N, np.einsum("k,nkj->nj", N, T), w * np.linalg.norm(np.cross(np.einsum("k,nkj->nj", D[0], T), np.einsum("k,nkj->nj", D[1], T)), axis=1)


def traction(X, T, f):
    """The force per area at the nodes X of the faces T that is worth exactly the nodal forces f (cases, n, 3) on this mesh."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    n = len(X); M = sum(a[:, None, None] * np.outer(N, N) for N, _, a in points(X[T])); lu = splu(coo_matrix((M.ravel(), (np.repeat(T, 6, 1).ravel(), np.tile(T, (1, 6)).ravel())), (n, n)).tocsc())
    return np.array([lu.solve(v) for v in f])


def save(out_file, SU, Z, U, steps, first, files):
    """Writes the joint forces of every body and load case to out_file. U: the movement (n, 3) per solved step; steps: their names; first: the name of the step that only tightens bolts."""
    names = {b: i for i, b in enumerate(Z.brow)}; cases = [k for k, n in enumerate(steps) if n != first]; mats = dict(Z.mats); out, info = {}, {}
    SL = [s["loads"] for s in SU["steps"]] if SU.get("steps") else [SU.get("loads") or []]
    from scipy.spatial import cKDTree
    for b, bi in names.items():
        r0, r1 = Z.brow[b]; e0, e1 = Z.bel[b]; X = Z.X[r0:r1]; R = Z.row(Z.conn[e0:e1]) - r0; on = lambda spec: Z.rm(spec)[r0:r1]; me = np.zeros(len(Z.X), bool); me[r0:r1] = True
        F = np.zeros((len(cases), r1 - r0, 3))
        for j, k in enumerate(cases):
            F[j] = inner(X, R, U[k][r0:r1], mats[b]["E_MPa"], mats[b]["nu"])
            if (p := Z.sup.P.get(steps[k])) is not None: F[j] -= p[r0:r1]
            for s in Z.sup.k.values(): F[j] += s[r0:r1] * U[k][r0:r1]  # a support that gives way stays with the part
        Q = Z.sup.Q[r0:r1] if Z.sup.Q is not None else None; held = Z.rfm[r0:r1]  # what a rigid support carries stays with the support
        F = np.where(held, 0.0, F) if Q is None else np.einsum("nji,snj->sni", Q, np.where(held, 0.0, np.einsum("nij,snj->sni", Q, F)))
        joint = [([c["name"]], m) for c in Z.cn for e in _ENDS if e in c and (m := on(c[e])).any()]; own = np.zeros(r1 - r0, bool); keep = []
        for i, c in enumerate(SU["bcs"]):
            if "coupling" in c: own |= on(c["region"])
        at_joint = np.logical_or.reduce([m for _, m in joint]) if joint else own & False
        for s, ls in enumerate(SL):
            for i, l in enumerate(ls):
                if l["type"] == "move": keep += [[s, i, 1.0]] * any(on(c["region"]).any() for c in SU["bcs"] if c.get("name") == l["support"]); continue
                if "region" not in l: keep += [[s, i, 1.0]] * (l.get("body", b) in (b, "*")); continue
                if not (m := on(l["region"])).any(): continue
                share = Z.share.get((s + len(steps) - len(cases), i))  # {body: its part} of a force that went in as forces at the nodes
                if l["type"] in ("force", "remote") and share is None:  # it comes through a rigid or averaging body, which shows in F
                    if (m & at_joint).any() or (Z.rm(l["region"]) & ~me).any(): joint.append(([l.get("name") or f"Load {i + 1}"], m)); continue
                    own |= m
                if (w := 1.0 if share is None else share.get(b, 0.0)) > 1e-9: keep.append([s, i, w])
        groups = []
        for n, m in joint:  # joints that share nodes are one: the force on such a node cannot be told apart
            hit = [g for g in groups if (g[1] & m).any()]; groups = [g for g in groups if not any(g is h for h in hit)] + [(list(dict.fromkeys(sum([h[0] for h in hit], []) + n)), np.logical_or.reduce([m, *(h[1] for h in hit)]))]
        faces = Z.fnb[b]; skin_ = outer(R); skin = np.zeros(r1 - r0, bool); many = np.zeros(r1 - r0, int)
        for q in faces.values(): many[Z.row(np.array(sorted(q))) - r0] += 1
        skin = many > 0; size = np.linalg.norm(F, axis=2).max(0) if len(F) else np.zeros(r1 - r0); big = size > 1e-4 * max(size.max(), 1e-30)
        if groups:  # a joint also pulls at nodes just beside its faces
            j = np.logical_or.reduce([m for _, m in groups]); left = np.nonzero(big & skin & ~j & ~own)[0]
            if len(left):
                near = np.argmin([cKDTree(X[m]).query(X[left])[0] for _, m in groups], 0)
                for g, (_, m) in enumerate(groups): m[left[near == g]] = True
        rows = []
        for g, (n, m) in enumerate(groups):
            q = np.nonzero(m & big)[0]
            if not len(q): continue  # a contact that stays open
            ids = {c: set((Z.row(np.array(sorted(v))) - r0).tolist()) & set(q.tolist()) for c, v in faces.items()}; ids = {c: v for c, v in ids.items() if v}
            on_, miss, gain = [], set(q.tolist()), lambda c: size[list(ids[c] & miss)].sum()  # the faces that carry it: not one that only shares an edge with them, or has a trace of it
            while miss and size[list(miss)].sum() > 0.01 * size[q].sum() and gain(c := max(ids, key=gain)) > 0: on_.append(c); miss -= ids[c]
            f = F[:, q]; at = np.round(np.average(X[q], axis=0, weights=size[q]), 3)
            near = np.zeros(r1 - r0, bool); near[q] = True; T = skin_[near[skin_].any(1) & np.logical_or.reduce([np.isin(skin_, Z.row(np.array(sorted(faces[c]))) - r0).all(1) for c in on_])]
            u, T = np.unique(T, return_inverse=True); T = T.reshape(-1, 6)
            for k, v in (("x", X[u]), ("t", T), ("p", traction(X[u], T, np.where(near[u][None, :, None], F[:, u], 0.0)))): out[f"{bi}.{g}.{k}"] = v
            rows.append({"key": f"{bi}.{g}", "names": n, "faces": sorted(int(c) for c in on_), "at": at.tolist(), "force": f.sum(1).tolist(), "moment": np.cross(X[q] - at, f).sum(1).tolist()})
        info[b] = {"joints": rows, "loads": keep, "bcs": [i for i, c in enumerate(SU["bcs"]) if on(c["region"]).any()], "free": int(loose(SU, Z, me).shape[1]), "gross": float(np.linalg.norm(F, axis=2).sum(1).max()) if len(F) else 0.0}
    np.savez_compressed(out_file, info=json.dumps({"setup": SU, "raw": RAN[0], "ran": RAN[1], "files": files, "first": first, "bodies": info, "nodes": len(Z.X)}), **out)


# --- in the solve of a part made from it ---------------------------------------------------------------------------------------------------
def field(P, l):  # (nodes, faces, force per area at the nodes) of a joint load: "J0.1" is joint 0 in load case 1
    k, s = l["field"].split(".")
    with np.load(os.path.join(P, "inputs", FILE)) as z: return z[k + ".x"], z[k + ".t"], z[k + ".p"][int(s)]


def problems(P, wh, l):  # what is wrong with a joint load, as messages
    three = lambda v: isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) and np.isfinite(x) for x in v)
    if not all(three(l.get(k)) for k in ("force", "moment", "at")): return [f"{wh}: force, moment and at need 3 numbers each"]
    try: field(P, l); return []
    except (OSError, KeyError, ValueError, IndexError, AttributeError): return [f"{wh}: its force pattern is missing (inputs/{FILE}). Split the assembly again"]


def spread(P, l, faces):
    """A joint load on the mesh of the part: (node ids (n, 6), forces (n, 6, 3)). The force per area is read off the faces of the assembly's mesh, so the same mesh gets the same nodal forces; a straight
    field on top makes the force and the moment exactly those of the load, so a changed "force" also counts."""
    from scipy.spatial import cKDTree
    import supports
    X0, T0, p0 = field(P, l); ids, T = (np.concatenate(a) for a in zip(*((i, t) for i, t, _ in faces))); n = len(ids); Ns, xs, ws = zip(*points(T)); x, w = np.concatenate(xs), np.concatenate(ws)
    C = X0[T0[:, :3]]; a, b = C[:, 1] - C[:, 0], C[:, 2] - C[:, 0]; nn = np.cross(a, b); A2 = np.linalg.norm(nn, axis=1); t = np.zeros(x.shape); best, on = np.full(len(x), -np.inf), np.zeros((len(x), 3)); which = np.zeros(len(x), int)
    for k in cKDTree(C.mean(1)).query(x, k=min(24, len(C)))[1].reshape(len(x), -1).T:  # the old face each point lies in
        d = x - C[k, 0]; m = nn[k] / A2[k, None]; l2 = np.einsum("ij,ij->i", np.cross(d, b[k]), m) / A2[k]; l3 = np.einsum("ij,ij->i", np.cross(a[k], d), m) / A2[k]
        for _ in range(3):  # the face is curved: its own coordinates of the point
            N, D = supports._tri(l2, l3); d = x - np.einsum("kn,nkj->nj", N, V := X0[T0[k]]); g, h = (np.einsum("kn,nkj->nj", e, V) for e in D); gg, gh, hh, gd, hd = (np.einsum("ij,ij->i", *e) for e in ((g, g), (g, h), (h, h), (g, d), (h, d)))
            q = np.maximum(gg * hh - gh * gh, 1e-3 * A2[k] ** 2); l2, l3 = (l2 + (hh * gd - gh * hd) / q).clip(-1, 2), (l3 + (gg * hd - gh * gd) / q).clip(-1, 2)
        d = x - np.einsum("kn,nkj->nj", supports._tri(l2, l3)[0], X0[T0[k]]); L = np.stack([1 - l2 - l3, l2, l3], 1); q = L.min(1).clip(max=0) - np.linalg.norm(d, axis=1) / np.sqrt(A2[k]); up = q > best; best[up], on[up], which[up] = q[up], L[up], k[up]
    hit = best > -0.1; L = on[hit].clip(0); L /= L.sum(1)[:, None]; t[hit] = np.einsum("kn,nkj->nj", supports._tri(L[:, 1], L[:, 2])[0], p0[T0[which[hit]]]) * w[hit, None]; used = hit if hit.any() else ~hit
    at, wu = np.array(l["at"], float), np.where(used, w, 0.0); c = wu @ x / wu.sum(); y = x - c; dF = np.array(l["force"], float) - t.sum(0); dM = np.array(l["moment"], float) + np.cross(at - c, np.array(l["force"], float)) - np.cross(y, t).sum(0)
    I = np.einsum("n,nij->ij", wu, (y ** 2).sum(1)[:, None, None] * np.eye(3) - y[:, :, None] * y[:, None, :]); t += wu[:, None] * (dF / wu.sum() + np.cross(np.linalg.lstsq(I, dM, rcond=1e-9)[0], y))
    return ids, sum(np.asarray(N)[None, :, None] * t[k * n:(k + 1) * n][:, None] for k, N in enumerate(Ns))


def hold(SU, Z):
    """The setup with its "balance" support written as single directions at single points, as few as stop the part. Z.drift: the motions they stop, for even()."""
    Z.drift = None
    if not any(b.get("balance") for b in SU["bcs"]): return SU
    from scipy.linalg import qr
    N = loose(SU, Z, np.ones(len(Z.X), bool)); rest = [b for b in SU["bcs"] if not b.get("balance")]; b = next(b for b in SU["bcs"] if b.get("balance")); taken = np.zeros(len(Z.X), bool)
    for c in rest: taken |= Z.rm(c["region"])
    Z.drift = N; k = N.shape[1]
    if not k: return {**SU, "bcs": rest}
    q = np.nonzero(Z.rm(b["region"]) & ~taken)[0]; q = q[:: max(1, len(q) // 3000)]; A = rigid(Z.X[q], Z.diag).reshape(-1, 6) @ N; _, R, p = qr(A.T, mode="economic", pivoting=True)
    if len(p) < k or abs(R[k - 1, k - 1]) < 1e-6 * abs(R[0, 0]): raise ValueError("The faces of the joints are too small to balance the part on. Give the part a support.")
    at = {}
    for i in p[:k]: at.setdefault(int(q[i // 3]), []).append(int(i % 3) + 1)
    return {**SU, "bcs": rest + [{"name": f"{b.get('name') or 'Balance'} {j}", "region": {"point": Z.X[n].tolist()}, "dofs": sorted(d)} for j, (n, d) in enumerate(at.items(), 1)]}


def even(Z, eq, weight):
    """What is missing until the loads of a case, eq = [force, moment about the origin], move the part in none of its free directions: (forces (n, 3) on the nodes with a weight, their size / the length scale)."""
    A = rigid(Z.X, Z.diag); N = Z.drift; g = N.T @ np.r_[eq[0], eq[1] / Z.diag]; AN = A @ N; y = np.linalg.solve(np.einsum("n,nij,nik->jk", weight, AN, AN), -g); return weight[:, None] * (AN @ y), float(np.linalg.norm(g))


# --- the new parts ---------------------------------------------------------------------------------------------------------------------------
RAN = None  # (setup.json as the run read it, the same with its formulas worked out), set by engine.py
_CARRIES = ("material", "part_solid", "mating_parts", "bcs", "loads", "steps", "connections")  # what the joint forces hang on


class Refused(Exception):
    """The one sentence the user reads."""


def _basis(S):  # what must not have changed since the forces were worked out, with every named region written out
    R = S.get("regions") or {}
    def out(x, deep=0):
        if isinstance(x, str) and x in R and deep < 20: return out(R[x], deep + 1)
        if isinstance(x, dict): return {k: v if k == "name" else out(v, deep) for k, v in x.items() if k not in ("criteria", "mesh_scale")}
        return [out(v, deep) for v in x] if isinstance(x, list) else x
    return out({k: S.get(k) for k in _CARRIES if S.get(k)})


def _files(P, S):
    import viz
    return {f: viz.step_key(os.path.join(P, f)) for f in ["cad/part.step", *(m["step"] for m in S.get("mating_parts") or [] if m.get("step"))]}


def forces(P):
    """What save() wrote in the newest run of the assembly at P: (info, the arrays). The finer mesh counts when both are there."""
    try:
        with open(os.path.join(P, "setup.json"), encoding="utf-8") as h: now = json.load(h)
    except (OSError, ValueError): raise Refused("The assembly has no setup yet.")
    if len(now.get("mating_parts") or []) < 1: raise Refused("This is one part alone, so there is nothing to split.")
    if w := why_not(now): raise Refused(f"This assembly cannot be split: {w}.")
    old = False
    for tag in ("fine", "coarse"):
        f = os.path.join(P, "fea", tag, FILE)
        if not os.path.isfile(f): continue
        with np.load(f) as z: info = json.loads(str(z["info"])); D = {k: z[k] for k in z.files if k != "info"}
        if _basis(info["raw"]) == _basis(now) and info["files"] == _files(P, now): return info, D
        old = True
    raise Refused("The assembly changed after its last run. Run it again, then split it." if old else "The forces between the parts are not known yet. Run the assembly once, then split it.")


def _region(S, spec, b, face, body=None, deep=0):
    """A region of the assembly as body b alone has it, or None when it has nothing on b. face: {face id in the assembly: in the new part}."""
    if isinstance(spec, str):
        return "ALL" if spec == "ALL" else _region(S, S["regions"][spec], b, face, body, deep + 1) if deep < 20 else None
    body = spec.get("body", body); k = next(k for k in spec if k not in ("tol", "body")); v = spec[k]; rest = {"tol": spec["tol"]} if "tol" in spec else {}
    if k in ("and", "or", "not"):
        L = [_region(S, x, b, face, body, deep + 1) for x in v]; on = [x for x in L if x is not None]
        if k == "not": return ({"not": on} if on else "ALL") if (body or "PART") in (b, "*") else None
        return None if not on or k == "and" and len(on) < len(L) else {k: on}
    if (body or "PART") not in (b, "*"): return None
    if k != "faces": return {k: v, **rest}
    ids = [i for i in v if i in face]
    if any(face[i] is None for i in ids): raise Refused(f"{b}: a face the setup uses could not be found again on the part alone.")
    return {"faces": [face[i] for i in ids], **rest} if ids else None


def setup_of(info, b, face):
    """The setup of body b alone. Its joint loads name their pattern J<n>.<load case>."""
    S, I = info["ran"], info["bodies"][b]; m = next((m for m in S.get("mating_parts") or [] if m["name"] == b), None); reg = lambda x: _region(S, x, b, face); new = {"analysis": "static", "material": (m or S)["material"]}
    mesh = {k: v for k, v in S["mesh"].items() if k not in ("local", "split_planes")}; mesh["size_mm"] = round(mesh["size_mm"] * ((m or {}).get("mesh_scale") or 1), 4); local = []
    for l in S["mesh"].get("local") or []:
        ids = [face[i] for i in l.get("faces") or [] if face.get(i)] if info["shared"] or not m else []
        if l.get("box") or ids: local.append({**l, **({"faces": ids} if ids else {})})
    new["mesh"] = {**mesh, **({"local": local} if local else {})}
    if any(k in S["bcs"][i] for i in I["bcs"] for k in ("coupling", "stiffness_N_per_mm") if sum(i in J["bcs"] for J in info["bodies"].values()) > 1): raise Refused(f"{b} shares a support with another part, and how much of it each part takes is not known. Give each part a support of its own.")
    new["bcs"] = [{**S["bcs"][i], "region": reg(S["bcs"][i]["region"])} for i in I["bcs"]]
    J = [{"type": "joint", "name": " + ".join(j["names"]), "region": {"faces": [face[f] for f in j["faces"]]}, "at": j["at"]} for j in I["joints"]]
    if I["free"]:
        if not J: raise Refused(f"{b} is held by nothing and touches nothing, so it carries no load.")
        new["bcs"].append({"name": "Balance", "region": {"faces": sorted({f for j in J for f in j["region"]["faces"]})}, "dofs": [1, 2, 3], "balance": True})
    def loads(s, given):
        out = []
        for _, i, w in (x for x in I["loads"] if x[0] == s):
            l = {k: v for k, v in given[i].items() if k != "body"}
            if "region" in l: l["region"] = reg(l["region"])
            if w < 1 - 1e-9: l.update({k: [w * x for x in l[k]] for k in ("vector", "force") if k in l and l["type"] != "gravity"})
            out.append(l)
        return out + [{**j, "force": I["joints"][n]["force"][s], "moment": I["joints"][n]["moment"][s], "field": f"J{n}.{s}"} for n, j in enumerate(J)]
    if S.get("steps"): new["steps"] = [{**t, "loads": loads(s, t["loads"])} for s, t in enumerate(S["steps"])]
    else: new["loads"] = loads(0, S.get("loads") or [])
    names = {t["name"] for t in S.get("steps") or []}; cr = dict((m or S).get("criteria") or {}); cr0 = S.get("criteria") or {}; pr = {}
    if not m: pr = {n: {**p, "region": r} for n, p in (S.get("probes") or {}).items() if p.get("field") == "S" and p.get("step") in (None, *names) and (r := reg(p["region"])) is not None}
    if "exclude" in cr: cr["exclude"] = [y for x in cr["exclude"] if (y := ({**x, "region": r} if (r := reg(x["region"])) is not None else None) if isinstance(x, dict) and "region" in x else reg(x)) is not None]
    top = cr.get("stress_probe")
    if top not in pr:
        top = "max_stress"; pr[top] = {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}
    full = (next(x for x in info["setup"]["mating_parts"] if x["name"] == b) if m else info["setup"])["material"]; need = cr.get("sf_required") or cr0.get("sf_required")
    if need and full.get("yield_MPa"): new["criteria"] = {"stress_probe": top, "sf_required": need, **({"exclude": cr["exclude"]} if cr.get("exclude") else {})}
    new["probes"] = pr; new["convergence"] = {**{k: v for k, v in (S.get("convergence") or {}).items() if k != "probes"}, "probes": [top]}
    if not m:
        for k in ("combinations", "fatigue"):
            if S.get(k) and f'"{info["first"]}"' not in json.dumps(S[k]): new[k] = S[k]
    return new


def _table(gmsh, f):  # [(face number, type, area, centre)]
    m, occ = gmsh.model, gmsh.model.occ; gmsh.clear(); occ.importShapes(os.path.abspath(f)); occ.synchronize()
    return [(t, m.getType(2, t), occ.getMass(2, t), np.array(occ.getCenterOfMass(2, t))) for _, t in m.getEntities(2)]


def _write(P, out, want):
    """python split.py <assembly> <empty folder> [bodies]: a part folder <out>/<n> for each body, and <out>/said.json."""
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    import assembly, contract, viz
    import gmsh
    info, D = forces(P); S = info["ran"]; order = list(info["bodies"]); want = want or order
    if bad := [b for b in want if b not in order]: raise Refused(f"The assembly has no part {', '.join(bad)}. It has {', '.join(order)}.")
    of = {b: f or os.path.join(P, "cad", "part.step") for b, f in assembly.bodies(P, S).items()}; info["shared"] = bool(S.get("part_solid")); dirs = {b: os.path.join(out, str(n)) for n, b in enumerate(want)}; tab = {}
    gmsh.initialize(interruptible=False); gmsh.option.setNumber("General.Terminal", 0)
    try:
        for b, d in dirs.items():
            for n in ("inputs", "cad"): os.makedirs(os.path.join(d, n))
            t = os.path.join(d, "inputs", "part.step"); tab[b] = _table(gmsh, of[b])
            gmsh.write(t) if of[b].endswith(".brep") else shutil.copyfile(of[b], t)
            with open(os.path.join(d, "cad", "part.py"), "w", encoding="utf-8") as h: h.write(contract.STEP_STUB)
            with open(os.path.join(d, "brief.json"), "w", encoding="utf-8") as h: json.dump({"part": os.path.basename(d)}, h)
        run = lambda b: subprocess.run([sys.executable, "-m", "engine", dirs[b], "faces"], cwd=os.path.dirname(os.path.abspath(__file__)), stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
        with ThreadPoolExecutor(3) as ex: done = dict(zip(dirs, ex.map(run, dirs)))
        said = []
        for b, d in dirs.items():
            if done[b].returncode: raise RuntimeError(f"{b}: its shape could not be read\n{(done[b].stdout + done[b].stderr)[-1500:]}")
            step = os.path.join(d, "cad", "part.step"); old, new = viz.face_map(of[b]) or {}, viz.face_map(step) or {}; T = _table(gmsh, step); size = max([a ** .5 for _, _, a, _ in T] + [1.0]); face = {}
            for t, k, a, c in tab[b]:
                hit = [n for n, k_, a_, c_ in T if k_ == k and abs(a_ - a) <= 1e-5 * max(a, a_) and np.linalg.norm(c_ - c) <= 1e-4 * size]; face[old.get(t, t)] = new.get(hit[0], hit[0]) if len(hit) == 1 else None
            if any(face.get(f) is None for j in info["bodies"][b]["joints"] for f in j["faces"]): raise Refused(f"{b}: a face of its joints could not be found again on the part alone.")
            SU = setup_of(info, b, face);
            np.savez_compressed(os.path.join(d, "inputs", FILE), **{f"J{n}.{k}": D[f"{j['key']}.{k}"] for n, j in enumerate(info["bodies"][b]["joints"]) for k in "xtp"})
            with open(os.path.join(d, "setup.json"), "w", encoding="utf-8") as h: json.dump(SU, h, indent=1)
            said.append({"body": b, "dir": d, "joints": [{"name": " + ".join(j["names"]), "force": j["force"]} for j in info["bodies"][b]["joints"]], "balance": bool(info["bodies"][b]["free"])})
    finally: gmsh.finalize()
    return {"parts": said, "cases": [t["name"] for t in S.get("steps") or []]}


def apart(con, pd, bodies=()):
    """The parts of the solved assembly pd, each as a new part with the forces its joints carry: (status, reply). con: the console server's module."""
    import secrets, shutil, textwrap
    from pathlib import Path
    import partfmt, partzip
    if con.job_live(pd): return 409, {"error": "A run is going on this assembly: split it when the run has ended."}
    tmp = con.PARTS.parent / f".split-{secrets.token_hex(6)}"; tmp.mkdir(parents=True)
    try:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), str(pd.resolve()), str(tmp.resolve()), *bodies], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=600)
        said = partfmt.read(tmp / "said.json")
        if not said: con.append_log(pd, f"The assembly could not be split: {(r.stdout + r.stderr)[-1500:]}", "console"); return 500, {"error": "The assembly could not be split. The Activity log says why."}
        if "error" in said: return 422, said
        title = (partfmt.read(pd / "brief.json") or {}).get("title") or pd.name; out = []
        with con.LOCK:
            for x in said["parts"]:
                name = "main part" if x["body"] == "PART" else x["body"]; part = partzip._new_id(con, f"{pd.name[:24]}-{name[:16]}"); d = Path(x.pop("dir"))
                con.wj(d / "brief.json", {"part": part, "title": con.free_title(f"{name[:1].upper()}{name[1:].lower().replace('_', ' ')} of {textwrap.shorten(title, 60, placeholder=' ...')}"), "objective": "analysis", "created": con.now(), "format": partfmt.FORMAT, "split_from": {"part": pd.name, "body": x["body"]}})
                os.rename(d, con.PARTS / part); out.append({"part": part, "title": con.rj(con.PARTS / part / "brief.json")["title"], **x})
        for x in out: con.append_log(con.PARTS / x["part"], f"Split from the assembly {title} ({pd.name}), with the forces of its joints: " + (", ".join(j["name"] for j in x["joints"]) or "none"), "console")
        con.append_log(pd, f"Split into {len(out)} part{'s' * (len(out) != 1)}: " + ", ".join(x["title"] for x in out), "console")
        return 201, {"parts": out, "cases": said["cases"]}
    except subprocess.TimeoutExpired: return 500, {"error": "Splitting the assembly took more than 10 minutes, so it was stopped."}
    finally: shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    import assembly
    try: said = _write(sys.argv[1], sys.argv[2], sys.argv[3:])
    except (Refused, assembly.AssemblyError) as ex: said = {"error": str(ex)}
    with open(os.path.join(sys.argv[2], "said.json"), "w", encoding="utf-8") as h: json.dump(said, h)
