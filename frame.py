"""Beam-frame solver: setup.json "frame" block -> 3D direct stiffness (12-dof Euler-Bernoulli beams, 4 elements per member), numpy only.
Usage: python frame.py <part_dir> [check]   Exit: 0 pass, 1 a criterion failed, 2 tool failure, 5 invalid setup (check: prints OK or the ERROR lines, writes nothing).
Axial + torsion + bending in two planes, no shear deformation (exact for nodal loads on prismatic members within beam theory). Units mm, N, MPa, tonne/mm3."""
import sys, os, json
import oskit  # first: puts the environment's DLL folders on PATH, or numpy's BLAS/LAPACK dies (oskit.fix_dll_path)
import numpy as np
import contract
from contract import material_keys, splice_report

if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr): _s.reconfigure(encoding="utf-8", errors="replace")  # member and load names reach a redirected stdout: UTF-8 whatever the Windows code page
NSUB = 4  # elements per member
CHECK = sys.argv[2:3] == ["check"]
P = sys.argv[1] if len(sys.argv) > 1 else "."
def log(msg, quiet=False):
    if CHECK: return
    contract.log_line(os.path.join(P, "log.jsonl"), "frame", msg)
    if not quiet: print(f"[frame] {msg}", flush=True)
def die(code, *msgs):
    for m in msgs:
        print("ERROR: " + m, flush=True)
        if not CHECK and os.path.isdir(P): log("ERROR: " + m, quiet=True)
    sys.exit(code)
def num(x): return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)
def vec(v): return isinstance(v, list) and len(v) == 3 and all(num(x) for x in v)
def r6(x): return float(f"{x:.6g}")

# --- setup
def sec_text(s):  # a section in words for the report ("tube OD 25.4 x 1.65 mm wall"), never its JSON; an unknown shape stays JSON
    kind, d = next(iter(s.items())) if isinstance(s, dict) and len(s) == 1 else (None, None)
    g = lambda k: f"{d[k]:g}" if isinstance(d, dict) and num(d.get(k)) else None
    t = {"tube": lambda: f"tube OD {g('od_mm')} x {g('wall_mm')} mm wall", "box": lambda: f"box {g('w_mm')} x {g('h_mm')} mm, {g('wall_mm')} mm wall",
         "rect": lambda: f"solid rectangle {g('w_mm')} x {g('h_mm')} mm", "circ": lambda: f"solid round, diameter {g('d_mm')} mm"}.get(kind)
    out = t() if t else None
    return out if out and "None" not in out else json.dumps(s, separators=(", ", ": "))
def props(name, s, err):  # section -> A, Iy (about local y, depth along `up`), Iz, J, Wt (torsion section modulus), stress points
    keys = {"tube": ("od_mm", "wall_mm"), "box": ("w_mm", "h_mm", "wall_mm"), "rect": ("w_mm", "h_mm"), "circ": ("d_mm",)}
    if not isinstance(s, dict) or len(s) != 1 or next(iter(s)) not in keys: return err(f"section {name}: need exactly one of tube, box, rect, circ")
    kind, d = next(iter(s.items()))
    if not isinstance(d, dict) or not all(num(d.get(k)) and d[k] > 0 for k in keys[kind]): return err(f"section {name}: {kind} needs positive {', '.join(keys[kind])}")
    v = [d[k] for k in keys[kind]]
    if kind in ("tube", "circ"):
        od, t = v[0], v[1] if kind == "tube" else v[0] / 2
        if 2 * t > od: return err(f"section {name}: wall_mm must be under half of od_mm")
        I = np.pi / 64 * (od ** 4 - (od - 2 * t) ** 4)
        return dict(A=np.pi / 4 * (od ** 2 - (od - 2 * t) ** 2), Iy=I, Iz=I, J=2 * I, Wt=4 * I / od, round=od / 2)
    w, h = v[:2]
    if kind == "rect":
        a, b = max(w, h), min(w, h)  # ponytail: Roark thin-rectangle torsion, shear at the middle of the long side taken at the corner too (conservative)
        return dict(A=w * h, Iy=w * h ** 3 / 12, Iz=h * w ** 3 / 12, J=a * b ** 3 * (1 / 3 - .21 * b / a * (1 - b ** 4 / (12 * a ** 4))), Wt=a * b * b / (3 + 1.8 * b / a), box=(w / 2, h / 2))
    t = v[2]
    if 2 * t >= min(w, h): return err(f"section {name}: wall_mm must be under half of the smaller side")
    wi, hi = w - 2 * t, h - 2 * t
    # St Venant torsion of a tube with sharp corners: stress function = f x psi (1 at the hole, 0 outside) + chi (0 at both). The four walls are strips; one corner adds .5587 to the integral of |grad psi|^2, .1448 t^2 to that of psi
    # and .4057 t^4 to J (solved once by finite elements). Within .1 % of the exact J up to a wall of about .4 of the short side; Bredt's thin-wall formula is 2 to 25 % low. f / t + t: the shear at the outside of the wall, twist rate x G = 1
    p = 2 * (wi + hi); C = p / t + 4 * .5587; f = (2 * wi * hi + p * t + 8 * .14485 * t * t) / C; J = f * f * C + p * t ** 3 / 3 + 4 * .4057 * t ** 4
    return dict(A=w * h - wi * hi, Iy=(w * h ** 3 - wi * hi ** 3) / 12, Iz=(h * w ** 3 - hi * wi ** 3) / 12, J=J, Wt=J / (f / t + t), box=(w / 2, h / 2))

def parse(S):
    errs = []; err = errs.append
    if not isinstance(S, dict): return None, ["setup.json must be an object"]
    if S.get("analysis") != "frame": err('"analysis" must be "frame"')
    mt, fr, cr = (S[k] if isinstance(S.get(k), dict) else {} for k in ("material", "frame", "criteria"))
    material_keys(errs, mt)
    if mt.get("brittle") is True: err("a frame is judged by yield, so a brittle material cannot be used: model the part as a solid")
    for k in ("E_MPa", "yield_MPa"):
        if not (num(mt.get(k)) and mt[k] > 0): err(f"material.{k} must be a positive number")
    if not (num(mt.get("nu")) and 0 <= mt["nu"] < .5): err("material.nu must be a number in [0, 0.5)")
    rho = mt.get("density_t_mm3")
    if rho is not None and not (num(rho) and rho > 0): err("material.density_t_mm3 must be a positive number")
    if not (num(cr.get("sf_required")) and cr["sf_required"] > 0): err("criteria.sf_required must be a positive number")
    bk = cr.get("buckle_required", cr.get("sf_required"))
    if not (num(bk) and bk > 0): err("criteria.buckle_required must be a positive number")
    nodes, secs, mems = fr.get("nodes"), fr.get("sections"), fr.get("members")
    if not (isinstance(nodes, dict) and nodes and all(vec(v) for v in nodes.values())): err("frame.nodes must be {name: [x, y, z]} with at least one node"); nodes = {}
    if not (isinstance(secs, dict) and secs): err("frame.sections must be a non-empty object"); secs = {}
    if not (isinstance(mems, list) and mems): err("frame.members must be a non-empty list"); mems = []
    pr = {n: props(n, s, err) for n, s in secs.items()}
    has = lambda k: isinstance(k, str) and k in nodes
    def bad_node(w, v):  # ONE wording for a node name missing from frame.nodes, whether a member end, a support or a load names it
        return f"{w}: node {v if isinstance(v, str) and v else '(none)'} is not in frame.nodes"
    X = [np.array(v, float) for v in nodes.values()]; nm = list(nodes); ix = {n: i for i, n in enumerate(nm)}
    mem, names, zl, rej = [], set(), {}, set()  # zl: node index -> names of the zero-length members that touch it; rej: nodes of a member rejected above
    for i, m in enumerate(mems):
        m = m if isinstance(m, dict) else {}; n = m.get("name"); w = f"member {n if isinstance(n, str) and n else i}"
        if not isinstance(n, str) or not n: err(f"member {i}: name must be a non-empty string")
        elif n in names: err(f"{w}: duplicate name")
        names.add(n)
        if not (has(m.get("a")) and has(m.get("b"))):
            for k in ("a", "b"):
                if not has(m.get(k)): err(bad_node(w, m.get(k)))
                else: rej.add(ix[m[k]])  # its other node is not "in no member": that error would be a follow-on of this one
            continue
        x = X[ix[m["b"]]] - X[ix[m["a"]]]; L = np.linalg.norm(x)
        if L < 1e-9 and m["a"] == m["b"]:
            err(f"{w} connects node {m['a']} to itself (zero length)")
            zl.setdefault(ix[m["a"]], []).append(n if isinstance(n, str) and n else str(i))
            continue
        if L < 1e-9:
            err(f"{w}: nodes {m['a']} and {m['b']} are both at [{', '.join(f'{c:g}' for c in X[ix[m['a']]])}] (zero length)")
            for k in ("a", "b"): zl.setdefault(ix[m[k]], []).append(n if isinstance(n, str) and n else str(i))  # the node is not orphaned by a bad member
            continue
        rej.update((ix[m["a"]], ix[m["b"]]))  # until it is accepted below
        if not isinstance(m.get("section"), str) or m["section"] not in secs: err(f"{w}: unknown section"); continue
        up = m.get("up", [0, 0, 1] if abs(x[2]) < .99 * L else [0, 1, 0])
        if not vec(up): err(f"{w}: up must be [x, y, z]"); continue
        ex, up = x / L, np.array(up, float); ez = up - up @ ex * ex
        if not np.linalg.norm(ez) > 1e-6 * np.linalg.norm(up): err(f"{w}: up is zero or parallel to the member"); continue
        ez /= np.linalg.norm(ez)
        if not (num(m.get("k", 1)) and m.get("k", 1) > 0): err(f"{w}: k must be a positive number")
        if not all(isinstance(m.get(k, False), bool) for k in ("pin_a", "pin_b")): err(f"{w}: pin_a and pin_b must be true or false")
        if pr[m["section"]] is None: continue
        mem.append(dict(name=n, ia=ix[m["a"]], ib=ix[m["b"]], p=pr[m["section"]], sec=m["section"], R=np.array([ex, np.cross(ez, ex), ez]), L=L, k=m.get("k", 1), pa=m.get("pin_a", False), pb=m.get("pin_b", False)))
    on = {m["ia"] for m in mem} | {m["ib"] for m in mem}
    told = set()  # nodes a support or load error already names as orphaned
    def orphan(nd):  # why a node has no member: only zero-length members touch it, or none does
        zs = list(dict.fromkeys(zl.get(ix[nd], [])))
        return f"node {nd} is only in zero-length {'member' if len(zs) == 1 else 'members'} {', '.join(zs)}" if zs else f"node {nd} is in no member"
    fix = {}
    for i, s in enumerate(fr.get("supports") if isinstance(fr.get("supports"), list) else []):
        s = s if isinstance(s, dict) else {}
        if not has(s.get("node")): err(bad_node(f"support {i}", s.get("node"))); continue
        if ix[s["node"]] not in on and ix[s["node"]] not in rej: err(f"support {i}: {orphan(s['node'])}"); told.add(ix[s["node"]])
        if not (isinstance(s.get("dofs"), list) and s["dofs"] and all(isinstance(d, int) and not isinstance(d, bool) and 1 <= d <= 6 for d in s["dofs"])): err(f"support {i}: dofs must be a list of 1..6"); continue
        fix.setdefault(ix[s["node"]], set()).update(s["dofs"])
    if not fix: err("frame.supports: at least one support is needed")
    g = fr.get("gravity")
    if g is not None and not vec(g): err("frame.gravity must be [gx, gy, gz] in mm/s2"); g = None
    if g is not None and any(g) and rho is None: err("gravity needs material.density_t_mm3")
    steps, lo = fr.get("steps"), fr.get("loads")
    if steps is not None and lo is not None: err("give frame.loads or frame.steps, not both"); steps = []
    elif steps is None: steps = [{"name": "static", "loads": lo or []}]
    elif not (isinstance(steps, list) and steps): err("frame.steps must be a non-empty list"); steps = []
    out, seen = [], set()
    for si, s in enumerate(steps):
        s = s if isinstance(s, dict) else {}; sn = s.get("name")
        if not isinstance(sn, str) or not sn: err(f"step {si}: name must be a non-empty string"); sn = str(si)
        elif sn in seen: err(f"step {sn}: duplicate name")
        seen.add(sn); ld = s.get("loads") if isinstance(s.get("loads"), list) else []
        if not isinstance(s.get("loads"), list): err(f"step {sn}: loads must be a list")
        f = np.zeros(6 * (len(X) + 3 * len(mem)))
        for li, l in enumerate(ld):
            l = l if isinstance(l, dict) else {}; w = f"load {li} (step {sn})"
            if not has(l.get("node")): err(bad_node(w, l.get("node"))); continue
            if ix[l["node"]] not in on and ix[l["node"]] not in rej: err(f"{w}: {orphan(l['node'])}"); told.add(ix[l["node"]])
            fo, mo = l.get("force", [0, 0, 0]), l.get("moment", [0, 0, 0])
            if not (vec(fo) and vec(mo)): err(f"{w}: force and moment must be [x, y, z]"); continue
            if any(fo + mo) and all(d + 1 in fix.get(ix[l["node"]], ()) for d, v in enumerate(fo + mo) if v):
                err((f"Load case {sn}: " if fr.get("steps") else "") + f"the load at joint {l['node']} does nothing to the frame: the support there holds that joint in every direction the load acts in, so all of it goes straight into the support. Move the load to another joint, or free that direction of the support"); continue
            f[6 * ix[l["node"]]:6 * ix[l["node"]] + 6] += fo + mo
        out.append((sn, f))
    # a node no member uses (often a typo'd name) is refused too, as the reference says, not only when a support or load names it
    if mems: [err(f"frame.nodes: node {nd} is in no member") for nd in nm if ix[nd] not in on | rej | told | set(zl)]
    if not errs and not any(f.any() for _, f in out) and not (g and any(g)): err("no loads: give a load or gravity")
    if errs: return None, errs
    return dict(E=mt["E_MPa"], G=mt["E_MPa"] / 2 / (1 + mt["nu"]), fy=mt["yield_MPa"], rho=rho, nm=nm, X=X, mem=mem, fix=fix, steps=out, g=np.array(g if g else [0, 0, 0], float),
                sf_req=cr["sf_required"], bk_req=bk), []

# --- elements
def bend(c, L, s):  # 4x4 (disp1, rot1, disp2, rot2), c = EI/L^3; s = +1 plane xy, -1 plane xz
    a = np.array([[12, 6 * L * s, -12, 6 * L * s], [0, 4 * L * L, -6 * L * s, 2 * L * L], [0, 0, 12, -6 * L * s], [0, 0, 0, 4 * L * L]])
    return c * (a + a.T - np.diag(np.diag(a)))
def kel(M, p, L):  # local 12x12 stiffness
    k, E, G = np.zeros((12, 12)), M["E"], M["G"]
    def put(i, m): k[np.ix_(i, i)] += m
    q = np.array([[1, -1], [-1, 1]])
    put([0, 6], E * p["A"] / L * q); put([3, 9], G * p["J"] / L * q)
    put([1, 5, 7, 11], bend(E * p["Iz"] / L ** 3, L, 1)); put([2, 4, 8, 10], bend(E * p["Iy"] / L ** 3, L, -1))
    return k
def kgeo(p, L, a, b):
    """Local 12x12 geometric stiffness of an element whose section forces at its ends are a and b (N, Vy, Vz, T, My, Mz; N in tension positive).
    It is the work of the stresses on the second-order part of the strains, for sections that stay plane and turn by (r, -w', v'):
      1/2 N (v'^2 + w'^2 + (Iy + Iz)/A r'^2) + 1/2 T (w' v'' - v' w'') + 1/2 My (v'' r) - 1/2 v' (My r)' + 1/2 Mz (w'' r) - 1/2 w' (Mz r)'
    The halves in the moment terms are the second-order part of the end sections' own rotation: it cancels between two members in line and keeps
    the moments in balance where members meet at a corner (Argyris et al., Comput. Methods Appl. Mech. Eng. 20, 1979). Terms with the axial strain are left out."""
    k = np.zeros((12, 12))
    for s, g in zip(*np.polynomial.legendre.leggauss(4)):
        s, g = (1 + s) / 2, g * L / 2; v1, v2, w1, w2, r, r1 = np.zeros((6, 12))
        v1[[1, 5, 7, 11]] = 6 * s * (s - 1) / L, (3 * s - 1) * (s - 1), 6 * s * (1 - s) / L, s * (3 * s - 2)
        v2[[1, 5, 7, 11]] = (12 * s - 6) / L ** 2, (6 * s - 4) / L, (6 - 12 * s) / L ** 2, (6 * s - 2) / L
        w1[[2, 4, 8, 10]], w2[[2, 4, 8, 10]] = v1[[1, 5, 7, 11]] * [1, -1, 1, -1], v2[[1, 5, 7, 11]] * [1, -1, 1, -1]
        r[[3, 9]], r1[[3, 9]] = (1 - s, s), (-1 / L, 1 / L)
        N, Vy, Vz, T, _, _ = a + (b - a) * s; x = s * L
        My, Mz = a[4] + x * (a[2] + (b[2] - a[2]) * s / 2), a[5] - x * (a[1] + (b[1] - a[1]) * s / 2)  # My' = Vz, Mz' = -Vy
        h = N / 2 * (np.outer(v1, v1) + np.outer(w1, w1) + (p["Iy"] + p["Iz"]) / p["A"] * np.outer(r1, r1)) + T / 2 * (np.outer(w1, v2) - np.outer(v1, w2)) \
            + (My * np.outer(v2, r) - np.outer(v1, My * r1 + Vz * r) + Mz * np.outer(w2, r) - np.outer(w1, Mz * r1 - Vy * r)) / 2
        k += g * (h + h.T)
    return k
def release(k, rel, fl):  # static condensation of released local dofs: u = Phi u_kept + c
    Phi, c = np.eye(12), np.zeros(12)
    if rel:
        keep = [i for i in range(12) if i not in rel]; krr = k[np.ix_(rel, rel)]
        Phi[:, rel] = 0; Phi[np.ix_(rel, range(12))] = 0
        Phi[np.ix_(rel, keep)] = -np.linalg.solve(krr, k[np.ix_(rel, keep)]); c[rel] = np.linalg.solve(krr, fl[rel])
    return Phi, c

def mesh(M):  # global K, gravity load, element list
    nN, mem = len(M["X"]), M["mem"]; nn = nN + 3 * len(mem)
    X = np.zeros((nn, 3)); X[:nN] = M["X"]
    K, fg, els = np.zeros((6 * nn,) * 2), np.zeros(6 * nn), []
    for mi, m in enumerate(mem):
        ids = [m["ia"]] + [nN + 3 * mi + j for j in range(3)] + [m["ib"]]; L = m["L"] / NSUB; p = m["p"]
        for j in range(1, 4): X[ids[j]] = X[ids[0]] + (X[ids[4]] - X[ids[0]]) * j / NSUB
        T, k = np.kron(np.eye(4), m["R"]), kel(M, p, L)
        fl = np.zeros(12)
        if M["rho"]:
            q = M["rho"] * p["A"] * (m["R"] @ M["g"])
            fl[[0, 6]], fl[[1, 7]], fl[[2, 8]] = q[0] * L / 2, q[1] * L / 2, q[2] * L / 2
            fl[5], fl[11], fl[4], fl[10] = q[1] * L * L / 12, -q[1] * L * L / 12, -q[2] * L * L / 12, q[2] * L * L / 12
        for j in range(NSUB):
            Phi, c = release(k, ([4, 5] if j == 0 and m["pa"] else []) + ([10, 11] if j == NSUB - 1 and m["pb"] else []), fl)
            PT, d = Phi @ T, np.r_[6 * ids[j] + np.arange(6), 6 * ids[j + 1] + np.arange(6)]
            K[np.ix_(d, d)] += PT.T @ k @ PT; fg[d] += PT.T @ fl
            els.append(dict(mi=mi, j=j, d=d, PT=PT, k=k, c=c, fl=fl, L=L))
    return X, K, fg, els

# ponytail: dense eigen-decomposition, fine to about 3000 dofs (500 members); scipy.sparse eigsh/splu beyond that
def solver(K, fixed, nm, mem):  # eigen-decomposed free stiffness (Jacobi scaled): returns solve(F) and the buckling eigenvalues of -Kg
    n = len(K); free = np.setdiff1d(np.arange(n), fixed); Kf = K[np.ix_(free, free)]; dg = np.diag(Kf)
    live = dg > 1e-12 * dg.max(); idx = free[live]  # a zero-stiffness dof is a rotation at a pin joint: harmless unless a moment is applied there
    D = 1 / np.sqrt(dg[live]); w, V = np.linalg.eigh(D[:, None] * Kf[np.ix_(live, live)] * D)
    soft = w < 1e-10 * w.max(); ok = ~soft
    def where(dof):
        node = dof // 6; c = ["x", "y", "z", "rotation about x", "rotation about y", "rotation about z"][dof % 6]
        if node < len(nm): return f"node {nm[node]} can move in {c}" if dof % 6 < 3 else f"node {nm[node]} can turn ({c})"
        m = mem[(node - len(nm)) // 3]; return f"member {m['name']} at {25 * ((node - len(nm)) % 3 + 1)}% can move in {c}"
    tr = (idx % 6) < 3
    if soft.any() and (V[tr][:, soft] ** 2).sum(0).max() > 1e-6:  # a floppy mode with translation: a mechanism
        s = (V[:, soft] ** 2).sum(1) * tr; die(5, f"mechanism: {where(idx[s.argmax()])}; add a support or a member")
    def solve(F):
        fs = D[:, None] * F[idx]
        if soft.any() and np.abs(V[:, soft].T @ fs).max() > 1e-8 * np.abs(fs).max():
            s = (V[:, soft] ** 2).sum(1); die(5, f"mechanism: a moment is applied where {where(idx[s.argmax()])}, with no member stiffness there")
        if np.abs(F[free[~live]]).max(initial=0) > 0: die(5, f"mechanism: a load acts on {where(free[~live][np.abs(F[free[~live]]).argmax()])}")
        u = np.zeros((n, F.shape[1])); u[idx] = D[:, None] * (V[:, ok] @ ((V[:, ok].T @ fs) / w[ok][:, None])); return u
    def buckle(Kg):  # lowest positive load factor, None without a compressed member
        B = V[:, ok] / np.sqrt(w[ok]); mu = np.linalg.eigvalsh(B.T @ (-(D[:, None] * Kg[np.ix_(idx, idx)] * D)) @ B)
        return None if mu[-1] <= 1e-9 * np.abs(mu).max() else float(1 / mu[-1])
    return solve, buckle

def vmax(p, N, T, My, Mz):  # von Mises at the stress points (tube/circ: the worst fibre; box/rect: the 4 corners), per station
    tau = np.abs(T) / p["Wt"]
    if "round" in p: s = np.abs(N) / p["A"] + np.hypot(My, Mz) * p["round"] / p["Iy"]
    else:
        y, z = p["box"]; s = np.max([np.abs(N / p["A"] + a * Mz * y / p["Iz"] + b * My * z / p["Iy"]) for a in (1, -1) for b in (1, -1)], 0)
    return np.sqrt(s * s + 3 * tau * tau)

# --- run
def analyse(M):
    nN, mem = len(M["X"]), M["mem"]
    X, K, fg, els = mesh(M)
    fixed = np.array(sorted(6 * n + d - 1 for n, ds in M["fix"].items() for d in ds))
    F = np.stack([f + fg for _, f in M["steps"]], 1)
    solve, buckle = solver(K, fixed, M["nm"], mem); U = solve(F)
    diag = np.linalg.norm(np.ptp(X[:nN], 0)) or 1.0
    res = dict(steps={}, members=[dict(name=m["name"], section=m["sec"], length_mm=r6(m["L"]), steps={}) for m in mem], reactions={}, equilibrium={}, bk={}); bal = {}
    for si, (sn, _) in enumerate(M["steps"]):
        u, f = U[:, si], F[:, si]; Rv = K @ u - f; Rv[np.setdiff1d(np.arange(len(u)), fixed)] = 0  # support reactions on the held dofs
        res["steps"][sn] = {"displacements": {n: [r6(x) for x in u[6 * i:6 * i + 6]] for i, n in enumerate(M["nm"])}, "max_disp_mm": r6(np.linalg.norm(u.reshape(-1, 6)[:, :3], axis=1).max()), "max_disp_node": M["nm"][int(np.linalg.norm(u.reshape(-1, 6)[:nN, :3], axis=1).argmax())]}  # the largest translation (magnitude) and its node
        rz = 1e-9 * max(np.abs(Rv[:6 * nN].reshape(-1, 6)[:, :3]).max() * diag, np.abs(Rv[:6 * nN].reshape(-1, 6)[:, 3:]).max(), 1e-30)  # float noise of the solve reads 0: forces against the largest force, moments against force x size
        res["reactions"][sn] = {M["nm"][n]: [r6(x) if abs(x) * (diag if k < 3 else 1) > rz else 0.0 for k, x in enumerate(Rv[6 * n:6 * n + 6])] for n in sorted(M["fix"])}
        mom = lambda v: (v.reshape(-1, 6)[:, 3:] + np.cross(X, v.reshape(-1, 6)[:, :3])).sum(0); frc = lambda v: v.reshape(-1, 6)[:, :3].sum(0)
        fa, ma = np.linalg.norm(frc(f)), np.linalg.norm(mom(f)); sF, sM = max(fa, ma / diag), max(ma, fa * diag)
        res["equilibrium"][sn] = {"applied_force": [r6(x) for x in frc(f)], "applied_moment": [r6(x) for x in mom(f)], "reaction_force": [r6(x) for x in frc(Rv)], "reaction_moment": [r6(x) for x in mom(Rv)],
                                  "force_residual_pct": round(float(100 * np.linalg.norm(frc(Rv + f)) / sF), 6) if sF else None, "moment_residual_pct": round(float(100 * np.linalg.norm(mom(Rv + f)) / sM), 6) if sM else None}  # rounded: a 1e-11 residual reads 0
        size = lambda v: float(np.linalg.norm(v.reshape(-1, 6)[:, :3], axis=1).sum()); bal[sn] = float(np.linalg.norm(frc(Rv + f))), [(float(fa), "applied"), (float(np.linalg.norm(mom(f) - np.cross(X.mean(0), frc(f))) / diag), "that the applied moment stands for"), (1e-3 * max(size(f), size(Rv)), "that is a thousandth of the forces in the frame")]
        Kg, st = np.zeros_like(K), [[] for _ in mem]
        for e in els:
            m = mem[e["mi"]]; fe = e["k"] @ (e["PT"] @ u[e["d"]] + e["c"]) - e["fl"]
            st[e["mi"]].append(-fe[:6]); last = fe[6:]
            if e["j"] == NSUB - 1: st[e["mi"]].append(last)
            PT = e["PT"]; Kg[np.ix_(e["d"], e["d"])] += PT.T @ kgeo(m["p"], e["L"], -fe[:6], fe[6:]) @ PT
        res["bk"][sn] = buckle(Kg)
        for mi, m in enumerate(mem):
            s = np.array(st[mi]); p = m["p"]; vm = vmax(p, s[:, 0], s[:, 3], s[:, 4], s[:, 5]); i = int(vm.argmax()); comp = -s[:, 0].min()
            eu = np.pi ** 2 * M["E"] * min(p["Iy"], p["Iz"]) / (m["k"] * m["L"]) ** 2
            res["members"][mi]["steps"][sn] = {"a": dict(zip(("N", "Vy", "Vz", "T", "My", "Mz"), map(r6, s[0]))), "b": dict(zip(("N", "Vy", "Vz", "T", "My", "Mz"), map(r6, s[-1]))),
                "vm_MPa": r6(vm[i]), "at": f"{i / NSUB * 100:.0f}% of the length", "sf": r6(M["fy"] / vm[i]) if vm[i] > 1e-9 else None, "euler_sf": r6(eu / comp) if comp > 1e-9 else None}
    if q := contract.balance(bal): res["balance"] = q
    return X, U, res

def summarize(M, res):
    sf, eu = None, None
    for m in res["members"]:
        for sn, v in m["steps"].items():
            if v["sf"] is not None and (sf is None or v["sf"] < sf["value"]): sf = dict(value=v["sf"], member=m["name"], step=sn)
            if v["euler_sf"] is not None and (eu is None or v["euler_sf"] < eu["value"]): eu = dict(value=v["euler_sf"], member=m["name"], step=sn)
        m["sf"] = min((v["sf"] for v in m["steps"].values() if v["sf"] is not None), default=None)
        m["euler_sf"] = min((v["euler_sf"] for v in m["steps"].values() if v["euler_sf"] is not None), default=None)
    gl = min(((v, k) for k, v in res.pop("bk").items() if v is not None), default=None)
    res["sf"] = {"value": sf["value"] if sf else None, "required": M["sf_req"], "member": sf and sf["member"], "step": sf and sf["step"], "pass": sf is None or sf["value"] >= M["sf_req"]}
    res["buckling"] = {"global": gl and {"value": r6(gl[0]), "step": gl[1]}, "member": eu, "required": M["bk_req"]}
    res["buckling"]["pass"] = all(x is None or x["value"] >= M["bk_req"] for x in (res["buckling"]["global"], eu))
    md = max(((v["max_disp_mm"], v.get("max_disp_node"), k) for k, v in res["steps"].items()), default=None, key=lambda x: x[0])
    res["max_disp"] = {"value": md[0], "node": md[1], "step": md[2]} if md else None  # the frame's largest displacement over every step, shown with the SF and buckling
    res["mass_kg"] = r6(1e3 * M["rho"] * sum(m["p"]["A"] * m["L"] for m in M["mem"])) if M["rho"] else None
    res["pass"] = bool(res["sf"]["pass"] and res["buckling"]["pass"] and not contract.unbalanced(res))
    res["analysis"] = "frame"; res["note"] = "linear, small displacement, Euler-Bernoulli (no shear deformation), nodal loads and self weight only"

def round_tol(res):  # solve round-off: 1e-9 of the largest applied/reaction force or moment (the report prints numbers under it as 0)
    return 1e-9 * max([1.0] + [abs(x) for e in res["equilibrium"].values() for k in ("applied_force", "applied_moment", "reaction_force", "reaction_moment") for x in e[k]])

def snap_roundoff(res):  # member end forces and stresses under the round-off read 0 in results.json too (job_results prints them as stored)
    tol = round_tol(res)
    for m in res["members"]:
        for v in m["steps"].values():
            for e in ("a", "b"): v[e] = {k: (0.0 if abs(x) <= tol else x) for k, x in v[e].items()}
            if abs(v["vm_MPa"]) <= tol: v["vm_MPa"] = 0.0

def sf_colour(v, top):  # RGBA of a member's yield SF on the bar 0..top (RdYlGn: red low, green high); no stress (None or 0) and SF above top take the green end
    import matplotlib.pyplot as plt
    if v is None or v == 0: t = 1.0
    elif not np.isfinite(v): t = 0.0  # an unknown SF reads as the failing end
    else: t = min(max(float(v) / top, 0.0), 1.0)  # a float: cm(1) would index the colour table at 1 (red)
    return plt.get_cmap("RdYlGn")(t)

def frame_box(P, size):  # one equal-length cube around the points P (undeformed and deformed): equal aspect, no squashed axis, zero centre snapped to 0
    lo, hi = P.min(0), P.max(0); c = (lo + hi) / 2; c[np.abs(c) < 1e-9 * size] = 0.0
    h = max(((hi - lo).max() / 2) * 1.1, 0.05 * size)
    return c - h, c + h

def picture(M, X, U, res, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sn = res["sf"]["step"] or M["steps"][0][0]; u = U[:, [s for s, _ in M["steps"]].index(sn)].reshape(-1, 6)[:, :3]
    size = np.ptp(X, 0).max() or 1; sc = .1 * size / max(np.abs(u).max(), 1e-12); nN = len(M["nm"])
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); cm = plt.get_cmap("RdYlGn")
    sfs = [res["members"][mi]["steps"][sn]["sf"] for mi in range(len(M["mem"]))]
    fin = [v for v in sfs if v is not None and np.isfinite(v)]
    cap = max(10.0, 5 * M["sf_req"])  # an idle member (SF in the thousands) no longer stretches the bar so that every passing member reads red
    top = max(2 * M["sf_req"], min(max(fin, default=0.0), cap))  # the bar spans the member SFs up to the cap, so low and high members differ
    capped = any(v > top for v in fin)
    gov = min(((v, mi) for mi, v in enumerate(sfs) if v is not None and np.isfinite(v)), default=None)
    for mi, m in enumerate(M["mem"]):
        ids = [m["ia"]] + [nN + 3 * mi + j for j in range(3)] + [m["ib"]]; v = sfs[mi]
        ax.plot(*X[ids].T, color="0.7", lw=1)
        ax.plot(*(X[ids] + sc * u[ids]).T, color=sf_colour(v, top), lw=4, solid_capstyle="round")
    for n in M["fix"]: ax.scatter(*X[n], marker="^", s=90, color="k")
    for l in [(n, f[6 * n:6 * n + 3]) for n in range(nN) for f in [dict(M["steps"])[sn]] if np.linalg.norm(f[6 * n:6 * n + 3])]:
        ax.quiver(*X[l[0]], *(l[1] / np.linalg.norm(l[1]) * .15 * size), color="C3", lw=2)
    lo, hi = frame_box(np.r_[X, X + sc * u], size)
    # the label names the lowest YIELD SF; when a buckling factor is lower, it says buckling governs, as the header and report do
    bks = [x["value"] for x in (res["buckling"]["global"], res["buckling"]["member"]) if x and x.get("value") is not None]
    bk = min(bks, default=None)
    # the governing member is circled; its sentence sits under the plot, clear of the members and the axis ticks
    if gov:
        ax.scatter(*(X[nN + 3 * gov[1] + 1] + sc * u[nN + 3 * gov[1] + 1]), s=220, facecolors="none", edgecolors="k", linewidths=1.5)
        ax.text2D(.5, -.04, f"lowest yield SF: {M['mem'][gov[1]]['name']} ({gov[0]:.3g}, circled)" + (f"; buckling governs at {bk:.3g}x the load" if bk is not None and bk < gov[0] else ""), transform=ax.transAxes, ha="center", va="top", color="k", fontsize=9)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_zlabel("z (mm)")
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2]); ax.set_box_aspect((1, 1, 1))
    ax.set_title(f"Safety factor (green high, red low), step {sn}; deformed x{sc:.0f} over undeformed grey")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, top), cmap=cm), ax=ax, shrink=.6, pad=.12)
    cb.set_label(f"yield safety factor{f' (display capped at {top:g})' if capped else ''}", labelpad=10)  # clear of the tick numbers
    fig.subplots_adjust(bottom=.1)
    os.makedirs(os.path.dirname(path), exist_ok=True); fig.savefig(path, dpi=110); plt.close(fig)

def model_lines(S):  # what the result rests on, as the solid parts' report lists it (record.model_lines): material, supports, loads
    mt, fr = S.get("material") or {}, S.get("frame") or {}
    dw = lambda d: ", ".join("xyz"[k - 1] if k <= 3 else "r" + "xyz"[k - 4] for k in d if isinstance(k, int) and 1 <= k <= 6)
    o = [f"- Material: {mt.get('name') or 'unnamed'} (E {mt.get('E_MPa')} MPa, nu {mt.get('nu')}, yield {mt.get('yield_MPa')} MPa" + (f", density {mt['density_t_mm3'] * 1e12:g} kg/m3" if mt.get("density_t_mm3") else "") + ")" + (f". Own material: your value, {mt.get('source_date')} | {mt.get('source')}" if mt.get("own") is True else "")]
    o.append("- Supports: " + "; ".join(f"node {x.get('node')} held in {'all dofs' if sorted(x.get('dofs') or []) == [1, 2, 3, 4, 5, 6] else dw(x.get('dofs') or [])}" for x in fr.get("supports") or []))
    ld = lambda l: f"node {l.get('node')}" + (f" force {l['force']} N" if l.get("force") else "") + (f" moment {l['moment']} N mm" if l.get("moment") else "")
    lds = [ld(l) for l in fr.get("loads") or []] + [f"[{st.get('name')}] {ld(l)}" for st in fr.get("steps") or [] for l in st.get("loads") or []]
    if fr.get("gravity") and any(fr["gravity"]): lds.append(f"gravity {fr['gravity']} mm/s2")
    o.append("- Loads: " + ("; ".join(lds) or "none"))
    o.append(f"- Members: {len(fr.get('members') or [])} between {len(fr.get('nodes') or {})} nodes; sections " + "; ".join(f"{n}: {sec_text(v)}" for n, v in (fr.get("sections") or {}).items()))
    return o

def report(M, res, S=None):
    ok = lambda b: "PASS" if b else "FAIL"; s, b = res["sf"], res["buckling"]
    gov = min((x for x in (s["value"], b["global"] and b["global"]["value"], b["member"] and b["member"]["value"]) if x is not None), default=None)
    t = ["# Frame report", "", "Units: mm, N, MPa. Beam theory (Euler-Bernoulli), linear, small displacement.", "", "## Analysis", "", *model_lines(S or {}), "",
         f"## Frame ({'PASS' if res['pass'] else 'FAIL'})", "",
         *([f"- Governing margin {gov:g}: the lowest of the yield safety factor and the buckling factors ({'buckling' if gov is not None and gov < (s['value'] or 1e99) else 'yield'} governs)"] if gov is not None else []),
         f"- Yield safety factor {s['value'] if s['value'] is not None else 'n/a (unloaded)'} (required {s['required']})" + (f" in member {s['member']}, step {s['step']}" if s["value"] is not None else "") + f": {ok(s['pass'])}",
         f"- Buckling: global {b['global'] and b['global']['value'] or 'n/a (no compressed member)'}, member Euler {b['member'] and b['member']['value'] or 'n/a (no compressed member)'} (required {b['required']}): {ok(b['pass'])}", *([f"- Largest displacement {res['max_disp']['value']:g} mm at node {res['max_disp']['node']}, step {res['max_disp']['step']}"] if res.get("max_disp") else []), f"- Mass {res['mass_kg'] if res['mass_kg'] is not None else 'n/a (no density)'} kg", "",
         "| Member | Section | L (mm) | SF yield | Step | SF Euler | von Mises (MPa) | N end a / b (N) | abs V end a / b (N) | abs M end a / b (N mm) |", "|---|---|---|---|---|---|---|---|---|---|"]
    # round-off of the solve: numbers under tol print as 0; a member whose axial force is under tol in every step is unloaded
    tol = round_tol(res)
    txt = lambda x: "0" if abs(x) <= tol else f"{x:.6g}"
    rows = sorted(res["members"], key=lambda m: (m["sf"] is None, m["sf"] or 0))
    for m in rows[:40]:
        v = min(m["steps"].items(), key=lambda kv: kv[1]["sf"] if kv[1]["sf"] is not None else 1e99)
        a, z = v[1]["a"], v[1]["b"]
        unloaded = max(abs(q[e]["N"]) for q in m["steps"].values() for e in ("a", "b")) <= tol
        eu = m["euler_sf"] if m["euler_sf"] is not None else ("n/a (unloaded)" if unloaded else "n/a (tension)")
        sf = m["sf"] if m["sf"] is not None else "unloaded"
        t.append(f"| {m['name']} | {m['section']} | {m['length_mm']} | {sf} | {v[0]} | {eu} | {txt(v[1]['vm_MPa'])} | {txt(a['N'])} / {txt(z['N'])} | "
                 f"{txt(np.hypot(a['Vy'], a['Vz']))} / {txt(np.hypot(z['Vy'], z['Vz']))} | {txt(np.hypot(a['My'], a['Mz']))} / {txt(np.hypot(z['My'], z['Mz']))} |")
    if len(rows) > 40: t.append(f"\n{len(rows) - 40} more members with higher safety factors are in results.json.")
    t += ["", "Reactions at the held nodes (forces in N, moments in N mm)", "", "| Step | Node | Fx (N) | Fy (N) | Fz (N) | Mx (N mm) | My (N mm) | Mz (N mm) |", "|---|---|---|---|---|---|---|---|"]
    t += [f"| {st} | {n} | " + " | ".join(map(str, r)) + " |" for st, d in res["reactions"].items() for n, r in d.items()]
    t += ["", "Equilibrium (residual of reactions plus applied loads)", "", "| Step | Force residual % | Moment residual % |", "|---|---|---|"]
    t += [f"| {st} | {e['force_residual_pct']:g} | {e['moment_residual_pct']:g} |" if e["force_residual_pct"] is not None else f"| {st} | - | - |" for st, e in res["equilibrium"].items()]
    if os.path.exists(os.path.join(P, "pics", "frame.png")): t += ["", "![Frame members coloured by yield safety factor](pics/frame.png)"]
    return "\n".join(t)

def main():
    if len(sys.argv) < 2: die(5, "usage: python frame.py <part_dir> [check]")
    p = os.path.join(P, "setup.json")
    if not os.path.exists(p): die(5, f"setup.json not found in {P}")
    try: ran = open(p, "rb").read(); S = json.loads(ran.decode("utf-8"))
    except ValueError as e: die(5, f"setup.json is not valid JSON: {e}")
    M, errs = parse(S)
    if errs: die(5, *errs)
    if CHECK: print("OK"); return 0
    try:
        os.makedirs(P, exist_ok=True); log(f"{len(M['mem'])} members, {len(M['nm'])} nodes, {len(M['steps'])} step(s)")
        X, U, res = analyse(M); summarize(M, res); snap_roundoff(res)
        res["equilibrium_max_pct"] = max(max(e["force_residual_pct"] or 0, e["moment_residual_pct"] or 0) for e in res["equilibrium"].values())
        res["ratchet"] = contract.version()
        if (n := os.environ.get("RATCHET_STEP", "")).isdigit(): res["for_step"] = int(n)  # as in engine.py
        contract.keep_ran(P, ran)  # as in engine.py
        json.dump(res, open(os.path.join(P, "results.json"), "w", encoding="utf-8"), indent=1)
        try: picture(M, X, U, res, os.path.join(P, "pics", "frame.png"))
        except Exception as e: log(f"WARNING: picture failed: {e}")
        splice_report(os.path.join(P, "report.md"), "frame", report(M, res, S))
        # labelled and rounded, as job_results and the report say it
        g3 = lambda d: "none" if not d or d.get("value") is None else f"{d['value']:.3g}"
        log(f"{'PASS' if res['pass'] else 'FAIL'}: yield SF {g3(res['sf'])} (need {M['sf_req']:g}), buckling: whole frame {g3(res['buckling']['global'])}, weakest member {g3(res['buckling']['member'])} (need {M['bk_req']:g})")
        return 0 if res["pass"] else 1
    except Exception:
        import traceback; die(2, "unexpected failure: " + " | ".join(traceback.format_exc().strip().splitlines()[-3:]))

if __name__ == "__main__": sys.exit(main())
