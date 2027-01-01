"""Vibration from natural frequencies: the preload before them, harmonic, random and shock response (CONTRACT.md, "More analyses").
The solver only delivers modes (frequency, shape and stress for a modal mass of 1 t); participation and every response, a weighted
sum of the modes, are made here, so each solver gives the same method. engine.py calls load_steps, split, modes_step, post and summary; viz.py reads views.

A response is a table of weights on a basis: for U and S the basis is the modes, for A it is a rigid motion along x, y, z plus the modes
(absolute acceleration = the base's + the relative one). Units: t, mm, s, N, MPa; A in g."""
import os
import numpy as np
import connections, prebuckle, solvers, strength, zones
from arrays import det3
from viz import mises, principal_stresses

KINDS = ("harmonic", "random", "shock"); MODAL = ("modal",) + KINDS
G = 9806.65  # mm/s2
SX = ("sxx", "syy", "szz", "sxy", "syz", "szx")
RESULTS = ("modes", "response", "peaks", "random", "shock", "preload", "judged")  # the keys post() adds to a level
REF, VIEWS = "VIB_REF", "vibration.npz"  # the node set of the reference nodes that carry a harmonic load; the pictures' nodal values in fea/<tag>
MASS_MIN = 90.0  # % effective mass under which few_modes is raised
TABLE_TOL = 0.01  # of the total mass or inertia: the solver's own effective masses may differ by this much before the log says so
CHUNK = 4e6  # numbers in one block of the frequency x node table
VIEW_MAX = 8  # frequencies shown in the 3D view


def damping(su): return float((su.get("damping") or {}).get("ratio", (su.get("material") or {}).get("damping_ratio", 0.0)))


def direction(su):  # unit vector of the shaking of random and shock
    d = np.array(su[su["analysis"]]["direction"], float); return d / np.linalg.norm(d)


def base(su):  # [(complex acceleration vector in g)] of the base_accel loads of a harmonic run, summed: a phase leads
    a = np.zeros(3, complex)
    for l in su.get("loads", []):
        if l["type"] == "base_accel": d = np.array(l["direction"], float); a += l["accel_g"] * d / np.linalg.norm(d) * np.exp(1j * np.radians(l.get("phase_deg", 0.0)))
    return a


# --- the deck ----------------------------------------------------------------------------------------------------------------------
def load_steps(su):
    """(the static steps before the natural frequencies, one pseudo step per harmonic load). Bolts are tightened in a first step and locked
    in a second one, as in a static run. A harmonic load never goes into the deck: split() keeps its nodal forces for post()."""
    out, pre = [], su.get("preload")
    if pre is not None:
        bolts = any(c["type"] == "bolt" for c in su.get("connections", []))
        if bolts: out.append({"name": connections.PRE, "loads": []})
        out.append({"name": connections.PRE + " loads" if bolts else connections.PRE, "loads": pre["loads"]})
    return out, [{"name": f"loads[{i}]", "loads": [l]} for i, l in enumerate(su.get("loads", [])) if l["type"] != "base_accel"] if su["analysis"] == "harmonic" else []


def split(su, Z, stp, sl, eq, remo, linfo):  # what level_loads built, cut into the deck's steps (returned) and Z.vib = [(phase factor, CLOAD lines, DLOAD lines)]
    n = len(load_steps(su)[0]); used = set(Z.used.tolist())
    Z.vib = [(np.exp(1j * np.radians(st["loads"][0].get("phase_deg", 0.0))), *x) for st, x in zip(stp[n:], sl[n:])]
    for st in stp[n:]:  # they are no static load: no equilibrium, no remote point to report
        eq.pop(st["name"], None)
        for k in [k for k, v in remo.items() if v.pop(st["name"], None) and not v]: del remo[k]
    linfo += [dict(l) for l in su.get("loads", []) if l["type"] == "base_accel" and su["analysis"] == "harmonic"]
    ref = sorted({int(l.split(",")[0]) for _, cl, _ in Z.vib for l in cl} - used)
    if ref: Z.sets[REF] = np.array(ref)
    return stp[:n], sl[:n]


def modes_step(su, sets, preloaded):  # PERTURBATION: with the stiffness of the preloaded state (its stress, its closed contacts)
    return ["*STEP, PERTURBATION" if preloaded else "*STEP", "*FREQUENCY", str(su["modes"]), *([f"*NODE PRINT, NSET={REF}", "U"] if REF in sets else []),
            "*NODE FILE", "U", *(["*EL FILE", "S"] if su["analysis"] in KINDS else []), "*END STEP"]


# --- the modes ---------------------------------------------------------------------------------------------------------------------
def rule(edges, points):  # [(weight, shape functions, their derivatives)] of a quadratic triangle or tetrahedron: corners first, then the middle of each edge
    n = len(points[0][1]); dL = np.vstack([-np.ones(n - 1), np.eye(n - 1)]); out = []
    for w, L in points:
        L = np.array(L); out.append((w, np.concatenate([L * (2 * L - 1), [4 * L[i] * L[j] for i, j in edges]]), np.vstack([(4 * L - 1)[:, None] * dL, [4 * (L[i] * dL[j] + L[j] * dL[i]) for i, j in edges]])))
    return out


def spread(n, a, b, at): return [a if i in at else b for i in range(n)]


# exact up to degree 4, which a shape function times x needs. The edges in gmsh's order
TRI_EDGES, TET_EDGES = np.array([(0, 1), (1, 2), (0, 2)]), np.array([(0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)])
TRI6 = rule(TRI_EDGES, [(w / 2, spread(3, 1 - 2 * g, g, (i,))) for w, g in ((.109951743655322, 0.091576213509771), (.223381589678011, 0.445948490915965)) for i in range(3)])
TET10 = rule(TET_EDGES, [(-74 / 5625, [0.25] * 4), *((343 / 45000, spread(4, 11 / 14, 1 / 14, (i,))) for i in range(4)),
                                                                *((56 / 2250, spread(4, .399403576166799, .100596423833201, p)) for p in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)))])


def mass_rows(Z):  # (nodes, 4): the mass on each node (density times its shape function over the mesh) and the integral of the same times x, y, z: M r of the rigid motions
    c = Z.row(Z.conn); rho = np.zeros(len(c)); W = np.zeros((4, len(Z.X)))
    for n, m in Z.mats: rho[Z.bel[n][0]:Z.bel[n][1]] = m.get("density_t_mm3", 0.0)
    w, N, D = (np.array(a) for a in zip(*(TRI6 if Z.sh else TET10))); n, q = c.shape[1], len(w); dim = D.shape[2]; edges = TRI_EDGES if Z.sh else TET_EDGES; one = np.eye(n)
    # with straight edges the volume at a point is the same all over the element, so one table holds all the integrals of a shape function times each other one. Beside it: the edges from the first corner, and how far each middle node lies off its edge
    G, T = w @ N, np.column_stack([(N * w[:, None]).T @ N, one[:, 1:dim + 1] - one[:, :1], one[:, dim + 1:] - (one[:, edges[:, 0]] + one[:, edges[:, 1]]) / 2])
    size = lambda J: np.linalg.norm(np.cross(J[..., 0], J[..., 1]), axis=-1) * Z.sh["thickness_mm"] if Z.sh else np.abs(det3(J))  # J (..., 3, dim)
    for i in range(0, len(c), 4096):  # in blocks that stay in the cache
        k = c[i:i + 4096]; P = Z.X[k].transpose(2, 0, 1).reshape(-1, n); e = len(k); r = rho[i:i + 4096]; Y = (P @ T).reshape(3, e, -1); J = Y[..., n:n + dim]
        v = size(J.transpose(1, 0, 2)) * r; E = np.empty((4, e, n)); E[0] = v[:, None] * G; np.multiply(Y[..., :n], v[:, None], out=E[1:])
        far = np.abs(Y[..., n + dim:]).max(2).max(0) > 1e-9 * np.abs(J).max(2).max(0)
        if far.any():  # curved: point by point
            B = P.reshape(3, e, n)[:, far]; x = B @ N.T; v = size((B @ D.transpose(1, 0, 2).reshape(n, -1)).reshape(3, -1, q, dim).transpose(1, 2, 0, 3)) * w * r[far, None]
            for j in range(4): E[j, far] = (v if j == 0 else v * x[j - 1]) @ N
        lo = k.min(); hi = k.max() + 1; k = (k - lo).ravel()
        for j in range(4): W[j, lo:hi] += np.bincount(k, E[j].ravel(), hi - lo)
    return W.T


def participation(Z, W, shapes):
    """(modes, 6) and the total mass and inertia (6), along x, y, z and about them through the origin: shape . M r. Made here and not read from the solver:
    CalculiX's own table is wrong as soon as the deck has a *RIGID BODY. Effective mass = the square, for a modal mass of 1 t. A coupling has no mass of its own."""
    x2, y2, z2 = (W[:, 1:] * Z.X).sum(0); m = W[:, 0].sum()
    return np.array([[*(W[:, 0] @ u), *np.cross(W[:, 1:], u).sum(0)] for u in shapes]), np.array([m, m, m, y2 + z2, x2 + z2, x2 + y2])


def aligned(b, used, k):  # the first k values of a result block for every node of `used`
    b = b[np.argsort(b[:, 0])]; r = np.minimum(np.searchsorted(b[:, 0], used), len(b) - 1)
    if (b[r, 0] != used).any(): raise RuntimeError(f"no result for node {int(used[b[r, 0] != used][0])}")
    return b[r, 1:1 + k]


def face_forces(Z, line):  # nodal forces of one "element, Pk, pressure" line: p over the curved face, positive into the solid
    e, k, p = line.split(","); e, p = int(e) - 1, float(p); a, b, c = connections.FACES[int(k.strip()[1:]) - 1]; mid = lambda i, j: connections.MID[min(i, j), max(i, j)]
    n = Z.conn[e, [a, b, c, mid(a, b), mid(b, c), mid(a, c)]]; X = Z.X[Z.row(n)]; inside = Z.X[Z.row(Z.conn[e, :4])].mean(0); F = np.zeros((6, 3))
    for w, N, D in TRI6:
        s, t = D.T @ X
        F += w * N[:, None] * np.cross(s, t)
    return n, F * p * (1 if F.sum(0) @ (inside - X[:3].mean(0)) > 0 else -1)


def forces(Z, d, U, steps):  # complex work of the harmonic loads on each mode (their nodal forces times the shape)
    N = len(U); q = np.zeros(N, complex); ref = Z.sets.get(REF, ()); rs = solvers.mode_motion(d, REF, ref, N, steps) if len(ref) else None; at = {int(n): i for i, n in enumerate(ref)}
    for ph, cl, dl in Z.vib:
        s = np.zeros(N)
        ld = [(int(n), int(k) - 1, float(v)) for n, k, v in (l.split(",") for l in cl)]
        for n, k, v in ld:
            if n in at: s += rs[:, at[n], k] * v
        mesh = [x for x in ld if x[0] not in at]
        if mesh: n, k, v = zip(*mesh); s += U[:, Z.row(np.array(n)), np.array(k)].astype(float) @ np.array(v)
        for l in dl: n, F = face_forces(Z, l); s += (U[:, Z.row(n)] * F).sum((1, 2))
        q += ph * s
    return q


# --- weights -----------------------------------------------------------------------------------------------------------------------
def weights(f, fn, zeta, part, a, F=0.0):
    """Weights at the frequencies f (Hz) for a base acceleration a (3, g) and modal forces F: (on the modes, for U and S; on x, y, z and the modes, for A)."""
    w, wn = 2 * np.pi * np.asarray(f, float)[:, None], 2 * np.pi * np.asarray(fn, float)
    D = wn ** 2 - w ** 2 + 2j * zeta * wn * w; tiny = 1e-9 * max(1.0, float(np.max(wn ** 2, initial=0.0))); D = np.where(np.abs(D) < tiny, tiny, D)  # the floor follows the scale of the modes
    q = (F - part[:, :3] @ a * G) / D
    return q, np.hstack([np.broadcast_to(np.asarray(a, complex), (len(w), 3)), -w ** 2 * q / G])


def frequencies(fn, lo, hi, points, zeta):  # the natural frequencies in range and `points` between two neighbours, gathered towards them (the resonance is about zeta x f wide)
    inside = sorted({float(f) for f in fn if lo <= f <= hi}); ends = [(lo, lo in inside)] + [(f, True) for f in inside if lo < f < hi] + [(hi, hi in inside)]; out = [f for f, _ in ends]
    for (a, na), (b, nb) in zip(ends, ends[1:]):
        half = (b - a) / 2
        def away(n, f, near):  # n distances from one end up to the middle
            if not near: return half * np.arange(1, n + 1) / (n + 0.5)
            d = min(max(0.25 * zeta * f, 1e-4 * half), half / 2); return np.geomspace(d, half * (1 - 0.5 / n), n) if n > 1 else np.array([d])
        k = points // 2; out += list(a + away(points - k, a, na)) + list(b - away(k, b, nb))
    return np.unique(out)


def loglog(tab, f, outside=None):  # straight lines on a log-log chart; outside the table 0 or the end value
    x, y = np.array(tab, float).T; f = np.asarray(f, float)
    with np.errstate(divide="ignore"): v = np.exp(np.interp(np.log(np.maximum(f, 1e-300)), np.log(x), np.log(np.maximum(y, 1e-300))))
    return np.where((f < x[0]) | (f > x[-1]), 0.0, v) if outside == 0 else v


def grms(tab):  # root of the area under a PSD, exact for its straight log-log lines
    s = 0.0
    for (f1, p1), (f2, p2) in zip(tab, tab[1:]):
        if min(p1, p2) <= 0 or f2 <= f1: continue
        m = np.log(p2 / p1) / np.log(f2 / f1); s += p1 * f1 * np.log(f2 / f1) if abs(m + 1) < 1e-9 else p1 * f1 / (m + 1) * ((f2 / f1) ** (m + 1) - 1)
    return float(np.sqrt(s))


def psd_grid(tab, fn, zeta):  # (frequencies, weights) of a Gauss rule on intervals that crowd at every resonance and end at every corner of the PSD
    lo, hi = tab[0][0], tab[-1][0]; g = [np.array([r[0] for r in tab]), np.geomspace(lo, hi, 200)]; th = np.linspace(-1.55, 1.55, 61)
    g += [f * (1 + max(zeta, 1e-5) * np.tan(th)) for f in fn if f > 0]
    g = np.unique(np.concatenate(g)); g = g[(g >= lo) & (g <= hi)]; x, w = np.polynomial.legendre.leggauss(4); h = np.diff(g)[:, None] / 2
    return ((g[:-1] + g[1:])[:, None] / 2 + h * x).ravel(), (h * w).ravel()


def root(C):  # L with C = L L', of a symmetric table without negative squares: one row of L' per independent part
    v, V = np.linalg.eigh((C + C.T) / 2); k = v > max(v[-1], 0) * 1e-14; return (V[:, k] * np.sqrt(v[k])).T


def cqc(fn, zeta):  # correlation of two modes at one damping ratio
    f = np.maximum(np.asarray(fn, float), 1e-12); r = f[:, None] / f; return np.where(r == 1, 1.0, 8 * zeta ** 2 * (1 + r) * r ** 1.5 / np.maximum((1 - r ** 2) ** 2 + 4 * zeta ** 2 * r * (1 + r) ** 2, 1e-300))


# --- from weights to a value per node ----------------------------------------------------------------------------------------------
def size(v, c):  # the size of a component in values (..., 1, 3 or 6)
    if c in ("umag", "amag"): return np.linalg.norm(v, axis=-1)
    if c == "mises": return mises(v)
    if c in ("s1", "s3"): return np.abs(principal_stresses(v)).max(-1)  # a swing turns s1 into -s3 half a cycle later, so both have one amplitude
    return np.abs(v[..., 0])


def dot(a, b, c):  # the product whose square root size() is
    if c != "mises": return (a * b).sum(-1)
    n, s = a[..., :3], b[..., :3]; return 1.5 * (n * s).sum(-1) - 0.5 * n.sum(-1) * s.sum(-1) + 3 * (a[..., 3:] * b[..., 3:]).sum(-1)


class Grows(RuntimeError): """The part has no steady swing at a mode; the sentence is for a person."""


class Harmonic:  # one case per frequency; the value is the largest within a cycle
    def __init__(self, u, a): self.w = {"U": u, "S": u, "A": a}

    def __call__(self, f, c, B):  # (cases, nodes) and the complex swing of a plain component
        y = (self.w[f] @ B.reshape(len(B), -1)).reshape(-1, *B.shape[1:]); a, b = y.real, y.imag
        if c in ("s1", "s3"): return np.max([size(a * np.cos(t) - b * np.sin(t), c) for t in np.linspace(0, np.pi, 24, endpoint=False)], axis=0), None
        if y.shape[-1] == 1: return np.abs(y[..., 0]), y[..., 0]
        p, q, r = dot(a, a, c), dot(b, b, c), dot(a, b, c); return np.sqrt(np.maximum((p + q + np.sqrt((p - q) ** 2 + 4 * r ** 2)) / 2, 0)), None


class Parts:  # one case; the root of the squares of independent parts (random; shock by cqc)
    def __init__(self, u, a): self.w, self.share = {"U": u, "S": u, "A": a}, np.linalg.norm(u, axis=0)

    def __call__(self, f, c, B):
        y = (self.w[f] @ B.reshape(len(B), -1)).reshape(-1, *B.shape[1:]); return np.sqrt((size(y, c) ** 2).sum(0))[None], None


class Peaks:  # one case; the size of each mode's peak, combined by `rule` (srss, abs, nrl)
    def __init__(self, u, a, rule): self.w, self.share, self.rule = {"U": u, "S": u, "A": a}, np.abs(u), rule

    def __call__(self, f, c, B):
        v = size(self.w[f].reshape(-1, 1, 1) * B, c)
        if self.rule == "abs": return v.sum(0)[None], None
        s, m = (v ** 2).sum(0), v.max(0); return (np.sqrt(s) if self.rule == "srss" else m + np.sqrt(np.maximum(s - m ** 2, 0)))[None], None


class Modes:
    def __init__(self, U, S): self.U, self.S = U, S

    def basis(self, f, c, i):  # (basis rows, nodes, components) at the node indices i
        k = {"U": "xyz", "A": "xyz"}.get(f); cols = [k.index(c[1])] if k and not c.endswith("mag") else [SX.index(c)] if c in SX else slice(None)
        B = (self.S if f == "S" else self.U)[:, i][..., cols].astype(float)
        return np.concatenate([np.broadcast_to(np.eye(3)[:, None, cols], (3, *B.shape[1:])), B]) if f == "A" else B

    def reduce(self, R, f, c, i, how, add=None, k=1.0):
        """The probe of region i for every case of R: (values, node index that rules or None, complex swing or None). k scales the response; add (per node) is a
        steady stress on top of it (the preload, for the safety factor)."""
        i = np.asarray(i)
        if how == "value" and len(i) != 1: raise ValueError(f"reduce value needs a single-node region, got {len(i)} nodes")
        plain = c in SX or f != "S" and not c.endswith("mag")
        if how == "mean" and plain:  # the mean moves as one value: its parts can cancel
            v, z = R(f, c, self.basis(f, c, i).mean(1, keepdims=True)); return k * v[:, 0] + (add.mean() if add is not None else 0), None, None if z is None else z[:, 0]
        cases = max(1, len(R.w[f]) if isinstance(R, Harmonic) else 1); step = max(1, int(CHUNK / cases / (6 if f == "S" else 3))); best = None
        for s in range(0, len(i), step):
            j = i[s:s + step]; v, z = R(f, c, self.basis(f, c, j)); v = k * v + (0 if add is None else add[s:s + step])
            if how == "mean": best = v.sum(1) + (0 if best is None else best); continue
            n = v.argmin(1) if how == "min" else v.argmax(1); r = np.arange(cases); new = (v[r, n], j[n], None if z is None else z[r, n])
            if best is None: best = new; continue
            w = new[0] < best[0] if how == "min" else new[0] > best[0]; best = tuple(None if a is None else np.where(w, a, b) for a, b in zip(new, best))
        return (best / len(i), None, None) if how == "mean" else best

    def nodal(self, R, f, c, i, add=None, k=1.0):  # the same at every single node of i, block by block: (its slice of i, (cases, nodes)). add: per node of the mesh
        step = max(1, int(CHUNK / (len(R.w[f]) if isinstance(R, Harmonic) else 1) / 6))
        for s in range(0, len(i), step): j = i[s:s + step]; yield slice(s, s + step), k * R(f, c, self.basis(f, c, j))[0] + (0 if add is None else add[j])

    def on_rim(self, R, f, c, rim, add=None, k=1.0):  # the largest value on the edge of the zones left out (zones.rim), per case: (values, which crossing rules)
        a, b, t = rim; best = None
        for (s, v), (_, u) in zip(self.nodal(R, f, c, b, add, k), self.nodal(R, f, c, a, add, k)):
            v = v + t[s] * (u - v); n = v.argmax(1); new = v.max(1), n + s.start
            best = new if best is None else tuple(np.where(new[0] > best[0], x, y) for x, y in zip(new, best))
        return best


# --- one level ---------------------------------------------------------------------------------------------------------------------
def few_modes(su, fn, pct, dirs):  # the plausibility flag when the modes taken cannot carry the response, or None
    an, N = su["analysis"], len(fn); top = max(fn); more = f'raise "modes" (now {N})'
    if pct is not None and pct < MASS_MIN:
        return {"code": "few_modes", "msg": f"the {N} natural frequencies used (up to {top:.4g} Hz) carry only {pct:.0f} % of the mass along {dirs}, under {MASS_MIN:.0f} %: stress and deflection can be too low; {more}"}
    if an == "harmonic" and pct is None and top < 1.5 * su["harmonic"]["f_max_Hz"]:
        return {"code": "few_modes", "msg": f"the highest natural frequency used is {top:.4g} Hz, under 1.5 x f_max_Hz ({su['harmonic']['f_max_Hz']:g} Hz): the response near the top of the range can be too low; {more}"}


def post(su, Z, out, d, fn, blocks, ex, hidden, rlabel=str):
    """Fills out["modes"] and, for harmonic, random and shock, the response blocks, the probes, the verdict stress and fea/<tag>/vibration.npz.
    ex: mask of the nodes criteria.exclude names; hidden: these and the mating parts, left out of the pictures' ranges; rlabel: a region in words. Returns {"flags", "note" (for the log), "umax", "at": (node index, case name, zones.edge or None) of the verdict stress}. ValueError = the setup, RuntimeError = the results."""
    an, N, npre = su["analysis"], len(fn), len(Z.stp); res = {"flags": [], "note": None, "umax": None, "at": None}; fn = np.nan_to_num(np.array(fn, float))
    used, DB, SB = Z.used, blocks.get("DISP", []), blocks.get("STRESS", []); preS = None
    if npre:
        if len(DB) < npre or len(SB) < npre: raise RuntimeError("the preload step has no result")
        preS, u = aligned(SB[npre - 1], used, 6), aligned(DB[npre - 1], used, 3); body = ~hidden if (~hidden).any() else np.ones(len(used), bool)
        out["preload"] = {"u_max": float(np.linalg.norm(u, axis=1).max()), "mises_max": float(mises(preS)[body].max())}; res["umax"] = out["preload"]["u_max"]
        if not np.isfinite([*out["preload"].values()]).all(): raise RuntimeError("the preload step gave no finite result")
        for k, g in enumerate(solvers.growth(d, N)):
            if g > 1e-3 * fn.max() + 0.01: raise Grows(f"natural frequency {k + 1} does not swing but grows: " + ("the preload is above the buckling load, so the part buckles before it can vibrate; lower the preload" if fn[k] < g else "sliding friction in the preloaded contact feeds the vibration; set its friction to 0 or make it bonded"))
    if len(DB) < npre + N: raise RuntimeError(f"{max(len(DB) - npre, 0)} of {N} mode shapes")
    part, tot = participation(Z, mass_rows(Z), (aligned(b, used, 3) for b in DB[-N:])); meff = part ** 2; r5 = lambda v: [float(f"{x:.5g}") for x in v]
    out["modes"] = [{"mode": k + 1, "f_Hz": float(fn[k]), "participation": r5(part[k]), "effective_mass_pct": r5(100 * meff[k] / np.maximum(tot, 1e-300))} for k in range(N)]
    own = solvers.mode_table(d, "effective_mass", N)  # the solver's table: only a check
    if own is not None and "rigid_body" not in solvers.deck_words(os.path.join(d, "job.inp")) and (off := float((np.abs(own - meff) / np.maximum(tot, 1e-300)).max())) > TABLE_TOL:
        res["note"] = f"the solver's own table of effective masses differs by up to {100 * off:.2g} % of the total from the one made from its mode shapes, which is used"
    if an == "modal": return res
    if len(SB) < npre + N: raise RuntimeError(f"{len(SB) - npre} of {N} mode shapes with stress")
    M = Modes(np.stack([aligned(b, used, 3).astype(np.float32) for b in DB[-N:]]), np.stack([aligned(b, used, 6).astype(np.float32) for b in SB[-N:]]))
    z, cr, sig = damping(su), su.get("criteria") or {}, 1.0
    probes = {n: (p, np.nonzero(Z.rm(p["region"]))[0]) for n, p in su.get("probes", {}).items() if p.get("field") != "F"}
    val = lambda R, n: M.reduce(R, probes[n][0]["field"], probes[n][0]["comp"], probes[n][1], probes[n][0]["reduce"])

    if an == "harmonic":
        h, a = su["harmonic"], base(su); F = forces(Z, d, M.U, npre + 1); f = frequencies(fn, h["f_min_Hz"], h["f_max_Hz"], h.get("points", 20), z); R = Harmonic(*weights(f, fn, z, part, a, F)); name = lambda k: f"f={f[k]:.4g} Hz"
        axes = [k for k in range(3) if abs(a[k]) > 1e-3 * np.abs(a).max()] if np.abs(a).any() else []
        pct = min(100 * meff[:, k].sum() / tot[0] for k in axes) if axes else None; dirs = "/".join("xyz"[k] for k in axes)
        rs = {n: val(R, n) for n in probes}; pk = {n: int(np.argmax(v)) for n, (v, _, _) in rs.items()}
        out["response"] = {"freqs_Hz": [float(x) for x in f], "probes": {n: {"amplitude": v.tolist(), **({} if s is None else {"phase_deg": np.degrees(np.angle(s)).tolist()})} for n, (v, _, s) in rs.items()}}
        out["peaks"] = [{"probe": n, "f_Hz": float(f[k]), "amplitude": float(rs[n][0][k])} for n, k in pk.items()]
        out["probes"].update({n: float(rs[n][0][k]) for n, k in pk.items()})
    else:
        dr = direction(su); g = part[:, :3] @ dr; pct = float(100 * (g ** 2).sum() / tot[0]); dirs = "[" + ", ".join(f"{x:.3g}" for x in dr) + "]"; name = lambda k: "RMS (1 sigma)" if an == "random" else "combined peak"
        head = {"modes_used": N, "effective_mass_pct": round(pct, 3)}
        if an == "random":
            tab = su["random"]["psd_g2_Hz"]; x, w = psd_grid(tab, fn, z); s = w * loglog(tab, x, 0); T = weights(x, fn, z, part, dr); sig = float(cr.get("sigma", 3))
            cov = lambda t, e: root(((t.conj() * (s * (2 * np.pi * x) ** e)[:, None]).T @ t).real)
            R, V = Parts(*(cov(t, 0) for t in T)), Parts(*(cov(t, 2) for t in T)); rs = {n: val(R, n) for n in probes}; rows = {}
            for n, (v, k, _) in rs.items():
                p, i = probes[n]; v2 = M.reduce(V, p["field"], p["comp"], i if k is None else k, p["reduce"] if k is None else "value")[0]  # the same place, for the rate of crossing zero
                rows[n] = {"rms": float(v[0]), "sigma": sig * float(v[0]), "f0_Hz": float(v2[0] / v[0] / 2 / np.pi) if v[0] > 0 else None}
            out["random"] = {**head, "input_grms": grms(tab), "probes": rows}
        else:
            sh = su["shock"]; rule = sh.get("combine", "srss"); sa = loglog(sh["spectrum_g"], fn); w2 = (2 * np.pi * np.asarray(fn, float)) ** 2; u = np.where(w2 > 1e-12 * max(1.0, float(w2.max(initial=0.0))), g * sa * G / np.where(w2 > 0, w2, 1.0), 0.0); acc = np.concatenate([np.zeros(3), g * sa])  # a rigid-body mode (f ~ 0) has no spring to load
            if rule == "cqc": C = cqc(fn, z); L = root(C); R = Parts(L * u, np.hstack([np.zeros((len(L), 3)), L * (g * sa)]))
            else: R = Peaks(u, acc, rule)
            rs = {n: val(R, n) for n in probes}
            out["shock"] = {**head, "combine": rule, "modes": [{"mode": k + 1, "f_Hz": float(fn[k]), "spectrum_g": float(sa[k])} for k in range(N)]}
        out["probes"].update({n: float(v[0]) for n, (v, _, _) in rs.items()})
    if not all(np.isfinite(v).all() for v, _, _ in rs.values()): raise RuntimeError("a response value is not finite")
    if fl := few_modes(su, fn, pct, dirs): res["flags"].append(fl)

    steady = lambda c: 0.0 if preS is None else size(preS[:, [SX.index(c)]] if c in SX else preS, c)
    # the stress a safety factor stands on: the steady part of a preload + the swing (random: sigma x RMS), added node by node. The pictures show the swing alone, so every
    # surface reads it here. Without criteria it is the von Mises peak of the whole Part and gives no verdict.
    if cr: p, whole = probes[cr["stress_probe"]]; i = whole[~ex[whole]]
    else: p, i = {"field": "S", "comp": "mises", "reduce": "max"}, np.nonzero(~hidden)[0]; i = i if len(i) else np.arange(len(used))
    if not len(i): raise ValueError(f"criteria exclude leaves no nodes for {cr['stress_probe']}")
    st = None if preS is None else steady(p["comp"]); add = None if st is None else st[i]; excl = cr.get("exclude") or []; rim = edge = None; peak = p["reduce"] in ("max", "maxabs")
    v, k, _ = M.reduce(R, p["field"], p["comp"], i, p["reduce"], add=add, k=sig)
    if peak and any(zones.entry(x)[1] for x in excl): rim = zones.rim(Z, excl, Z.rm(p["region"]))
    if rim: e, q = M.on_rim(R, p["field"], p["comp"], rim, st, sig); on = e > v; v = np.where(on, e, v)
    gov = int(np.argmax(v)); top = float(v[gov])
    if rim and on[gov]: a, b, t = (x[q[gov]] for x in rim); edge = (top, Z.X[b] + t * (Z.X[a] - Z.X[b]), int(b))
    k = None if k is None or not peak else edge[2] if edge else int(k[gov]); held = None if st is None else float(add.mean() if k is None else st[b] + t * (st[a] - st[b]) if edge else st[k]); y = None if strength.ruled(su["material"]) else strength.limit(su["material"])
    out["judged"] = {"stress_MPa": top, **({"sigma": sig} if an == "random" else {}), **({} if held is None else {"steady_MPa": held}), "case": name(gov),
                     **({} if k is None else {"node": int(used[k]), "xyz": [round(float(x), 3) + 0.0 for x in (edge[1] if edge else Z.X[k])], **({"zone_edge": True} if edge else {})}), **({"sf": y / top} if y and top > 0 else {})}
    called = lambda k: f"{sig:g} x RMS" if an == "random" else name(k)
    if cr: out["stress"] = top; res["at"] = (k, called(gov), edge)
    if excl:  # as in a static run: each zone with the worst stress in it, and the verdict stress with nothing left out
        out["stress_all"] = float(M.reduce(R, p["field"], p["comp"], whole, p["reduce"], add=None if st is None else st[whole], k=sig)[0].max())
        most, when = np.zeros(len(used)), np.zeros(len(used), int); i = whole[ex[whole]]
        for s, v in M.nodal(R, p["field"], p["comp"], i, st, sig): most[i[s]], when[i[s]] = v.max(0), v.argmax(0)
        out["excluded_zones"] = zones.report(Z, excl, Z.rm(p["region"]), [most], [None], rlabel)
        for o in out["excluded_zones"]:
            if "node" in o: o["step"] = called(when[np.searchsorted(used, o["node"])])
    views(su, Z, d, M, R, hidden, sig, steady, name, gov, res, (f, fn, pk) if an == "harmonic" else None)
    return res


def views(su, Z, d, M, R, ex, sig, steady, name, gov, res, har):
    """fea/<tag>/vibration.npz: the nodal values viz.py draws, the governing case first. ux, uy, uz are drawn as a shape: harmonic, the instant of the largest
    movement; random and shock, the size with the sign of the mode that moves most. The other fields are the values the probes read."""
    n, y = len(Z.used), None if strength.ruled(su["material"]) else strength.limit(su["material"]); comps = [("U", "umag"), ("A", "amag"), ("S", "mises")]; cases = [0]
    def nodal(R, f, c, m=1):
        o = np.zeros((m, n), np.float32)
        for s, v in M.nodal(R, f, c, np.arange(n)): o[:, s] = v
        return o
    if har:  # the governing frequency, those of the probes' peaks and the natural frequencies in range, worst stress first
        f, fn, pk = har; pick = lambda k: Harmonic(R.w["U"][k], R.w["A"][k]); 
        rest = sorted({*pk.values(), *(int(np.argmin(np.abs(f - x))) for x in fn if f[0] <= x <= f[-1])} - {gov})
        if rest: body = ~ex if (~ex).any() else np.ones(n, bool); rest = [rest[k] for k in np.argsort(-nodal(pick(rest), "S", "mises", len(rest))[:, body].max(1))]
        cases = [gov, *rest][:VIEW_MAX]
    else: lead = int(np.argmax(R.share * np.linalg.norm(M.U, axis=2).max(1)))
    arr = {"ids": Z.used, "labels": np.array([name(k) for k in cases])}
    for q, k in enumerate(cases):
        r = pick([k]) if har else R; v = {c: nodal(r, f_, c)[0] for f_, c in comps}
        if har: u = np.einsum("j,jnk->nk", r.w["U"][0], M.U); top = u[int(np.argmax(v["umag"]))]; u = (u * np.exp(-0.5j * np.angle((top ** 2).sum()))).real
        else: u = np.stack([nodal(R, "U", c)[0] for c in ("ux", "uy", "uz")], 1); u = np.where(M.U[lead] < 0, -u, u)
        if y: v["sf"] = y / np.maximum(sig * v["mises"] + steady("mises"), 1e-9)
        arr[f"{q}:u"] = u.astype(np.float32); arr.update({f"{q}:{c}": x.astype(np.float32) for c, x in v.items()}); res["umax"] = max(res["umax"] or 0.0, float(v["umag"].max()))
    np.savez(os.path.join(d, VIEWS), **arr)


def read_views(d):  # [{"label", "ids", "u" (n, 3), "umag", "amag", "mises" and, with a yield strength, "sf"}], the governing one first
    with np.load(os.path.join(d, VIEWS)) as z: a = {k: z[k] for k in z.files}
    return [{"label": str(l), "ids": a["ids"], **{k.partition(":")[2]: v for k, v in a.items() if k.startswith(f"{q}:")}} for q, l in enumerate(a["labels"])]


def summary(lv, say=lambda k, v: f"{k} {v}"):  # say: a probe and its value in words (record.py). One level of results.json in sentences: the words of report.md and of the MCP job_results
    o, g4 = [], lambda v: "n/a" if v is None else f"{v:.4g}"; r, s = lv.get("random"), lv.get("shock")
    if p := lv.get("preload"): o.append(prebuckle.words(p) if "buckles_at" in p else f"Preload step: largest movement {g4(p['u_max'])} mm, largest von Mises stress {g4(p['mises_max'])} MPa. The natural frequencies include its stiffening or softening.")
    if lv.get("peaks"): o.append("Largest amplitude over the frequency range: " + ", ".join(f"{say(p['probe'], g4(p['amplitude']))} at {g4(p['f_Hz'])} Hz" for p in lv["peaks"]) + ".")
    if r: o.append(f"Random vibration, input {g4(r['input_grms'])} g RMS. The values are RMS (1 sigma); the apparent frequency is in brackets: " + (", ".join(f"{say(n, g4(p['rms']))} ({g4(p['f0_Hz'])} Hz)" + (f", {p['sigma'] / p['rms']:.3g} sigma {g4(p['sigma'])}" if p["rms"] else "") for n, p in r["probes"].items()) or "no values asked for") + ".")
    if s: o.append(f"Shock response spectrum, modes combined by {s['combine'].upper()}: " + ", ".join(f"mode {m['mode']} {g4(m['f_Hz'])} Hz {g4(m['spectrum_g'])} g" for m in s["modes"][:8]) + (f" and {len(s['modes']) - 8} more" if len(s["modes"]) > 8 else "") + ".")
    if x := r or s: o.append(f"The {x['modes_used']} modes used carry {x['effective_mass_pct']:.1f} % of the mass in the shaking direction.")
    if j := lv.get("judged"):
        swing = f"{j['sigma']:g} x RMS" if "sigma" in j else "the combined peak" if s else f"the swing at {j['case'].removeprefix('f=')}"
        o.append(f"Stress the safety factor stands on: {g4(j['stress_MPa'])} MPa, " + (f"preload + {swing}, added at that point (the preload alone gives {g4(j['steady_MPa'])} MPa there)" if "steady_MPa" in j else swing) + (f", at {j['xyz']}" if "xyz" in j else "") + (f": safety factor {g4(j['sf'])}" if "sf" in j else "") + ". The pictures show the " + ("RMS (1 sigma)" if "sigma" in j else "shaking") + " alone.")
    if not x and lv.get("modes"):
        o.append(f"The {len(lv['modes'])} modes carry " + ", ".join(f"{sum(m['effective_mass_pct'][k] for m in lv['modes']):.1f} % in {c}" for k, c in enumerate("xyz")) + " of the mass.")
    return o
