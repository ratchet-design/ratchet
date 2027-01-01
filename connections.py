"""Connections for engine.py: surfaces, distributing couplings written as *EQUATION, rigid (kinematic) couplings, ties, penalty contact,
preloaded bolts, pins/bushings, and the reading of their results from job.dat. Verified keywords (CalculiX 2.20): *EQUATION (first term =
dependent dof; it must carry no SPC and no other MPC), *RIGID BODY with REF/ROT NODE (BCs and RF on both work), *TIE with element-face
surfaces, *SURFACE INTERACTION + LINEAR *SURFACE BEHAVIOR + *FRICTION + *CONTACT PAIR, *SECTION PRINT SOF/SOM/SOAREA (net force, normal and shear through a surface), SPRINGA / SPRING2 (the *SPRING
constant needs a decimal point), *BOUNDARY, FIXED. ccx's own *DISTRIBUTING makes the reference node dependent (BCs on it are ignored), so a
distributing coupling is a weighted-average *EQUATION: translations hold the area-weighted mean displacement, rotations the least-squares rigid
rotation of the region about `at`. Reactions of such a coupling = sum of the RF of the region nodes. Units mm, N, MPa."""
import os, re, math
import oskit  # first: puts the environment's DLL folders on PATH, or numpy's BLAS/LAPACK dies (oskit.fix_dll_path)
import numpy as np
import arrays, contract

FACES = ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0))  # C3D10 face k = 1..4 by corner nodes 
OPP = (3, 2, 0, 1)  # corner opposite to face k
MID = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (2, 3): 8, (1, 3): 9}  # tet10 midside column per corner edge
FMID = np.array([[MID[tuple(sorted((f[i], f[j])))] for i, j in ((0, 1), (1, 2), (0, 2))] for f in FACES])  # 3 midside columns per C3D10 face
PRE = "preload"
HOLDS = 0.1  # a bond that joins less of its area than this is refused: it then stands on a few mesh points at one edge, and how the two parts turn about it follows the mesh, not the design
STICK = 0.1  # the spring that holds a contact in friction before it slides, as a share of the contact stiffness. At 0.01 two pressed blocks moved 14 to 27 % farther sideways than bonded ones, at 0.1 2 to 4 %, at 1 about 1 % but with many more iterations
STICK_CCX = 0.01  # what CalculiX gets (for_calculix): with 0.05 it needed 4 times as long for a sliding block, with 0.1 6 times for a partly slipping bar (12-24). creep() says what that costs
LOOSE = 0.1  # more than this share of the area (or of the points) left open: a warning. Under it the rest of the bond still carries the load as drawn
HALF = 0.5  # the finer side of a bond is its slave while whole elements of it cover this share of the smaller face
f6 = lambda x: f"{x:.8e}"  # *SPRING and friends need a decimal point in every number


def step_names(su):  # step names as the job writes them: a bolt adds a first step `preload` (static only)
    n = [s["name"] for s in su.get("steps", [])]
    if su.get("analysis", "static") == "static" and any(c.get("type") == "bolt" for c in su.get("connections", [])): n = [PRE] + (n or ["static"])
    return n


def off_axis(X, at, a): d = X - np.asarray(at, float); return np.linalg.norm(d - np.outer(d @ np.asarray(a, float), a), axis=1)  # distance of each point to a line


def round_edge(q):
    """The circle of the CAD edge the points q (in a plane) lie on: (centre, radius), or None. However few elements go around it, the corner nodes lie on the circle and the middle nodes on it, on the chords,
    or in between, where a mesher moves the middle node of an element that would fold. The corners of the hull of q are on the circle, but for those middle nodes in between: each lies inside, halfway
    between the corner nodes on either side, so it is left out. None: the rest is not on one circle, or a point lies outside it or further in than the chord of a quarter turn."""
    q = np.unique(np.round(q, 9), axis=0)
    if len(q) < 3: return None
    m = q.mean(0); t = 1e-4 * float(((q - m) ** 2).sum(1).max()); cut = lambda o, u, v: (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    def half(P):
        h = []
        for p in P:
            while len(h) > 1 and cut(h[-2], h[-1], p) <= t: h.pop()
            h.append(p)
        return h[:-1]
    k = np.array(half(q) + half(q[::-1])) - m
    if len(k) < 3: return None
    on = np.ones(len(k), bool); A, B = np.linalg.norm(k - np.roll(k, 1, 0), axis=1), np.linalg.norm(k - np.roll(k, -1, 0), axis=1); half_ = np.abs(A - B) < 0.05 * (A + B)
    while True:
        c = k[on]; s = np.linalg.lstsq(np.column_stack([2 * c, np.ones(len(c))]), (c ** 2).sum(1), rcond=None)[0]; z = s[:2] + m; r = math.sqrt(max(s[2] + s[:2] @ s[:2], 0.0)); off = np.linalg.norm(k + m - z, axis=1) - r
        if np.abs(off[on]).max() < 0.01 * r: break
        free = half_ & on & np.roll(on, 1) & np.roll(on, -1)  # never two next to each other
        if on.sum() < 5 or not free.any() or off[i := int(np.argmin(np.where(free, off, np.inf)))] >= 0: return None
        on[i] = False
    far = np.linalg.norm(q - z, axis=1); return (z, r) if off.max() < 0.01 * r and far.min() > 0.65 * r else None


def wall_radius(q, p, a):
    """The radius of the round wall the points q lie on, about the line p, a, else None. Of a coarse wall the middle nodes lie on the chords, well inside the circle (13 % with six elements around), so only
    the corner nodes tell: at both ends of a wall they are equally far from the axis, at those of a chamfer or a cone they are not."""
    s = off_axis(q, p, a); h = q @ np.asarray(a, float); r = float(s.max()); t = max(1e-6, 0.02 * float(np.ptp(h)))
    return r if s.min() > 0.65 * r and min(s[h <= h.min() + t].max(), s[h >= h.max() - t].max()) > 0.99 * r else None


def body_of(R, x, deep=0):
    """The body that a region, by its name in R or as a selector, lies on: "PART" when nothing else is said."""
    if isinstance(x, str): return body_of(R, R.get(x), deep + 1) if deep < 20 else "PART"
    return x.get("body") or next((b for k in ("and", "or") for y in x.get(k) or [] if (b := body_of(R, y, deep + 1)) != "PART"), "PART") if isinstance(x, dict) else "PART"


def nut_on_wall(c): return bool(c.get("threaded")) or (c.get("nut") or contract.NUT_END) == "wall"


def holes(X, seat, walls):
    """The round holes that open into a flat face, by their edge there (a chamfer may follow it): [(point on the axis, axis, radius)]. seat: the rows of X on each face of it, walls: those of each other
    face of the body. The walls of one hole can be several faces; an outer rounding or a notch does not go all the way round, a boss has the seat inside it."""
    P = X[np.unique(np.concatenate(seat))]; c = P.mean(0); a = np.linalg.svd(P - c, full_matrices=False)[2][2]; tol = 1e-3 * max(1.0, float(np.ptp(P, axis=0).max()))
    if len(P) < 4 or np.abs((P - c) @ a).max() > tol: return []
    a = a * np.sign(a[np.argmax(abs(a))]); e = np.linalg.svd(a[None])[2][1:]; on = P @ e.T; found = []
    for w in walls:
        up = np.abs((X[w] - c) @ a)
        if (up <= tol).sum() < 3 or up.max() <= tol: continue  # it does not reach the seat, or lies in it
        q = X[w][up <= tol] @ e.T
        if (o := round_edge(q)) is None: continue
        z, r = o
        if r <= tol or np.linalg.norm(on - z, axis=1).min() < min(0.95 * r, 0.999 * np.linalg.norm(q - z, axis=1).min()): continue  # the seat lies inside the edge: a boss, not a hole
        f = next((f for f in found if np.linalg.norm(f[0] - z) < 0.02 * r and abs(f[1] - r) < 0.02 * r), None)
        if f: f[2].append(q)
        else: found.append((z, r, [q]))
    def round_(z, q): t = np.sort(np.arctan2(*(np.concatenate(q) - z).T)); return np.diff(np.append(t, t[0] + 2 * math.pi)).max() < math.pi / 2
    return [((z @ e + (c @ a) * a).tolist(), a.tolist(), r) for z, r, q in found if round_(z, q)]


def slots(X, seat, walls):
    """The slots that open into a flat face, by the two half-round edges at their ends: [(the middle, axis, radius, from the middle to the centre of one end)]. seat, walls as in holes()."""
    P = X[np.unique(np.concatenate(seat))]; c = P.mean(0); a = np.linalg.svd(P - c, full_matrices=False)[2][2]; tol = 1e-3 * max(1.0, float(np.ptp(P, axis=0).max()))
    if len(P) < 4 or np.abs((P - c) @ a).max() > tol: return []
    a = a * np.sign(a[np.argmax(abs(a))]); e = np.linalg.svd(a[None])[2][1:]; on = (P - c) @ e.T; ends = []
    for w in walls:
        up = np.abs((X[w] - c) @ a)
        if (up <= tol).sum() < 3 or up.max() <= tol: continue
        q = (X[w][up <= tol] - c) @ e.T
        if (o := round_edge(q)) is None: continue
        z, r = o; m = (q - z).mean(0); t = np.arctan2(*((q - z) @ np.array([m, [-m[1], m[0]]]).T).T[::-1])
        if r > tol and np.linalg.norm(m) > 0.3 * r and 1.4 < t.max() < 1.75 and 1.4 < -t.min() < 1.75: ends.append((z, r, m / np.linalg.norm(m), np.linalg.norm(q - z, axis=1).min()))  # half a turn, no whole circle and no rounded corner
    out = []
    for i, (z, r, m, near) in enumerate(ends):
        for y, s, n, _ in ends[:i]:
            v = (z - y) / 2; L = float(np.linalg.norm(v)); k = (z + y) / 2
            if abs(r - s) > 0.02 * r or L < tol or m @ v < 0.99 * L or n @ v > -0.99 * L: continue  # the two ends turn their backs on each other
            if np.linalg.norm(on - k - np.outer((((on - k) @ v) / L ** 2).clip(-1, 1), v), axis=1).min() < min(0.95 * r, 0.999 * near): continue  # the seat lies inside: a long boss, not a slot
            out.append(((k @ e + c).tolist(), a.tolist(), max(r, s), v @ e))
    return out


def ring_of(X, seat, walls, other, d, on_wall=False):
    """Of a bolt end picked as nothing but the wall of a hole: which of `walls` is the flat face the hole opens into on the side away from the other end of the bolt. The nut sits there.
    (its place in walls, whether the mesh has points on the ring that can hold it: at least three beyond the edge of the hole, not all on one side). Two CAD faces share an edge exactly when they share mesh nodes, so the size of the elements does not decide whether there is a ring.
    None: a thread, so the bolt holds on to the wall itself. That is a hole narrower than the bolt (drawn with the core of its thread), one that ends inside the body, or an end that is to hold on to the wall (on_wall: nut_on_wall for the nut end).
    A bolt that pulled on the wall of a plain hole gave a stress at the rim of that hole that grew with every finer mesh (361 to 414 MPa where the rings give 188), so the part failed for nothing."""
    if on_wall or any(flat(X[s]) is not None for s in seat): return None
    import assembly  # it imports this module
    q = X[np.unique(np.concatenate(seat))]; out = []
    for i, f in enumerate(walls):
        if flat(X[f]) is None: continue
        for p, a, r in holes(X, [f], [*seat, *(w for k, w in enumerate(walls) if k != i)]):
            r0 = wall_radius(q, p, a); a = np.array(a) * (np.sign((q.mean(0) - X[other].mean(0)) @ a) or 1.0)
            if r0 and 2 * r0 > 0.98 * d and r0 < d and r < 1.3 * r0 and (h := float(a @ p) - float((q @ a).max())) > -0.02 * r0:
                s = off_axis(X[f], p, a); v = X[f][(s > 1.02 * r) & (s <= assembly.head_radius(d, r))] - np.asarray(p); e = np.linalg.svd(a[None])[2][1:]; t = np.sort(np.arctan2(*(v @ e.T).T))
                out.append((h, i, len(t) > 2 and bool(np.diff(np.append(t, t[0] + 2 * math.pi)).max() < math.pi)))
    return min(out)[1:] if out else None


def room(X, seat, walls, p, a, r):
    """How far from the axis (p, a) of its hole of radius r the flat faces `seat` reach on every side: to their nearest edge, which they share with one of `walls`. None: no edge but that of the hole."""
    s = off_axis(X[np.intersect1d(np.concatenate(seat), np.concatenate(walls))], p, a) if walls else np.zeros(0); s = s[s > 1.02 * r]; return float(s.min()) if len(s) else None


def held(name, head, nut, d, threaded=False, wall=False, loose=(), thin=()):
    """One sentence for the page and the report: what each end of a bolt of diameter d holds on to. head, nut: the points of the two ends as they are used, flat (the ring under the head or the nut) or the wall of a hole.
    wall: the nut end is on the wall because that is the choice, or the default, of the bolt. loose: the ends ("head", "thread") on an area that is no whole face of the CAD. thin: the ends whose flat ring is there but has too few mesh points to hold them."""
    if loose: w = " and ".join({"head": "head", "thread": "nut end"}[k] for k in loose); return f"Bolt '{name}' is not seated: no whole face is picked for its {w}. The stress there can be wrong. Pick that face."
    H, N = (flat(P) is not None for P in (head, nut)); on = lambda ring, t: f"the flat ring under its {t}" if ring else "the wall of its hole"
    if H and N: return f"The bolt '{name}' is held on the flat ring under its head and on the flat ring under its nut."
    P = head if not H else nut; c = P.mean(0); a = np.linalg.svd(P - c, full_matrices=False)[2]; r = min((off_axis(P, c, x) for x in a), key=np.ptp).max()  # about its own axis all points of a wall are equally far
    why = "the hole is marked as threaded" if threaded and not N else "the hole is narrower than the bolt" if 2 * r <= 0.98 * d else "its nut end is set to the wall of the hole, not to the flat ring under the nut" if wall and H else f"the mesh is too coarse to hold it on the flat ring at the end of that hole. Smaller elements at the hole help" if ("thread" if H else "head") in thin else "there is no flat ring at the end of that hole, as in a blind hole"
    return f"The bolt '{name}' is held on {on(H, 'head')} at its head and on {on(N, 'nut')} at its other end, as a thread holds it: {why}." if not H else f"The bolt '{name}' is held on the flat ring under its head and, at its other end, on the wall of its hole, as a thread holds it: {why}."


def rim_words(rows):
    """The sentence for a part that fails at nothing but the rim of a hole whose wall holds a bolt, else None. rows: [(name of the body or None, its safety factor, the needed one, that of the rest of it or None)] of all bodies."""
    low = [r for r in rows if r[1] is not None and r[1] < r[2]]
    if not low or any(r[3] is None or r[3] < r[2] for r in low): return None
    n, _, _, v = min(low, key=lambda r: r[3]); of = f" of '{n}'" if n else ""
    return f"The highest stress{of} is at the rim of the bolt's hole, where the model holds the bolt on the wall. The rest of {of[4:] or 'the part'} takes {math.floor(10 * v + 1e-9) / 10:.1f} times the load."


def shared_holes(X, head, thread, d):
    """The holes a bolt of diameter d can go through, by its two ends (seat, walls) as in holes(): [(point, axis, the larger radius)]. Of one end the wall
    of the hole itself may be picked: it then says which hole of the other end's flat face is meant. Picked together with the flat face, it says which hole of that face.
    In a slot the bolt stands where the hole of the other end is, between two slots where they cross or in the middle of what they share. An end without any hole of its own (a round
    face, a face drawn without the hole) takes the hole of the other end, when the bolt meets that face: spread over the whole face its force bent nothing under the head."""
    def end(seat, walls):
        F = [s for s in seat if flat(X[s]) is not None] if len(seat) > 1 else []
        F, W = (F, [s for s in seat if not any(s is f for f in F)]) if 0 < len(F) < len(seat) else (seat, walls); found = holes(X, F, W)
        return found, [(*h, np.zeros(3)) for h in found] + slots(X, F, W)
    (H, Hs), (T, Ts) = end(*head), end(*thread); fits = lambda r: 0.35 * d < r < d
    if len(Hs) > len(H) or len(Ts) > len(T):
        to = lambda x, p, v: np.asarray(p) + (min(1.0, max(-1.0, float((x - p) @ v) / float(v @ v))) if v.any() else 0.0) * v; out = []  # the point of a slot nearest to x
        for p, a, r, v in Hs:
            for q, b, s, u in Ts:
                if abs(np.dot(a, b)) < 0.999 or not (fits(r) and fits(s)): continue
                a_ = np.array(a); q_ = np.array(q) + ((np.array(p) - q) @ a_) * a_; x = np.array(p)
                if v.any() and u.any() and abs(v @ u) > 0.999 * np.linalg.norm(v) * np.linalg.norm(u):  # side by side: the middle of the length they share
                    n = v / np.linalg.norm(v); lo, hi = max(-np.linalg.norm(v), (q_ - x) @ n - np.linalg.norm(u)), min(np.linalg.norm(v), (q_ - x) @ n + np.linalg.norm(u)); x = x + (lo + hi) / 2 * n
                else:
                    for _ in range(50): x = to(to(x, q_, u), np.array(p), v)
                if np.linalg.norm(x - to(x, q_, u)) < 0.25 * d: out.append((x.tolist(), a, max(r, s)))
        if out: return out
    if H and T: return [(p, a, max(r, s)) for p, a, r in H for q, b, s in T if abs(np.dot(a, b)) > 0.999 and off_axis(np.array([q]), p, a)[0] < 0.25 * d and fits(r) and fits(s)]
    q = X[np.concatenate((thread if Hs else head)[0])]
    if (own := [(p, a, r) for p, a, r in H or T if fits(r) and (w := wall_radius(q, p, a)) and fits(w)]) or Hs and Ts: return own
    import assembly  # it imports this module
    return [(p, a, r) for p, a, r, v in Hs or Ts if fits(r) and not wall_radius(q, p, a) and (off_axis(q, p, a) <= assembly.head_radius(d, r)).sum() > 2]


def near_end(X, end, other, at, a, R):
    """The rows of X in `end` that a bolt on the line (at, a) presses on, and how far along the line they reach, for an end that is a round face the line can meet twice (a tube): the side nearest to the other end."""
    q = X[end]; t = (q - at) @ np.asarray(a, float); k = off_axis(q, at, a) <= R; o = float(np.median((X[other] - at) @ np.asarray(a, float))); g = np.abs(t - o)
    return (lambda n: (float(t[n].min()), float(t[n].max())))(k & (g <= g[k].min() + R)) if k.any() else None


def hole_words(name, n): return f"The bolt '{name}' could sit in {n} holes of the picked faces. Pick the round wall of its hole in place of one of the flat faces."


def straight(a, c=1 - 1.5e-6): g = int(np.argmax(abs(a))); return np.eye(3)[g] * np.sign(a[g]) if abs(a[g]) > c else a  # the unit vector a, or the global axis it lies next to


def askew(ah, at, flats, d):
    """True when the line from head (ah) to nut (at) leaves a flat face of either end at more than 15 degrees from its normal, and by more than a quarter of the
    diameter: no bolt stands like that. flats: the normals of the ends that are flat. Thin sheets meet the angle by the rounding of the mesh alone."""
    v = np.asarray(ah, float) - at; L = float(np.linalg.norm(v)); return any(abs(v @ n) < 0.966 * L and np.linalg.norm(v - (v @ n) * np.asarray(n)) > 0.25 * d for n in flats)


def flat(P):  # the normal of points that lie in one plane, else None
    s, n = np.linalg.svd(P - P.mean(0), full_matrices=False)[1:]; return n[2] if s[1] > 1e-6 and s[2] < 1e-3 * s[1] else None


def askew_words(name): return f"The bolt '{name}' would stand askew: its head and its nut are not opposite each other. Pick the two flat faces around the same hole, or the round wall of that hole for one of them."


def small_turns(lines, sets, at):
    """The same lines with every *RIGID BODY written as linear equations: u = u_ref + turn x r for each of its nodes. For a step that iterates without
    NLGEOM (contact, yielding, response over time, thermal stress): CalculiX then still turns a rigid body by its true finite angle, but reads the
    strain next to it as linear, which gives a stress of E x angle^2 / 2 in a face that only moves along (150 MPa in steel at 2.2 degrees).
    sets: {name: node ids}, at: {node: xyz}."""
    out = []
    for l in lines:
        m = l.startswith("*RIGID") and re.fullmatch(r"\*RIGID BODY, NSET=([^,]+), REF NODE=(\d+), ROT NODE=(\d+)", l)
        if not m: out.append(l); continue
        R, Q = int(m[2]), int(m[3]); c = np.asarray(at[R], float)
        for n in np.asarray(sets[m[1]]).tolist():
            r = np.asarray(at[n], float) - c
            for j in range(3):
                k, i = (j + 1) % 3, (j + 2) % 3
                t = [(n, j + 1, 1.0), (R, j + 1, -1.0), *[(Q, d + 1, v) for d, v in ((k, -r[i]), (i, r[k])) if v]]
                out += ["*EQUATION", str(len(t)), ", ".join(f"{a}, {d}, {v:.9g}" for a, d, v in t)]
    return out


class Places:  # {node: xyz} of a mesh and the nodes beside it, looked up one by one: a dict of every node took longer than all that is asked of it
    def __init__(self, X, row, extra): self.X, self.row, self.extra = X, row, dict(extra)
    def __getitem__(self, n): return self.extra[n] if n in self.extra else self.X[self.row(n)]


class Conn:
    def __init__(self, used, X, conn, row, bf=None, t=0.0):  # t: thickness of a shell model (conn = tri6, X = its middle surface), 0 for solids
        self.used, self.X, self.conn, self.row, self.t = used, X, conn, row, t
        self.nid = int(used.max()) + 1; self.extra, self.lines, self.sel, self.sets = [], [], [], {}  # extra nodes, model lines, spring element blocks, new NSETs
        self.hot = None  # thermal runs: the nodes with a set temperature (thermal.loads)
        self.notes = []  # messages for the engine log
        self.eqsq = 0  # sum of (terms per equation)^2, for the engine's memory estimate
        self.eqs, self.work = [], None  # reduced earlier equations for the dependent pick: (key of the dependent term, keys, coefficients / pivot), a key is 8 node + dof; and an array with one place per key (reduced)
        from supports import Bodies  # here: supports reads this module
        self.bodies = Bodies(X, used)
        self.blocked, self.dep = set(), set()  # (node, dof) pairs that cannot be the dependent dof of an equation
        self.last = None  # the last answer of turn()
        self.near, self.ecnt = set(), None  # nodes of every element that touches the dependent node of a big equation; elements per node (built on first use)
        self.held, self.gnd = set(), set()  # (node, dof) held by a bc; nodes that are both held and an equation term (their MPC force goes to ground, not into RF)
        self.bc, self.fixed, self.pre, self.rem, self.items, self.ties, self.apart, self.rim, self.eid = [], [], [], {}, [], [], [], set(), len(conn); self.glued = []
        self._crow = self._out = self._at = None  # of all boundary faces, kept from the first use on: the rows of their corners, their outward normals (an assembly with 30 bonds asks for both over 100 times)
        self.Q = None  # (n, 3, 3): the directions of the nodes of a cylindrical support (supports.frames): an equation names those, not x, y, z
        self.hangs = {}  # node a bond moves: the nodes of the master face it hangs on
        if t: self.bel, self.bk, self.bc3, self.bm3 = np.arange(len(conn)), np.zeros(len(conn), int), conn[:, :3], conn[:, 3:]; return  # a shell element is its own face
        if bf is not None:
            self.bel, self.bk, self.bc3 = bf
        else:
            n = len(conn); F = np.concatenate([conn[:, list(f)] for f in FACES])
            ix = arrays.singles(arrays.triples(F, int(F.max(initial=-1)) + 1))  # boundary faces: element, face, corner and midside ids
            self.bel, self.bk, self.bc3 = ix % n, ix // n, F[ix]
        self.bm3 = conn[self.bel[:, None], FMID[self.bk]]

    def new(self, xyz):
        self.extra.append((self.nid, np.asarray(xyz, float))); self.nid += 1; return self.nid - 1

    def block(self, m, dofs=(1, 2, 3)): self.blocked |= {(int(n), d) for n in self.used[m] for d in dofs}

    def corners(self):  # the rows of the 3 corners of every boundary face
        if self._crow is None: self._crow = self.row(self.bc3)
        return self._crow

    def around(self, n):  # the boundary faces that have a corner among the rows n (each row once), and how many of their corners: read from a list per node, because in an assembly a joint has a hundredth of all faces
        if self._at is None: c = self.corners().ravel(); self._at = np.argsort(c, kind="stable") // 3, np.r_[0, np.cumsum(np.bincount(c, minlength=len(self.X)))]
        F, p = self._at; w = p[n + 1] - p[n]; t = np.cumsum(w); return np.unique(F[np.repeat(p[n] - t + w, w) + np.arange(int(t[-1]) if len(t) else 0)], return_counts=True)

    def faces(self, m):  # boundary faces with all 3 corners in the node mask
        n = np.flatnonzero(m)
        if 8 * len(n) > len(m): return np.nonzero(m[self.corners()].all(1))[0]
        f, k = self.around(n); return f[k == 3]

    def normals(self, f):  # (rows of the corners of the boundary faces f, each once; their places in it per face, unit normal of these faces at each)
        n, k = np.unique(self.corners()[f], return_inverse=True); k = k.reshape(-1, 3); a = np.zeros((len(n), 3)); np.add.at(a, k.ravel(), np.repeat(self.fnorm(f), 3, axis=0))
        return n, k, a / np.maximum(np.linalg.norm(a, axis=1), 1e-300)[:, None]

    def area(self, i):
        p = self.X[self.corners()[i]]; return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)

    def surface(self, name, m, s=None):  # element-face *SURFACE of the boundary faces in region mask m (or the face indices s); returns the face indices
        if s is None: s = self.faces(m)
        if not len(s): raise ValueError(f"no boundary element faces in the region for surface {name}")
        self.lines += [f"*SURFACE, NAME={name}, TYPE=ELEMENT"] + [f"{e+1}, S{k+1}" for e, k in zip(self.bel[s], self.bk[s])]
        return s

    def weights(self, m):  # (node ids, weights summing to 1, centroid): consistent tri6 nodal areas (midsides A/3) on boundary faces with >=2 midsides in m (counts partial faces cut by a region boundary, skips perpendicular walls sharing 1 edge), else equal weights
        im = m[self.row(self.bm3)]; s = np.nonzero(im.sum(1) >= 2)[0]; w = {}
        for ms, ok, A in zip(self.bm3[s], im[s], self.area(s)):
            for nd, k in zip(ms, ok):
                if k: nd = int(nd); w[nd] = w.get(nd, 0.0) + A / 3
        if not w and self.t:  # an edge of a shell: consistent weights of its quadratic lines (Simpson: ends 1/6, middle 4/6)
            for e in self.edges(m):
                for nd, f in ((e[0], 1), (e[1], 1), (e[3], 4)): w[nd] = w.get(nd, 0.0) + f * float(np.linalg.norm(np.subtract(*self.X[self.row(e[:2])]))) / 6
        if len(w) < 3: w = {int(n): 1.0 for n in self.used[m]}
        ids = np.array(sorted(w)); wt = np.array([w[i] for i in ids]); wt /= wt.sum()
        return ids, wt, (wt[:, None] * self.X[self.row(ids)]).sum(0)

    def edges(self, m):  # shell elements with a side in the mask m, as (i, j, k, mid ij, mid jk, mid ki) with that side first; a side shared by two elements comes twice
        R = np.concatenate([self.conn[:, [i, j, k, 3 + i, 3 + j, 3 + k]] for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))])
        return R[m[self.row(R[:, [0, 1, 3]])].all(1)]

    def line(self, m, ids, wt):  # a straight shell edge: displacements on it cannot say how it turns about itself. (its direction a, [(node, dof, coef)] of that turn = the slope of the shell across the edge, from the elements along it), None for every other region
        if not self.t: return None
        E = self.edges(m); r = self.X[self.row(ids)]; r = r - (wt[:, None] * r).sum(0); ev, V = np.linalg.eigh((wt[:, None, None] * r[:, :, None] * r[:, None, :]).sum(0))
        if ev[2] <= 1e-12 * self.t ** 2: raise ValueError("a remote load on a shell needs an edge or a face, not a point")
        if self.faces(m).size or not len(E) or ev[:2].sum() > min(self.t ** 2, 0.05 * ev[2]): return None
        a, acc = V[:, 2], {}; p = self.X[self.row(E[:, :3])]; L = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
        for nd, (p0, p1, p2), l in zip(E, p, L / L.sum()):
            n = np.cross(p1 - p0, p2 - p0); n2 = n @ n; n = n / math.sqrt(n2); g = [np.cross(n, q) / math.sqrt(n2) for q in (p2 - p1, p0 - p2, p1 - p0)]  # gradients of the area coordinates
            e = np.cross(n, a); s = np.cross(a, e)  # a turn t about a moves a point at distance x along e by t x s
            for k, G in zip(nd, (g[0], g[1], -g[2], -2 * g[2], 2 * g[2], 2 * g[2])):  # tri6 gradients at the middle of the side
                for j in range(3): acc[(int(k), j + 1)] = acc.get((int(k), j + 1), 0.0) + l * float(G @ e) * float(s[j])
        return a, [(k, j, c) for (k, j), c in acc.items() if abs(c) > 1e-14 / self.t]

    def spread(self, r, f, mo):  # *CLOAD lines of a force and moment at r["at"] on a straight shell edge: the nodal forces of the distributing coupling, and the moment about the edge itself as nodal moments
        a, Xi = r["line"][0], self.X[self.row(r["ids"])]; c = (r["wt"][:, None] * Xi).sum(0); d = Xi - c; f = np.asarray(f, float)
        M = np.asarray(mo, float) + np.cross(r["at"] - c, f); Ma = (M @ a) * a; th = np.linalg.pinv(sum(w * (x @ x * np.eye(3) - np.outer(x, x)) for w, x in zip(r["wt"], d)), rcond=1e-2) @ (M - Ma)
        N = r["wt"][:, None] * np.hstack([f + np.cross(th, d), np.tile(Ma, (len(d), 1))]); tol = 1e-12 * max(np.abs(N).max(), 1e-300)
        return [f"{n}, {j + 1}, {v:.9g}" for n, q in zip(r["ids"], N) for j, v in enumerate(q) if abs(v) > tol]

    def turn(self, ids, wt, line=None):  # (centroid c, rows G): the LS rigid rotation of the region about c is theta_i = sum of G[n, i, j] u_j over its nodes n. The last one is kept: a coupling asks for it once per dof
        if self.last and self.last[0] is ids and self.last[1] is wt and self.last[2] is line: return self.last[3:]
        Xi = self.X[self.row(ids)]; c = (wt[:, None] * Xi).sum(0); r = Xi - c; o = np.zeros(len(r))
        I = (wt[:, None, None] * ((r * r).sum(1)[:, None, None] * np.eye(3) - r[:, :, None] * r[:, None, :])).sum(0); Iv = np.linalg.pinv(I, rcond=1e-2 if line else 1e-9)
        if line: Iv = (np.eye(3) - np.outer(line[0], line[0])) @ Iv
        G = Iv @ np.stack([o, -r[:, 2], r[:, 1], r[:, 2], o, -r[:, 0], -r[:, 1], r[:, 0], o], 1).reshape(-1, 3, 3) * wt[:, None, None]
        self.last = (ids, wt, line, c, G); return c, G

    def terms(self, ids, wt, at, dof, line=None):  # [(node, dof, coef)] of the weighted mean displacement (1-3) or LS rigid rotation about `at` (4-6)
        c, G = self.turn(ids, wt, line); d = np.asarray(at, float) - c  # rotation is taken about the centroid c; the translation of `at` is mean(u) + theta x (at - c), so a force at `at` = force at c + moment (at-c) x F
        if dof <= 3:
            acc = {(n, dof): w for n, w in zip(ids.tolist(), wt.tolist())}
            for k, s in ((dof % 3, float(d[(dof + 1) % 3])), ((dof + 1) % 3, -float(d[dof % 3]))):  # (theta x d)_j = theta_{j+1} d_{j+2} - theta_{j+2} d_{j+1}, 0-based j = dof-1
                if s != 0:
                    for n, j, cf in self.terms(ids, wt, c, k + 4, line): acc[(n, j)] = acc.get((n, j), 0.0) + s * cf
            return [(n, j, cf) for (n, j), cf in acc.items()]
        out = [(n, j, float(line[0][dof - 4]) * c_) for n, j, c_ in line[1] if abs(line[0][dof - 4]) > 1e-12] if line else []
        g = G[:, dof - 4]; n, j = np.nonzero(abs(g) > 1e-12 * np.maximum(abs(G).max((1, 2)), 1e-300)[:, None])
        return out + list(zip(ids[n].tolist(), (j + 1).tolist(), g[n, j].tolist()))

    def local(self, tm):  # the terms [(node, dof, coef)] in x, y, z with those of turned nodes (Q) in the directions of the node
        if self.Q is None or not tm: return list(tm)
        n = np.array([t[0] for t in tm]); on = n <= self.used[-1]; r = np.zeros(len(n), int); r[on] = self.row(n[on]); on &= (self.Q[r] != np.eye(3)).any((1, 2)); out, acc = [t for t, o in zip(tm, on) if not o], {}
        for (k, d, c), q in ((tm[i], self.Q[r[i]]) for i in np.nonzero(on)[0]):
            for j in range(3): acc[(k, j + 1)] = acc.get((k, j + 1), 0.0) + c * float(q[j, d - 1])
        big = max((abs(c) for c in acc.values()), default=0.0); return out + [(k, d, c) for (k, d), c in acc.items() if abs(c) > 1e-12 * big]

    def equation(self, tm, ref=(), label=""):  # tm: terms in x, y, z. ref terms (e.g. a reference node dof) come first and become dependent; else the biggest free term does
        tm = self.local(tm); top = list(ref)
        if not top:
            big = sorted(range(len(tm)), key=lambda i: -abs(tm[i][2])); ok = [tm[i] for i in big if tm[i][:2] not in self.blocked and tm[i][:2] not in self.dep]
            if not ok: raise ValueError(f"no free dependent dof for coupling equation{f' ({label})' if label else ''} (every node already has an SPC or tie/other constraint)")
            # the dependent term must stay non-zero after ccx substitutes the dependent dofs of the earlier equations into this one: pick on the
            # reduced coefficients, not the raw ones (two nodes with the same lever arm cancel exactly, ccx then loops for ever).
            keys, red = self.reduced(tm); got = abs(red[np.searchsorted(keys, [8 * t[0] + t[1] for t in ok])]); raw = np.array([abs(t[2]) for t in ok]); rmax, scale = got.max(), raw.max() if len(ok) == len(tm) else max(abs(t[2]) for t in tm)
            if not rmax > 1e-12 * scale:  # the earlier equations already fix every free term: a dependent term of 0 is a zero pivot in ccx
                if abs(red).max() <= 1e-9 * scale: return  # the same equation again (implied by the earlier ones): nothing to write
                raise ValueError(f"coupling equation{f' ({label})' if label else ''} contradicts the earlier ones on dofs that are already held")
            snd = np.nonzero(got >= np.maximum(1e-3 * raw, 1e-6 * rmax))[0]; snd = snd if len(snd) else np.nonzero(got >= rmax)[0]; pick = ok[snd[0]]
            if len(tm) >= 300:  # big equation: ccx assembly time grows with (dependent dofs in one element)^2 x terms^2, so each big equation gets its own node, in elements no other one uses
                if self.ecnt is None: self.ecnt = np.bincount(self.conn.ravel())
                far = [t for t in (ok[i] for i in snd[raw[snd] >= 0.9 * raw[snd[0]]].tolist()) if t[0] not in self.near]
                if far: pick = min(far, key=lambda t: self.ecnt[t[0]] if t[0] < len(self.ecnt) else 0)  # fewest elements; ties keep the larger coefficient
                self.near |= set(self.conn[np.any(self.conn == pick[0], axis=1)].ravel().tolist())
            top = [pick]; tm.remove(pick)
            pk = 8 * pick[0] + pick[1]; piv = red[np.searchsorted(keys, pk)]; on = (red != 0) & (keys != pk)
            if piv: self.eqs.append((pk, keys[on], red[on] / piv))
        self.dep.add((top[0][0], top[0][1])); tm = top + tm; self.eqsq += len(tm) ** 2  # an n-term equation fills an n x n dense block in the solver matrix
        if self.held: self.gnd |= {n for n, d, _ in tm if (n, d) in self.held}
        four = ", ".join(["%d, %d, %.9g"] * 4) + "\n"; q, r = divmod(len(tm), 4); self.lines += ["*EQUATION", str(len(tm))] + ((four * q + ", ".join(["%d, %d, %.9g"] * r)) % tuple([x for t in tm for x in t])).splitlines()

    def reduced(self, tm):  # (keys in order, coefficients) of an equation once the dependent dofs of the earlier equations are put into it
        k = np.array([8 * t[0] + t[1] for t in tm], np.int64); keys, at = np.unique(k, return_inverse=True); top = 1 + max(int(keys[-1]), max((int(e[1][-1]) for e in self.eqs if len(e[1])), default=0), max((e[0] for e in self.eqs), default=0))
        if self.work is None or len(self.work) < top: self.work = np.zeros(max(top, 8 * (self.nid + 64)))  # only the pages that are written take memory; it is all zeros between two calls
        w = self.work; w[keys] = np.bincount(at.ravel(), np.array([t[2] for t in tm], float)); seen = [keys]
        for dk, ks, cs in self.eqs:
            if f := w[dk]: w[dk] = 0.0; w[ks] -= f * cs; seen.append(ks)
        if len(seen) > 1: keys = np.unique(np.concatenate(seen))
        c = w[keys]; w[keys] = 0.0; return keys, c

    def rest(self, name, m, at):  # the rigid body of a support, made before those of the loads
        if ("support", name) not in self.bodies.of and any((m & b["m"]).any() for b in self.bodies.all): raise ValueError(f"The rigid support {name} touches another rigid support. Pick faces that do not touch, or make one support of both.")
        return self.rigid(name, m, self.weights(m)[2] if at is None else np.array(at, float), "support")

    def rigid(self, name, m, at, what="load"):  # kinematic coupling = rigid body; ref node = translations, rot node = rotations (dofs 1-3 of that node)
        self.block(m, (1, 2, 3)); return self.bodies.add((what, name), name, m, at, self.sets, self.lines, self.new)

    def support(self, name, m, dofs, at, kind):  # bc with coupling: hold the mean (distributing) or rigid (kinematic) dofs 1-6 of a region at zero
        ids, wt, c = self.weights(m); at = c if at is None else np.array(at, float)
        if kind == "kinematic":
            R, Q = self.rest(name, m, at); self.bc += [f"{R if d <= 3 else Q}, {d if d <= 3 else d - 3}, {d if d <= 3 else d - 3}" for d in dofs]; ns = f"RBN_{name}"; self.sets[ns] = np.array([R, Q])
            self.items.append(dict(name=name, type="support", kind=kind, nset=ns, R=R, Q=Q, at=at, ids=self.used[next(b["m"] for b in self.bodies.all if b["Q"] == Q)]))
        else:
            for d in dofs: self.equation(self.terms(ids, wt, at, d), label=f"support {name!r} dof {d}")
            self.sets[f"SUP_{name}"] = ids; self.items.append(dict(name=name, type="support", kind=kind, nset=f"SUP_{name}", ids=ids, at=at, m=m))
        return at

    def remote(self, name, m, at, kind, dofs, body=None):  # body: the nodes a rigid coupling moves (supports.loose), m when None; reference nodes R (translations) and Q (rotations, as dofs 1-3) for remote loads; equations come in finish()
        if name not in self.rem:
            ids, wt, c = self.weights(m); at = c if at is None else np.array(at, float)
            r = dict(m=m, ids=ids, wt=wt, at=at, kind=kind, dofs=set(), line=self.line(m, ids, wt))
            if kind == "kinematic" and r["line"]: raise ValueError(f"remote load {name!r}: a rigid (kinematic) coupling cannot turn a straight shell edge about itself; use coupling distributing")  # CalculiX's rigid body holds only the positions of shell nodes: the turn about their line stays free
            if kind == "kinematic": r["R"], r["Q"] = self.rigid(name, m if body is None else body, at)
            else: r["R"], r["Q"] = self.new(at), self.new(at)
            self.rem[name] = r; self.sets[f"RM_{name}"] = np.array([r["R"], r["Q"]])
            self.items.append(dict(name=name, type="remote", nset=f"RM_{name}", R=r["R"], Q=r["Q"]))
        r = self.rem[name]
        at2 = r["at"] if at is None else np.array(at, float)  # a name reused in a later step must mean the same reference point, region and coupling: the reference nodes are built once per name
        if kind != r["kind"] or not np.allclose(at2, r["at"], atol=1e-6) or not (m == r["m"]).all():
            raise ValueError(f"remote load {name!r} is used again with a different 'at', region or coupling; the reference node is made once per name, so give each position its own load name")
        r["dofs"] |= set(dofs); return r

    def finish(self):  # equations of the distributing remote-load couplings. What they put on held nodes is known (Supports.spread_on), so those nodes do not count as unknown (gnd)
        known = set(self.gnd)
        for name, r in self.rem.items():
            if r["kind"] == "kinematic": continue
            for d in sorted(r["dofs"]):
                self.equation(self.terms(r["ids"], r["wt"], r["at"], d, r["line"]), ref=[((r["R"] if d <= 3 else r["Q"]), d if d <= 3 else d - 3, -1.0)], label=f"remote {name!r} dof {d}")
        self.gnd = known

    def mean_normal(self, s):  # unit area-weighted mean OUTWARD normal of boundary faces s
        v = (self.fnorm(s) * self.area(s)[:, None]).sum(0)
        return v / np.linalg.norm(v)

    def sides(self, ma, mb, name="", ra="a", rb="b"):  # (slave, master) = (finer, coarser) by mean boundary face area
        fa, fb = self.faces(ma), self.faces(mb)
        bad = [f"{k} ({r!r})" if isinstance(r, str) and r != k else k for k, r, f in (("a", ra, fa), ("b", rb, fb)) if not len(f)]
        if bad: raise ValueError(f"{f'connection {name!r}: ' if name else 'connection '}region {', '.join(bad)} has no boundary element faces")
        return (ma, mb) if self.area(fa).mean() <= self.area(fb).mean() else (mb, ma)

    def fnorm(self, f):  # unit OUTWARD normals of boundary faces f
        if self._out is None:
            p = self.X[self.corners()]; pd = self.X[self.row(self.conn[self.bel, np.array(OPP)[self.bk]])]
            v = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); v = np.where(((pd - p[:, 0]) * v).sum(1)[:, None] > 0, -v, v)
            self._out = v / np.maximum(np.linalg.norm(v, axis=1), 1e-300)[:, None]
        return self._out[f]

    def ring(self, fm, cos=0.866):  # fm plus the boundary faces that share a node with it and face within ~30 degrees of the master face there (same body: node ids are disjoint; no wrapping onto a perpendicular wall)
        n, _, a = self.normals(fm); near = self.around(n)[0]; c = self.corners()[near]; k = np.minimum(np.searchsorted(n, c), len(n) - 1)  # only a face with a node of fm can come in
        return np.union1d(fm, near[((n[k] == c) & ((a[k] * self.fnorm(near)[:, None]).sum(2) > cos)).any(1)])

    def sag(self, ids, f):  # how far the straight edges of the boundary faces f lie off the round face they stand for (length * turn / 8): per face of f (ids None), or per node of ids, where only a middle node has any
        n, k, a = self.normals(f); b = np.roll(k, -1, axis=1); x = self.X[n]
        s = np.linalg.norm(x[k] - x[b], axis=2) * np.arccos(np.clip((a[k] * a[b]).sum(2), -1, 1)) / 8
        if ids is None: return s.max(1)
        out = np.zeros(len(self.X)); np.maximum.at(out, self.row(self.bm3[f]).ravel(), s.ravel()); return out[self.row(ids)]

    def off(self, ids, f, way=None):  # distance of node ids[i] to the round tri6 face f[i] itself: the best of 15 points on it, then Gauss-Newton inside the face. way: a direction per node; then it is how far the face lies along it
        p, q = self.X[self.row(ids)], self.X[self.row(np.concatenate([self.bc3[f], self.bm3[f]], axis=1))]
        N = lambda x, e: np.stack([(1 - x - e) * (1 - 2 * x - 2 * e), x * (2 * x - 1), e * (2 * e - 1), 4 * (1 - x - e) * x, 4 * x * e, 4 * e * (1 - x - e)], -1)
        def along(x, e):  # the two tangents of the face at that point
            z, o = 1 - x - e, 0 * x
            return [np.einsum("nk,nkj->nj", np.stack(d, -1), q) for d in ([1 - 4 * z, 4 * x - 1, o, 4 * (z - x), 4 * e, -4 * e], [1 - 4 * z, o, 4 * e - 1, -4 * x, 4 * x, 4 * (z - e)])]
        g = np.array([(a, b) for a in range(5) for b in range(5 - a)]) / 4; D = np.linalg.norm(np.einsum("gk,nkj->ngj", N(g[:, 0], g[:, 1]), q) - p[:, None], axis=2); x, e = g[D.argmin(1)].T; best = D.min(1); to = np.full_like(p, np.nan)
        for _ in range(6):
            r = p - np.einsum("nk,nkj->nj", N(x, e), q); a, b = along(x, e)
            aa, bb, ab, ra, rb = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1), (r * a).sum(1), (r * b).sum(1); det = np.maximum(aa * bb - ab * ab, 1e-300)
            x = np.maximum(x + (bb * ra - ab * rb) / det, 0); e = np.maximum(e + (aa * rb - ab * ra) / det, 0); t = np.maximum(x + e, 1); x, e = x / t, e / t
            r = np.einsum("nk,nkj->nj", N(x, e), q) - p; l = np.linalg.norm(r, axis=1); b = l <= best; best = np.minimum(best, l); to[b] = r[b]
        if way is None: return best
        n = np.cross(*along(x, e))  # along the normal of the face at that very point: a node a little beside its face is not off by the lean of the whole face
        return (to * n).sum(1) * np.sign((n * way).sum(1)) / np.maximum(np.linalg.norm(n, axis=1), 1e-300)

    def pressed(self, ids, fs, fm, on):
        """How far the slave nodes ids are drawn inside the round faces fm[on] they meet (mm), below 0 when they are drawn a gap away from them all the way, 0 when that is no more than the mesh itself is off.
        Only the corner nodes of the slave tell: they lie on the CAD."""
        k = np.isin(ids, self.bc3[fs]); f = fm[on[k]]
        if not k.any(): return 0.0
        v = self.off(ids[k], f, self.fnorm(f)); g = self.sag(None, f); b = np.isfinite(v) & (abs(v) <= 1.5 * g); g = 1e-4 + 2 * g ** 3 / np.maximum(self.area(f) / 0.433, 1e-300)  # a tri6 face lies inside its circle by sag^3 / length^2
        v, g = v[b], g[b]  # a node over the seam of two faces can have been given a face on the far side of the hole
        if not len(v): return 0.0
        return float(np.median(v)) if np.median(v - g) > 0 else float(np.quantile(v, 0.9)) if np.quantile(v + g, 0.9) < 0 else 0.0  # two faces of different radius that touch in a line are apart beside it, not at it

    def cover(self, ids, fm, k=12, last=True):  # last=False: more faces follow, so a node outside its k nearest is not asked of all the others yet. per node of ids: (distance to the master faces fm, projects inside a face, distance to the nearest face vertex, index in fm of the face it projects onto nearest); each tri6 face is 4 linear triangles on its corner and midside nodes
        r = lambda a: self.X[self.row(a)]; c, m = self.bc3[fm], self.bm3[fm]
        A, B, C, AB, BC, AC = r(c[:, 0]), r(c[:, 1]), r(c[:, 2]), r(m[:, 0]), r(m[:, 1]), r(m[:, 2])
        T = np.concatenate([np.stack(t, 1) for t in ((A, AB, AC), (AB, B, BC), (AC, BC, C), (AB, BC, AC))]); v0 = T[:, 0]; e1, e2 = T[:, 1] - v0, T[:, 2] - v0
        n = np.cross(e1, e2); nn = np.linalg.norm(n, axis=1); good = nn > 1e-12; n = n / np.where(good, nn, 1)[:, None]
        d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1); den = np.where(good, d11 * d22 - d12 ** 2, 1.0); cen = T.mean(1)
        def calc(p, near):
            w = p[:, None] - v0[near]; a1, a2 = (w * e1[near]).sum(2), (w * e2[near]).sum(2)
            u, v = (d22[near] * a1 - d12[near] * a2) / den[near], (d11[near] * a2 - d12[near] * a1) / den[near]
            ins = good[near] & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
            dv = np.full(len(p), np.inf)  # distance to the nearest triangle edge (not vertex): a node just past a flush master edge, on a chordal sag, is still on the master
            for a_, b_ in ((0, 1), (1, 2), (2, 0)):
                a, ab = T[near, a_], T[near, b_] - T[near, a_]; t = ((p[:, None] - a) * ab).sum(2) / np.maximum((ab * ab).sum(2), 1e-300)
                dv = np.minimum(dv, np.linalg.norm(p[:, None] - a - t.clip(0, 1)[..., None] * ab, axis=2).min(1))
            h = np.where(ins, np.abs((w * n[near]).sum(2)), np.inf); i = h.argmin(1); o = np.arange(len(p))
            return h[o, i].clip(max=dv), ins.any(1), dv, near[o, i] % len(fm)
        P = r(ids); d, ins, dv, on = np.zeros(len(P)), np.zeros(len(P), bool), np.zeros(len(P)), np.zeros(len(P), int)
        tree = arrays.Near(cen); near_all = tree.first(P, k)  # k nearest triangles per node
        for i in range(0, len(P), 64): d[i:i + 64], ins[i:i + 64], dv[i:i + 64], on[i:i + 64] = calc(P[i:i + 64], near_all[i:i + 64])
        out = np.nonzero(~ins)[0]; on[out] = 0
        if last and len(out) and near_all.shape[1] < len(T):  # a node dropped from a tie must be outside EVERY face, not only the k nearest: calc() against all of them, as products of matrices
            O = cen.mean(0); G1, G2 = (d22[:, None] * e1 - d12[:, None] * e2) / den[:, None], (d11[:, None] * e2 - d12[:, None] * e1) / den[:, None]
            c1, c2, cn = (((v0 - O) * g).sum(1) for g in (G1, G2, n)); R = float(np.linalg.norm(T - cen[:, None], axis=2).max()); step = max(1, (1 << 20) // len(T))
            for i in range(0, len(out), step):
                j = out[i:i + step]; p = P[j] - O; u, v = p @ G1.T - c1, p @ G2.T - c2; a = good & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
                h = np.where(a, np.abs(p @ n.T - cn), np.inf); b = h.argmin(1)
                w, t_ = tree.within(P[j], (dv[j] + R) * (1 + 1e-9))  # no other triangle can have an edge nearer than the nearest known one
                m_ = np.bincount(w, minlength=len(j)); w = P[j][w]; s = np.full(len(t_), np.inf)
                for a_, b_ in ((0, 1), (1, 2), (2, 0)):
                    q = w - T[t_, a_]; ab = T[t_, b_] - T[t_, a_]; s = np.minimum(s, np.linalg.norm(q - ((q * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-300)).clip(0, 1)[:, None] * ab, axis=1))
                dv[j] = np.minimum.reduceat(s, np.cumsum(m_) - m_); d[j] = h[np.arange(len(j)), b].clip(max=dv[j]); ins[j] = a.any(1); on[j] = b % len(fm)
        return d, ins, dv, on

    def touching(self, name, fs, fm, ids, tol, d, ins, on):  # d, ins, on: of cover(ids, fm)
        """The share of the slave area that faces the master within tol. Only what lies over a master face that looks back at it is counted: the rim outside the
        other face, and the far sides of a region that holds a whole body, are no gap. Under HOLDS the bond is refused, over LOOSE left open it is a warning."""
        import assembly  # here: contract, which assembly needs, imports this file
        k = np.searchsorted(ids, self.bm3[fs]); a = np.repeat(self.area(fs) / 3, 3)  # tri6: a pressure on a face goes to its three midside nodes alone
        see = (np.repeat(self.fnorm(fs), 3, axis=0) * self.fnorm(fm)[on[k.ravel()]]).sum(1) < -0.5; d, ins = d[k.ravel()], ins[k.ravel()]
        if self.t: see[:] = True  # a skin has no outside
        shut, open_ = ins & see & (d <= tol), ins & see & (d > tol); A, B = float(a[shut].sum()), float(a[open_].sum())
        if not B: return
        s = A / (A + B); words = lambda: assembly.gap_words(name, float(d[open_].max()), 100 * s)
        if not A: raise ValueError(assembly.gap_words(name, float(d[open_].min())))
        if s < HOLDS: raise ValueError(words())
        if s < 1 - LOOSE: self.apart.append((name, f"The two faces of '{name}' touch on {100 * s:.0f} % of their area only. The rest is up to {d[open_].max():.3g} mm apart and passes no force or heat. To join it, move the part or set 'Gap closed' (tol_mm) to {d[open_].max():.3g} mm"))

    def shared(self, ids, ok, fm, on):
        """The nodes this bond must leave out: where three bodies meet in an edge, a node there is moved by another bond already, or it would hang on itself around the three. The bonds before hold that point to both bodies. The rest goes into self.hangs."""
        fn = np.concatenate([self.bc3[fm], self.bm3[fm]], axis=1)[on]; again, late = set(), []
        for n, f in zip(ids[ok].tolist(), fn[ok].tolist()):
            if n in self.hangs: again.add(n)
            elif any(m in self.hangs for m in f): late.append((n, f))
            else: self.hangs[n] = f
        for n, f in late:  # a ring has to pass through one of these
            todo, seen = list(f), set()
            while todo and n not in seen:
                m = todo.pop()
                if m not in seen: seen.add(m); todo += self.hangs.get(m, ())
            if n in seen: again.add(n)
            else: self.hangs[n] = f
        return again

    def over(self, s, M):
        """The nodes of the faces of s over the faces of M: (faces of s, faces of M, the same with their element ring, nodes, and per node what cover() says of it)."""
        fs = self.faces(s); fm0 = self.faces(M)
        ids = np.unique(np.concatenate([self.bc3[fs].ravel(), self.bm3[fs].ravel()]))  # the nodes ccx ties: all nodes of the slave faces
        fm = self.ring(fm0); d, ins, dv, on = self.cover(ids, fm, last=False)  # master faces + one element ring: at the edge of a region the master surface must not stop at the slave perimeter
        if not ins.all():  # slave nodes still uncovered: one more ring. A node over a face keeps it unless one of the new faces is as near
            was, fm = fm, self.ring(fm); on = np.searchsorted(fm, was[on]); T = self.X[self.row(self.bc3[np.setdiff1d(fm, was)])]; k = ~ins
            if len(T): c = T.mean(1); p = self.X[self.row(ids)]; k |= np.linalg.norm(p - c[arrays.Near(c).first(p)[:, 0]], axis=1) <= d + 1.1 * np.linalg.norm(T - c[:, None], axis=2).max()
            k = np.flatnonzero(k); d[k], ins[k], dv[k], on[k] = self.cover(ids[k], fm)
        return fs, fm0, fm, ids, d, ins, dv, on

    def share(self, o, tol):  # the share of the smaller of the two faces that whole slave faces cover, for the answer o of over()
        fs, fm0, _, ids, d, ins = o[:6]; ok = ins & (d <= max(tol, 0.05 * float(np.sqrt(2 * self.area(fm0).mean() / 0.866)))); A = self.area(fs)
        return float(A[ok[np.searchsorted(ids, np.concatenate([self.bc3[fs], self.bm3[fs]], axis=1))].all(1)].sum() / min(A.sum(), self.area(fm0).sum()))

    def narrow(self, s, M):
        """For a contact: the share of the flat face M that whole faces of the finer flat side s cover, when the coarser side covers more of it than that and it is under HALF, else None. Then s is no good slave: the force stands on
        the one row of its nodes that lies under the narrow face and turns about it like a hinge (the 2 mm edge of a plate on 3 mm elements: the tip 6 to 9 % too far, or no result). How far the faces are apart does not
        count, a contact may close later. Round faces keep the finer side: they touch in a patch that only small elements see."""
        if not all((self.fnorm(f) @ self.mean_normal(f) > 0.999).all() for f in (self.faces(s), self.faces(M))): return None
        def whole(a, b):
            fs, fm, _, ids, _, ins = self.over(a, b)[:6]; A = self.area(fs); k = ins[np.searchsorted(ids, np.concatenate([self.bc3[fs], self.bm3[fs]], axis=1))]
            return float(A[k.all(1)].sum() / max(min(A.sum(), self.area(fm).sum(), A[k.any(1)].sum()), 1e-300))  # of the smaller face, or of the faces that lie over the other at all: two plates that overlap a little are not narrow
        return was if (was := whole(s, M)) < HALF and whole(M, s) > was else None

    def tie(self, name, ma, mb, tol, ra="a", rb="b", ba=None, bb=None):  # ba, bb: the names of the bodies
        s, M = self.sides(ma, mb, name, ra, rb); hs, hM = (0, 0) if self.hot is None else (self.hot[s].mean(), self.hot[M].mean())
        if hs > hM: s, M = M, s  # a slave node with a set temperature leaves the tie, and no heat would pass there
        o = self.over(s, M)
        if hs == hM and (was := self.share(o, tol)) < HALF:  # a narrow face (the edge of a sheet) on a wide one with smaller elements: only the few slave nodes that happen to lie over it would hold it, and one row of them is a hinge. All nodes of the narrow face do
            if self.share(p := self.over(M, s), tol) > was: s, M, o = M, s, p; self.notes.append(f"bonded tie {name!r}: the coarser side is the slave, because the finer one covers only {100 * was:.0f} % of the smaller face with whole elements")
        fs, fm0, fm, ids, d, ins, dv, on = o
        h = float(np.sqrt(2 * self.area(fm0).mean() / 0.866)); cap = 0.05 * h; ok = ins & (d <= cap); need = float(d[ok].max()) if ok.any() else 0.0  # curved interface meshed with chordal faces: coincident slave nodes sit up to the face sag off the master
        if need > tol: self.notes.append(f"bonded tie {name!r}: tol_mm raised {tol:g} -> {min(cap, 1.5 * need):.3g} (slave nodes sit up to {need:.3g} mm off the master faces: chordal faces of a curved interface, or nodes at the edge of the master region)"); tol = min(cap, 1.5 * need)
        w = np.maximum(d, self.off(ids, fm[on]))  # to the round face itself it can be more than to its 4 flat triangles, and the node has to be found either way
        far = ins & (w > tol) & (d <= self.sag(ids, fs) + self.sag(None, fm)[on]) & (w <= 3 * cap)  # single points of a joint that touches, no farther off than their own straight edge and the master's explain: one left loose in a screw hole moved the stress there by 5 % of the highest
        if far.any() and (d[ins] <= tol).mean() >= 1 - LOOSE: self.notes.append(f"bonded tie {name!r}: tol_mm raised {tol:g} -> {1.05 * w[far].max():.3g} for {int(far.sum())} point(s) on straight element edges of a round face"); tol = 1.05 * float(w[far].max())
        self.touching(name, fs, fm, ids, tol, d, ins, on)
        out = ~ins & (dv > tol)  # beyond the master body's surface: they touch nothing (a node that projects inside a face but is farther than tol stays, so ccx still warns about a real gap)
        keep = ids[~out]; self.rim |= {int(n) for n in ids[~ins & ~out]}
        if not len(keep): raise ValueError(f"The two faces of '{name}' ({ra!r} and {rb!r}) do not touch. Pick two faces that lie on each other, or move the part")
        again = self.shared(ids, ~out, fm, on); out |= np.isin(ids, list(again)); keep = ids[~out]
        if not len(keep): raise ValueError(f"The faces of '{name}' are joined already, by {' and '.join(repr(t[0]) for t in self.ties if t[1] & again)}. Take one of these connections out")
        sn = {int(n) for n in keep}
        self.surface(f"{name}_M", M, fm)
        if out.any(): self.lines += [f"*SURFACE, NAME={name}_S, TYPE=NODE"] + [str(int(n)) for n in keep]
        else: self.surface(f"{name}_S", s)
        self.notes.append(f"bonded tie {name!r}: master surface extended by {len(fm) - len(fm0)} face(s) (one element ring), {int(out.sum())} of {len(ids)} slave node(s) left out as outside the master footprint" + (f" or held through other bonds already ({len(again)}, where three bodies meet)" if again else ""))
        self.blocked |= {(int(n), d_) for n in keep for d_ in (1, 2, 3)}
        self.ties.append((name, sn, tol)); in_ = np.isin(self.bm3[fs], keep).all(1); self.glued.append((name, fs[in_] if in_.any() else fs)); sw = s is not ma
        self.sets[f"TS_{name}"] = keep; self.items.append(dict(name=name, type="bonded", nset=f"TS_{name}", ids=keep, at=self.weights(np.isin(self.used, keep))[2], on=bb if sw else ba, by=ba if sw else bb))  # the slave nodes: what holds each of them is the force of the joint
        self.lines += [f"*TIE, NAME={name}, POSITION TOLERANCE={tol:g}, ADJUST=NO", f"{name}_S, {name}_M"]

    def bond_forces(self, steps, S):
        """{bond: {step: {"pull_N", "press_N", "through_N"}}} from the stress in its faces. Pull and press are added up on their own: a bent joint opens on
        one side although its whole force is zero. S: per step the stress of every node (sxx syy szz sxy syz szx)."""
        out = {}
        for name, fs in self.glued:
            n, w, k = self.fnorm(fs)[:, None], (self.area(fs) / 3)[:, None], self.row(self.bm3[fs]); o = out[name] = {}  # tri6: the three midsides carry the whole face
            for st, s in zip(steps, S):
                s = np.asarray(s)[k]; t = np.stack([(s[..., i] * n).sum(-1) for i in ([0, 3, 5], [3, 1, 4], [5, 4, 2])], -1); p = (t * n).sum(-1)
                o[st] = {"pull_N": float((p.clip(0) * w).sum()), "press_N": float((-p.clip(None, 0) * w).sum()), "through_N": float((np.linalg.norm(t, axis=-1) * w).sum())}
        return out

    def contact(self, name, ma, mb, K, mu, lam, ba=None, bb=None, ra="a", rb="b", adjust=True, cond=None, an="static"):  # cond: W/(m2 K) through the faces in touch; an: the analysis (thermal = a model without stiffness)
        s, M = self.sides(ma, mb, name, ra, rb)
        if (was := self.narrow(s, M)) is not None: s, M = M, s; self.notes.append(f"contact {name!r}: the coarser side is the slave, because the finer one covers only {100 * was:.0f} % of the narrow face with whole elements")
        sw = s is not ma; fs = self.surface(f"{name}_S", s); self.surface(f"{name}_M", M)
        fm = self.faces(M); adj = ""
        if adjust:  # CAD-coincident curved faces (a pin in a same-radius seat): tet10 facets leave gaps and overlaps of the chordal sag, which ccx takes as real clearance or as an interference fit, so the load path changes with the mesh (loop-18). Start those nodes exactly in touch.
            r = lambda a: self.X[self.row(a)]; c, m = self.bc3[fm], self.bm3[fm]
            sag = np.max([np.linalg.norm(r(m[:, k]) - 0.5 * (r(c[:, i]) + r(c[:, j])), axis=1) for k, (i, j) in enumerate(((0, 1), (1, 2), (0, 2)))], axis=0)  # per master face: midside node off its chord: 0 on a flat master, so flat faces and their designed gaps are never touched
            ids = np.unique(np.concatenate([self.bc3[fs].ravel(), self.bm3[fs].ravel()])); d, ins, _, on = self.cover(ids, fm)
            T = np.minimum(0.3 * sag, 0.05 * np.sqrt(2 * self.area(fm) / 0.866))[on]; near = ins & (d <= T) & (T > 1e-9)  # each node against the sag and size of the one face it meets (the 4-triangle face form is off by about sag/4): coarse faces elsewhere on the region say nothing about the gap here, so a ball on a plate keeps its opening gap. A designed clearance below it is closed too, "adjust": false keeps it
            p = self.pressed(ids[near], fs, fm, on[near]) if near.any() else 0.0
            if p < -1e-3: self.apart.append((name, f"The gap of {-p:.2g} mm between the two round faces of '{name}' is too small for this element size, so they start in touch. Deflection and stress there can be too small or too large. Smaller elements at these faces keep the gap"))
            if p > 0:
                self.notes.append(f"contact {name!r}: the two round faces are drawn {p:.3g} mm into each other, so they start as drawn, as a press fit"); near[:] = False  # closed up, a press fit of 0.02 mm on 20 mm gave 1 MPa at 4 mm elements where it gives 400
            if near.any() and d[near].max() > 1e-6:
                self.sets[f"CA_{name}"] = ids[near]; adj = f", ADJUST=CA_{name}"
                self.notes.append(f"contact {name!r}: {int(near.sum())} of {len(ids)} slave node(s) moved onto the master faces at the start (up to {d[near].max():.3g} mm, threshold up to {T[near].max():.3g} mm = mesh faceting of a curved interface); set \"adjust\": false to keep a designed clearance or interference smaller than that")
        # the second number is the tension across a wide gap (MPa): ccx takes it from E when it is left out and stops when no material has one; with heat alone nothing moves, so its size has no effect
        self.lines += [f"*SURFACE INTERACTION, NAME=SI_{name}", "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR", f6(K) + (", 1" if an == "thermal" else "")] + ([ "*FRICTION", f"{mu:g}, {f6(lam)}"] if mu else []) + (["*GAP CONDUCTANCE", f"{cond * 1e-3:.9g}"] if cond else []) + \
                      [f"*CONTACT PAIR, INTERACTION=SI_{name}, TYPE={'SURFACE' if an == 'thermal_stress' else 'NODE'} TO SURFACE{adj}", f"{name}_S, {name}_M"]  # thermal_stress: bodies grow past each other, and with node-to-surface the edge row of flush faces then drops out (5 % less heat through a 10 mm joint). Else node-to-surface: ~50x fewer contact elements than surface-to-surface, 30% faster on the coupler, stresses above 250 MPa within 0.2%
        it = dict(name=name, type="contact", surf=f"{name}_S", n_out=self.mean_normal(fs), fs=fs, fm=fm, mu=mu, K=K)
        it["mids"], it["wn"] = self.bm3[fs], self.fnorm(fs) * (self.area(fs) / 3)[:, None]  # per slave face: its 3 midside nodes and outward normal x A/3 (consistent tri6 nodal area), to weight the normal by the contact pressure of CSTR
        it["A"], it["ef"] = self.area(fs), list(zip((self.bel[fs] + 1).tolist(), (self.bk[fs] + 1).tolist()))  # per slave face, for patches() and pressures()
        it["corners"] = self.bc3[fs]  # beside `mids`, for the picture of the contact pressure (views.contact_pressure)
        it["at"] = it["A"] @ self.X[self.row(it["mids"])].mean(1) / it["A"].sum()  # the middle of the slave faces: the point the moment refers to
        if ba is not None and bb is not None: it.update(sb=bb if sw else ba, mb=ba if sw else bb)
        self.items.append(it)

    def stands(self, m):
        """(0, the normal) of a flat seat, (1, the axis) of a round wall, else None: the direction of a bolt that holds on to the region m. Next to a global axis it is that axis: the
        straight faces on a round wall lean by up to a degree or so."""
        if self.t or not len(f := self.faces(m)): return None
        n = self.fnorm(f); w = self.area(f); s, v = np.linalg.eigh((n * w[:, None]).T @ n / w.sum())
        k = 0 if s[2] > 1 - 1e-6 else 1 if s[0] < 2e-3 and s[1] > 0.1 else None
        if k is None: return None
        return k, straight(v[:, 2 - 2 * k], *([0.9994] if k else []))

    def bolt(self, name, mh, mt, d, E, P, bh=None, bt=None, hole=None):  # hole: (a point on the axis, the axis) of the hole a seated bolt goes through; axial spring head-ref H to thread-ref T; preload by an extra node p: C = H + a u_p, force P on p in step `preload`
        ih, wh, ah = self.weights(mh); it, wt, at = self.weights(mt); eh, et = ah, at
        if hole: q, u = (np.asarray(x, float) for x in hole); u = own = straight(u / np.linalg.norm(u)); eh, et = (q + ((x - q) @ u) * u for x in (ah, at))  # large elements on a narrow ring put its middle beside the hole (1.7 mm at a hole of 3.65 mm), so a short bolt looked askew: it stands on the axis of its hole, and only a seat that is not square to that axis is askew
        if not self.t and askew(eh, et, [n for i in (ih, it) if len(i) > 3 and (n := flat(self.X[self.row(i)])) is not None], d): raise ValueError(askew_words(name))
        dv = eh - et
        if np.linalg.norm(dv) < 1e-3 * d: raise ValueError(f"The bolt '{name}' has its head and nut on the same place. Pick one face for the head and another for the nut.")
        a = dv / np.linalg.norm(dv)
        for u in [n * (np.sign(n @ a) or 1.0) for n in ([own] if hole else [])] + [n * (np.sign(n @ a) or 1.0) for _, n in sorted(filter(None, map(self.stands, (mh, mt))), key=lambda q: q[0])] + [np.eye(3)[np.argmax(abs(dv))] * np.sign(dv[np.argmax(abs(dv))])]:
            if a @ u > 0.966: a = u; break  # the middles of the seats on an uneven mesh can sit off the axis of the bolt by a fraction of a mm: within 15 degrees the bolt stands along its hole, square on its flat seat or along the wall it holds on to, else along a global axis
        L = float(dv @ a); at = ah - a * L; k = E * math.pi / 4 * (0.9 * d) ** 2 / L  # stress area of a thread with d_mm major diameter; the reference nodes only locate the spring line, so T is put straight below H
        H, T, C, p = self.new(ah), self.new(at), self.new(ah), self.new(ah)
        known, held = set(self.gnd), []  # held: what 1 N of bolt tension puts straight into the ground at the held nodes under its head or nut
        for dof in (1, 2, 3):
            for ref, sg, tm in ((H, 1.0, self.terms(ih, wh, ah, dof)), (T, -1.0, self.terms(it, wt, at, dof))):
                self.equation(tm, ref=[(ref, dof, -1.0)]); held += [(n, k + 1, sg * c * float(a[dof - 1]) * q) for n, d_, c in self.local(tm) if (n, d_) in self.held and abs(a[dof - 1]) > 1e-12 for k, q in enumerate(np.eye(3)[d_ - 1] if self.Q is None else self.Q[self.row(n)][d_ - 1]) if q]
            self.equation([], ref=[(C, dof, 1.0), (H, dof, -1.0)] + ([(p, 1, -float(a[dof - 1]))] if abs(a[dof - 1]) > 1e-12 else []))
        self.eid += 1; self.sel.append(("SPRINGA", name, [(self.eid, C, T)])); self.lines += [f"*SPRING, ELSET={name}", f6(k)]
        self.sets[f"BN_{name}"] = np.array([C, T]); self.fixed.append(p); self.pre.append(f"{p}, 1, {P:g}")
        self.items.append(dict(name=name, type="bolt", C=C, T=T, a=a, nset=f"BN_{name}", ground=held, at=ah, on=bh, by=bt)); self.gnd = known  # bolt_ground counts these

    def bolt_ground(self, rf, res, step):
        """rf ({node: force} of the held nodes, as CalculiX prints it) with the bolt forces that go straight into the ground at held nodes:
        CalculiX leaves the force of an equation out of what it prints."""
        out = {n: np.array(v, float) for n, v in rf.items()}
        for it in self.items:
            if it["type"] == "bolt" and it["ground"] and (r := res.get(it["name"], {}).get(step)):
                for n, d, c in it["ground"]:
                    if n in out: out[n][d - 1] += c * r["axial_N"]
        return out

    def fixed_axes(self):  # for a step that iterates without NLGEOM: SPRINGA takes its stretch from the true positions, so a bolt that only turns with its joint would stretch by L x angle^2 / 2 (3 kN in an M5 at 2.7 degrees); SPRING2 keeps the direction and is linear, like the strains
        for it in self.items:
            if it["type"] != "bolt": continue
            nm, a = it["name"], np.asarray(it["a"], float); i = next(i for i, x in enumerate(self.sel) if x[:2] == ("SPRINGA", nm)); self.sel[i] = ("SPRING2", nm, self.sel[i][2]); j = self.lines.index(f"*SPRING, ELSET={nm}"); g = int(np.argmax(abs(a)))
            if abs(a[g]) > 1 - 1e-12: self.lines[j:j + 1] = [f"*SPRING, ELSET={nm}", f"{g + 1}, {g + 1}"]; continue
            b = np.cross(a, np.eye(3)[np.argmin(abs(a))]); self.lines[j:j + 1] = [f"*ORIENTATION, NAME=AX_{nm}", ", ".join(f6(v) for v in (*a, *b)), f"*SPRING, ELSET={nm}, ORIENTATION=AX_{nm}", "1, 1"]

    def pin(self, name, ma, mb, dofs, k, ba=None, bb=None):  # tie global translations `dofs` of the two regions: by equation (rigid pin) or springs of k N/mm (bushing)
        ia, wa, ca = self.weights(ma); ib, wb, cb = self.weights(mb); m = (ca + cb) / 2  # both sides act at one point: forces at two offset centroids (coarse or offset regions) would make a couple the tie never carries
        if k is None:
            for d in dofs: self.equation(self.terms(ia, wa, m, d) + [(n, d_, -c) for n, d_, c in self.terms(ib, wb, m, d)], label=f"pin {name!r} dof {d}")
            self.sets[f"PN_{name}"] = ia; self.items.append(dict(name=name, type="pin", kind="eq", nset=f"PN_{name}", ids=ia, m=ma, far=ib, at=m, on=ba, by=bb))
        else:
            A, B = self.new(m), self.new(m)
            for d in dofs:
                self.equation(self.terms(ia, wa, m, d), ref=[(A, d, -1.0)]); self.equation(self.terms(ib, wb, m, d), ref=[(B, d, -1.0)])
                self.eid += 1; self.sel.append(("SPRING2", f"{name}_{d}", [(self.eid, A, B)])); self.lines += [f"*SPRING, ELSET={name}_{d}", f"{d}, {d}", f6(k)]
            self.bc += [f"{n}, {d}, {d}" for n in (A, B) for d in (1, 2, 3) if d not in dofs]  # CalculiX gives a spring's nodes all three directions: one that nothing holds is an empty row, and in a run with contact its stock solver stops there without a word
            self.sets[f"PN_{name}"] = np.array([A]); self.items.append(dict(name=name, type="pin", kind="spring", nset=f"PN_{name}", at=m, on=ba, by=bb))

    def print_sets(self, typ=("bolt", "pin", "support", "bonded")):  # NODE PRINT sets a result needs: RF of bolts, pins, supports, bonded faces; U (typ=("remote",)) of the reference nodes of remote loads
        return list(dict.fromkeys(it["nset"] for it in self.items if it["type"] in typ))


def read_dat(p):  # {("forces"|"displacements", SET): [(time, {node: [values]})], ("section", SURFACE): [(time, [numeric lines])]}
    out, cur, by_face = {}, None, False
    for l in open(p, encoding="utf-8"):
        m = re.match(r"\s*(forces|displacements) \(.*\) for set (\S+) and time\s+(\S+)", l)
        if m: cur = {}; out.setdefault((m.group(1), m.group(2).upper()), []).append((float(m.group(3)), cur)); continue
        m = re.match(r"\s*total force \(fx,fy,fz\) for set (\S+) and time\s+(\S+)", l)  # NODE PRINT, TOTALS=ONLY
        if m: cur = []; out.setdefault(("total", m.group(1).upper()), []).append((float(m.group(2)), cur)); continue
        m = re.match(r"\s*contact stress \(.*\) for all contact elements and time\s+(\S+)", l)  # *CONTACT PRINT, CSTR: one row per slave node: node, pressure, 2 tangential stresses
        if m: cur = {}; by_face = "element+face" in l; out.setdefault(("cstr", ""), []).append((float(m.group(1)), cur)); continue  # surface-to-surface pairs: one row per integration point: element, face, pressure, ...
        m = re.match(r"\s*statistics for surface set (\S+) and time\s+(\S+)", l)  # *SECTION PRINT: force lines in the order total force + moment, centre + mean normal, moment about centre, area + normal + shear + ...
        if m: cur = []; out.setdefault(("section", m.group(1).upper()), []).append((float(m.group(2)), cur)); continue
        x = l.split()
        if not x: continue
        if isinstance(cur, list):
            try: cur.append([float(v) for v in x]); continue
            except ValueError:
                if l.strip().startswith(("total surface force", "center of gravity", "moment about the center", "area, normal force")): continue  # sub-headers of a section block
        if not x[0].isdigit(): cur = None; continue
        if isinstance(cur, dict) and by_face and len(x) == 5: cur.setdefault((int(x[0]), int(x[1])), []).append(float(x[2])); continue
        if isinstance(cur, dict): cur[int(x[0])] = [float(v) for v in x[1:]]
    return out


BY_NODES, BY_FACES = "TYPE=NODE TO SURFACE", "TYPE=SURFACE TO SURFACE"


def face_contact(d):
    """The second try of a contact run that stopped: the deck in folder d with surface-to-surface contact, same stiffness and friction.
    CalculiX freezes the open and closed nodes of node-to-surface contact after 8 iterations, so a joint that peels open row by row
    never settles; surface-to-surface follows the opening. Its increments start larger, and it may cut them further than the first try.
    False when the deck has nothing to change."""
    import nonlinear  # here: nonlinear.py imports this file
    p = os.path.join(d, "job.inp"); t = open(p, encoding="utf-8").read()
    if BY_NODES not in t: return False
    open(p, "w", encoding="utf-8").write(t.replace(BY_NODES, BY_FACES).replace(nonlinear.FIRST_TRY, nonlinear.SECOND_TRY)); return True


def moving_contact(cx, U):
    """In words, which contact opened or closed most in the last state of a run that stopped (U: displacement per row of cx.X), or ''."""
    best, X = (0.0, ""), cx.X
    for it in cx.items:
        if it["type"] != "contact": continue
        s = cx.row(it["mids"].ravel()); m = cx.row(np.unique(cx.bm3[it["fm"]])); n = np.repeat(it["wn"], 3, 0); w = np.linalg.norm(n, axis=1); n = n / w[:, None]
        k = np.concatenate([((X[q][:, None] - X[m][None]) ** 2).sum(2).argmin(1) for q in np.array_split(s, len(s) // 500 + 1)])
        g = ((U[m[k]] - U[s]) * n).sum(1); top = float(abs(g).max())  # + = the faces move apart
        if top > best[0]:
            far = g > 0.01 * top
            best = (top, f"contact {it['name']} was opening ({100 * w[far].sum() / w.sum():.0f}% of its area apart, by up to {g.max():.2g} mm)" if g.max() >= top else f"contact {it['name']} was closing (by up to {top:.2g} mm)")
    return best[1]


def thick(cx, m, body):  # how thick a body (its rows from, to) is under the contact face m: the middle one of nine places, 1e9 when nothing is behind them. A 1 mm shim meshed with 5 mm elements needs the contact stiffness of 1 mm: with that of 5 mm five of them sank 7 % too far
    import edges
    f = cx.faces(m); f = f[np.linspace(0, len(f) - 1, min(len(f), 9)).astype(int)]
    t = [x for x in (edges._through(cx, body, p, n) for p, n in zip(cx.X[cx.row(cx.bc3[f])].mean(1), cx.fnorm(f))) if x]; return float(f"{np.median(t):.3g}") if t else 1e9  # 3 digits: the same number from a coarse and a fine mesh


def press_of(cx, dat, it, k):  # the contact pressures of this pair in step k, None without. One shaft face can touch two bushes, and CalculiX prints one table for all pairs: there a node counts for the pair whose other face is nearest
    s = (it.get("surf") or "").upper()
    for key in (s, "".join(s.split()), ""):
        if b := [d for t, d in dat.get(("cstr", key), []) if k - 1 < t <= k + 1e-9]:
            if not key and not isinstance(next(iter(b[-1]), 0), tuple):
                if "theirs" not in it:  # its slave nodes that belong to another pair
                    ids = np.unique(it["mids"]); far = np.zeros(len(ids), bool); gap = lambda o, n: (lambda M, p: np.linalg.norm(M[arrays.Near(M).first(p)[:, 0]] - p, axis=1))(cx.X[cx.row(np.unique(cx.bm3[o["fm"]]))], cx.X[cx.row(n)])
                    for o in cx.items:
                        if o["type"] == "contact" and o is not it and len(c := np.intersect1d(ids, o["mids"])): far[np.searchsorted(ids, c)] |= gap(o, c) < gap(it, c)
                    it["theirs"] = set(ids[far].tolist())
                return {n: v for n, v in b[-1].items() if n not in it["theirs"]} if it["theirs"] else b[-1]
            return b[-1]


def for_calculix(deck):  # the friction springs of a deck that CalculiX solves: STICK_CCX instead of STICK
    t = open(deck, encoding="utf-8").read(); mark = "** friction springs for CalculiX\n"
    if "*FRICTION\n" not in t or mark in t: return
    oskit.write(deck, re.sub(r"\*FRICTION\n([^,\n]+), *([^,\n]+)", lambda m: f"{mark}*FRICTION\n{m[1]}, {f6(float(m[2]) * STICK_CCX / STICK)}", t))


def creep(cx, dat, steps, res, umax, an):  # notes to the user, for CalculiX only: contacts that friction holds and whose faces still move on their soft springs, by shear stress / spring. umax: the largest movement
    out = []
    for it in cx.items:
        if it["type"] != "contact" or not it.get("mu"): continue
        far, on = 0.0, False
        for k, sn in enumerate(steps, 1):
            r = (res.get(it["name"]) or {}).get(sn) or {}; N, T = r.get("normal_N") or 0.0, r.get("shear_N") or 0.0
            if N <= 0 or T > 0.95 * it["mu"] * N or not (b := press_of(cx, dat, it, k)): continue  # open, or it slides
            p = pressures(it, b)
            if p.max() > 0: on = True; far = max(far, T / (it["A"][(p > 0.05 * p.max()).any(1)].sum() * STICK_CCX * it["K"]))
        if not on: continue
        if an not in ("static", "thermal_stress", "transient"):
            out.append(f"Friction holds the faces of '{it['name']}', but here they can move a little on each other, so {'the buckling load' if an == 'buckle' else 'the natural frequency of a mode that rubs them'} can come out too low. Smaller elements reduce it" + ("" if an == "buckle" else ": in tests it was up to 10 % with elements as large as the part is thick"))
        elif umax and far > 0.01 * umax:
            out.append(f"Friction holds '{it['name']}', but here its faces still move about {far:.2g} mm on each other, so the sideways deflection is too large: 2 to 27 % in tests. Smaller elements reduce it")
    return out


def pressures(it, cs):  # contact pressure at the 3 midside nodes of every slave face. Surface-to-surface pairs print it at the 7 points of each piece of a face, only where it touches: the mean goes to all three, or to two of them when part of the face is open
    if not any(isinstance(k, tuple) for k in cs): return np.maximum([[cs.get(int(n), [0.0])[0] for n in r] for r in it["mids"]], 0)
    v = [cs.get(k, []) for k in it["ef"]]; m = [max(float(np.mean(p)), 0) if p else 0.0 for p in v]
    return np.array([[a, a, a] if len(p) % 7 == 0 else [1.5 * a, 1.5 * a, 0.0] for p, a in zip(v, m)])


def eff_normal(it, cs):  # unit outward slave normal weighted by where the contact pressure is (sum over slave faces of p_mid A/3 n_face), None without pressures; the whole-surface mean normal changes with how much of a curved surface is meshed
    if not cs: return None
    v = (it["wn"] * pressures(it, cs).sum(1)[:, None]).sum(0); nv = np.linalg.norm(v)  # ponytail: corner nodes carry no weight (consistent tri6 areas)
    return v / nv if nv > 0 else None


def patches(cx, dat, steps):  # per contact pair, how well the slave mesh resolves the area that carries pressure: ratio = area of the slave faces with all 3 midside nodes in contact / area of those with any. Near 1 = many elements across the patch; near 0 = one or two rows of nodes, where the mesh sets the direction of the contact force (loop-18 stop pin: 5.5 kN coarse, 8.3 kN fine). Worst step among those with >= 10% of the pair's largest force; box = bounds of the midside nodes in contact in the steps under 0.5 (else the worst step), h = edge length of the faces there
    out = []
    for it in cx.items:
        if it["type"] != "contact": continue
        st = []
        for k, sn in enumerate(steps, 1):
            b = press_of(cx, dat, it, k)
            p = pressures(it, b) if b else np.zeros((0, 3))  # ponytail: midside nodes only, like eff_normal (corner nodes of a tri6 carry no consistent area)
            if p.size and p.max() > 0: a = p > 0.05 * p.max(); st.append((float((p.sum(1) * it["A"]).sum()), sn, a))
        st = [(float(it["A"][a.all(1)].sum() / it["A"][a.any(1)].sum()), sn, a) for f, sn, a in st if f >= 0.1 * max(s[0] for s in st)]
        if not st: continue
        r, sn, a = min(st, key=lambda s: s[0]); a = np.any([a_ for q, _, a_ in st if q < 0.5] or [a], axis=0)
        pts = cx.X[cx.row(it["mids"][a])]; h = float(np.sqrt(2 * it["A"][a.any(1)].mean() / 0.866)); lo, hi = pts.min(0), pts.max(0)
        out.append({"name": it["name"], "ratio": r, "step": sn, "h": h, "box": [[float(v) for v in lo], [float(v) for v in hi]], "points": int(((cx.X >= lo - h) & (cx.X <= hi + h)).all(1).sum())})  # points: the mesh points in that box and one edge around it, which engine.contact_boxes makes finer
    return out


def split(F, n, mu):  # (normal_N compression positive, shear_N) of the net contact force F against unit outward normal n; frictionless contact carries no shear, so all of |F| is normal
    Fn = float(F @ n); return (-math.copysign(float(np.linalg.norm(F)), Fn), 0.0) if not mu else (-Fn, float(np.linalg.norm(F - Fn * n)))


def shared(cts, est, tot):
    """The contact forces of bodies that hang on more than one contact. est {contact: the force on its slave body from the printed surface
    stress, several % off}, tot {body: the sum of the contact forces on it, exact}: est with the smallest change, as a share of each force,
    that gives every body its sum."""
    cts = [it for it in cts if it["name"] in est]; F = np.array([est[it["name"]] for it in cts], float); w = np.sqrt(np.linalg.norm(F, axis=1))
    A = np.array([[(b == it["sb"]) - (b == it["mb"]) for it in cts] for b in tot], float)
    return dict(zip([it["name"] for it in cts], F + w[:, None] * (np.linalg.pinv(A * w) @ (np.array(list(tot.values()), float) - A @ F))))


def joint(F, M, at, on=None, by=None):  # the record every joint has: the force and the moment about the point `at` that the body `on` gets from the body `by`, which gets the opposite
    v = lambda x: [float(a) for a in x]
    return {"force": v(F), **({"moment": v(M)} if M is not None else {}), **({"on_body": on} if on else {}), **({"from_body": by} if by else {}), "at": [round(float(a), 4) + 0.0 for a in at]}


def text_lines(cn, most=24):  # the lines of the MCP reply
    rows = [(nm, sn, r) for nm, ss in (cn or {}).items() for sn, r in ss.items() if "force" in r and "at" in r and r.get("on_body")]; v = lambda x: ", ".join(f"{a:.5g}" for a in x)
    return [f"joint {nm}, {sn}: force [{v(r['force'])}] N" + (f", moment [{v(r['moment'])}] N mm about [{v(r['at'])}]" if "moment" in r else "") + f" on {r['on_body']}" + (f" from {r['from_body']}" if r.get("from_body") else "") for nm, sn, r in rows[:most]] + ([f"... {len(rows) - most} more in results.json levels.fine.connections"] if len(rows) > most else [])


def collect(cx, dat, steps, X, row, own=None, loads=None):  # {connection name: {step: {...}}} from the print blocks of every step (the last block with time in (k-1, k]). own(step, item): Supports.own_load: what the solvers print at a coupled face holds the loads on that face as well, and they are no force of the joint. loads: Supports.P, for the nodes that are not printed
    tight = lambda s: "".join(s.split()); dat = {(q, tight(s)): v for (q, s), v in dat.items()}  # CalculiX takes the blanks out of the names of the deck, so "Bolt 1" comes back as BOLT1
    def blk(key, k):
        b = [d for t, d in dat.get((key[0], tight(key[1])), []) if k - 1 < t <= k + 1e-9]; return b[-1] if b else None
    out, cts, sums = {}, [it for it in cx.items if it["type"] == "contact"], {}
    for k in range(1, len(steps) + 1) if any(not it.get("fb") for it in cts) else ():
        tot = {b: -np.array(t[0][:3], float) for b in getattr(cx, "sums", ()) if (t := blk(("total", f"BODY_{b}".upper()), k))}
        est = {it["name"]: b[0][:3] for it in cts if (b := blk(("section", it["surf"].upper()), k)) and len(b) >= 4}
        if tot and len(est) == len(cts): sums[k] = shared(cts, est, tot)
    def turn(it, k, sn, on, sec):  # moment of a contact about it["at"] on the body `on`
        if c := blk(("pair", it["surf"].upper()), k): return (1 if on == it.get("sb") else -1) * np.cross(X[row(np.array(list(c)))] - it["at"], np.array(list(c.values()))).sum(0) if "at" in it else None  # another solver writes the contact force of every slave node
        m = getattr(cx, "skin", {}).get(on); b = blk(("forces", f"SKIN_{on}".upper()), k) if m is not None else None
        if b and it.get("fb") == on:  # as its force: minus the sum over the whole body, where a node inside carries nothing but its load
            p = (loads or {}).get(sn); R = np.zeros((len(X), 3)) if p is None else np.where(m[:, None], p, 0.0); R[row(np.array(list(b)))] = np.array(list(b.values()), float)[:, :3]
            return -np.cross(X - it["at"], R).sum(0)
        if sec and "at" in it and len(sec[0]) >= 6: return (1 if on == it.get("sb") else -1) * (np.array(sec[0][3:6], float) - np.cross(it["at"], sec[0][:3]))  # printed about the origin, on the slave body
    for it in cx.items:
        o = out.setdefault(it["name"], {}); J = lambda F, M, on, by: joint(F, M, it["at"], on, by) if "at" in it else {"force": [float(v) for v in F], **({"on_body": on} if on else {})}
        for k, sn in enumerate(steps, 1):
            if it["type"] == "contact":
                fb = it.get("fb"); t = blk(("total", f"BODY_{fb}".upper()), k) if fb else None; ne = eff_normal(it, press_of(cx, dat, it, k)); mu = it.get("mu"); b = blk(("section", it["surf"].upper()), k); sb, mb = it.get("sb"), it.get("mb")
                if t:  # free body: in ccx, RF is internal nodal force fn (solid + contact) = applied + SPC + MPC; solid forces sum to 0 on fb, so total RF of BODY_fb is -F_contact directly (do not add applied loads)
                    F = -np.array(t[0][:3], float); n = (it["n_out"] if ne is None else ne) if fb == it["sb"] else (cx.mean_normal(it["fm"]) if ne is None else -ne); nN, sh = split(F, n, mu)  # master side: its outward normal is the slave's, reversed
                    o[sn] = {"normal_N": nN, "shear_N": sh, **J(F, turn(it, k, sn, fb, b), fb, mb if fb == sb else sb), "method": "equilibrium"}
                    continue
                if k in sums:
                    F = sums[k][it["name"]]; nN, sh = split(F, it["n_out"] if ne is None else ne, mu)
                    o[sn] = {"normal_N": nN, "shear_N": sh, **J(F, turn(it, k, sn, sb, b), sb, mb), "method": "shared"}
                    continue
                if b and len(b) >= 4:  # fallback: *SECTION PRINT of the slave surface (stress based, off by several % where the pressure is very uneven)
                    nN, sh = (-b[3][1], b[3][2]) if ne is None else split(np.array(b[0][:3], float), ne, mu)  # same pressure-weighted normal as the free-body path (its force is the total surface force on the slave body)
                    o[sn] = {"normal_N": nN, "shear_N": sh, **J(b[0][:3], turn(it, k, sn, sb, b), sb, mb), "method": "section"}
                continue
            if it["type"] == "remote":  # displacement and rotation (rad) of the reference point
                ub = blk(("displacements", it["nset"].upper()), k)
                if ub: o[sn] = {"u": ub[it["R"]], "rot": ub[it["Q"]]}
                continue
            rf = blk(("forces", it["nset"].upper()), k)
            if rf is None: continue
            P, Mp = (own(sn, it) if own and "ids" in it else None) or (np.zeros(3), np.zeros(3))
            if it["type"] == "bolt":
                F = np.array(rf[it["C"]], float); ax = float(F @ it["a"])  # the spring is axial, but with NLGEOM (large_deflection) a tilted bolt carries a lateral part too
                o[sn] = {"axial_N": ax, "shear_N": float(np.linalg.norm(F - ax * np.asarray(it["a"], float))), **J(-F, np.zeros(3), it.get("on"), it.get("by"))}  # F is what stretches the spring at the head: the body under the head gets the opposite
            elif it["type"] == "pin":
                F = np.sum(list(rf.values()), axis=0) - P if it["kind"] == "eq" else -np.array(rf[min(rf)])  # force on region a from the pin
                o[sn] = J(F, np.zeros(3), it.get("on"), it.get("by"))  # it ties mean movements at one point, so it carries no moment about that point
            elif it["type"] != "bonded" and it["kind"] == "kinematic": o[sn] = {"force": (np.array(rf[it["R"]][:3], float) - P).tolist(), "moment": (np.array(rf[it["Q"]][:3], float) - Mp).tolist()}
            else:
                f = np.array(list(rf.values()), float)[:, :3]; r = X[row(np.array(list(rf)))] - it["at"]; F, M = f.sum(0) - P, np.cross(r, f).sum(0) - Mp
                o[sn] = J(F, None if cx.t else M, it["on"], it["by"]) if it["type"] == "bonded" else {"force": F.tolist(), "moment": M.tolist()}  # a bonded shell node also carries a moment of its own that is not printed
        if not o and it["type"] == "bonded": del out[it["name"]]  # a run without load cases
    return out
