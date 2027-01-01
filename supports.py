"""Body loads, a pressure that grows with depth, supports with a stiffness, supports that move, and what every support carries in every load
case. engine.level_loads makes one Supports object per mesh level; the deck lines, the reactions and the balance of forces come from it.

What a solver prints as RF at a held node is the support force plus the load that sits on that node itself (its share of the pressure, of the
weight, ...). So the loads are kept as nodal forces per load case (P), added up with the shape functions as the solver does, and a support
carries RF - P in the directions it holds. The same goes for the face of a coupled support or of a rigid pin (own_load). A load that sits on held directions never reaches the part: Supports.taken measures how much, and
held_setup finds the plain cases in the setup itself. Units mm, N, MPa, t."""
import json, math
import numpy as np
from arrays import det3
from connections import f6
from contract import STIFFNESS as STIFF

AX = {"x": 0, "y": 1, "z": 2}
EDGES3 = ((0, 1), (1, 2), (0, 2))  # midside nodes 3, 4, 5 of a tri6
EDGES4 = ((0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3))  # midside nodes 4 to 9 of a tet10 (gmsh order, connections.MID)
NO_REGION = ("centrifugal", "gravity", "move")  # loads that act on bodies or on a support, not on a region
ON_FACES = ("force", "distributed", "bearing", "pressure", "remote")  # forces on a region: the ones a support there can take away
_T3 = [(1 / 6, (1 / 6, 1 / 6)), (1 / 6, (2 / 3, 1 / 6)), (1 / 6, (1 / 6, 2 / 3))]  # (weight, (L2, L3)): the rule CalculiX uses for a pressure on a tet10 face
_a, _b = (6 - math.sqrt(15)) / 21, (6 + math.sqrt(15)) / 21
_T7 = [(9 / 80, (1 / 3, 1 / 3))] + [(w / 2400, p) for w, a in ((155 - math.sqrt(15), _a), (155 + math.sqrt(15), _b)) for p in ((a, a), (1 - 2 * a, a), (a, 1 - 2 * a))]  # degree 5

# The share of a load that goes straight into a support. ALL: nothing is left to judge, refused (the last percent is the rounding of curved faces). PART: from here
# on a warning: 5 % is about the accuracy of a load in a hand calculation. A face that only shares an edge with a held one gives 0 on every mesh, so it stays quiet
ALL_HELD, PART_HELD = 0.99, 0.05


def elastic(b): return any(k in b for k in STIFF)


def load_words(l, label):  # a load for people: "500 N force on Face 1"
    k, g = l["type"], lambda v: f"{float(np.linalg.norm(v)):.4g}"; f, mo = l.get("force") or [0, 0, 0], l.get("moment") or [0, 0, 0]
    w = {"force": lambda: f"{g(l['vector'])} N force", "distributed": lambda: f"{g(l['vector'])} N force", "bearing": lambda: f"{g(f)} N bearing load", "pressure": lambda: "pressure that grows with depth" if "depth" in l else f"{l['p_MPa']:g} MPa pressure",
         "remote": lambda: " and ".join([f"{g(f)} N force"] * any(f) + [f"{g(mo)} N mm moment"] * any(mo)) + (" at a point away from the face, acting" if any(f) else "")}[k]()
    return w + (f" \"{l['name']}\"" if l.get("name") else "") + f" on {label(l['region'])}"


def spread_words(l, label):  # a force on a face that is partly held: the solver cannot move that face as one stiff piece, so engine.py spreads the force
    return f"The {load_words(l, label)} is spread evenly over the face. Part of that face is held, so the solver cannot push on it as one stiff piece. The deflection and the stress right at this face can differ a little from a load that comes through a stiff part"


def held_words(l, label, who, case, share=1.0):  # what a person reads about a load that a support takes; share from ALL_HELD on: nothing reaches the part
    c = "" if not case else "Preload: " if case == "preload" else f"Load case {case}: "; t = "the " if case else "The "; s = f"the support{'s' if len(who) > 1 else ''} {' and '.join(who)}" if who else "a support"
    if share < ALL_HELD: return f"{c}{t}{load_words(l, label)}: {100 * share:.0f} % of it sits on {s} and goes straight into the support, so only the rest loads the part. If all of it should load the part, leave the held faces out of this load"
    return f"{c}{t}{load_words(l, label)} does nothing to the part: it sits where {s} already hold{'s' * (len(who) < 2)} the part in that direction, so all of it goes straight into the support. Put the load on another face, or take that face or direction out of the support"


def partly_words(l, label, who, pin=False):  # a load through a rigid body that lies only partly on the face `who` holds: Supports.own_load
    s = f"pin {who}" if pin else f"support {who}"
    return f"The {load_words(l, label)} lies partly on the face that the {s} holds and partly beside it. Another support or pin holds a part of the same faces, so the force shown for the {s} is not exact, in any load case. For an exact force, put the load wholly on that face or wholly beside it"


def held_setup(S, faces, label, unsized=()):
    """The loads of a setup that lie wholly on held faces, as messages: found before any mesh, by the faces picked. Only what is certain is said here;
    Supports.taken measures the rest on the mesh. faces: the rows of cad/faces.json (a pressure on a flat face needs only its normal held).
    unsized: the loads that have no size yet, so no direction either."""
    R = S.get("regions") or {}; nm = {f.get("id"): f for f in faces or [] if isinstance(f, dict)}
    def keys(r, n=0):  # the places a region names: its CAD faces, or the region itself where it is given in another way
        while isinstance(r, str) and r in R and n < 20: r, n = R[r], n + 1
        if isinstance(r, dict) and isinstance(r.get("faces"), list) and set(r) <= {"faces", "body"} and r.get("body", "PART") == "PART": return [("face", f) for f in r["faces"]]
        return [json.dumps(r, sort_keys=True)]
    H, who = {}, {}  # place: directions held (4 to 6: a shell's rotations), the names of its supports
    for b in S.get("bcs") or []:
        if "coupling" in b or "dofs" not in b or b.get("balance") or elastic(b) or "cyl" in b and not {1, 2, 3} <= set(b["dofs"]): continue
        for k in keys(b["region"]): H.setdefault(k, set()).update(b["dofs"]); who.setdefault(k, []).append(b.get("name") or label(b["region"]))
    out = []; steps = S.get("steps")
    for case, ls in [("", S.get("loads") or []), *((s.get("name") or str(i + 1), s.get("loads") or []) for i, s in enumerate(steps or [])), ("preload", (S.get("preload") or {}).get("loads") or [])]:
        for l in ls:
            if l["type"] not in ON_FACES or any(l is x for x in unsized): continue
            v = l.get("vector") if l["type"] in ("force", "distributed") else l.get("force") if l["type"] == "bearing" else None; ks = keys(l["region"])
            def need(k):
                if v is not None: return {d + 1 for d in range(3) if v[d]}
                if l["type"] == "remote": return ({1, 2, 3} | ({4, 5, 6} if S.get("shell") else set())) if any(l.get("force") or []) or any(l.get("moment") or []) else set()
                if not (l.get("p_MPa") or "depth" in l): return set()
                n = nm.get(k[1]) if isinstance(k, tuple) else None; n = n["normal"] if n and n.get("type") == "Plane" and n.get("normal") else (1, 1, 1)
                return {d + 1 for d in range(3) if abs(n[d]) > 1e-6}
            if ks and all(need(k) and need(k) <= H.get(k, set()) for k in ks): out.append(held_words(l, label, list(dict.fromkeys(w for k in ks for w in who[k])), case))
    return out


def loose(m, held, X, line=False):  # the nodes of a face that a rigid body can carry: a node cannot be held by a support and moved by a rigid body, so held ones (a shared edge) stay with the support as long as the others still span a plane (line: a cut edge of a shell, whose nodes turn with the body)
    f = m & ~held; r = X[f] - X[f].mean(0) if f.any() else X[f]
    return f if f.sum() < m.sum() and f.sum() >= 3 and np.linalg.matrix_rank(r, tol=1e-6 * float(np.linalg.norm(np.ptp(X, axis=0)))) >= 2 - line else m


class Bodies:
    """The rigid bodies of a level. A node can belong to one of them only: CalculiX leaves it out of every later one without a word, so a second force on
    the same face did nothing. A later body therefore takes the nodes that are still free; where those no longer span a plane it is part of the
    body that has most of its nodes: its reference node joins that body, and it turns with it."""
    def __init__(self, X, used): self.X, self.used, self.all, self.of, self.at, self.notes = X, used, [], {}, {}, []  # at: reference node -> (rotation node of its body, place)

    def add(self, key, name, m, at, sets, lines, new, nset=None, free=None):
        """The reference node (forces) and the rotation node (moments) of the body `key`, called `name` in the deck, that moves the nodes m about `at`. sets, lines: where its node set and its
        card go; new(xyz): makes a node; nset: a node set of the deck that holds all of m; free: m without the nodes a support holds."""
        if key in self.of: return self.of[key]
        n = free = m if free is None else free; busy = np.any([b["m"] for b in self.all], axis=0) if self.all else np.zeros(len(m), bool); R = new(at)
        if (n & busy).any() and (n := loose(free, busy, self.X)) is free:
            b = max(self.all, key=lambda b: int((b["m"] & free).sum())); sets_, k, lines_ = b["sets"], b["set"], b["lines"]
            if b["shared"]: k = f"RB_{b['name']}"; sets_[k] = sets_[b["set"]]; lines_[lines_.index(b["line"])] = b["line"] = b["line"].replace(f"NSET={b['set']},", f"NSET={k},"); b.update(set=k, shared=False)  # the region's own set stays as it is: others read it
            sets_[k] = np.append(sets_[k], R); self.at[R] = b["Q"], np.asarray(at, float); self.of[key] = R, b["Q"]; self.notes.append(f"{name} moves with the rigid body {b['name']}, which has its nodes"); return self.of[key]
        if n is not free: self.notes.append(f"{name}: {int(free.sum() - n.sum())} of {int(free.sum())} nodes already belong to another rigid body and stay out of this one")
        Q = new(at); self.at[R] = Q, np.asarray(at, float); k = nset if nset and n is m else f"RB_{name}"
        if k != nset: sets[k] = self.used[n]
        lines.append(f"*RIGID BODY, NSET={k}, REF NODE={R}, ROT NODE={Q}"); self.all.append(dict(name=name, m=n, Q=Q, sets=sets, set=k, shared=k == nset, lines=lines, line=lines[-1])); self.of[key] = R, Q; return R, Q

    def gather(self, lines):  # *CLOAD lines "node, direction, value" with every force on a reference node as its force and its moment about the origin, so the forces on one body can be added up
        out = []
        for l in lines:
            n, d, v = (x.strip() for x in l.split(",")); n, d = int(n), int(d)
            if n not in self.at: out.append(l); continue
            f = np.zeros(3); f[d - 1] = float(v); Q, c = self.at[n]; out += [f"force of {Q}, {d}, {v}", *(f"{Q}, {k + 1}, {m:.12g}" for k, m in enumerate(np.cross(c, f)) if m)]
        return out


def on_axis(b, X):  # (nodes on the axis of a cylindrical support, the directions x y z = 0 1 2 held there). A point on the axis has no radial direction: held radially or tangentially it stays on the axis, so both directions across it are held, and it keeps the global system
    a = AX[b["cyl"]["axis"]]; r = np.delete(X - np.array(b["cyl"]["center"], float), a, 1)
    return np.linalg.norm(r, axis=1) < 1e-5, [d for d in range(3) if (3 in b["dofs"] if d == a else {1, 2} & set(b["dofs"]))]


def frames(rows, X):
    """The directions a deck holds at every node. rows: [(bc, node mask)] of the supports that hold points. The nodes of a cylindrical support get its radial, tangential and
    axial direction (*TRANSFORM), and from then on every line of the deck names those: "2" on the rim of a bore is no longer y but tangential there. So a node that a second support
    holds too is asked what the two hold together: x on top of radial is radial again where the bore faces x, and everything across the axis elsewhere.
    -> (local directions (n, 3, 3) as rows or None, which support turned a node (n,) or -1, per support [(node mask, [directions 0-2 of the node])], the first one its main set)."""
    n = len(X); Q = np.tile(np.eye(3), (n, 1, 1)); who = np.full(n, -1); own = []
    for j, (b, m) in enumerate(rows):
        ds = [d - 1 for d in b["dofs"] if d <= 3]
        if "cyl" not in b: own.append((m, [(m, ds)], lambda q, ds=ds: np.tile(np.eye(3)[ds], (len(q), 1, 1)))); continue
        a = AX[b["cyl"]["axis"]]; ax = np.eye(3)[a]; on, dx = on_axis(b, X)
        if ds == [2]: own.append((m, [(m, [a])], lambda q, ax=ax: np.tile(ax, (len(q), 1, 1)))); continue  # held along the axis alone: that is x, y or z, and needs no directions of its own
        def turn(q, b=b, a=a, ax=ax):
            r = X[q] - np.array(b["cyl"]["center"], float); r[:, a] = 0.0; r /= np.maximum(np.linalg.norm(r, axis=1), 1e-30)[:, None]; return np.stack([r, np.cross(ax, r), np.tile(ax, (len(r), 1))], 1)
        new = np.nonzero(m & ~on & (who < 0))[0]; Q[new], who[new] = turn(new), j
        def dirs(q, on=on, dx=dx, ds=ds, turn=turn): r = turn(q)[:, ds]; i = on[q]; k = np.zeros((len(q), 3, 3)); k[:, :len(ds)] = r; k[i] = 0.0; k[i, :len(dx)] = np.eye(3)[dx]; return k
        own.append((m, [(m & ~on, ds), (m & on, dx)], dirs))
    both = np.nonzero((who >= 0) & (np.sum([m for m, *_ in own], axis=0) > 1))[0] if own else np.zeros(0, int); out = []
    if len(both):
        L = []; A = np.zeros((len(both), 3, 3)); at = np.full(n, -1); at[both] = np.arange(len(both))
        for m, _, f in own: q = both[m[both]]; l = np.einsum("nkj,nij->nki", f(q), Q[q]); L.append((q, np.abs(l).max(1, initial=0.0))); np.add.at(A, at[q], np.einsum("nki,nkj->nij", l, l))
        w, V = np.linalg.eigh(A); held = np.einsum("nik,nk,nik->ni", V, w > 1e-6, V) > 1 - 1e-5  # less than 0.06 degrees apart counts as the same direction
    for i, (m, main, _) in enumerate(own):
        if len(both):
            q, l = L[i]; real = held[at[q]] & (l > 1e-3); said = np.zeros((len(q), 3), bool)
            for k, ds in main: said[np.ix_(k[q], ds)] = True
            odd = np.zeros(n, bool); odd[q[(real != said).any(1)]] = True
            if odd.any():
                main = [(k & ~odd, ds) for k, ds in main]; real = real[odd[q]]; q = q[odd[q]]
                for g in np.unique(real, axis=0):
                    if g.any(): k = np.zeros(n, bool); k[q[(real == g).all(1)]] = True; main.append((k, np.nonzero(g)[0].tolist()))
        out.append([main[0], *((k, ds) for k, ds in main[1:] if k.any())])
    return (Q, who, out) if (who >= 0).any() else (None, who, out)


def _tri(l2, l3):  # shape functions of a tri6 (corners, then midsides 12, 23, 31) and their derivatives to L2 and L3
    L, d = (1 - l2 - l3, l2, l3), ((-1, -1), (1, 0), (0, 1))
    N = [l * (2 * l - 1) for l in L] + [4 * L[i] * L[j] for i, j in EDGES3]
    D = [[(4 * L[i] - 1) * d[i][k] for i in range(3)] + [4 * (L[i] * d[j][k] + L[j] * d[i][k]) for i, j in EDGES3] for k in (0, 1)]
    return np.array(N), np.array(D)


def face_forces(P, value, rule=_T7):
    """Nodal forces (n, 6, 3) and the area of curved tri6 faces P (n, 6, 3). value(x, nA): the force on the area vector nA (n, 3) at the points x."""
    F, A = np.zeros(P.shape), 0.0
    for w, l in rule:
        N, D = _tri(*l); nA = np.cross(np.einsum("k,nkj->nj", D[0], P), np.einsum("k,nkj->nj", D[1], P)) * w; A += float(np.linalg.norm(nA, axis=1).sum())
        F += N[None, :, None] * value(np.einsum("k,nkj->nj", N, P), nA)[:, None]
    return F, A


def part_forces(P, Q, value):
    """The same for the part of each face that lies in a region: force and moment of exactly that part. Q: (face rows, places on them (m, 3), shares of the face) of areas.cover; value(x, nA, face rows)."""
    at, L, w = Q; N, D = _tri(L[:, 1], L[:, 2]); p = P[at]; nA = np.cross(np.einsum("km,mkj->mj", D[0], p), np.einsum("km,mkj->mj", D[1], p)) * (w / 2)[:, None]; f = value(np.einsum("km,mkj->mj", N, p), nA, at); F = np.zeros((len(P), 6, f.shape[1]))
    for k in range(6): np.add.at(F[:, k], at, N[k][:, None] * f)
    return F, float(np.linalg.norm(nA, axis=1).sum())


def size(x, nA, at=None): return np.linalg.norm(nA, axis=1)[:, None]  # a value for part_forces: the area itself


class Supports:
    def __init__(self, SU, Z, LF, label):  # LF(mask, region): the outer faces of a region (engine.level_loads); label: a region as text
        self.SU, self.X, self.used, self.conn, self.row, self.sh, self.LF, self.label, self.mask, self.over = SU, Z.X, Z.used, Z.conn, Z.row, Z.sh, LF, label, Z.rm, Z.over
        self.off, self.XM = Z.off, Z.XM  # XM: where the nodes carry their forces: their place, and in a shell half a thickness inside the picked skin
        n = len(Z.used); self.own = np.full((n, 3), -1, np.int16)  # which support holds each direction of each node: the first one, so nothing counts twice
        self.k = {}  # support: (n, 3) spring stiffness per node and direction
        self.Q, _, self.parts = Z.frames  # Q (n, 3, 3): rows = the local directions of nodes in a cylindrical support, None without one; parts: frames()
        self.led = {}  # {load case: [{"f", "m", "at": force and moment about a point, "Q": rotation node of the rigid body or "r": averaging coupling (Conn.rem) that brings them onto the part}]}
        self.P, self.F, self.sel, self.lines, self.names, self.at, seen = {}, {}, [], [], [], {}, {}
        for i, b in enumerate(SU["bcs"]):
            nm = b.get("name") or label(b["region"]); seen[nm] = k = seen.get(nm, 0) + 1; self.names.append(nm if k == 1 else f"{nm} {k}")
        self.moved = {l["support"] for st in SU.get("steps") or [SU, SU.get("preload") or {}] for l in st.get("loads") or [] if l["type"] == "move"}
        self.sets = {}; j = 0  # support that moves: (its node set, the directions it holds)
        for i, b in enumerate(SU["bcs"]):
            if "coupling" in b or "dofs" not in b: continue  # Connections reads a coupling; a bc of temperature alone holds nothing
            nset, m = Z.nset(b["region"], f"BC{i}"); self.centre(i, m)
            if elastic(b): self.spring(i, m)
            else: self.hold(i, m, nset, self.parts[j]); j += 1
        self.stop = self.own.copy()  # the same with the faces a rigid support holds in every way: what a load meets there (Supports.taken)
        for i, b in enumerate(SU["bcs"]):
            if b.get("coupling") == "kinematic" and set(range(1, 7)) <= set(b["dofs"]): _, m = Z.nset(b["region"], f"BC{i}"); self.stop[m] = np.where(self.stop[m] < 0, i, self.stop[m])

    # --- supports ------------------------------------------------------------------------------------------------------------------
    def hold(self, i, m, nset, parts):  # a support that holds the nodes in mask m; nset: its node set in the deck; parts: of frames()
        b = self.SU["bcs"][i]; clash = lambda j, d: ValueError(f"the supports {self.names[j]} and {self.names[i]} share mesh points{f' held in {d}' if d else ''}, and a load moves one of them, so these points would have two positions: pick faces that do not touch, or hold that direction in one of the two only")
        for m_, d in ((m_, d) for m_, ds in parts for d in ds):
            if (c := np.unique(self.own[m_, d][self.own[m_, d] >= 0])).size and (hit := [int(j) for j in c if self.names[j] in self.moved or b.get("name") in self.moved]): raise clash(hit[0], "xyz"[d])
            free = m_ & (self.own[:, d] < 0); self.own[free, d] = i
        if b.get("name") in self.moved:
            if self.Q is not None and (t := m & (self.Q != np.eye(3)).any((1, 2))).any() and set(b["dofs"]) - {1 + int(np.argmax(self.Q[t][0, 2]))}: raise clash(next(j for j, c in enumerate(self.SU["bcs"]) if "cyl" in c and self.mask(c["region"])[t].any()), "")  # its position is written in x, y, z
            self.sets[b["name"]] = (nset, [d - 1 for d in b["dofs"] if d <= 3])

    def spring(self, i, m):  # a support with a stiffness: every node gets its share of the area, so a uniform displacement gives a uniform pressure
        b = self.SU["bcs"][i]; w = np.zeros(len(self.X))
        fs, cut = self.over("support", b["region"], self.LF(m, b["region"]))
        for ids, P, _ in self.faces(m, lambda _: fs): f, _ = face_forces(P, lambda x, nA: np.repeat(np.linalg.norm(nA, axis=1)[:, None], 3, 1)); np.add.at(w, self.row(ids).ravel(), f[:, :, 0].ravel())
        if cut: np.add.at(w, self.row(cut.ids).ravel(), part_forces(cut.P, cut.Q, size)[0].ravel())
        if not w.sum() > 0: raise ValueError(f"support {self.names[i]}: a support with a stiffness needs a face (its region holds no whole face of the part)")
        w = np.where(w > 1e-9 * w.max(), w, 0.0); k = w / w.sum() * b[STIFF[0]] if STIFF[0] in b else w * b[STIFF[1]]  # a curved face can leave a corner with nothing or a hair below it
        self.k[i] = np.zeros((len(self.X), 3)); self.k[i][:, [d - 1 for d in b["dofs"]]] = k[:, None]

    def local(self, k):  # spring stiffnesses in x, y, z -> in the directions of the nodes. Exact: a node with directions of its own is held in one of the two across the axis, so nothing couples them
        return k if self.Q is None else np.einsum("nij,nj->ni", self.Q ** 2, k)

    def springs(self, eid):  # the grounded springs of the deck, one *SPRING per stiffness and direction; eid: the last element number used so far
        for i, k in self.k.items():
            k = self.local(k)
            for d in range(3):
                v, g = np.unique([float(f6(x)) for x in k[:, d]], return_inverse=True)
                for j in np.nonzero(v > 0)[0]:
                    ns = self.used[g == j]; nm = f"KS{i}_{d + 1}_{j}"; self.sel.append((nm, range(eid + 1, eid + 1 + len(ns)), ns)); eid += len(ns); self.lines += [f"*SPRING, ELSET={nm}", f"{d + 1}", f6(v[j])]

    def elements(self): return "".join(f"*ELEMENT, TYPE=SPRING1, ELSET={nm}\n" + "".join(f"{e}, {n}\n" for e, n in zip(es, ns)) for nm, es, ns in self.sel)

    def soft(self, a, b): return any((k[a:b] > 0).any() for k in self.k.values())  # does an elastic support hold a body (its rows a to b)

    def move_lines(self, st):  # the *BOUNDARY lines of a step: every support that moves in some step gets its position in every step (a step keeps what the last one set)
        v = {}
        for l in st["loads"]:
            if l["type"] == "move": v[l["support"]] = l["vector"]
        o = [f"{ns}, {d + 1}, {d + 1}, {float(v.get(nm, (0, 0, 0))[d]):.9g}" for nm, (ns, ds) in self.sets.items() for d in ds]
        return ["*BOUNDARY", *o] if o else []

    # --- loads as nodal forces -------------------------------------------------------------------------------------------------------
    def faces(self, m, LF):  # (node ids (n, 6), xyz (n, 6, 3), outward area vectors) of the outer faces in a region
        mid = {e: 3 + i for i, e in enumerate(EDGES3)} if self.sh else {e: 4 + i for i, e in enumerate(EDGES4)}
        for _, c, sel, _, _, _, v in LF(m):
            if len(sel): ids = self.conn[sel][:, [*c, *(mid[tuple(sorted((c[i], c[j])))] for i, j in EDGES3)]]; yield ids, self.X[self.row(ids)], v

    def _table(self, D, st): return D.setdefault(st["name"], np.zeros((len(self.X), 3)))

    def add(self, st, ids, F, deck=False):  # nodal forces F (..., 3) on nodes ids; deck: they go into the deck as *CLOAD lines
        r = self.row(ids).ravel(); f = np.asarray(F, float).reshape(-1, 3)
        for d in range(3):
            v = np.bincount(r, f[:, d], len(self.X)); self._table(self.P, st)[:, d] += v
            if deck: self._table(self.F, st)[:, d] += v

    def on_nodes(self, st, lines):  # *CLOAD lines the couplings wrote onto the part's own nodes (a remote load spread along a shell edge); their reference nodes carry nothing here
        for n, d, v in (l.split(",") for l in lines):
            if int(n) <= self.used[-1] and int(d) <= 3: self._table(self.P, st)[self.row(int(n)), int(d) - 1] += float(v)

    def cloads(self, st, local=True):  # one line per node and direction, whatever number of loads meet there; a node of a cylindrical support takes its load in its own directions, as *TRANSFORM asks (local=False: along x, y, z, for a harmonic load, which stays out of the deck)
        F = self.F.get(st["name"])
        if F is None: return []
        if self.Q is not None and local: F = np.einsum("nij,nj->ni", self.Q, F)
        r = np.nonzero(F.any(1))[0]; return [f"{n}, {d + 1}, {v:.9g}" for n, f in zip(self.used[r].tolist(), F[r].tolist()) for d, v in enumerate(f) if v]

    def layer(self, r):  # (n, 6, 3): the middle surface of the shell elements with node rows r, each moved along its own normals: where elements meet at an angle each keeps its full size, as in the solvers (XM has one place per node)
        P = self.X[r]; n = np.stack([np.cross(np.einsum("k,nkj->nj", D[0], P), np.einsum("k,nkj->nj", D[1], P)) for _, D in (_tri(*q) for q in ((0, 0), (1, 0), (0, 1), (.5, 0), (.5, .5), (0, .5)))], 1)
        return P - self.off * self.sh["thickness_mm"] * n / np.linalg.norm(n, axis=2, keepdims=True)

    def _sum(self, ids, F):  # force, moment about the origin, gross force
        f = np.asarray(F, float).reshape(-1, 3); return f.sum(0), np.cross(self.XM[self.row(ids).ravel()], f).sum(0), float(np.linalg.norm(f, axis=1).sum())

    def pressure(self, st, m, LF, p):  # the share of a uniform pressure on every node (the solver applies the pressure itself)
        for ids, P, v in self.faces(m, LF): self.add(st, ids, face_forces(P, lambda x, nA: -p * nA * np.sign((nA * v).sum(1))[:, None], _T3)[0])

    def pressure_cut(self, st, cut, p):  # the same on the element faces that the border of a region cuts (engine.over) -> (force, moment, gross force, area)
        """The solver puts p x the share on the whole element face, which has the right size and follows the face when it moves, but sits in its middle. What is missing to the pressure on just the part inside goes into the deck as forces that add up to nothing."""
        f, a = part_forces(cut.P, cut.Q, lambda x, nA, i: -p * nA * np.sign((nA * cut.v[i]).sum(1))[:, None]); g, _ = face_forces(cut.P, lambda x, nA: -(p * cut.share * np.sign((nA * cut.v).sum(1)))[:, None] * nA, _T3)
        self.add(st, cut.ids, g); self.add(st, cut.ids, f - g, True); return (*self._sum(cut.ids, f), a)

    def depth(self, st, m, fs, cut, l):  # fs, cut: whole element faces and those the border of the region cuts (engine.over); p_MPa + slope x depth below the free surface, pushing into the face -> (force, moment, gross force, faces, area, lowest and highest pressure at a node)
        d = l["depth"]; dn = np.array(d.get("down", [0, 0, -1]), float); dn /= np.linalg.norm(dn); o = np.array(d["from"], float)
        p = lambda x: l.get("p_MPa", 0.0) + d["MPa_per_mm"] * np.maximum(0.0, (x - o) @ dn); F, M, g, n, A, q = np.zeros(3), np.zeros(3), 0.0, 0, 0.0, []
        push = lambda x, nA, v: -(p(x) * np.sign((nA * v).sum(1)))[:, None] * nA
        for ids, P, v, Q in [(*q_, None) for q_ in self.faces(m, lambda _: fs)] + ([(cut.ids, cut.P, cut.v, cut.Q)] if cut else []):
            f, a = part_forces(P, Q, lambda x, nA, i: push(x, nA, v[i])) if Q else face_forces(P, lambda x, nA: push(x, nA, v)); self.add(st, ids, f, True)
            s = self._sum(ids, f); F += s[0]; M += s[1]; g += s[2]; n += len(ids); A += a; q += [p(P).min(), p(P).max()]
        return F, M, g, n, A, min(q, default=0.0), max(q, default=0.0)

    def body(self, st, rho, acc):  # rho (n elements): density, 0 where the load does not act; acc(x): acceleration at the points x -> (force, moment, gross force). The 4-point rule of a C3D10, on the curved element
        on = np.nonzero(rho)[0]; c = self.conn[on]; P = self.layer(self.row(c)) if self.sh else self.XM[self.row(c)]
        if self.sh:
            F, _ = face_forces(P, lambda x, nA: (rho[on] * self.sh["thickness_mm"] * np.linalg.norm(nA, axis=1))[:, None] * acc(x)); self.add(st, c, F); f = F.reshape(-1, 3)
            return f.sum(0), np.cross(P.reshape(-1, 3), f).sum(0), float(np.linalg.norm(f, axis=1).sum())
        F = np.zeros(P.shape); dL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
        for L in np.where(np.eye(4) > 0, .5854101966249685, .1381966011250105):
            N = np.array([a * (2 * a - 1) for a in L] + [4 * L[i] * L[j] for i, j in EDGES4]); D = np.array([(4 * L[i] - 1) * dL[i] for i in range(4)] + [4 * (L[i] * dL[j] + L[j] * dL[i]) for i, j in EDGES4])
            V = np.abs(det3(np.einsum("ka,nkj->naj", D, P))) / 24
            F += N[None, :, None] * ((rho[on] * V)[:, None] * acc(np.einsum("k,nkj->nj", N, P)))[:, None]
        self.add(st, c, F); return self._sum(c, F)

    # --- loads that a support takes before they reach the part ------------------------------------------------------------------------
    def patches(self, m, LF, edges=None):  # rows (n, k) of the nodes of every loaded face in a region, or of the sides of a shell's elements where the region is an edge
        p = [self.row(ids) for ids, _, _ in self.faces(m, LF)]
        return p or ([self.row(edges(m)[:, [0, 1, 3]])] if self.sh and edges else [])

    def share(self, r, f, H):  # forces f (..., 3) on the node rows r, H: the directions held -> (the part of the force that is held, by support, all of the force). Each force counts with its size, so the held and the free part add up to it
        q = f if self.Q is None else np.einsum("...ij,...j->...i", self.Q[r], f); s = np.linalg.norm(q, axis=-1); h = np.where(H, q, 0.0) ** 2 / np.maximum(s, 1e-300)[..., None]
        return np.bincount(self.stop[r][H], h[H], len(self.names)), float(s.sum())

    def taken(self, l, m, LF, spread=None, body=None, edges=None, line=None):
        """(share of a load that goes straight into the supports, their names). A direction counts as held on an element face only when all six nodes hold it,
        so a face beside a held one loses nothing. spread: (node ids, weights, point, straight shell edge) of a distributing coupling; body: the nodes and the point
        of a rigid body, which loses what its free motions cannot carry; line: node rows of line elements and the force on each (the cut edge of a shell)."""
        none = (0.0, [])
        if not (self.stop[m] >= 0).any(): return none
        by, tot = np.zeros(len(self.names)), 0.0; f, mo = (np.array(l.get(k) or [0, 0, 0], float) for k in ("force", "moment")); v = np.array(l["vector"], float) if l["type"] in ("force", "distributed") else f
        if body is not None:
            bm, c = body; o = self.stop[bm] >= 0; n, d = np.nonzero(o)
            if not len(n): return none
            r = self.X[bm] - c; L = max(float(np.sqrt((r ** 2).sum(1).mean())), 1e-9); q = np.eye(3)[d] if self.Q is None else self.Q[bm][n, d]
            A = np.hstack([q, np.cross(r[n], q) / L]); w, V = np.linalg.eigh(A.T @ A); N = V[:, w < 1e-9 * len(A)]; g = np.r_[v, mo / L]
            by, tot = np.bincount(self.stop[bm][o], minlength=len(self.names)).astype(float), float(g @ g); by *= max(0.0, tot - float(((g @ N) ** 2).sum())) / by.sum()
        elif line is not None: r = line[0]; by, tot = self.share(r, line[1], np.repeat((self.stop[r] >= 0).all(1)[:, None], r.shape[1], 1))
        elif spread is not None:
            ids, wt, at, line = spread; H = np.zeros((len(self.X), 3), bool)
            for r in self.patches(m, LF, edges):
                n, d = np.nonzero((self.stop[r] >= 0).all(1)); H[r[n].ravel(), np.repeat(d, r.shape[1])] = True
            r = self.row(ids); x = self.XM[r]; c = wt @ x; x = x - c; M = mo + np.cross(at - c, v); Ma = (M @ line) * line if line is not None else np.zeros(3)
            th = np.linalg.pinv((wt[:, None, None] * ((x ** 2).sum(1)[:, None, None] * np.eye(3) - x[:, :, None] * x[:, None])).sum(0), rcond=1e-2 if line is not None else 1e-9) @ (M - Ma)
            by, tot = self.share(r, wt[:, None] * (v + np.cross(th, x)), H[r])
            if (T := float(np.linalg.norm(Ma)) / max(float(np.sqrt(wt @ (x ** 2).sum(1))), 1e-9)) > 0:  # the turn about a straight shell edge goes in as moments: held where the support holds the rotations
                tot += T; k = [i for i, b in enumerate(self.SU["bcs"]) if {4, 5, 6} <= set(b.get("dofs") or []) and (self.stop[r] == i).any()]
                if k and H[r].all(): by[k[0]] += T
        else:
            nA = lambda n: np.linalg.norm(n, axis=1)[:, None]; u = v / max(float(np.linalg.norm(v)), 1e-300)
            p = (lambda x: l.get("p_MPa", 0.0) + l["depth"]["MPa_per_mm"] * np.maximum(0.0, (x - np.array(l["depth"]["from"], float)) @ dn)) if "depth" in l else lambda x: np.full(len(x), float(l.get("p_MPa", 0.0)))
            if "depth" in l: dn = np.array(l["depth"].get("down", [0, 0, -1]), float); dn = dn / np.linalg.norm(dn)
            for ids, P, a in self.faces(m, LF):
                val = {"distributed": lambda x, n: v * nA(n), "bearing": lambda x, n: u * np.maximum(0.0, -(n * np.sign((n * a).sum(1))[:, None]) @ u)[:, None]}.get(l["type"], lambda x, n: p(x)[:, None] * n)
                r = self.row(ids); b_, t_ = self.share(r, face_forces(P, val, _T3)[0], np.repeat((self.stop[r] >= 0).all(1)[:, None], r.shape[1], 1)); by += b_; tot += t_
        if not tot > 0: return none
        return float(by.sum() / tot), [self.names[i] for i in np.argsort(-by, kind="stable") if by[i] > 0.01 * tot]

    # --- what the supports carry -----------------------------------------------------------------------------------------------------
    def centre(self, i, m):  # the point a support's moment is taken about: the centre of its face
        A, S = 0.0, np.zeros(3)
        for _, P, v in self.faces(m, lambda m_: self.LF(m_, self.SU["bcs"][i]["region"])): a = np.linalg.norm(v, axis=1); A += float(a.sum()); S += (a[:, None] * P[:, :3].mean(1)).sum(0)
        self.at[i] = S / A if A > 0 else self.X[m].mean(0)

    def normals(self):  # {support: unit direction out of the part, or None where its face has no one direction (a bore)}: which way its bolts pull (joints.py)
        out = {}
        for i, b in enumerate(self.SU["bcs"]):
            if "dofs" not in b and "coupling" not in b: continue
            v = [v for _, _, v in self.faces(self.mask(b["region"]), lambda m_: self.LF(m_, b["region"]))]; v = np.concatenate(v) if v else np.zeros((1, 3)); s = v.sum(0); L = float(np.linalg.norm(s))
            out[self.names[i]] = (s / L).round(9).tolist() if L > 0.95 * float(np.linalg.norm(v, axis=1).sum()) and L > 0 else None
        return out

    def spread_on(self, cx, sn):
        """(n, 3): what the averaging couplings of the loads of the case sn put on each node. The weights are fixed by the shape alone, so this is known before the solve."""
        g = np.zeros((len(self.X), 3))
        for l in self.led.get(sn, ()):
            for d, v in enumerate((*l["f"], *l["m"]), 1) if "r" in l else ():
                if v:
                    for n, k, c in cx.terms(l["r"]["ids"], l["r"]["wt"], l["r"]["at"], d): g[self.row(n), k - 1] += c * v
        return g

    def reactions(self, st, rf, U, cres, cx):
        """[(support, force, moment about at, at)] of one load case: the force each support puts on the part. rf: {node: RF} of the held nodes,
        U (n, 3): displacements, cres: the results of the couplings, cx: Connections or None. A remote load whose face
        reaches the held face puts a known part straight on the held nodes (spread_on), like a force on them: it is no force of the support."""
        out = {}  # {support: (rows of its nodes, their forces)}
        if rf:
            r = self.row(np.array(list(rf))); R = np.array(list(rf.values()), float)[:, :3]; P = self.P.get(st["name"])
            if P is not None: R = R - P[r]
            if cx: R = R - self.spread_on(cx, st["name"])[r]
            if self.Q is not None: Q = self.Q[r]; R = np.einsum("nij,nj->ni", Q, R)
            for i in np.unique(self.own[self.own >= 0]).tolist():
                f = R * (self.own[r] == i); out[i] = r, f if self.Q is None else np.einsum("nij,ni->nj", Q, f)
        for i, k in self.k.items(): r = np.nonzero(k.any(1))[0]; out[i] = r, -k[r] * U[r]
        rows = [(self.names[i], f.sum(0), np.cross(self.XM[r] - self.at[i], f).sum(0), self.at[i]) for i, (r, f) in sorted(out.items())]
        cb = [self.names[i] for i, b in enumerate(self.SU["bcs"]) if "coupling" in b]
        for nm, it in zip(cb, [it for it in (cx.items if cx else []) if it["type"] == "support"]):
            if r_ := (cres.get(it["name"]) or {}).get(st["name"]): rows.append((nm, np.array(r_["force"], float), np.array(r_["moment"], float), np.asarray(it["at"], float)))
        return rows

    def print_whole(self, cx):
        """Before the deck is written: an averaged support or a rigid pin prints the forces of the nodes with a weight, and the corners of the elements have none. A rigid body that brings a load
        onto that face ties all its nodes together, in every load case and also where it lies only partly in the face. The forces it ties them with cancel over the whole body and nowhere else, so all its
        nodes are printed as well: the sum then holds the whole load, and own_load takes it out. Not where another support or pin holds one of those nodes: its force would come in (partly())."""
        used = lambda it: [np.asarray(it[k]) for k in ("ids", "far") if k in it and it["type"] in ("support", "pin")]; Q = {l["Q"] for ls in self.led.values() for l in ls if "Q" in l}
        for it in cx.items:
            if "m" not in it: continue
            no = np.concatenate([np.zeros(0, int), *(i for o in cx.items if o is not it for i in used(o)), *(np.asarray(it[k]) for k in ("far",) if k in it)])
            for b in cx.bodies.all:
                if b["Q"] in Q and (b["m"] & it["m"]).any() and not np.isin(self.used[b["m"]], no).any(): it["ids"] = cx.sets[it["nset"]] = np.union1d(it["ids"], self.used[b["m"]])

    def partly(self, cx):
        """[(load case, load, name of the support or pin, True: a pin)]: the loads own_load leaves out because only a part of the nodes of their rigid body is printed."""
        nm = dict(zip((it["name"] for it in cx.items if it["type"] == "support"), (self.names[i] for i, b in enumerate(self.SU["bcs"]) if "coupling" in b)))
        return [(sn, l["load"], nm.get(it["name"], it["name"]), it["type"] == "pin") for it in cx.items if "m" in it and it["type"] in ("support", "pin") for sn, ls in self.led.items() for l in ls
                if "Q" in l for b in cx.bodies.all if b["Q"] == l["Q"] and (b["m"] & it["m"]).any() and not np.isin(self.used[b["m"]], it["ids"]).all()]

    def own_load(self, cx, sn, it):
        """(force, moment about it["at"]) of all loads of the case sn on the face of the coupled support or rigid pin `it` (Connections.items). A load through a rigid body counts
        whole where that body is the support's own or all its nodes are printed (print_whole); with a part of them nobody can say what share goes there, and it stays out."""
        at = np.asarray(it.get("at", (0, 0, 0)), float); r = self.row(np.asarray(it["ids"])); on = np.zeros(len(self.X), bool); on[r] = True; F, M = np.zeros(3), np.zeros(3)
        def take(f, p, m=0.0): nonlocal F, M; f = np.atleast_2d(f); F = F + f.sum(0); M = M + np.cross(np.atleast_2d(p) - at, f).sum(0) + m
        if (P := self.P.get(sn)) is not None: take(P[on], self.XM[on])
        for l in self.led.get(sn, ()):
            if "Q" in l:
                if l["Q"] == it.get("Q") or on[next(b["m"] for b in cx.bodies.all if b["Q"] == l["Q"])].all(): take(l["f"], l["at"], l["m"])
        g = self.spread_on(cx, sn); take(g[on], self.XM[on])
        return F, M

    def root(self, rows, out, plain=True):  # rows: reactions() of one load case, out: mask of the nodes left out of the verdict, plain: small movements and a straight stress-strain line
        """What the supports whose face lies wholly in a left-out place still ask of that face: (node rows, their stresses (n, 6), names of the supports this says nothing about).
        N / A + M y / I about both principal axes of a flat face, from the support's own force and moment, as in a hand calculation. A mesh cannot say how high the stress is at the edge of a stiff support,
        so that edge may be left out, but not the bending the support carries: it is highest there. It holds for the end of a beam: the bending across an axis counts where the part is at least as long
        behind the face as the face is wide that way. A plate held on its whole back is none."""
        I, V, no = [np.zeros(0, int)], [np.zeros((0, 6))], []; part = self.mask("ALL")
        for i, b in enumerate(self.SU["bcs"]):
            m = self.mask(b["region"]) & part if b.get("dofs") or "coupling" in b else part & ~part
            if not m.any() or not out[m].all(): continue
            q = self.end(i, m, next((r for r in rows if r[0] == self.names[i]), None), part) if plain and not self.sh else None
            if q is None or not q[2]: no.append(self.names[i])
            if q is not None: I.append(q[0]); V.append(q[1])
        return np.concatenate(I), np.concatenate(V), no

    def end(self, i, m, r, part):  # of root(): (node rows, stresses, True: nothing that matters is missing) of support i, None: its face is no flat end of a beam
        L = [(p, v) for _, p, v in self.faces(m, lambda m_: self.LF(m_, self.SU["bcs"][i]["region"]))]
        if r is None or not L or ((self.own[m] >= 0) & (self.own[m] != i)).any(): return None  # nodes shared with another support: neither force is that of the whole face
        p = np.concatenate([p for p, _ in L]); v = np.concatenate([v for _, v in L]).sum(0); T = p[:, [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]].reshape(-1, 3, 3); a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2; A = a.sum()
        if not A > 0 or not np.linalg.norm(v) > 0: return None
        n = v / np.linalg.norm(v); c = a @ T.mean(1) / A; q = np.nonzero(m)[0]; X = self.X[q] - c
        if np.abs(X @ n).max() > 1e-3 * np.sqrt(A): return None  # not one flat face
        e1 = np.cross(n, np.eye(3)[np.argmin(np.abs(n))]); e1 /= np.linalg.norm(e1); E = np.stack([e1, np.cross(n, e1)]); mid = ((T + np.roll(T, 1, 1)) / 2 - c) @ E.T
        F, M = np.asarray(r[1], float), np.asarray(r[2], float) + np.cross(np.asarray(r[3], float) - c, r[1]); M = E @ M  # M about the middle of the face
        J, W = np.linalg.eigh(np.einsum("f,fki,fkj->ij", a / 3, mid, mid)); Y = X @ E.T @ W; long = -((self.X[part] - c) @ n).min() >= np.ptp(Y, axis=0)  # both principal axes, exact for the triangles
        if not long.any(): return None
        s = Y * (W.T @ [-M[1], M[0]]) / J; axial = F @ n / A; S = axial + s[:, long].sum(1); lost = np.abs(s[:, ~long]).max(initial=0)
        return q, np.outer(S, n[[0, 1, 2, 0, 1, 2]] * n[[0, 1, 2, 1, 2, 0]]), lost <= .05 * np.abs(S).max()


def table(steps):  # {step: rows of reactions()} -> {support: {step: {"force", "moment", "at"}}}, 6 digits of the largest value, so the noise of a zero component is not shown
    out = {}
    for sn, rows in steps.items():
        q = [max([float(np.abs(r[k]).max()) for r in rows], default=0.0) for k in (1, 2)]; q[1] = max(q[1], 1e-3 * q[0])
        g = lambda v, m: [round(float(x), 5 - math.floor(math.log10(m))) + 0.0 for x in v] if m > 0 else [0.0, 0.0, 0.0]
        for nm, F, M, at in rows: out.setdefault(nm, {})[sn] = {"force": g(F, q[0]), "moment": g(M, q[1]), "at": [round(float(x), 4) + 0.0 for x in at]}
    return out


def text_lines(re, most=24):  # the lines of the MCP reply
    rows = [(nm, sn, r) for nm, ss in (re or {}).items() for sn, r in ss.items()]; v = lambda x: ", ".join(f"{a:.5g}" for a in x)
    return [f"support {nm}, {sn}: force [{v(r['force'])}] N, moment [{v(r['moment'])}] N mm about [{v(r['at'])}]" for nm, sn, r in rows[:most]] + ([f"... {len(rows) - most} more in results.json levels.fine.reactions"] if len(rows) > most else [])
