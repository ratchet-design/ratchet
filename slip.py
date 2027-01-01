"""Parts that only friction holds against sliding: whether it does, from the setup and the faces that touch, before anything is solved. Above what friction
holds there is no balance, and a contact solve halves its steps for many minutes to find that out.
The page has the same rule for the setup on its screen (console/static/studio/slip.js; tests/test_slip.py holds the two against each other)."""
import numpy as np
import connections
import joints

SURE = 0.95  # of what the joint holds with nothing lost: from here on the solve crawls, and a joint that has to lose nothing is no pass
_unclear = lambda names: [{"contacts": [n], "bolts": None, "slides": None} for n in names]
WAYS = 10000  # steps the search for the ways a bolt's clamp runs may take before it calls the joint unclear


def _joined(bodies, firm):  # {body: the name of what it is one piece with}
    of = {b: b for b in bodies}
    for a, b in firm: x, y = of[a], of[b]; of = {k: x if v == y else v for k, v in of.items()}
    return of


def slides(bodies, held, firm, touch, bolts, loads, joints_=None):
    """The joint that is nearest to sliding, or None: friction is not what holds it, or that cannot be said.
    bodies: names. held: {body: the directions its supports hold, of 0 1 2}. firm: pairs of bodies joined for good.
    touch: (name, a, b, outward normal of a or None where the faces are not flat, friction). bolts: (name, body of the head, body of the thread, tightened to, share of it that counts as lost, its direction or None).
    loads: {load case: {body: force}}.
    joints_: a list that takes every joint that bolts press together, whatever its load: {"contacts", "bolts", "slides"}, slides: only its friction holds it. joints.py judges those by the forces of the solve.
    Where it is not clear which faces a bolt presses: every contact that one of the bolts could press by itself, with None for its bolts.
    Returns {"contacts", "bolts", "body", "load", "holds" (less what counts as lost), "most" (nothing lost), "loss", "step"}."""
    of = _joined(bodies, firm); grip = {}
    for b, d in held.items(): grip[of[b]] = grip.get(of[b], set()) | set(d)
    L = [(n, of[a], of[b], None if m is None else np.array(m, float), mu) for n, a, b, m, mu in touch if of[a] != of[b]]; to = {}
    for _, a, b, _, _ in L: to.setdefault(a, set()).add(b); to.setdefault(b, set()).add(a)
    def ways(at, end, seen, cap=None):  # the simple ways from at to end; a dense contact graph has too many to list, so past WAYS steps it stops (None)
        cap = cap if cap is not None else [WAYS]
        if at == end: return [seen]
        out = []
        for x in sorted(to.get(at, ())):
            if x in seen: continue
            cap[0] -= 1
            if cap[0] < 0: return None
            w = ways(x, end, [*seen, x], cap)
            if w is None: return None
            out += w
        return out
    def pressed(c, h, t, ax):  # whether the bolt could press these faces together: they lie on a way from its head to its thread, and across it as far as that is known
        w = ways(of[h], of[t], [of[h]])
        return (w is None or any({x, y} == {c[1], c[2]} for p in w for x, y in zip(p, p[1:]))) and (c[3] is None or ax is None or abs(c[3] @ np.array(ax, float)) >= 0.98)  # too many ways to list: it may press them
    clamp = {}  # two bodies: the bolts that press them together
    for n, h, t, P, lost, ax in bolts:
        if of[h] == of[t]: continue
        w = ways(of[h], of[t], [of[h]])
        if w is None or len(w) != 1 or ax is None:  # which faces it presses is not clear
            if joints_ is not None: joints_ += _unclear(c[0] for c in L if any(pressed(c, *x[1:3], x[5]) for x in bolts))
            return None
        for x, y in zip(w[0], w[0][1:]): clamp.setdefault(frozenset((x, y)), []).append((n, P, lost, ax))
    def side(start, cut):  # what hangs together without the contacts between those two
        on, todo = {start}, [start]
        while todo:
            x = todo.pop()
            for y in to.get(x, ()):
                if y not in on and frozenset((x, y)) != cut: on.add(y); todo.append(y)
        return frozenset(on)
    held_by = {}
    for n, a, b, m, _ in L if joints_ is not None else ():  # what the bolts press together: it can come apart
        B = [x for x in clamp.get(frozenset((a, b)), []) if m is not None and abs(m @ np.array(x[3], float)) >= 0.98]
        if B: held_by.setdefault((frozenset((a, b)), tuple(x[0] for x in B)), []).append(n)
    sets = {frozenset((g,)) for g in of.values()} | {side(x, frozenset((a, b))) for _, a, b, _, _ in L for x in (a, b)}; best = None
    for I in sorted(sets, key=sorted):
        C = [(n, a, b, m if a in I else None if m is None else -m, mu) for n, a, b, m, mu in L if (a in I) != (b in I)]; own = set().union(*(grip.get(g, set()) for g in I))
        if not C or own >= {0, 1, 2} or any(c[3] is None for c in C): continue
        n0 = C[0][3]
        if any(abs(n0 @ c[3]) < 0.9998 for c in C): continue  # faces that look different ways hold it by their shape
        both = any(n0 @ c[3] < 0 for c in C); pairs = {}
        for n, a, b, _, mu in C: k = frozenset((a, b)); pairs[k] = max(pairs.get(k, 0.0), mu)
        B = [(x, mu) for k, mu in pairs.items() for x in clamp.get(k, [])]; top = max(pairs.values())
        if (not B and not top) or any(abs(n0 @ np.array(x[3], float)) < 0.98 for x, _ in B): continue  # nothing but a sliding face: said elsewhere
        if both and not B: continue  # held between two faces: the other side may be pressed on through it (a jaw with a load, a moved one, an overlap), or it wedges like a drawer. What holds is not known here
        if B and top: held_by[frozenset(c[0] for c in C)] = [c[0] for c in C], list(dict.fromkeys(x[0] for x, _ in B))
        for step, F in loads.items():
            if both and any(abs(n0 @ np.array(v, float)) > 1e-3 * np.linalg.norm(v) for v in F.values()): continue  # beside the bolts, a load on any of the parts may press it as well
            f = sum((np.array(v, float) for b, v in F.items() if of[b] in I), np.zeros(3)); press = float(f @ n0); t = f - press * n0
            for d in own: t[d] = 0.0
            load = float(np.linalg.norm(t))
            if load <= 1e-3 * np.linalg.norm(f): continue
            push = 0.0 if both else top * press; most = max(sum(mu * x[1] for x, mu in B) + push, 0.0); holds = max(sum(mu * x[1] * (1 - x[2]) for x, mu in B) + push, 0.0)
            if best is None or holds * best["load"] < best["holds"] * load:
                best = {"contacts": [c[0] for c in C], "bolts": list(dict.fromkeys(x[0] for x, _ in B)), "body": sorted(I)[0], "load": load, "holds": holds, "most": most, "loss": max((x[2] for x, _ in B), default=0.0), "step": step}
    if joints_ is not None:
        only = {k: v for k, v in held_by.items() if isinstance(k, frozenset)}
        only = [v for k, v in only.items() if frozenset().union(*(q for q in only if q < k)) != k]  # two faces of one plate, each of them a joint by itself: said once
        joints_ += [{"contacts": c, "bolts": b, "slides": True} for c, b in only] + [{"contacts": c, "bolts": list(k[1]), "slides": False} for k, c in held_by.items() if isinstance(k, tuple) and not any(set(c) == set(q) for q, _ in only)]
    return best


def stops(x): return bool(x) and x["load"] > max(x["holds"], SURE * x["most"] if x["loss"] else x["most"])  # the run would find no balance, or none in a time worth waiting for


def words(x, many=False):  # short: the server keeps 400 signs of why a check ended
    n = joints._n; at = " and ".join(f"'{c}'" for c in x["contacts"][:2]); lost = f" ({100 * x['loss']:.0f} % of the tightening counted as lost)" if x["loss"] else ""
    return (f"The parts slide on each other at {at}{f' in load case {x['step']}' if many else ''}: " + (f"the bolts hold {n(x['holds'])} N by friction{lost}" if x["bolts"] else f"friction holds {n(x['holds'])} N") + f", the load is {n(x['load'])} N. "
            + ("Tighten them more, use more or larger bolts, or add a pin or a stop. What a bolt carries at the side of its hole is not counted." if x["bolts"] else "Press them together harder, bolt them, or add a pin or a stop."))


def of_mesh(SU, Z):
    """slides() of a level: the bodies, faces and forces come from its mesh. Z.clamped: the joints its bolts press together (slides, joints_), None when it has none to say anything about."""
    Z.clamped = None
    if SU.get("analysis", "static") != "static" or not Z.cx or len(Z.brow) < 2 or Z.sh: return None
    cx, rm = Z.cx, Z.rm; cn = Z.cn
    if not any(c["type"] == "contact" for c in cn): return None
    def on(spec): m = rm(spec); return [b for b, (r0, r1) in Z.brow.items() if m[r0:r1].any()], m
    def out(m): f = cx.faces(m); return (cx.fnorm(f) * cx.area(f)[:, None]).sum(0), float(cx.area(f).sum())  # sum of area x outward normal, area
    def flat(m): v, a = out(m); s = float(np.linalg.norm(v)); return (v / s).tolist() if a and s > 0.9998 * a else None
    def mid(m): f = cx.faces(m); return (Z.X[cx.corners()[f]].mean(1) * cx.area(f)[:, None]).sum(0) / max(cx.area(f).sum(), 1e-300)
    held, firm, touch, bolts, loads, wide = {}, [], [], [], {}, []
    for b in SU.get("bcs") or []:
        plain = b.get("dofs") and not any(k in b for k in ("coupling", "cyl", "disp", "values", "axes"))
        for q in on(b["region"])[0] if b.get("dofs") or any(k.startswith("stiffness") for k in b) else []: held.setdefault(q, set()).update({d - 1 for d in b["dofs"] if d < 4} if plain else {0, 1, 2})
    lost = {n: b.get("preload_scatter", joints.SCATTER) for b in SU.get("bolts") or [] for n in joints._list(b.get("connection"))}
    for c in cn:
        h, t = ("head", "thread") if c["type"] == "bolt" else ("a", "b"); (A, ma), (B, mb) = on(c[h]), on(c[t])
        if len(A) != 1 or len(B) != 1: wide.append(c); continue
        if c["type"] == "bolt": v = mid(ma) - mid(mb); s = float(np.linalg.norm(v)); bolts.append((c["name"], A[0], B[0], c.get("preload_N") or 0.0, lost.get(c["name"], 0.0), flat(ma) or flat(mb) or ((v / s).tolist() if s > 1e-9 else None)))
        elif c["type"] == "contact": touch.append((c["name"], A[0], B[0], flat(ma), c.get("friction", 0.0)))
        else: firm.append((A[0], B[0]))
    if wide:  # faces of several bodies under one name
        of = _joined(Z.brow, firm)
        if any(c["type"] == "bolt" for c in cn): Z.clamped = _unclear([t[0] for t in touch if of[t[1]] != of[t[2]]] + [c["name"] for c in wide if c["type"] == "contact"])
        return None
    J = []; slides(list(Z.brow), held, firm, touch, bolts, {}, J); Z.clamped = J; rho = {b: m.get("density_t_mm3", 0.0) for b, m in Z.mats}
    for st in Z.stp:
        if st["name"] == connections.PRE: continue
        F = loads[st["name"]] = {}
        def add(b, v): F[b] = (np.array(F.get(b, (0, 0, 0)), float) + v).tolist()
        for l in st["loads"]:
            k = l["type"]
            if k == "gravity":
                for b, (e0, e1) in Z.bel.items():
                    if l.get("body", b) == b: P = Z.X[Z.row(Z.conn[e0:e1, :4])]; V = np.abs(np.einsum("ni,ni->n", P[:, 1] - P[:, 0], np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]))).sum() / 6; add(b, V * rho[b] * np.array(l["vector"], float))
                continue
            if k not in ("force", "distributed", "remote", "bearing", "pressure") or "depth" in l: return None  # what it does to each body is not known here
            bs, m = on(l["region"])
            if len(bs) != 1:
                if not bs or k in ("remote", "bearing"): return None
                w = {b: out(np.where(Z.bmask(b), m, False)) for b in bs}
            else: w = {bs[0]: out(m)}
            tot = sum(a for _, a in w.values())
            for b, (v, a) in w.items():
                if k == "pressure": add(b, -l["p_MPa"] * v)
                else: add(b, np.array(l.get("vector") or l.get("force") or (0, 0, 0), float) * (a / tot if len(w) > 1 else 1.0))
    return slides(list(Z.brow), held, firm, touch, bolts, loads)
