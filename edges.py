"""The stress at a sharp contact edge, and the mean pressure under it (CONTRACT.md "contact_edge").
Where the sharp edge of one body presses on the flat face of another, the calculated stress grows with every finer mesh: it has no finite value. `judge` says, from two meshes that differ only at that edge,
whether this is so, and what decides instead: the stress outside a narrow band along the edge, and the contact pressure inside it, the mean over the most loaded piece, against the yield strength. `seat` is the pressure half alone, for a bolt head on its hole."""
import math

GROWS = 5.0   # %: the mean at the edge grows by at least this much when the elements there get half as large. A sharp corner on a flat face without friction gives 17, with friction 0.2 between 7.6 and 25; another mesh of the same size moves that mean by up to 5
STANDS = 2.0  # %: and the band beside it moves by less than this, or by less than a sixth of that growth: on a coarse mesh a finer edge also takes over some of the force of its neighbours (a shelf: +27 % at the edge, -4.4 % beside it)
SHARE = 8     # the band left out is the thinner of the two plates / this


def seat_pressure(force_N, r_hole, r_head):  # MPa under a round head on a round hole: the mean over the ring that touches
    a = math.pi * (r_head ** 2 - r_hole ** 2)
    if not a > 0: raise ValueError(f"the head (radius {r_head:g} mm) is not larger than its hole (radius {r_hole:g} mm), so it has no seat")
    return abs(force_N) / a

def pressed(p, y, need):  # a mean pressure against the yield strength of the softer body: every caller shows these numbers and calculates none again
    sf = y / p if p > 0 else None
    return {"pressure": p, "yield": y, "need": need, "sf": sf, "ok": sf is None or sf >= need}

def helps(force_N, r_hole, r_head, yield_MPa, need, load_N=0.0, room_mm=None, least_N=0.0):
    """What makes a seat that fails hold, in one sentence: how wide a washer must be (rounded up to 1 mm), or how far the bolt may be tightened (rounded down). force_N: the force that is judged, load_N: what the load adds to the tightening in it.
    room_mm: how far from the middle of the hole the flat face reaches: a washer wider than that presses on nothing there. least_N: the tightening the joint needs so that its parts hold together: no force below it is offered."""
    d = math.ceil(2 * math.sqrt(abs(force_N) * need / (math.pi * yield_MPa) + r_hole ** 2)); F = yield_MPa / need * math.pi * (r_head ** 2 - r_hole ** 2) - load_N
    F = math.floor(F / (s := 100 if F >= 1000 else 10 if F >= 100 else 1)) * s; fits = room_mm is None or d <= 2 * room_mm; loose = 0 < F < least_N; F = 0 if loose else F; added = load_N > 0.01 * abs(force_N)
    ways = ([f"a washer of at least {d} mm across"] if fits else []) + ([f"{'tightening to ' if added else ''}at most {F:,} N"] if F > 0 else [])
    say = f"{', or '.join(ways)}{',' if len(ways) > 1 else ''} would do." if ways else "neither a wider washer nor less tightening is enough: take a stronger material or more bolts."
    say = say[0].upper() + say[1:] + (f" The load adds {load_N:,.0f} N to the tightening." if added and F > 0 else "") + (f" Tightened less, the parts would not hold together at {need:g} times the load." if loose else "") + ("" if fits else f" The flat face has no room for the washer of {d} mm it would need.")
    return {"washer_mm": d if fits else None, "force_N": F if F > 0 else None, "say": say}

def seat(force_N, r_hole, r_head, yield_MPa, need, load_N=0.0, room_mm=None, beside=1.0, least_N=0.0, help_N=None):
    """The seat under a bolt head or nut that was solved without contact. yield_MPa: of the softer of the two bodies that touch. Counts in the verdict always. help: what makes it hold when it does not (helps).
    beside: the largest stress in the part at this hole over the pressure under the head, both from the tightening alone. Above 1 the advice keeps that stress below its limit too: with the washer that is just enough for the pressure the part would still fail beside it.
    help_N: the force the advice is for when the bolt has to be tightened further than it is."""
    o = pressed(seat_pressure(force_N, r_hole, r_head), yield_MPa, need); sf = o["sf"]
    say = f"The bolt head presses on its seat with a mean of {o['pressure']:.4g} MPa; the softer side yields at {yield_MPa:.4g} MPa. Safety factor {'above 100' if not sf or sf > 100 else f'{sf:.2f}'}, needed {need:g}. A tilted or bent head presses harder on one side."
    return {**o, "say": say, "help": None if o["ok"] else helps(help_N or force_N, r_hole, r_head, yield_MPa / beside, need, load_N, room_mm, least_N)}

def proven(growth_pct, band_pct): return growth_pct >= GROWS and abs(band_pct) < max(STANDS, growth_pct / 6)

def judge(growth_pct, band_pct, values, need, pressure, yield_MPa, width_mm, stress_yield=None, seen=()):
    """growth_pct, band_pct: change of the mean stress at the edge and of the band beside it between the two edge meshes. values: the largest stress outside half, one and two times width_mm, from one result.
    pressure: the mean contact pressure (MPa) of the most loaded piece of the band, yield_MPa: of the softer body, stress_yield: of the body whose stress is judged, when that is another one.
    seen: that pressure on the two edge meshes (the first two) and on every other mesh. It can still move by what these two differ, beyond the lowest and the highest that was seen: the pressure counts when that whole range is on one side of the limit.
    proved False: nothing is left out. steady False: the width, or the range of the pressure, decides between Pass and Fail, so the result is not proven."""
    if not proven(growth_pct, band_pct):
        why = f"the stress at the contact edge changed by {growth_pct:+.1f} % and the stress beside it by {band_pct:+.1f} % with elements half as large there. To leave the edge out, the first must grow by {GROWS:g} % or more and the second stay within {max(STANDS, growth_pct / 6):.2g} %"
        return {"proved": False, "steady": None, "sf": None, "by": None, "sentence": None, "why": why}
    ys = stress_yield or yield_MPa; sfs = [ys / v if v > 0 else math.inf for v in values]; p = pressed(pressure, yield_MPa, need); oks = [s >= need for s in sfs]
    more = abs(seen[1] - seen[0]) if len(seen) > 1 else 0.0; lo, hi = max(min([pressure, *seen]) - more, 0.0), max([pressure, *seen]) + more; p.update(low=lo, high=hi)
    safe, weak = pressed(hi, yield_MPa, need)["ok"], not pressed(lo, yield_MPa, need)["ok"]; steady = not any(oks) or weak or safe and all(oks); sp = p["sf"] or math.inf; by = "pressure" if sp < sfs[1] else "stress"; sf = min(sp, sfs[1])
    said = (f"Stress at the sharp contact edge has no finite value, so {width_mm:.3g} mm along it are left out. The lower of two safety factors decides: "
            f"{sfs[1]:.2f} from the largest stress outside ({values[1]:.4g} MPa) and " + (f"{sp:.2f} from the contact pressure in that strip ({pressure:.4g} MPa, the mean over the {SHARE * width_mm:.3g} mm of the edge that press hardest" + (f"; between {lo:.3g} and {hi:.3g} MPa on the meshes" if hi > lo else "") + ")." if p["sf"] else "none from the contact pressure in that strip, which is zero."))
    why = None if steady else (f"the contact pressure at the sharp edge is only known to lie between {lo:.3g} and {hi:.3g} MPa, so its safety factor is between {yield_MPa / hi:.2f} and " + (f"{yield_MPa / lo:.2f}" if lo else "much more") + f", and {need:g} is asked for") if all(oks) else f"the result depends on how much is left out along the sharp contact edge: the safety factor is {sfs[0]:.2f}, {sfs[1]:.2f} and {sfs[2]:.2f} with {width_mm / 2:.3g}, {width_mm:.3g} and {2 * width_mm:.3g} mm left out, and {need:g} is asked for"
    return {"proved": True, "steady": steady, "open": None if steady else "edge_pressure" if all(oks) else "edge_width", "sf": sf, "by": by, "sentence": said, "why": why, "sf_stress": sfs[1], "pressure": p}


# --- where a sharp edge presses, and the two meshes that show it --------------------------------------------------------------------
import numpy as np
import arrays
from trust import mises

SQUARE = math.cos(math.radians(80))  # the two faces at the edge turn by 80 degrees or more: a chamfer (45) and the mesh of a rounding never do
FINE = (0.5, 0.25)                   # the element sizes of the two edge meshes, in widths of the band left out
CURVES = {}                          # {name of the edge: points (n, 3) all along it, closer together than any element}. A criteria.exclude region {"contact_edge": name} is this curve
_MIDS = ((0, 1), (1, 2), (0, 2))     # the corners beside each mid node of a boundary face (connections.bm3)


def wanted(SU):  # only a static check of a ductile body against its yield strength: fatigue, a brittle or fibre material and plastic strain are judged at the edge itself
    import nonlinear, strength
    cr = SU.get("criteria") or {}; p = (SU.get("probes") or {}).get(cr.get("stress_probe")) or {}
    return bool(SU.get("analysis", "static") == "static" and not any(SU.get(k) for k in ("fatigue", "fdm", "shell")) and not nonlinear.on(SU) and not nonlinear.rubber(SU) and not strength.ruled(SU["material"]) and SU["material"].get("yield_MPa") and cr.get("sf_required")
                and (p.get("field"), p.get("comp"), p.get("reduce")) == ("S", "mises", "max") and any(c["type"] == "contact" for c in SU.get("connections") or []))

def blind(SU):  # why the edge rule may not run for this contact check, in words; "" when it may, or when nothing is judged at an edge
    import nonlinear, strength
    if wanted(SU) or SU.get("shell") or not any(c["type"] == "contact" for c in SU.get("connections") or []): return ""
    return ("with fatigue" if SU.get("fatigue") else "with printed layers" if SU.get("fdm") else "for a rubber" if nonlinear.rubber(SU) else "with plastic strain" if nonlinear.plastic(SU) else "with large deflection" if nonlinear.on(SU) else "for a brittle or fibre material" if strength.ruled(SU["material"])
            else "for a load that changes with time" if SU.get("analysis", "static") != "static" else "with this stress criterion")

UNSEEN = {  # why nobody looked closer at a sharp contact edge that carries the highest stress, and what to do about it: mesh_passes.unseen
    "off": ("automatic refinement is off", "Switch it on (Refine by itself, under Mesh; mesh.auto_passes and mesh.auto_refine in the setup)"),
    "last": ("this was the last mesh the setup allows, and a finer one has to follow such a look", "Allow more meshes (mesh.auto_passes, up to 4) or start with smaller elements"),
    "points": ("the finer mesh that has to follow such a look goes over the mesh point limit or the memory of this computer", "Raise that limit or use larger elements"),
    "time": ("the finer mesh that has to follow such a look would take too long on this computer", "Use larger elements"),
    "uncompared": ("the highest stress is not among the values the two meshes are compared by", "Add it there (convergence.probes)"),
    "second": ("it has left out another such edge already and looks at one only", ""), "body": ("besides the main part it does that on one other body only, and only when the main part is settled", ""), "kind": ("the rule that decides beside such an edge does not hold for a brittle or fibre material", ""), "failed": ("the two extra meshes at that edge gave no answer", "")}

OPEN = "Not refined at the contact edge"  # said instead of "Converged" with results.json edge_open. The page reads it too (status.js)

def unseen(mh, npass, npass_max, full, compared, ahead):  # the word of UNSEEN when this pass may not look at the edge, else None. full: a finer mesh did not fit; ahead(): engine.no_next_pass, what stands against one more mesh of the whole part
    if not compared: return "uncompared"
    if npass_max == 1 or mh.get("auto_refine", True) is False: return "off"
    if npass >= npass_max: return "last"
    if full: return "points"
    return {"node_limit": "points", "time_limit": "time"}[a[0]] if (a := ahead()) else None

def unseen_words(e, body, why):
    if why == "beside": return f"on {body} a strip along the sharp contact edge of {e['name']} is left out, but the highest stress beside it still changed by {e['beside_pct']:+.2g} % on the finer mesh. Use smaller elements or round that edge"
    a, b = UNSEEN[why]; a = a if body == "PART" else a.replace("that has to follow such a look", "of the whole model, which must still fit before such a look,"); return f"the highest stress{'' if body == 'PART' else ' of ' + body} sits on the sharp contact edge of {e['name']}. It can grow without end there, and the check did not look closer: {a}. {b + ', or round' if b else 'Round'} that edge"

def open_words(e, body): return f"The stress{'' if body == 'PART' else ' of ' + body} at the sharp contact edge of {e['name']} was not refined; it can be higher than shown."  # results.json edge_open

def own_words(e, body, c): return f"{'' if body == 'PART' else 'on ' + body + ' '}a rounding, hole or step begins beside the sharp contact edge of {e['name']} and carries the highest stress, {c['MPa']:.4g} MPa. It still changed by {c['change_pct']:+.2g} % with elements half as large. Give that place smaller elements"

def second_words(e): return f" This stress lies on another sharp contact edge, of {e['name']}. Only one such edge is left out, so the real safety factor can be higher. Round that edge or use smaller elements."  # after the sentence of judge(), when the largest stress outside fails there

def seen(e, looked):  # one of the places looked at (centres) is so close that its two extra meshes covered this one too (boxes)
    return bool(len(looked)) and bool((np.linalg.norm(np.asarray(looked, float) - e["centre"], axis=1) <= 2.5 * e["width"]).any())

def _tree(P):
    from scipy.spatial import cKDTree
    return cKDTree(P)

def _line(X, a, m, b, n=17):  # points on the curved mesh edges a-m-b, (k, n, 3)
    t = np.linspace(0, 1, n)[None, :, None]; return (1 - t) * (1 - 2 * t) * X[a][:, None] + 4 * t * (1 - t) * X[m][:, None] + t * (2 * t - 1) * X[b][:, None]

def _sides(cx, f):  # the edges around the boundary faces f, each once: (corner row, corner row, mid row, face of f, the face on the other side)
    c, m = cx.corners(), cx.row(cx.bm3); inside = np.zeros(len(c), bool); inside[f] = True; near = np.zeros(len(cx.X), bool); near[c[f]] = True
    g = np.nonzero(near[c].any(1))[0]; E = np.sort(np.concatenate([c[g][:, list(k)] for k in _MIDS]), 1); M = m[g].T.ravel(); F = np.tile(g, 3)
    o = np.lexsort((E[:, 1], E[:, 0], ~inside[F])); o = o[np.argsort(M[o], kind="stable")]; M, E, F = M[o], E[o], F[o]
    i = np.nonzero((M[:-1] == M[1:]) & inside[F[:-1]] & ~inside[F[1:]])[0]
    return E[i, 0], E[i, 1], M[i], F[i], F[i + 1]

def _chains(X, a, b):  # a number per edge: edges that follow each other without a corner of 60 degrees or more get the same one
    at, up = {}, list(range(len(a)))
    def top(i):
        while up[i] != i: up[i] = up[up[i]]; i = up[i]
        return i
    for i, p in enumerate(zip(a.tolist(), b.tolist())): [at.setdefault(q, []).append(i) for q in p]
    d = lambda i, q: (lambda v: v / np.linalg.norm(v))(X[b[i] if a[i] == q else a[i]] - X[q])
    for q, l in at.items():
        if len(l) == 2 and d(l[0], q) @ d(l[1], q) < -0.5: up[top(l[0])] = top(l[1])
    return np.array([top(i) for i in range(len(a))])

def _through(cx, body, at, n):  # the thickness of a body from the point at on its surface along -n (n: outward), None when nothing is hit
    c = cx.corners(); r0, r1 = body; T = cx.X[c[(c[:, 0] >= r0) & (c[:, 0] < r1)]]; u, v = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; h = np.cross(-n, v); det = (u * h).sum(1); ok = np.abs(det) > 1e-12; q = np.where(ok, det, 1)
    s = at - T[:, 0]; a = (s * h).sum(1) / q; w = np.cross(s, u); b = -(w @ n) / q; t = (v * w).sum(1) / q; ok &= (a > -1e-9) & (b > -1e-9) & (a + b < 1 + 1e-9) & (t > 1e-3 * np.sqrt(np.abs(u).max()))
    return float(t[ok].min()) if ok.any() else None

def find(Z, at, of="PART"):
    """The sharp contact edge the highest stress of the body `of` sits on: {"name", "width", "points", "centre", "tangent", "normal", "bodies", "contact"}, or None. at: the place of that stress.
    An edge counts when its two faces stand square to each other, one of them is in the contact and the edge lies on the other body's contact face, not along that face's own border."""
    cx, X = Z.cx, Z.X; at = np.asarray(at, float); best = None
    for it in cx.items if cx else []:
        if it["type"] != "contact" or "sb" not in it or of not in (it["sb"], it["mb"]): continue
        for f, g, body, other in ((it["fs"], it["fm"], it["sb"], it["mb"]), (it["fm"], it["fs"], it["mb"], it["sb"])):
            a, b, m, own, by = _sides(cx, np.asarray(f))
            if not len(a): continue
            n, k = cx.fnorm(own), cx.fnorm(by); c = cx.corners(); out = X[c[by]].mean(1) - X[m]; ok = ((n * k).sum(1) <= SQUARE) & ((out * n).sum(1) < 0)  # the second: an outside edge, its other face turns away from the contact
            a, b, m, own, n = a[ok], b[ok], m[ok], own[ok], n[ok]
            if not len(a): continue
            q = _through(cx, Z.brow[body], X[c[own]].mean(1)[(i := int(np.argmin(np.linalg.norm(X[m] - at, axis=1))))], n[i]), _through(cx, Z.brow[other], X[c[own]].mean(1)[i], -n[i])
            if None in q: continue
            w = float(f"{min(q) / SHARE:.3g}"); d, ins, _, _ = cx.cover(cx.used[m], np.asarray(g)); ra, rb, rm_, _, _ = _sides(cx, np.asarray(g))
            on = ins & (d <= 0.05 * w)
            if len(ra): on &= _tree(_line(X, ra, rm_, rb).reshape(-1, 3)).query(X[m])[0] > 0.1 * w
            if not on.any(): continue
            a, b, m, n = a[on], b[on], m[on], n[on]; L = _line(X, a, m, b); D = np.linalg.norm(L - at, axis=2); i = int(np.argmin(D.min(1))); e = float(D[i].min())
            if e > max(w, Z.size) or best and e >= best[0]: continue
            j = int(np.argmin(D[i])); t = L[i, min(j + 1, 16)] - L[i, max(j - 1, 0)]; same = _chains(X, a, b); P = L[same == same[i]].reshape(-1, 3)
            best = e, {"name": it["name"], "contact": it["name"], "width": w, "points": P, "centre": L[i, j], "tangent": t / np.linalg.norm(t), "normal": n[i], "bodies": [it["sb"], it["mb"]]}
    return best[1] if best else None

def boxes(e, s):  # the mesh.local entries of an edge mesh with elements of s widths, 0.6 widths above and below the contact face: 2.5 widths each way around the highest stress, and along the piece of the edge that presses hardest. That piece gets elements of 0.6 and 0.4 widths: its pressure is a mean over the whole width, and with 0.25 the mesh had 1.7 times the points
    w, n = e["width"], np.abs(e["normal"]); f = np.sqrt(np.maximum(1 - n * n, 0)); made = lambda lo, hi: {k: [float(a), float(b)] for k, a, b in zip("xyz", lo, hi)}; h = w * (2.5 * f + 0.6 * n); o = [{"box": made(e["centre"] - h, e["centre"] + h), "size_mm": s * w}]
    if e.get("hardest") is not None: P = e["points"]; P = P[np.linalg.norm(P - e["hardest"], axis=1) <= (SHARE / 2 + 0.5) * w]; h = w * (1.25 * f + 0.6 * n); o += [{"box": made(P.min(0) - h, P.max(0) + h), "size_mm": (0.2 + 0.8 * s) * w}] if len(P) else []
    return o

def rounded(Z, at):  # the highest stress sits in a contact and no square edge presses there, on either side: a finer mesh settles it, and nobody is told to round what is round. at: stress_at of the level
    cx, X, p = Z.cx, Z.X, np.asarray(at["xyz"], float); its = [it for it in cx.items if it["type"] == "contact" and it["name"] == at.get("connection") and "sb" in it] if cx and not at.get("thread") else []
    for it in its:
        for f, g in ((it["fs"], it["fm"]), (it["fm"], it["fs"])):
            a, b, m, own, by = _sides(cx, np.asarray(f))
            if not len(a): continue
            d, ins, _, _ = cx.cover(cx.used[m], np.asarray(g)); q = ((cx.fnorm(own) * cx.fnorm(by)).sum(1) <= SQUARE) & ins & (d <= 0.05 * Z.size)
            if q.any() and np.linalg.norm(_line(X, a[q], m[q], b[q]) - p, axis=2).min() <= Z.size: return False
    return bool(its)

def _read(Z, F, P, body="PART"):  # nodal fields F (k, nodes) at the points P inside the body, by the shape functions of its elements: (k, points), nan where a point is outside
    r0, r1 = Z.bel[body]; lo, hi = P.min(0) - 2 * Z.size, P.max(0) + 2 * Z.size; R = Z.row(Z.conn[r0:r1]); m = Z.X[R[:, :4]].mean(1); R = R[((m >= lo) & (m <= hi)).all(1)]; V = Z.X[R[:, :4]]; cen = V.mean(1)
    J = np.linalg.inv(np.stack([V[:, 1] - V[:, 0], V[:, 2] - V[:, 0], V[:, 3] - V[:, 0]], 2)); k = min(60, len(R)); near = _tree(cen).query(P, k=k)[1].reshape(len(P), k)
    l = np.einsum("pkij,pkj->pki", J[near], P[:, None] - V[near][:, :, 0]); l = np.concatenate([1 - l.sum(2, keepdims=True), l], 2); i = np.argmax(l.min(2), 1); s = np.arange(len(P)); l, e = l[s, i], R[near[s, i]]
    N = np.concatenate([l * (2 * l - 1), 4 * np.stack([l[:, a] * l[:, b] for a, b in ((0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3))], 1)], 1)
    return np.where(l.min(1) > -0.02, (F[:, e] * N).sum(2), np.nan)

def places(e):  # the fixed points of both edge meshes: (along the edge, in the band beside it), 1.5 widths each way from the centre
    w = e["width"]; P = e["points"]; P = P[np.linalg.norm(P - e["centre"], axis=1) <= 1.5 * w]; P = P[_thin(P, w / 20)]; n = e["normal"]; Q = []
    T = _tree(e["points"])
    for p in P[::3]:
        l = e["points"][T.query_ball_point(p, 0.3 * w)] - p; t = l[int(np.argmax((l * l).sum(1)))]; t = t / np.linalg.norm(t); s = np.cross(n, t)
        Q += [p + r * w * (math.cos(g) * s + math.sin(g) * n) for r in (0.25, 0.31, 0.37, 0.43, 0.5) for g in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    return P, np.array(Q)

def _thin(P, d):  # rows of P at least about d apart
    return np.unique(np.round(P / d).astype(np.int64), axis=0, return_index=True)[1]

def compare(e, runs, body="PART"):  # runs: [(Z, stresses per step)] of the two edge meshes -> (growth %, change of the band %, [edge means], [band means]) of the step with the highest stress at the edge
    P, Q = places(e); V = []
    for Z, S in runs:
        F = np.array([mises(s) for s in S]); V.append((_read(Z, F, P, body), _read(Z, F, Q, body)))
    ok = [np.isfinite(V[0][j][0]) & np.isfinite(V[1][j][0]) for j in (0, 1)]
    if ok[0].sum() < 5 or ok[1].sum() < 20: return None
    m = np.array([[v[j][:, ok[j]].mean(1) for j in (0, 1)] for v in V]); k = int(np.argmax(m[1, 0])); g = 100 * (m[1, :, k] / m[0, :, k] - 1)
    return float(g[0]), float(g[1]), m[:, 0, k].tolist(), m[:, 1, k].tolist()

def region(e): return {"region": {"contact_edge": e.get("curve") or e["name"]}, "distance_mm": e["width"]}  # curve: the edge of a mating part, whose joint may have one of the Part too

def beside(Z, S, e, probe, body, q=1):  # per step the largest stress of a mating part outside q widths of the edge: [(MPa, place, row of the mesh point)]. probe: its nodes that its own criteria leave in
    import zones
    X = [{**region(e), "distance_mm": q * e["width"]}]; m = probe & ~zones.mask(Z, X[0], body); o = []
    for f in map(mises, S): i = int(np.argmax(np.where(m, f, -1.0))); a = (float(f[i]), Z.X[i], i) if m.any() else (0.0, Z.X[0], 0); r = zones.edge(Z, X, probe, f, body); o.append(r if r and r[0] > a[0] else a)
    return o

def outside(Z, S, excl, e, probe):  # the largest stress of the probe's nodes outside half, one and two widths of the edge, with everything else that is left out: from one result
    import zones
    rest = [x for x in excl if x != region(e)]; F = [mises(s) for s in S]; o = []
    for q in (0.5, 1, 2):
        X = [*rest, {**region(e), "distance_mm": q * e["width"]}]; m = probe.copy()
        for x in X: m &= ~zones.mask(Z, x)
        o.append(max(max(float(f[m].max()) if m.any() else 0.0, (r[0] if (r := zones.edge(Z, X, probe, f)) else 0.0)) for f in F))
    return o

def inner(Z, S, excl, e, probe):  # the largest stress between half a width and one width from the edge around its highest place, on the finer edge mesh. On a mesh of the whole part the elements there are as large as that half width and carry the stress of the edge itself: the lap joint had 169 to 175 MPa on elements of 0.36 to 0.53 mm, 154 on 0.25 mm
    import zones
    d = _tree(e["points"]).query(Z.X)[0]; w = e["width"]; m = probe & (d >= w / 2) & (d < w) & (np.linalg.norm(Z.X - e["centre"], axis=1) <= 2 * w)
    for x in excl: m &= ~zones.mask(Z, x)
    return max(float(mises(s)[m].max()) for s in S) if m.any() else None

def own(Z, S, e, probe, excl, body="PART"):  # the real stress inside the strip, on an edge mesh: per step the largest one on a rounding, hole or step of the body that begins there, [[MPa, place], ...], [] without one. Within 2.5 widths of the centre, where the elements are small. The contact face and the faces the edge lies on or ends at carry the stress of the edge
    import zones
    cx, w = Z.cx, e["width"]; it = next(i for i in cx.items if i["type"] == "contact" and i["name"] == e["contact"]); c = cx.corners(); T, P = _tree(e["points"]), e["points"]; d, j = T.query(Z.X); near = np.linalg.norm(Z.X - e["centre"], axis=1) <= 2.5 * w
    r0, r1 = Z.brow[body]; f = np.nonzero((c[:, 0] >= r0) & (c[:, 0] < r1) & near[c].any(1))[0]; ids = (Z.cad.get(body) or arrays.Faces([], [])).of(cx.bc3[f]); R = np.concatenate([c[f], cx.row(cx.bm3[f])], 1)
    on = d <= 0.02 * w
    for i in np.nonzero(near & ~on & (d <= 0.5 * w))[0]: l = P[T.query_ball_point(P[j[i]], 0.3 * w)] - P[j[i]]; t = l[int(np.argmax((l * l).sum(1)))]; v = Z.X[i] - P[j[i]]; on[i] = np.linalg.norm(np.cross(t, v)) <= 0.02 * w * np.linalg.norm(t)  # straight on past its end: find() drops the last piece before a side face
    touch = np.isin(f, np.concatenate([np.asarray(it["fs"]), np.asarray(it["fm"])])) | on[R].any(1); m = np.zeros(len(Z.X), bool); m[R[~np.isin(ids, [-1, *ids[touch]])]] = True; m &= near & probe & (d < w)
    for x in excl: m &= ~zones.mask(Z, x, body)
    return [[float(f_[i]), Z.X[i].tolist()] for f_ in map(mises, S) for i in [int(np.argmax(np.where(m, f_, -1.0)))]] if m.any() else []

def counted(e, top):  # that stress when it is higher than top, the largest one outside: {"MPa", "xyz", "step": its number, "change_pct": between the two edge meshes, "say"}, else None
    if not (o := e.get("own")) or not o[1]: return None
    k = max(range(len(o[1])), key=lambda i: o[1][i][0]); v, at = o[1][k]; was = max((x for x, _ in o[0]), default=0.0)
    return {"MPa": v, "xyz": at, "step": k, "change_pct": 100 * (v / was - 1) if was > 0 else math.inf, "say": lambda s: s.replace("the largest stress outside", "the largest stress that counts") + f" A rounding, hole or step begins inside that strip. Its stress of {v:.4g} MPa is a real one, so it counts too, and it is the largest."} if v > top else None

def hardest(M, p, A, r):  # the largest mean of the pressures p (areas A) at the points M over a piece of the edge that reaches r to each side of a point: a mean over the whole edge would hide a load on one end of it
    pa = p * A; v = [float(pa[i].sum() / A[i].sum()) for i in _tree(M).query_ball_point(M, r)]; i = int(np.argmax(v)) if v else None; return (v[i], M[i]) if v else (0.0, None)  # and where that is

def pressure(Z, e, steps):  # (MPa, the middle of that piece): the contact pressure on the part of the band that touches: the mean over the piece of the edge, as long as the thinner plate is thick, that presses hardest, the largest of all steps
    import connections
    it = next(i for i in Z.cx.items if i["type"] == "contact" and i["name"] == e["contact"]); M = Z.X[Z.row(it["mids"])].reshape(-1, 3); near = _tree(e["points"]).query(M)[0] <= e["width"]; A = np.repeat(it["A"] / 3, 3); best = 0.0, None
    for k in range(1, steps + 1):
        b = connections.press_of(Z.cx, Z.dat0, it, k)
        if b: p = connections.pressures(it, b).ravel(); w = near & (p > 0); best = max(best, hardest(M[w], p[w], A[w], SHARE / 2 * e["width"]), key=lambda v: v[0]) if w.any() else best
    return best

def keep(e): return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in e.items()}  # for the stamp of the solved levels
def again(o): e = {k: np.array(v) if k in ("points", "centre", "tangent", "normal", "hardest") and v is not None else v for k, v in o.items()}; CURVES[e.get("curve") or e["name"]] = e["points"]; return e
