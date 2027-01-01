"""Heat: temperatures, steady or over time (`thermal`), and the stresses they cause (`thermal_stress`). CONTRACT.md "More analyses" is
the format. engine.py meshes, solves and judges; this file writes the heat part of the deck and reads the heat part of the results.
Deck units: mW, mm, C, s and t, so k in W/(m K) keeps its number, h in W/(m2 K) and q in W/m2 are x 1e-3, W x 1e3, c in J/(kg K) x 1e6."""
import math
import numpy as np
import materials, nonlinear, oskit, strength
from arrays import det3

ANALYSES = ("thermal", "thermal_stress")
LOADS = ("film", "heat_flux", "heat_power")
ALL, POINTS = "HT_ALL", "HT_TP"  # every node (the start temperature); the result times
SHOWN = 20  # result times drawn in the 3D view
ROOM = 20  # C: the single values of a material hold there, and its mean expansion counts from there, as in data sheets
WARM = (80.0, 40.0)  # C: up to here a strength at room temperature is taken as it is: metals and other stiff materials, plastics (E under 10 GPa)
MAX_BYTES = 3e9  # a result file larger than this is refused before the solve


# --- setup --------------------------------------------------------------------------------------------------------------------------
def times(S):  # the result times in s, or None for a steady run
    t = S.get("time")
    if not t or S.get("analysis") not in (*ANALYSES, "transient"): return None
    o, end = t.get("outputs", 20), float(t["end_s"])
    ts = [end * (k + 1) / o for k in range(o)] if isinstance(o, int) else [float(x) for x in o]
    return ts if ts[-1] >= end * (1 - 1e-9) else ts + [end]


def too_big(n, size): return f"{n} result times would write about {size / 1e9:.0f} GB of results. Ask for fewer times, or set a larger element size."


def frame_names(S): return ["steady"] if (ts := times(S)) is None else [f"t={t:.6g} s" for t in ts]


def start(S, key): return float((S.get("thermal") or {}).get(key, 20))


def fill(S):  # a value given only in by_temperature gets its single value at 20 C, for the checks and stiffnesses that take one number; rows with a curve but no yield strength get one: where their curve begins, in ratio to the material's single number at 20 C
    for m in [S.get("material"), *(mp.get("material") for mp in S.get("mating_parts", []))]:
        if (rows := (m or {}).get("by_temperature")) and "plastic_curve" in rows[0] and "yield_MPa" not in rows[0]:
            y = [r["plastic_curve"][0][0] for r in rows]; f = m["yield_MPa"] / float(np.interp(20.0, [r["T_C"] for r in rows], y)) if "yield_MPa" in m else 1.0
            for r, v in zip(rows, y): r["yield_MPa"] = v * f
        for k in (m or {}).get("by_temperature") and m["by_temperature"][0] or []:
            if k not in ("T_C", "plastic_curve") and k not in m: m[k] = float(at_temperature(m, k, 20.0))


def at_temperature(m, key, T):  # a material value at the temperatures T: linear between the by_temperature rows, constant outside
    rows = m.get("by_temperature") or []
    if not rows or key not in rows[0]: return np.full(np.shape(T), float(m[key]))
    return np.interp(T, [r["T_C"] for r in rows], [r[key] for r in rows])


def curve_at(c, t): return 1.0 if c is None else float(np.interp(t, [p[0] for p in c], [p[1] for p in c]))


def _tab(v): return None if v is None else tuple((float(a), float(b)) for a, b in v)


# --- loads --------------------------------------------------------------------------------------------------------------------------
def conducts(c): return c["type"] == "bonded" or c["type"] == "contact" and "conductance_W_m2K" in c


def split(S):  # (the mechanical loads as one entry each, so each keeps its own curve; the heat loads with their place in `loads`). A `force` is spread like `distributed`: the rigid body it has in a static run would stop its region from expanding
    ls = [(i, {**l, "type": "distributed"} if l["type"] == "force" else l) for i, l in enumerate(S.get("loads", []))]
    return [{"name": str(i), "loads": [l]} for i, l in ls if l["type"] not in LOADS], [(i, l) for i, l in ls if l["type"] in LOADS]


def face_area(P):  # P (n, 6, 3): corners, then midsides 12 23 31 -> the area of each curved face, by the 3-point rule the solver uses for its fluxes
    A = np.zeros(len(P))
    for r, s in ((1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3)):
        q = 1 - r - s
        dr = np.array([1 - 4 * q, 4 * r - 1, 0, 4 * (q - r), 4 * s, -4 * s]); ds = np.array([1 - 4 * q, 0, 4 * s - 1, -4 * r, 4 * r, 4 * (q - s)])
        A += np.linalg.norm(np.cross(np.einsum("i,nik->nk", dr, P), np.einsum("i,nik->nk", ds, P)), axis=1) / 6
    return A


def volume(P):  # P (n, 10, 3): tet10 nodes in gmsh order -> the volume of all elements, by the 4-point rule
    V, mid = 0.0, ((0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3))
    for L in np.where(np.eye(4) > 0, .5854101966, .1381966011):
        d = np.zeros((10, 4)); d[range(4), range(4)] = 4 * L - 1
        for k, (i, j) in enumerate(mid): d[4 + k, i], d[4 + k, j] = 4 * L[j], 4 * L[i]
        V += np.abs(det3(np.einsum("ik,nij->nkj", d[:, 1:] - d[:, :1], P))).sum() / 24
    return float(V)


def loads(E, S, tag, Z, items, nset, LFc, MID):  # Z.heat: temperatures, fluxes and films as the deck needs them; items: from split()
    X, conn, row, multi = Z.X, Z.conn, Z.row, len(Z.brow) > 1
    temp, flux, film, seen = [], [], [], {}
    for i, b in enumerate(S["bcs"]):
        if "temperature_C" in b:
            v = b["temperature_C"]; nm, m = nset(b["region"], f"BC{i}"); temp.append((nm, m, _tab(v) if isinstance(v, list) else float(v)))
    for i, l in items:
        c, info = _tab(l.get("curve")), {"type": l["type"]}
        if "body" in l:
            r0, r1 = Z.bel[l["body"]] if multi else (0, len(conn)); V = volume(X[row(conn[r0:r1])])
            flux.append(((l["body"] if multi else "EALL", "BF"), l["power_W"] * 1e3 / V, c)); Z.linfo.append({**info, "body": l["body"], "volume_mm3": V, "power_W": l["power_W"]}); continue
        nm, m = nset(l["region"], f"LD{i}"); fs, ws, area = [], [], 0.0  # ws: what a border inside the face makes of each element face (areas.share)
        for w, (k, (a, b, c_), sel, p0, p1, p2, _) in Z.by_area({"film": "cooling", "heat_flux": "heat flow"}.get(l["type"], "heat"), l["region"], LFc(m, l["region"])):
            md = lambda p, q: X[row(conn[sel, MID[(min(p, q), max(p, q))]])]
            area += w * float(face_area(np.stack([p0, p1, p2, md(a, b), md(b, c_), md(a, c_)], 1)).sum()); fs += [(int(e) + 1, k) for e in sel]; ws += [w] * len(sel)
        if not fs: E.die(5, "setup", f"The heat load on {nm} has no whole face to act on. Pick whole faces for it.", f"[{tag}] {l['type']} region {nm} has no element faces with all 3 corner nodes inside")
        if l["type"] == "film":
            for f in fs:
                if (o := seen.setdefault(f, i)) != i: E.die(5, "setup", f"Two air or liquid coolings share faces of {nm}, and a face takes one. Give them different faces, or make them one.", f"[{tag}] loads[{o}] and loads[{i}] are both film loads and share faces of {nm}: a face takes one film. Give the regions no common face, or one film with the summed h_W_m2K")
            sk = l["sink_C"]; film += [([f for f, x in zip(fs, ws) if x == w], _tab(sk) if isinstance(sk, list) else float(sk), w * l["h_W_m2K"] * 1e-3, c) for w in dict.fromkeys(ws)]; info.update(h_W_m2K=l["h_W_m2K"], sink_C=sk)
        else:
            q = l["q_W_m2"] * 1e-3 if l["type"] == "heat_flux" else l["power_W"] * 1e3 / area
            flux += [((e, f"S{k}"), w * q, c) for (e, k), w in zip(fs, ws)]; info.update({k_: l[k_] for k_ in ("q_W_m2", "power_W") if k_ in l})
        E.log("mesh", f"[{tag}] {l['type']} on {nm}: {len(fs)} faces, area {area:.4g} mm2")
        Z.linfo.append({**info, "region": nm, "faces": len(fs), "area_mm2": area})
    Z.heat = {"temp": temp, "flux": flux, "film": film}
    if Z.cx:
        hot = np.zeros(len(Z.used), bool)
        for _, m, _ in temp: hot |= m
        Z.cx.hot = hot


def shut_in(names): return f"{', '.join(names)} can give {'its' if len(names) == 1 else 'their'} heat to nothing, so no steady temperature exists. Set a temperature or a cooling there, connect {'it' if len(names) == 1 else 'them'} to a part that has one, or solve over time."


def check_bodies(E, S, tag, Z, creg):  # a steady run: every body, and every separate piece of one, needs a way for its heat to a fixed temperature or a film
    if times(S): return
    lab, name = E.mesh_pieces(Z)
    if len(name) == 1: return
    at = lambda m: set(np.unique(lab[m]).tolist()); nn = 3 if Z.sh else 4
    has = set().union(*(at(m) for _, m, _ in Z.heat["temp"]), *(at(Z.row(Z.conn[np.array([e for e, _ in fs]) - 1, :nn])) for fs, *_ in Z.heat["film"]))
    links = [at(creg(c, "a")) | at(creg(c, "b")) for c in S.get("connections", []) if conducts(c)]
    if cold := [E.assembly.called(name[k]) for k in E.assembly.adrift(list(name), links, has)]:
        E.die(5, "setup", shut_in(cold), f"[{tag}] {', '.join(cold)} cannot give heat to anything: no temperature_C, no film and no connection that passes heat (bonded, or a contact with conductance_W_m2K) to a body that has one, so its steady temperature has no fixed level. Add one of these, or run over time")


# --- deck ---------------------------------------------------------------------------------------------------------------------------
def dt(S, size):  # the longest step on a level: dt_s on the coarse mesh, finer in the ratio of the element sizes, so the two levels also show what the time step does
    return S["time"]["dt_s"] * min(1.0, size / S["mesh"]["size_mm"])


def material(name, m, S):  # one *MATERIAL block, with a row per temperature where by_temperature gives one
    rows, on = m.get("by_temperature") or [], S["analysis"] == "thermal_stress"
    own = m.get("orthotropic") or {}  # 3 numbers in the directions of the material win over its single number
    def card(head, *ks):
        if (k := ks[0][0]) in own: return [head.replace(",", ", TYPE=ORTHO,", 1) if "," in head else head + ", TYPE=ORTHO", ", ".join(f"{v:.9g}" for v in own[k])]
        if not any(k in m or rows and k in rows[0] for k, _ in ks): return []
        if rows and any(k in rows[0] for k, _ in ks): return [head] + [", ".join(f"{r.get(k, m.get(k, 0)) * u:.9g}" for k, u in ks) + f", {r['T_C']:.9g}" for r in rows]
        return [head, ", ".join(f"{m[k] * u:.9g}" for k, u in ks)]
    out = ["*MATERIAL, NAME=" + name]
    if on: out += nonlinear.elastic(m, S) + card(f"*EXPANSION, ZERO={ROOM:g}", ("expansion_per_K", 1))  # the rows are mean values from room temperature; the strain at the start temperature (reference_C, job) is taken off by the solver
    out += card("*CONDUCTIVITY", ("conductivity_W_mK", 1))
    if times(S): out += card("*SPECIFIC HEAT", ("specific_heat_J_kgK", 1e6))
    if times(S) or m.get("density_t_mm3") and any(l["type"] in ("centrifugal", "gravity") for l in S.get("loads", [])): out += ["*DENSITY", f"{m['density_t_mm3']:.9g}"]
    return out


def merge(items):
    """[(place, value, curve)] -> [(curve, [(place, value)])] with every place in one group: CalculiX keeps one amplitude per place, so
    loads with different curves on one place are added up over time and get a curve of their own."""
    by, out = {}, {}
    for k, v, c in items: by.setdefault(k, []).append((v, c))
    for k, vs in by.items():
        if len({c for _, c in vs}) == 1: v, c = sum(v for v, _ in vs), vs[0][1]
        else: v, c = 1.0, tuple((t, sum(v_ * curve_at(c_, t) for v_, c_ in vs)) for t in sorted({0.0} | {p[0] for _, c_ in vs for p in c_ or ()}))
        out.setdefault(c, []).append((k, v))
    return list(out.items())


def mechanical(Z, start=""):  # start: only the entries whose name begins with it; the mechanical loads of a run over time or with temperatures: [(card, curve, rows)]
    out = []
    for kw, k in (("*CLOAD", 0), ("*DLOAD", 1)):
        it = []
        for i, st in enumerate(Z.stp):
            if not st["loads"] or not st["name"].startswith(start): continue  # an entry without a load is a preload step
            for x in Z.sl[i][k]:
                f = x.split(", "); it.append(((f[0], f[1]) if k == 0 or f[1] not in ("CENTRIF", "GRAV") else (f[0], f[1], i, *f[3:]), float(f[2]), _tab(st["loads"][0].get("curve"))))
        out += [(kw, c, [", ".join([p[0], p[1], f"{v:.9g}", *p[3:]]) for p, v in rows]) for c, rows in merge(it)]
    mv = [((ns, d + 1), l["vector"][d], _tab(l.get("curve"))) for st in Z.stp if st["name"].startswith(start) for l in st["loads"] if l["type"] == "move" for ns, ds in [Z.sup.sets[l["support"]]] for d in ds]  # supports that move
    return out + [("*BOUNDARY", c, [f"{ns}, {d}, {d}, {v:.9g}" for (ns, d), v in rows]) for c, rows in merge(mv)]


def job(E, S, tag, Z, prints):  # (lines before the steps, the steps)
    ts, H, mech = times(S), Z.heat, S["analysis"] == "thermal_stress"; Z.look = bool(ts) and tag == "coarse"; al = nonlinear.points(S, Z)[0] if ts else []
    card = "*UNCOUPLED TEMPERATURE-DISPLACEMENT" if mech else "*HEAT TRANSFER"
    if ts:
        per = 90 if not mech else 250  # bytes a node takes in the result file per result time
        if (n := len(al) * (len(Z.used) * per + (nonlinear.point_bytes(S, Z) if mech else 0))) > MAX_BYTES: E.die(5, "setup", too_big(len(ts), n), f"[{tag}] {len(ts)} result times on {len(Z.used):,} nodes would write about {n / 1e9:.0f} GB of results: ask for fewer in time.outputs, or raise mesh.size_mm")
    amps, end = {}, ts[-1] if ts else 1.0
    def amp(c, par="AMPLITUDE"):  # over time every load names its amplitude, so nothing is left to a solver's default ramp
        if not ts: return ""
        c = c or ((0.0, 1.0), (end, 1.0))
        return f", {par}={amps.setdefault(c, f'HT_A{len(amps) + 1}')}"
    L = []
    def block(card, c, rows): L.append(card + amp(c)); L.extend(rows)
    for nm, _, v in H["temp"]: block("*BOUNDARY", v if isinstance(v, tuple) else None, [f"{nm}, 11, 11, {1 if isinstance(v, tuple) else v:.9g}"])
    for kw, c, rows in mechanical(Z): block(kw, c, rows)
    for c, rows in merge(H["flux"]): block("*DFLUX", c, [f"{p[0]}, {p[1]}, {v:.9g}" for p, v in rows])
    for fs, sink, h, c in H["film"]:
        tab = isinstance(sink, tuple)
        L.append("*FILM" + amp(sink if tab else None) + amp(c, "FILM AMPLITUDE")); L += [f"{e}, F{k}, {1 if tab else sink:.9g}, {h:.9g}" for e, k in fs]
    fq = f", TIME POINTS={POINTS}" if ts else ", FREQUENCY=1000"
    if ts: d = dt(S, Z.size); head = [f"*STEP, INC={int(10 * (end / d + len(al))) + 100}" + nonlinear.follow(S), card, f"{min(d, end):.9g}, {end:.9g}, {1e-6 * d:.9g}, {d:.9g}"]
    else: head = [f"*STEP, INC={nonlinear.most(S)}" + nonlinear.follow(S), card + ", STEADY STATE", "0.1, 1., 1e-5, 0.5" if Z.nl else "1., 1."]
    out = [*(["*NODE FILE" + fq, "U, NT", "*EL FILE" + fq, nonlinear.outputs(S) + ", HFL"] if mech else ["*NODE FILE" + fq, "NT", "*EL FILE" + fq, "HFL"]), "*END STEP"]
    ref, ini = start(S, "reference_C"), start(S, "initial_C")
    T0 = ref if mech else ini  # CalculiX counts thermal strain from the start temperature, so a stress run starts at reference_C
    pre = []
    if mech and ts and ini != ref:  # a first step takes every node to initial_C (over time, not steady: CalculiX stops when a run changes from steady to transient); its result is dropped in fields()
        fr = ", FREQUENCY=1000"
        pre = ["*STEP, INC=200" + nonlinear.follow(S), card, "1., 1., 1e-6, 1.", "*BOUNDARY", f"{ALL}, 11, 11, {ini:.9g}", "*NODE FILE" + fr, "U, NT", "*EL FILE" + fr, nonlinear.outputs(S) + ", HFL", "*END STEP"]
        L = ["*BOUNDARY, OP=NEW", *Z.bc, *Z.rb, *L]
    Z.t0, Z.pre, Z.nt = 1.0 * bool(pre), bool(pre), len(al)
    if ts: nonlinear.write_frames(E, S, tag, Z)
    before = ["*INITIAL CONDITIONS, TYPE=TEMPERATURE", f"{ALL}, {T0:.9g}"]
    for c, nm in amps.items(): before += [f"*AMPLITUDE, NAME={nm}"] + [f"{t:.9g}, {v:.9g}" for t, v in c]
    if ts: before += [f"*TIME POINTS, NAME={POINTS}"] + [f"{t:.9g}" for t in al]
    return before, [*pre, *head, *L, *([p.replace("FREQUENCY=1000", fq[2:]) for p in prints] if mech else []), *out]


def for_calculix(S, deck):
    """CalculiX solves heat and stress of a metal that may yield in one system. One after the other it puts the new load of an increment on twice in the first try: a bar then
    yields at half its load and no increment settles, however small (found on a bar at one temperature, 12-24)."""
    if S.get("analysis") != "thermal_stress" or not nonlinear.plastic(S): return
    t = open(deck, encoding="utf-8").read(); n = t.replace("*UNCOUPLED TEMPERATURE-DISPLACEMENT", "*COUPLED TEMPERATURE-DISPLACEMENT")
    if n != t: oskit.write(deck, n)


# --- results ------------------------------------------------------------------------------------------------------------------------
def fields(E, S, tag, Z, B):  # [(temperature C, heat flux W/m2)] of the mesh nodes per result time; Z.stp, Z.eq ... then stand for the result times
    names = frame_names(S); al, ix = nonlinear.points(S, Z) if times(S) else (names, [0])
    if getattr(Z, "pre", False) and len(B.get("NDTEMP", [])) == len(al) + 1: B.update({k: v[1:] for k, v in B.items()}); Z.pre = False
    if len(ix) < len(al) == len(B.get("NDTEMP", [])) and all(len(v) in (0, len(al)) for v in B.values()): Z.between = nonlinear.between(S, Z, B, al, ix); B.update({k: [v[i] for i in ix] for k, v in B.items() if v})
    nt, fx = B.get("NDTEMP", []), B.get("FLUX", [])
    if len(nt) != len(names) or len(fx) != len(names): E.die(2, "results", E.NO_RESULT, f"[{tag}] the result has {len(nt)} temperature and {len(fx)} heat flux fields for {len(names)} result time(s); see fea/{tag}/{Z.solver.log}")
    def at(b, k):
        b = b[np.argsort(b[:, 0])]; r = np.minimum(np.searchsorted(b[:, 0], Z.used), len(b) - 1)
        if (b[r, 0] != Z.used).any(): E.die(2, "results", E.NO_RESULT, f"[{tag}] the result has no temperature or heat flux for node {int(Z.used[b[r, 0] != Z.used][0])}")
        return b[r, 1:1 + k]
    TA = [(at(a, 1)[:, 0], at(b, 3) * 1e3) for a, b in zip(nt, fx)]
    if not all(np.isfinite(t).all() and np.isfinite(q).all() for t, q in TA): E.die(2, "results", E.NO_RESULT, f"[{tag}] the temperatures or heat fluxes are not finite; see fea/{tag}/{Z.solver.log}")
    frames(S, Z)
    return TA


def frames(S, Z):  # Z.stp, Z.eq ... were one entry per load and stand for the result times from here on
    names = frame_names(S)
    ts, mech = times(S) or [None], [(st["name"], _tab(st["loads"][0].get("curve"))) for st in Z.stp if st["loads"]]
    eq, eqg, remo, P, led = {}, {}, {}, {}, {}
    for nm, t in zip(names, ts):
        f = {n: 1.0 if t is None else curve_at(c, t) for n, c in mech}
        eq[nm] = [sum((f[n] * Z.eq[n][j] for n in f if n in Z.eq), np.zeros(3)) for j in (0, 1)]
        eqg[nm] = sum(abs(f[n]) * Z.eqg[n] for n in f if n in Z.eqg)
        P[nm] = sum((f[n] * Z.sup.P[n] for n in f if n in Z.sup.P), np.zeros((len(Z.used), 3)))
        led[nm] = [{**l, "f": f[n] * l["f"], "m": f[n] * l["m"]} for n in f for l in Z.sup.led.get(n, ())]
        for k, v in Z.remo.items():
            for n, r in v.items(): remo.setdefault(k, {})[nm] = {**r, "force": [f[n] * x for x in r["force"]], "moment": [f[n] * x for x in r["moment"]]}
    Z.fac = [[1.0 if t is None else curve_at(c, t) for _, c in mech] for t in ts]  # what each entry of Z.sl counts at each result time
    Z.stp, Z.eq, Z.eqg, Z.remo, Z.sup.P, Z.sup.led = [{"name": n} for n in names], eq, eqg, remo, P, led


def frame_prints(S, Z, dat):  # the printed tables with the number of the result time in place of the time, as the steps of a static run have it
    ts = times(S)
    if not ts: return {k: [(1, v[-1][1])] for k, v in dat.items() if v}
    out, a = {}, np.array(ts) + Z.t0
    for k, v in dat.items():
        for t, d in v:
            j = int(np.argmin(np.abs(a - t)))
            if abs(a[j] - t) < min(1e-4 * a[-1], 0.2 * dt(S, Z.size)): out.setdefault(k, []).append((j + 1, d))
    return out


def probe_values(E, S, rm, SA, TA, xf={}):  # {result time: {probe: value}}
    def val(p, k):
        if p["field"] in xf: return nonlinear.value(xf, p, k)
        if p["field"] == "T": return TA[k][0]
        if p["field"] == "HFL": q = TA[k][1]; return np.linalg.norm(q, axis=1) if p["comp"] == "qmag" else q[:, "xyz".index(p["comp"][1])]
        return E.fieldval(*SA[k], p["field"], p["comp"])
    ms = {n: rm(p["region"]) for n, p in S.get("probes", {}).items()}
    return {nm: {n: E.reduce(val(p, k)[ms[n]], p["reduce"], n) for n, p in S.get("probes", {}).items()} for k, nm in enumerate(frame_names(S))}


def pick(ts, p, v):  # the value of a probe out of its history
    w = p.get("time")
    return v[-1] if w is None else {"max": max, "min": min}[w](v) if isinstance(w, str) else v[int(np.argmin(np.abs(np.array(ts) - w)))]


def results(S, Z, TA, per, part):  # the probes and the keys `history` and `temperature` of a level
    ts, names = times(S), frame_names(S); hist = {n: [per[k][n] for k in names] for n in S.get("probes", {})}
    out = {"probes": {n: pick(ts, p, hist[n]) for n, p in S.get("probes", {}).items()}}
    ip = np.nonzero(part)[0]; hi = [float(t[ip].max()) for t, _ in TA]; k = int(np.argmax(hi)); j = ip[int(np.argmax(TA[k][0][ip]))]
    out["temperature"] = {"value": hi[k], "at": {"node": int(Z.used[j]), "xyz": [round(float(c), 3) + 0.0 for c in Z.X[j]], **({"time_s": ts[k]} if ts else {})}}
    out["_T_span"] = max(hi + [v for v in _sources(S)]) - min([float(t[ip].min()) for t, _ in TA] + _sources(S))
    if ts: out["history"] = {"times_s": ts, "probes": hist, "T_min_C": [float(t[ip].min()) for t, _ in TA], "T_max_C": hi}
    return out


def _sources(S):  # every temperature the setup names: the start (over time), set temperatures, fluids
    out = [start(S, "initial_C")] if times(S) else []
    for v in [b["temperature_C"] for b in S["bcs"] if "temperature_C" in b] + [l["sink_C"] for l in S.get("loads", []) if l["type"] == "film"]: out += [float(p[1]) for p in v] if isinstance(v, list) else [float(v)]
    return out


def change(S, co, fi, ch):  # coarse to fine change of the temperature probes in % of the largest temperature difference of the run: a % of a number in C would depend on where 0 C lies
    span = max(co["_T_span"], fi["_T_span"], 1.0)
    return {n: 100 * (fi["probes"][n] - co["probes"][n]) / span for n in ch if S.get("probes", {}).get(n, {}).get("field") == "T"}


def level_result(S, lv):  # {"temperature": the hottest node of the Part against criteria.T_max_C}, or {} without that limit
    lim = (S.get("criteria") or {}).get("T_max_C"); t = lv.get("temperature")
    return {} if lim is None or not t else {"temperature": {"value": t["value"], "limit": lim, "pass": t["value"] <= lim, "at": t["at"]}}


def yields(S, TA):  # the Part's yield strength at each node and result time, or None when it does not depend on the temperature
    m = S["material"]
    return [at_temperature(m, "yield_MPa", t) for t, _ in TA] if m.get("brittle") is not True and "orthotropic" not in m and "yield_MPa" in (m.get("by_temperature") or [{}])[0] else None


def hot_strength(S, Z, TA, called=str):
    """results.json `hot_strength`: the bodies that get warmer than their strength is known for; None when there is none or nothing judges a strength. Beyond the last row of by_temperature, and
    without rows, one constant value judges, although nearly every material is weaker in the heat. `pass` is None (no verdict, contract.near_limit; a fail stays a fail) when that value is the last
    row's or the shipped material's, which holds at room temperature. It is True when somebody typed a value of their own, which may be meant for that heat: then the words only say so."""
    own = {p["name"]: p.get("criteria") for p in S.get("mating_parts") or []}; rows_ = []
    if not TA or not any((c or {}).get("sf_required") or (c or {}).get("plastic_strain_max") for c in (S.get("criteria"), *own.values())): return None
    for name, m in Z.mats:
        soft = strength.yields(S, m); value = m.get("yield_MPa") if soft else strength.of(S, m)
        if not soft and not value: continue
        k = Z.bmask(name) if len(Z.mats) > 1 else slice(None); hot = max(float(t[k].max()) for t, _ in TA); r = m.get("by_temperature") or [{}]
        known = float(r[-1]["T_C"]) if not strength.ruled(m) and ("yield_MPa" in r[0] or soft and "plastic_curve" in r[0]) else None
        if hot <= (known + 5 if known is not None else WARM[m.get("E_MPa", 1e5) < 1e4]): continue
        q = materials.shipped(m.get("name")); typed = known is None and (not q or strength.limit(q, bool(S.get("shell"))) != strength.limit(m, bool(S.get("shell"))))
        rows_.append({"body": name, "material": m.get("name"), "hottest_C": hot, "known_to_C": known, "pass": True if typed else None})
    if not rows_: return None
    say = lambda r: f"{called(r['body'])[:1].upper()}{called(r['body'])[1:]} gets {r['hottest_C']:.0f} °C hot"; mat = lambda r: r["material"] or "its material"
    w = [f"{say(r)}, but the strength of {mat(r)} is only known " + (f"up to {r['known_to_C']:.0f} °C" if r["known_to_C"] is not None else "at room temperature") + "." for r in rows_ if r["pass"] is None]
    if w: w.append("Most materials get weaker in the heat, so the real safety factor can be lower. Enter the strength at that temperature, then check again.")
    w += [f"{say(r)}. Check that the strength of {mat(r)} is the one at {r['hottest_C']:.0f} °C." for r in rows_ if r["pass"]]
    return {"pass": True if all(r["pass"] for r in rows_) else None, "of": ["sf", *(f"body {r['body']}" for r in rows_ if r["pass"] is None)], "bodies": rows_, "words": " ".join(w)}


def warnings(S, Z, TA):  # what makes a level doubtful: temperatures nothing in the setup can cause, and tables faster than the time step
    out, ts = [], times(S)
    src = _sources(S)
    q = [v * f for _, v, c in Z.heat["flux"] for f in ([p[1] for p in c] if c else [1])]
    lo, hi = min(src), max(src); tol = max(0.02 * (hi - lo), 0.1)
    if q and max(q) > 0: hi = math.inf
    if q and min(q) < 0: lo = -math.inf
    k0, k1 = int(np.argmin([t.min() for t, _ in TA])), int(np.argmax([t.max() for t, _ in TA])); a, b = float(TA[k0][0].min()), float(TA[k1][0].max())
    if a < lo - tol or b > hi + tol:
        k, v, w = (k1, b, f"hotter than {hi:g} C") if b - hi > lo - a else (k0, a, f"colder than {lo:g} C")
        out.append({"code": "temperature_range", "msg": f"a node reaches {v:.4g} C" + (f" at {frame_names(S)[k]}" if ts else "") + f", but nothing in the setup is {w}: the mesh is too coarse for the steep temperatures there"
                    + (", so the early times near heated or cooled faces are not reliable. Use smaller elements there (mesh.local)" if ts else ". Use smaller elements there (mesh.local)")})
    return out + fast_tables(S, Z)


def fast_tables(S, Z):
    if not (ts := times(S)): return []
    d = dt(S, Z.size); tabs = [b["temperature_C"] for b in S["bcs"] if isinstance(b.get("temperature_C"), list)] + [l[k_] for l in S.get("loads", []) for k_ in ("curve", "sink_C") if isinstance(l.get(k_), list)]
    fast = [q_[0] - p_[0] for t in tabs for p_, q_ in zip(t, t[1:]) if p_[1] != q_[1] and p_[0] < ts[-1]]
    if not fast or min(fast) >= d * (1 - 1e-9): return []
    return [{"code": "time_step", "msg": f"a load or temperature changes within {min(fast):.4g} s, but the time step is up to {d:.4g} s, so the solver can step over that change. Set time.dt_s to {min(fast) / 2:.3g} or less"}]


def step_warning(S, co, fi, limit=0.05):  # the two levels differ in element size and in time step: a history that moves with them is not settled
    a, b = co.get("history"), fi.get("history")
    if not a or not b: return []
    T0, ts, worst = start(S, "initial_C"), b["times_s"], None
    prs = {n: (a["probes"].get(n), v) for n, v in b["probes"].items() if S["probes"][n]["field"] == "T"}
    for n, (u, v) in {**prs, "the hottest node": (a["T_max_C"], b["T_max_C"]), "the coldest node": (a["T_min_C"], b["T_min_C"])}.items():
        if not u or len(u) != len(v): continue
        u, v = np.array(u), np.array(v); k = int(np.argmax(np.abs(v - u))); sc = max(np.abs(v - T0).max(), np.ptp(v))
        if sc > 0.1 and (r := abs(v[k] - u[k]) / sc) > limit and (worst is None or r > worst[0]): worst = (r, n, ts[k], u[k], v[k], sc)
    if not worst: return []
    r, n, t, u, v, sc = worst
    return [{"code": "time_step", "msg": f"the temperatures over time still depend on the mesh and the time step: {n} at t={t:.6g} s is {u:.4g} C on the coarse level and {v:.4g} C on the fine one, {100 * r:.0f}% of its {sc:.4g} C change. Use a smaller time.dt_s and mesh.size_mm, or leave the first moments after a sudden change out of the result times"}]


# --- report -------------------------------------------------------------------------------------------------------------------------
def table_text(v, u): return f"{v:g} {u}" if not isinstance(v, list) else "a table over time (" + ", ".join(f"{b:g} {u} at {a:g} s" for a, b in v[:4]) + (", ..." if len(v) > 4 else "") + ")"


def load_text(l, w):
    on = f"body {l['body']}" if "body" in l else w(l.get("region")); f = f", x curve {l['curve']}" if l.get("curve") else ""
    if l["type"] == "film": return f"film on {on}, h {l['h_W_m2K']:g} W/(m2 K), fluid at {table_text(l['sink_C'], 'C')}{f}"
    return f"{l['type'].replace('_', ' ')} on {on}, " + (f"{l['q_W_m2']:g} W/m2" if "q_W_m2" in l else f"{l['power_W']:g} W") + f


def material_text(m):
    o = "".join(f", {t} {m[k]:g} {u}".rstrip() for k, t, u in (("conductivity_W_mK", "conductivity", "W/(m K)"), ("expansion_per_K", "expansion", "1/K"), ("specific_heat_J_kgK", "specific heat", "J/(kg K)")) if isinstance(m.get(k), (int, float)))
    r = m.get("by_temperature")
    return o + (f"; {', '.join(k for k in r[0] if k != 'T_C')} by temperature, {len(r)} rows from {r[0]['T_C']:g} to {r[-1]['T_C']:g} C" if r else "")


def run_text(S):
    t, mech = S.get("time"), S["analysis"] == "thermal_stress"
    return [(f"Over time: 0 to {t['end_s']:g} s from {start(S, 'initial_C'):g} C, time step up to {t['dt_s']:.4g} s on the coarse mesh and smaller in step with the elements on the fine one, {len(times(S))} result times." if t else "Steady temperatures.")
            + (f" No thermal strain at {start(S, 'reference_C'):g} °C." if mech else "")]
