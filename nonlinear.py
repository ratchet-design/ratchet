"""Nonlinear statics, material models and the response over time: plasticity, large deflection, rubber, orthotropic materials and the
`transient` analysis. CONTRACT.md "More analyses" is the format. engine.py meshes, solves and judges; this file writes these parts of the
deck and reads their results. Units mm, N, t, s, MPa."""
import json, math, os, re
import numpy as np
import assembly, connections, meshers, prebuckle, solvers, strength, supports, thermal, viz
from arrays import det3

G = 9806.65  # mm/s2
STATIC = "0.1, 1., 1e-5, 0.5"  # first, total, smallest and largest increment of a nonlinear static step
FIRST_TRY = "1., 1., 0.003, 1."  # the same for the first contact method while everything else is linear: the whole load at once, made smaller only where that does not settle. Starting at 0.1 and holding 0.5 took 43 iterations on a pin in a clevis and 46 on a bolted lap joint, the whole step 10 and 16, with the same forces and the peak stress within 0.4%. Runs that finish hardly ever go below 0.006 of the step; one that needs less goes on to the second method (connections.face_contact), which meets the same textbook cases
SECOND_TRY = "0.5, 1., 1e-5, 1."  # for the second one: it settles in a few iterations whatever the increment, and is made smaller where it does not. Two increments per step in place of four took half the time on a bolted lug, with the same stresses within 0.13% of the peak and the same friction and bolt forces in the textbook cases
MOST = 1000  # the most increments a setup can ask for: the deck writes its results every 1000 and at the end
CURVE_MIN = 1e-6  # plastic strain below this is solver noise
STRAIN_MAX = 0.01  # the plastic strain a body may reach when the setup asks for a safety factor and gives no limit of its own


# --- setup --------------------------------------------------------------------------------------------------------------------------
def materials(S): return [m for m in [S.get("material"), *(mp.get("material") for mp in S.get("mating_parts") or [])] if isinstance(m, dict)]
def rubber(S): return any("hyperelastic" in m for m in materials(S))
def runs(S): return S.get("analysis", "static") in ("static", "thermal_stress", "transient")
def large(S): return (runs(S) or bool(S.get("preload"))) and bool((S.get("nonlinear") or {}).get("large_deflection")) or runs(S) and rubber(S)  # before a vibration it is the preload step that deflects
def plastic(S): return runs(S) and bool((S.get("nonlinear") or {}).get("plasticity"))
def on(S): return large(S) or plastic(S)
def remotes(S, kind): return [l.get("name", l.get("region")) for s in [*(S.get("steps") or [S]), S.get("preload") or {}] for l in s.get("loads") or [] if l.get("type") == "remote" and (any(l.get("force") or []) or any(l.get("moment") or [])) and coupling(S, l) == kind]
def coupling(S, l):  # how a remote load holds its region. CalculiX does not turn a distributing coupling with the part. With yielding metal the fixed linear pattern of a distributing coupling can ask more than the yield stress of the edge of the region, which then has no state in balance although the section behind it still holds
    return "kinematic" if large(S) else l.get("coupling", "kinematic" if plastic(S) else "distributing")
def coupling_why(S, l):  # why the region is held rigid although the setup does not ask for it, or None
    if l.get("coupling") == coupling(S, l) or coupling(S, l) == "distributing": return None
    return "because the part may bend far" if large(S) else "because a fixed load pattern can ask more than the yield stress at the edge of the face"
def wants(S, field): return any(p.get("field") == field for p in (S.get("probes") or {}).values())
def follow(S): return ", NLGEOM" if large(S) else ""
def most(S): return int((S.get("nonlinear") or {}).get("max_increments") or 200)  # the increments one step may take


def rubber_moduli(h):  # (shear modulus, bulk modulus) of the unloaded rubber
    c = h["constants"]
    mu = sum(c["mu_MPa"]) if h["model"] == "ogden" else 2 * (c["C10_MPa"] + c.get("C01_MPa", 0))
    d = (c.get("D_per_MPa") or [0])[0] if h["model"] == "ogden" else c.get("D1_per_MPa", 0)
    return mu, 2 / d if d > 0 else 2 * mu * 1.475 / (3 * (1 - 2 * .475))


def fill(S):  # rubber and orthotropic materials need no E_MPa and nu; the checks and default stiffnesses that take one number get the small-strain value (rubber) or the mean (orthotropic)
    for m in materials(S):
        if "hyperelastic" in m: mu, k = rubber_moduli(m["hyperelastic"]); m["E_MPa"], m["nu"] = 9 * k * mu / (3 * k + mu), (3 * k - 2 * mu) / (2 * (3 * k + mu))
        elif "orthotropic" in m: o = m["orthotropic"]; m["E_MPa"], m["nu"] = float(np.mean(o["E_MPa"])), min(max(float(np.mean(o["nu"])), 0.0), 0.49)


# --- materials ----------------------------------------------------------------------------------------------------------------------
_row = lambda v: ", ".join(f"{x:.9g}" for x in v)


def go_on(c):  # kinematic hardening: CalculiX reads the curve at the plastic strain added up over every reversal, which soon runs past the last row, so the last slope goes on
    if len(c) < 2: return c
    (s0, e0), (s1, e1) = c[-2:]
    return [*c, [s1 + 10 * (s1 - s0) / (e1 - e0), e1 + 10]] if s1 > s0 else c


def curves(m, S):
    """[(curve, its temperature)] of a material that may yield, [(curve, None)] for one curve at every temperature. Rows by temperature with a yield strength but no
    curve take the material's curve, which is the one at 20 C, with its stresses in the ratio of the yield strengths."""
    rows = (m.get("by_temperature") or []) if S.get("analysis") == "thermal_stress" else []
    if any("plastic_curve" in r for r in rows): return [(r["plastic_curve"], r["T_C"]) for r in rows]
    if "plastic_curve" not in m: return []
    c = m["plastic_curve"]
    if not rows or "yield_MPa" not in rows[0] or len({r["yield_MPa"] for r in rows}) == 1: return [(c, None)]
    y = float(thermal.at_temperature(m, "yield_MPa", 20.0)); return [([[s * r["yield_MPa"] / y, p] for s, p in c], r["T_C"]) for r in rows]


def many_rows(S):  # a curve with a bend, read at the plastic strain added up, gets flatter with every reversal
    if plastic(S) and len(S.get("steps") or []) > 1 and any(m.get("hardening") == "kinematic" and any(len(c) > 2 for c, _ in curves(m, S)) for m in materials(S)):
        return "With more than two rows in its curve after yield, this material gets softer each time the load turns round. Two rows give the same loop every time."


def elastic(m, S):
    """The lines of a material that give stress from strain, with a row per temperature in thermal_stress."""
    if "hyperelastic" in m and runs(S): return _rubber(m["hyperelastic"])
    if "orthotropic" in m:
        o = m["orthotropic"]; E, n, g = o["E_MPa"], o["nu"], o["G_MPa"]
        return ["*ELASTIC, TYPE=ENGINEERING CONSTANTS", _row([*E, *n, *g[:2]]), _row([g[2], 20])]
    rows = (m.get("by_temperature") or []) if S.get("analysis") == "thermal_stress" else []
    at = lambda k: any(k in r for r in rows)
    T = [r["T_C"] for r in rows] if at("E_MPa") or at("nu") else [None]
    val = lambda k, t: float(m[k]) if t is None else float(thermal.at_temperature(m, k, t))
    cs = curves(m, S) if plastic(S) else []; kin = bool(cs) and m.get("hardening") == "kinematic"
    out = ["*ELASTIC"]
    if kin and not large(S):  # CalculiX 2.24 gives wrong strains for kinematic hardening at small strain on the isotropic card, and right ones on this card with the same constants
        out = ["*ELASTIC, TYPE=ORTHO"]
        for t in T: E, n = val("E_MPa", t), val("nu", t); a, b, g = E * (1 - n) / ((1 + n) * (1 - 2 * n)), E * n / ((1 + n) * (1 - 2 * n)), E / (2 * (1 + n)); out += [_row([a, b, a, b, b, a, g, g]), _row([g, 20 if t is None else t])]
    else:
        for t in T: out.append(f"{m['E_MPa']:.8g}, {m['nu']:.8g}" if t is None else _row([val("E_MPa", t), val("nu", t), t]))
    if cs: out.append("*PLASTIC" + (", HARDENING=KINEMATIC" if kin else ""))
    for c, t in cs: out += [_row([*p] + ([] if t is None else [t])) for p in (go_on(c) if kin else c)]
    return out


def _rubber(h):
    c, mo = h["constants"], h["model"]; mu, k = rubber_moduli(h); d1 = 2 / k
    if mo == "ogden":
        n = len(c["mu_MPa"]); d = list(c.get("D_per_MPa") or [0] * n); d = [d1] + [x if x > 0 else d1 ** (i + 2) for i, x in enumerate(d[1:])]
        v = [x for p in zip(c["mu_MPa"], c["alpha"]) for x in p] + d
        return [f"*HYPERELASTIC, OGDEN, N={n}", _row(v[:8]), *([_row(v[8:])] if len(v) > 8 else [])]
    if mo == "yeoh": return ["*HYPERELASTIC, YEOH", _row([c["C10_MPa"], c["C20_MPa"], c["C30_MPa"], d1, *(x if x > 0 else d1 ** i for i, x in ((2, c.get("D2_per_MPa", 0)), (3, c.get("D3_per_MPa", 0))))])]
    return ["*HYPERELASTIC, " + mo.upper().replace("_", "-" if mo == "mooney_rivlin" else " "), _row([c[k_] for k_ in ("C10_MPa", "C01_MPa") if k_ in c] + [d1])]


def orientation(name, m):  # (lines, the words to add to its *SOLID or *SHELL SECTION) for an orthotropic material with a direction
    d = m.get("direction") if "orthotropic" in m else None
    if not d: return [], ""
    nm = "OR_" + name
    if "axis" in d: c = np.array(d.get("center", [0, 0, 0]), float); return [f"*ORIENTATION, NAME={nm}, SYSTEM=CYLINDRICAL", _row([*c, *(c + np.array(d["axis"], float))])], ", ORIENTATION=" + nm
    return [f"*ORIENTATION, NAME={nm}, SYSTEM=RECTANGULAR", _row([*d["x"], *d["y"]])], ", ORIENTATION=" + nm


# --- the result fields --------------------------------------------------------------------------------------------------------------
def outputs(S): return "S" + ", E" * wants(S, "E") + ", PEEQ" * plastic(S)  # of *EL FILE
def at_points(S): return plastic(S) and not S.get("shell")  # stress and plastic strain come from the integration points where the metal yields (points_read)
def must(S): return ["strain"] * (runs(S) and wants(S, "E")) + (["judged_stress", "judged_plastic_strain"] if at_points(S) else ["plastic_strain"] * plastic(S)) + ["velocity"] * (S.get("analysis") == "transient" and wants(S, "A"))  # what a solver has to give for them


def point_prints(S, Z):  # the cards that make CalculiX write the integration points of every body that may yield
    return [f"*EL PRINT, ELSET={'EALL' if len(Z.mats) == 1 else n}, FREQUENCY=1000\nS, PEEQ" for n, m in Z.mats if strength.yields(S, m)] if at_points(S) else []


POINT_BYTES = 520  # what the integration points of one element take in the text file, per result
POINT_HEAD = re.compile(rb"^ *(stresses|equivalent plastic strain) \(elem, integ[^\n]*?for set +(\S+) and time +(\S+)[^\n]*\n", re.M)
BLANK = re.compile(rb"\n[ \r]*\n")  # the end of a table; on Windows CalculiX ends its lines with \r\n
def point_bytes(S, Z): return POINT_BYTES * sum(e1 - e0 for (e0, e1), (_, m) in ((Z.bel[n], (n, m)) for n, m in Z.mats) if strength.yields(S, m)) if at_points(S) else 0  # of one result
EDGES = np.array([(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)])  # the corners beside each middle node of a C3D10


def points_read(d, S, Z):
    """The judged fields of a CalculiX run, from the integration points: in an element with a yielded point every corner takes the values of the point next to it and a middle node the mean of its
    two; an elastic element is extrapolated to its nodes as CalculiX does it. A yielded stress that is extrapolated lies off the curve
    the material follows. The plastic strain of a node is the largest of the points next to it, so the largest one of the field is the largest one of the body.
    They go into fea/<tag>/judged.npz, which solvers.result_blocks lays over the nodal fields; the tables leave job.dat, which is read many times."""
    if not at_points(S): return
    p = os.path.join(d, solvers.DAT)
    with open(p, "rb") as h: raw = h.read()
    heads, left, end, tabs = list(POINT_HEAD.finditer(raw)), [], 0, {}
    for h in heads:
        a = h.end(); a += len(raw[a:a + 200]) - len(raw[a:a + 200].lstrip()); z = BLANK.search(raw, a); z = min(z.start() + 1 if z else len(raw), next((g.start() for g in heads if g.start() > a), len(raw)))
        k = 8 if h[1] == b"stresses" else 3
        try: v = np.fromstring(raw[a:z], sep=" ")
        except ValueError: v = np.empty(0)
        if v.size % k or v.size // k != raw.count(b"\n", a, z): v = np.fromstring(re.sub(rb"(\d)([-+]\d{3})\b", rb"\1e\2", raw[a:z]), sep=" ")  # Fortran leaves the E out of a number below 1e-99
        tabs.setdefault((h[2].decode().upper(), k), []).append(v.reshape(-1, k)); left.append(raw[end:h.start()]); end = z
    n = len(Z.used); g, b = 0.5854101966249685, 0.1381966011250105; St, Pe, on = [], [], np.zeros(n, bool)
    for name, m in Z.mats:
        if not strength.yields(S, m): continue
        e0, e1 = Z.bel[name]; C = Z.row(Z.conn[e0:e1].ravel()).reshape(e1 - e0, 10)[:, meshers.CCX_ORDER]; key = "EALL" if len(Z.mats) == 1 else name.upper(); s_, p_ = tabs.get((key, 8), []), tabs.get((key, 3), [])
        if not s_ or len(s_) != len(p_) or any(len(t) != 4 * len(C) or (t[::4, 0] != np.arange(e0 + 1, e1 + 1)).any() for t in (*s_, *p_)): raise ValueError(f"job.dat has not the integration points of every element of {name}")
        cnt = np.maximum(np.bincount(C.ravel(), minlength=n), 1)
        while len(St) < len(s_): St.append(np.zeros((n, 6), np.float32)); Pe.append(np.zeros(n, np.float32))
        for i, (s, q) in enumerate(zip(s_, p_)):
            V, P = s[:, [2, 3, 4, 5, 7, 6]].reshape(-1, 4, 6), np.maximum(q[:, 2].reshape(-1, 4), 0.0); hot = (P > 0).any(1)  # CalculiX prints xx, yy, zz, xy, xz, yz
            V = np.where(hot[:, None, None], V, (V - b * V.sum(1, keepdims=True)) / (g - b)); V = np.concatenate([V, V[:, EDGES].mean(2)], 1).reshape(-1, 6)
            Q = np.concatenate([P, P[:, EDGES].max(2)], 1); on[C[hot].ravel()] = True
            St[i] += np.column_stack([np.bincount(C.ravel(), V[:, k], n) / cnt for k in range(6)]).astype(np.float32); np.maximum.at(Pe[i], C.ravel(), Q.ravel())
    ids = np.asarray(Z.used, np.int64); np.savez(os.path.join(d, solvers.JUDGED), ids=ids, on=ids[on], stress=np.array([s[on] for s in St]), strain=np.array(Pe))
    with open(p, "wb") as h: h.write(b"".join([*left, raw[end:]]))


def extra_fields(E, S, tag, Z, B, at, n):  # {"E": [...], "PE": [...]}: strain and equivalent plastic strain of the mesh nodes, one array per result
    out = {}
    for f, key, k in (("E", "TOSTRAIN", 6), ("PE", "PE", 1)):
        if not (wants(S, "E") if f == "E" else plastic(S)): continue
        b = B.get(key, [])
        if len(b) != n: E.die(2, "results", E.NO_RESULT, f"[{tag}] the result has {len(b)} {'strain' if f == 'E' else 'plastic strain'} fields for {n} result(s); see fea/{tag}/{Z.solver.log}")
        out[f] = [at(x, k) if k > 1 else np.maximum(at(x, 1)[:, 0], 0.0) for x in b]
    return out


def value(xf, p, k):  # a probe of field E, PE or A at every node of result k
    v, c = xf[p["field"]][k], p["comp"]
    if p["field"] == "PE": return v
    if p["field"] == "A": return np.linalg.norm(v, axis=1) if c == "amag" else v[:, "xyz".index(c[1])]
    if c in ("e1", "e3"): w = viz.principal_stresses(v); return w[:, 2] if c == "e1" else w[:, 0]
    return v[:, ("exx", "eyy", "ezz", "exy", "eyz", "ezx").index(c)]


# --- the solver's record of its increments ------------------------------------------------------------------------------------------
def increments(text, periods):  # job.sta -> {deck step: {"increments", "iterations", "cutbacks", "load_factor"}}; periods: the length of each deck step
    out = {}
    for s, _, bad, it, _, t, _ in re.findall(r"^\s*(\d+)\s+(\d+)\s+\d+(U?)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$", text, re.M):
        o = out.setdefault(int(s), {"increments": 0, "iterations": 0, "cutbacks": 0, "load_factor": 0.0}); o["iterations"] += int(it)
        if bad: o["cutbacks"] += 1
        else: o["increments"] += 1; o["load_factor"] = round(min(float(t) / periods[min(int(s), len(periods)) - 1], 1.0), 6)
    return out


def read_increments(d, periods):
    if (t := solvers.increments(d)) is not None: return t
    try: return increments(open(os.path.join(d, "job.sta"), encoding="utf-8", errors="replace").read(), periods)
    except OSError: return {}


def step_info(S, d, names, Z):  # one entry per step of the setup; a run over time is one step, named like the analysis
    ts, sk = thermal.times(S), int(getattr(Z, "t0", 0))  # sk: the steps before it, for the start temperature or the preload
    inc = read_increments(d, [1.0] * sk + ([ts[-1]] if ts else [1.0] * len(names)))
    return {n: inc[i + 1 + sk] for i, n in enumerate([S["analysis"]] if ts else names) if i + 1 + sk in inc}


RAN_OUT = re.compile(r"exceeded INC=|max\. # of increments reached", re.I)  # every increment settled, there were only too few of them
WENT_THROUGH = re.compile(r"go through the surface they press against", re.I)  # the external solver refuses a balance on the far side of the other body
LIMIT = re.compile(r"no balance above", re.I)  # the external solver found the load above which nothing holds the part
STOPPED = re.compile(r"no convergence|diverge|too many|increment size smaller|best solution and residuals|no balance above", re.I)


def reached(S, d, names, Z):  # (step, share of its load) where a run stopped: a step that stopped before its first increment was solved has 0
    ts = thermal.times(S); inf = step_info(S, d, names, Z); names = [S["analysis"]] if ts else names or ["static"]
    if ts and not inf and getattr(Z, "t0", 0): return "preload", read_increments(d, [1.0]).get(1, {}).get("load_factor", 0.0)
    n = list(inf)[-1] if inf else names[0]; f = inf.get(n, {}).get("load_factor", 0.0)
    return (names[names.index(n) + 1], 0.0) if f >= 1 - 1e-9 and n in names[:-1] else (n, f)


def ran_out(S, text, d, names, Z):  # the sentence of a run that took all the increments it may take, or None when it ended for another reason. Goes before stopped() and contact_stopped(): a step that was halved on the way left their words too
    if not RAN_OUT.search(text): return None
    ts = thermal.times(S); n, f = reached(S, d, names, Z); a = most(S)
    if not f and (m := re.search(r"exceeded INC=\d+ at t=([\d.eE+-]+)/([\d.eE+-]+)", text)): f = float(m[1]) / float(m[2])  # a solver that left no result file
    if ts: return f"The run took all the increments it may take and got to {f * ts[-1]:.4g} s of {ts[-1]:g} s ({100 * f:.0f}%). This is not a limit of the part. What helps: a shorter time, or a longer time step"
    head = f"The run took all {a} increments it may take and got to {100 * f:.3g}% of the load{f' of load case {n}' if S.get('steps') or n != 'static' else ''}. It was still moving on, so this is not a limit of the part. What helps: "
    return head + (f"allow more increments (up to {MOST:,}), or a smaller load" if a < MOST else "a smaller load, or a finer mesh where bodies touch or the metal yields")


def went_through(S, text, d, names, Z):  # the sentence of a run in which one body would pass through another, or None
    if not WENT_THROUGH.search(text): return None
    n, f = reached(S, d, names, Z); c = [it["name"] for it in (Z.cx.items if Z.cx else []) if it["type"] == "contact"]
    if not f and (m := re.search(r"at t=([\d.eE+-]+)/([\d.eE+-]+)", text)): f = float(m[1]) / float(m[2])  # a solver that left no result file
    return (f"The solve stopped at {100 * f:.3g}% of the load" + (f" of load case {n}" if n != "static" else "") + ", because above that one body would pass through the other" + (f" at the contact {c[0]}" if len(c) == 1 else "") +
            ": they slip past each other there, or one gives way. What helps: a smaller load, or smaller elements on the faces that touch")


def moving(Z, d):  # the contact that was opening or closing in the last state the solver wrote before it stopped, in words, or ''
    if not Z.cx or not any(it["type"] == "contact" for it in Z.cx.items): return ""
    try: u = viz.read_frd(os.path.join(d, "job.frd"))["DISP"][-1]
    except (OSError, ValueError, KeyError, IndexError): return ""
    X = Z.cx.X; ids = u[:, 0].astype(np.int64); U = np.zeros((len(X), 3)); ok = np.isin(ids, Z.used); U[Z.cx.row(ids[ok])] = u[ok, 1:4]
    return connections.moving_contact(Z.cx, U)


def contact_stopped(S, text, d, names, Z):
    """The sentence of a run with contact that stopped before its full load, or None when it ended for another reason."""
    if not STOPPED.search(text) or not Z.cx or not (c := [it for it in Z.cx.items if it["type"] == "contact"]): return None
    n, f = reached(S, d, names, Z)
    if not f and (hit := re.search(r"at t=([\d.eE+-]+)/([\d.eE+-]+)", text)): f = float(hit[1]) / float(hit[2])  # a solver that left no result file
    m = moving(Z, d); K = min(it["K"] for it in c); T = {x["type"] for x in S.get("connections") or []}; by = "contact" + (" and bolts" if "bolt" in T else "")
    free = "".join(f"Nothing but {by} holds {assembly.called(b)}, so it can slide, turn or lift off. " for b in assembly.loose(S, ("contact", "bolt")))
    return (f"The solve stopped at {100 * f:.3g}% of the load" + (f" of load case {n}" if n != "static" else "") + (f" while {m}" if m else "") + ", because the parts find no balance above that. " + free +
            "What helps: a load that the joint can hold (a smaller load, or more bolt preload), a support, bolt or pin that keeps each body from sliding or turning once the contact opens, " +
            ("a friction of 0, " if any(it.get("mu") for it in c) else "") + f"or a softer contact (a stiffness of {K / 10:.2g} N/mm³ on the connection, a tenth of the present {K:.2g})")


def stopped(S, text, d, names, Z):  # the sentence of a run that did not reach its full load, or None when it ended for another reason
    if not on(S) or not STOPPED.search(text): return None
    ts = thermal.times(S); n, f = reached(S, d, names, Z); m = moving(Z, d)
    if not f and (hit := re.search(r"at t=([\d.eE+-]+)/([\d.eE+-]+)", text)): f = float(hit[1]) / float(hit[2])  # a solver that left no result file
    if ts: head = f"The run stopped at {f * ts[-1]:.4g} s of {ts[-1]:g} s ({100 * f:.0f}%), because the part finds no balance after that"
    else: head = f"The run stopped at {100 * f:.3g}% of the load{f' of load case {n}' if S.get('steps') or n != 'static' else ''}, because the part finds no balance above that: the full load was not reached"
    c, why = S.get("connections") or [], []
    if plastic(S): why.append("the part has reached its limit load, where a whole section yields: lower the load, make the part thicker, or give a metal that hardens a stress-strain curve that keeps rising")
    if plastic(S) and (r := remotes(S, "distributing")): why.append(f"the edge of the faces under the remote load {r[0]} yields before the section behind it does: let the faces of that load stay rigid")
    if rubber(S): why.append("rubber elements were squeezed or stretched too far: lower the load, use smaller elements where it deforms most, or check the material constants")
    elif large(S): why.append("the part may buckle or snap to another shape there: lower the load, or hold the motion that starts")
    if m: head += f"; {m} there"
    if any(x.get("type") in ("contact", "pin", "bolt") for x in c): why.append("a body may slide or turn freely until a contact closes: close the gap, add a support or set friction 0")
    return head + ". Most likely " + "; or ".join(why) + "."


# --- the response over time -----------------------------------------------------------------------------------------------------------
POINTS, FRAMES = "NL_TP", "frames.json"  # the times the solver writes; the place of each result time among the blocks of the result file


def pre_steps(S):  # the static steps of a preload
    import vibration  # not at the top: vibration.py reads from viz.py, and viz.py loads this module
    return vibration.load_steps(S)[0]


def split(S):  # the static steps of a preload (their loads come from job), then one entry per load, so each keeps its own curve
    pre = (S.get("preload") or {}).get("loads", [])
    return [{**s, "loads": []} for s in pre_steps(S)] + [{"name": f"{connections.PRE} {i}", "loads": [l]} for i, l in enumerate(pre)] + [{"name": str(i), "loads": [l]} for i, l in enumerate(S.get("loads", [])) if l["type"] != "base_accel"]


def rayleigh(S):  # (alpha in 1/s, beta in s) of C = alpha M + beta K, or None
    d = S.get("damping") or {}
    if "ratio" in d: a, b = d["f1_Hz"], d["f2_Hz"]; r = d["ratio"]; return 4 * math.pi * r * a * b / (a + b), r / (math.pi * (a + b))
    return (d.get("alpha_per_s", 0), d.get("beta_s", 0)) if any(d.values()) else None


def damping(S): return [f"*DAMPING, ALPHA={r[0]:.9g}, BETA={r[1]:.9g}"] if S.get("analysis") == "transient" and (r := rayleigh(S)) else []


LOOK_BYTES = 1.5e8  # what the extra times of looks() may add to a result file


def looks(S, Z, ts, d):  # extra times between the result times on the coarse mesh, about every second time step: a peak that lies between two result times is in no picture and no verdict, so between() looks for it
    if not getattr(Z, "look", False) or plastic(S): return []  # the plastic strain of a metal that yields adds up: the result times after a peak still have it
    s = d * max(2, int(np.ceil(ts[-1] * len(Z.used) * 250 / LOOK_BYTES / d))); near = np.array([0.0, *ts])  # whole time steps: at any other time CalculiX takes a step of what is left, and a hundred steps of a thousandth of a step gave a bar with a stress wave numbers that are not finite
    return [k * s for k in range(1, int(ts[-1] / s) + 1) if np.abs(near - k * s).min() > 0.5 * d]


def between(S, Z, B, al, ix):
    """level.between: [{"what": "stress" | "displacement" | "temperature", "time_s", "peak", "shown"}], the highest value at any time written against the highest at the result times, where it is more; `small`: by 5 % at most.
    Stress: of the `body` whose peak is nearest to its strength; of the highest stress where no body has one."""
    if len(ix) == len(al): return []
    out = []; put = lambda what, v, base=0.0, **k_: (lambda k, m: out.append({"what": what, "time_s": al[k], "peak": float(v[k]), "shown": float(m), **k_, **({} if v[k] - base > 1.05 * (m - base) else {"small": True})}) if v[k] - base > 1.001 * (m - base) and v[k] - base > 1e-9 else None)(int(np.argmax(v)), np.max(v[ix]))
    nodes = {n: np.unique(Z.conn[slice(*Z.bel[n])]) for n, _ in Z.mats}; of = lambda b, n: b[np.isin(b[:, 0], nodes[n])]
    if len(s := B.get("STRESS", [])) == len(al):
        V = [(n, strength.limit(m), np.array([viz.mises(of(b, n)[:, 1:7]).max() for b in s])) for n, m in Z.mats]; n, _, v = max(V, key=lambda x: (x[1] is not None, x[2].max() / (x[1] or 1.0))); put("stress", v, body=n)
    if len(u := B.get("DISP", [])) == len(al): put("displacement", np.array([np.linalg.norm(b[:, 1:4], axis=1).max() for b in u]))
    if len(t := B.get("NDTEMP", [])) == len(al): v = np.array([of(b, "PART")[:, 1].max() for b in t]); put("temperature", v, float(v.min()))
    return out


def points(S, Z):  # (the times the solver writes, the place of each result time in them). An acceleration comes from the speeds one time step before and after its result time
    ts = thermal.times(S); d = thermal.dt(S, Z.size); more = looks(S, Z, ts, d) + [y for t in ts for y in (t - d, t + d) if 0.01 * d < y < ts[-1]] * wants(S, "A")
    if not more: return ts, list(range(len(ts)))
    al = []
    for t in sorted({*ts, *more}, key=lambda x: (x, x not in ts)):
        if not al or t - al[-1] > 0.02 * d: al.append(t)
        elif t in ts: al[-1] = t
    return al, [int(np.argmin(np.abs(np.array(al) - t))) for t in ts]


def base(S):  # the motion of the supports: {unit direction: [(mm/s2, curve)]}, loads with the same direction together
    out = []
    for l in S.get("loads", []):
        if l["type"] == "base_accel": v = np.array(l["direction"], float); v = v / np.linalg.norm(v); out.append((tuple(round(float(x), 12) + 0.0 for x in v), l["accel_g"] * G, thermal._tab(l.get("curve"))))
    return out


def energy_scale(Z):
    """CalculiX cuts the time step of a dynamic run with contact when the energy of the model is off by more than a small part of the largest energy so far.
    Next to that share stands a fixed 0.005, meant for N m: in N mm any small part is above it, and the run cuts its step until it stops. One element far below
    any stiffness that matters (0.012 MPa), with its own held nodes and a given stretch, gives the energy a floor of 2e7 N mm. It touches nothing else and is in no result."""
    if not (Z.cx and any(it["type"] == "contact" for it in Z.cx.items)): return []
    n = max([int(Z.used.max()), *(i for i, _ in Z.extra)]) + 1; a, b, c, d = range(n, n + 4); L, u = 1e4, 1e3
    return ["*NODE, NSET=NL_ENERGY", f"{a}, 0, 0, 0", f"{b}, {L:g}, 0, 0", f"{c}, 0, {L:g}, 0", f"{d}, 0, 0, {L:g}", "*ELEMENT, TYPE=C3D4, ELSET=NL_ENERGY", f"{Z.cx.eid + 1}, {a}, {b}, {c}, {d}",
            "*MATERIAL, NAME=NL_ENERGY", "*ELASTIC", "0.012, 0.", "*DENSITY", "1e-20", "*SOLID SECTION, ELSET=NL_ENERGY, MATERIAL=NL_ENERGY", "*INITIAL CONDITIONS, TYPE=DISPLACEMENT", f"{b}, 1, {u:g}",
            "*AMPLITUDE, NAME=NL_ENERGY", "0, 1, 1e9, 1", "*BOUNDARY, AMPLITUDE=NL_ENERGY", f"{b}, 1, 1, {u:g}", "*BOUNDARY", "NL_ENERGY, 2, 3", *(f"{i}, 1, 1" for i in (a, c, d))]


def write_frames(E, S, tag, Z):  # for viz.py and rawout.py when they read the result from disk: the steps before the run and the times of points() that are no result times are in the file too
    with open(E.path("fea", tag, FRAMES), "w", encoding="utf-8") as h: json.dump([int(Z.pre) + i for i in points(S, Z)[1]], h)


def shown_blocks(d, B, n):  # the blocks of the n result times out of a result read from disk
    if not (p := os.path.join(d, FRAMES)) or len(B.get("DISP") or B.get("NDTEMP") or []) == n or not os.path.exists(p): return B
    with open(p, encoding="utf-8") as h: ix = json.load(h)
    return {k: [v[i] for i in ix] if len(v) > max(ix, default=0) else v for k, v in B.items()}


def job(E, S, tag, Z, prints):  # (lines before the step, the step)
    ts, d = thermal.times(S), thermal.dt(S, Z.size); Z.look = tag == "coarse"; al, _ = points(S, Z); end = ts[-1]; E.DOING[0] = "Solving the motion over time"
    if (n := len(al) * len(Z.used) * (190 + 80 * wants(S, "E") + 25 * plastic(S) + 50 * wants(S, "A")) + len(al) * point_bytes(S, Z)) > thermal.MAX_BYTES: E.die(5, "setup", thermal.too_big(len(ts), n), f"[{tag}] {len(ts)} result times on {len(Z.used):,} nodes would write about {n / 1e9:.0f} GB of results: ask for fewer in time.outputs, or raise mesh.size_mm")
    amps, L = {}, []
    def block(card, c, rows): c = c or ((0.0, 1.0), (end, 1.0)); L.append(f"{card}, AMPLITUDE={amps.setdefault(c, f'NL_A{len(amps) + 1}')}"); L.extend(rows)
    for kw, c, rows in thermal.mechanical(Z): block(kw, c, rows)
    for c, rows in thermal.merge(base(S)): block("*DLOAD", c, [f"EALL, GRAV, {v:.9g}, " + ", ".join(f"{-x + 0.0:.12g}" for x in p) for p, v in rows])  # seen from the supports, every mass is pushed the other way
    before = [x for c, nm in amps.items() for x in [f"*AMPLITUDE, NAME={nm}"] + [f"{t:.9g}, {v:.9g}" for t, v in c]] + [f"*TIME POINTS, NAME={POINTS}"] + [f"{t:.9g}" for t in al]
    fq = f", TIME POINTS={POINTS}"; Z.pre = len(pre_steps(S)); Z.t0, Z.nt = 1.0 * Z.pre, len(al)
    write_frames(E, S, tag, Z)
    if Z.pre and (S["preload"].get("loads")):  # the last static step holds the preload loads at the size they have at t = 0
        Z.sl[Z.pre - 1] = tuple([x for k, c, rows in thermal.mechanical(Z, connections.PRE) if k == kw for x in prebuckle.scaled(rows, thermal.curve_at(c, 0.0) if c else 1.0)] for kw in ("*CLOAD", "*DLOAD"))
    return before + energy_scale(Z), [f"*STEP, INC={int(10 * (end / d + len(al))) + 100}" + follow(S), "*DYNAMIC", f"{min(d, end):.9g}, {end:.9g}, {1e-6 * d:.9g}, {d:.9g}", *L,
                    *[p.replace("FREQUENCY=1000", fq[2:]) for p in prints], "*NODE FILE" + fq, "U" + ", V" * wants(S, "A"), "*EL FILE" + fq, outputs(S), "*END STEP"]


def frames(E, S, tag, Z, B):  # keeps the result times of what the solver wrote; returns the accelerations in g, {"A": [...]}, when a probe asks for them
    al, ix = points(S, Z); d = thermal.dt(S, Z.size); out = {}; ts = thermal.times(S)
    for k, v in B.items():
        v = B[k] = v[Z.pre:] if len(v) == len(al) + Z.pre else v  # the preload steps write their state too
        if len(v) != len(al): E.die(2, "results", E.NO_RESULT, f"[{tag}] the result has {len(v)} {k} fields for {len(al)} result times; see fea/{tag}/{Z.solver.log}")
    if wants(S, "A"):
        if "VELO" not in B: E.die(2, "results", E.NO_RESULT, f"[{tag}] the result has no velocities; see fea/{tag}/{Z.solver.log}")
        def V(k):
            if k is None: return np.zeros((len(Z.used), 3))
            b = B["VELO"][k]; b = b[np.argsort(b[:, 0])]; return b[np.minimum(np.searchsorted(b[:, 0], Z.used), len(b) - 1), 1:4]
        near = lambda t: None if t < 0.01 * d else int(np.argmin(np.abs(np.array(al) - t)))
        out["A"] = []
        for t in ts:
            i, j = near(t - d), near(min(t + d, ts[-1])); t0, t1 = 0.0 if i is None else al[i], al[j]
            a = (V(j) - V(i)) / (t1 - t0) / G
            out["A"].append(a + sum((np.array(p) * v / G * np.mean([thermal.curve_at(c, x) for x in np.linspace(t0, t1, 9)]) for p, v, c in base(S)), np.zeros(3)))  # the motion of the supports on top: the acceleration in space
    Z.between = between(S, Z, B, al, ix); B.update({k: [v[i] for i in ix] for k, v in B.items() if k != "VELO"}); B.pop("VELO", None)
    thermal.frames(S, Z)
    return out


def motion_results(S, per):  # the probes and the key `history` of a level
    ts, names, pr = thermal.times(S), thermal.frame_names(S), S.get("probes", {}); hist = {n: [per[k][n] for k in names] for n in pr}
    return {"probes": {n: thermal.pick(ts, p, hist[n]) for n, p in pr.items()}, "history": {"times_s": ts, "probes": hist}}


def step_warning(S, co, fi, limit=0.05):  # the levels differ in element size and time step: a history that moves with them is not settled
    a, b = co["history"]["probes"], fi["history"]["probes"]; ts, w = fi["history"]["times_s"], None
    for n, v in b.items():
        if S["probes"][n]["field"] != "U": continue
        u, v = np.array(a[n]), np.array(v); k = int(np.argmax(np.abs(v - u))); sc = np.abs(v).max()
        if sc > 0 and (r := abs(v[k] - u[k]) / sc) > limit and (w is None or r > w[0]): w = (r, n, ts[k], u[k], v[k])
    return [{"code": "time_step", "msg": f"the motion over time still depends on the mesh and the time step: {w[1]} at t={w[2]:.6g} s is {w[3]:.4g} mm on the coarse level and {w[4]:.4g} mm on the fine one, {100 * w[0]:.0f}% of its largest value. Use a smaller time.dt_s and mesh.size_mm"}] if w else []


# --- a remote moment that bends a slender part far ----------------------------------------------------------------------------------
def hold_plane(E, S, tag, Z, d):
    """A pure end moment that turns a slender part by more than about one radian lets CalculiX drift out of the bending plane on rounding
    noise, and the run stops. When the motion so far is a turn about the moment's own axis only, the two other rotations of the loaded
    region are held for a second run. Returns the note for the report, or None when this does not apply."""
    rem = [it for it in (Z.cx.items if Z.cx else []) if it["type"] == "remote"]
    ls = [l for s in Z.stp for l in s["loads"] if l["type"] == "remote"]
    if not large(S) or not rem or not ls: return None
    ax = {l.get("name"): np.array(l.get("moment", [0, 0, 0]), float) for l in ls}; M = sum((np.abs(v) for v in ax.values()), np.zeros(3))
    k = int(np.argmax(M))
    if M[k] <= 0 or M.sum() > M[k] * (1 + 1e-9) or any(abs(l.get("force", [0, 0, 0])[k]) > 0 for l in ls): return None
    try: u = viz.read_frd(os.path.join(d, "job.frd"))["DISP"][-1]
    except (OSError, ValueError, KeyError, IndexError): return None
    U = np.zeros((len(Z.used), 3)); i = np.searchsorted(Z.used, u[:, 0].astype(np.int64)); ok = i < len(Z.used); ok[ok] = Z.used[i[ok]] == u[ok, 0]; U[i[ok]] = u[ok, 1:4]
    out = []
    for it in rem:
        m = Z.cx.rem[it["name"]]["m"]; a = Z.X[m] - Z.X[m].mean(0); b = Z.X[m] + U[m]; b = b - b.mean(0)
        P, _, Q = np.linalg.svd(a.T @ b); R = Q.T @ np.diag([1, 1, np.sign(np.linalg.det(Q.T @ P.T))]) @ P.T
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]); w = np.abs(w)
        if w[k] < 0.3 or np.delete(w, k).max() > 0.02 * w[k]: return None
        out += [f"{it['Q']}, {j + 1}, {j + 1}" for j in range(3) if j != k]
    p = os.path.join(d, "job.inp"); t = open(p, encoding="utf-8").read(); i = t.index("\n*STEP")
    open(p, "w", encoding="utf-8").write(t[:i] + "\n*BOUNDARY\n" + "\n".join(out) + t[i:])
    return f"The loaded faces could turn only about {'xyz'[k]}, the axis of the moment, because the solve did not settle without that. If the part would really tip sideways, this does not show it."


# --- equilibrium in the deformed shape ----------------------------------------------------------------------------------------------
def follow_force(Z, k, U):  # (n, 3): what the pressures and the rotation of step k push more (or less) on every node because the part has moved, to add to the share on the undeformed shape
    by, D = {}, np.zeros((len(Z.used), 3)); fac = getattr(Z, "fac", None)  # fac: over time every load has a step of its own in Z.sl and counts by its curve
    for i, w in enumerate(fac[k]) if fac else [(k, 1.0)]:
        for x in Z.sl[i][1]:
            f = x.split(", ")
            if f[1] == "CENTRIF": D += spin_more(Z, f[0], w * float(f[2]), np.array([float(v) for v in f[6:9]]), U)
            if f[1][:1] == "P" and f[1][1:].isdigit(): by.setdefault(int(f[1][1:]) - 1, []).append((int(f[0]) - 1, w * float(f[2])))
    for fc, v in by.items():
        el = Z.conn[[e for e, _ in v]]; r = Z.row(np.concatenate([el[:, list(connections.FACES[fc])], el[:, connections.FMID[fc]]], 1)); X = Z.X[r]
        out = np.sign(np.einsum("ij,ij->i", np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), X[:, 0] - Z.X[Z.row(el[:, connections.OPP[fc]])])); q = (-out * np.array([p for _, p in v]))[:, None]
        np.add.at(D, r, supports.face_forces((Z.X + U)[r], lambda x, nA: q * nA, supports._T3)[0] - supports.face_forces(X, lambda x, nA: q * nA, supports._T3)[0])
    return D


def spin_more(Z, body, w2, axis, U):  # (n, 3): density x w^2 x how far the mass around every node has moved away from the axis
    import vibration
    F = np.zeros((len(Z.used), 3))
    for n, m in Z.mats:
        if body not in ("EALL", n) or not m.get("density_t_mm3"): continue
        c = Z.row(Z.conn[slice(*Z.bel[n])]); P, V = Z.X[c], U[c] - (U[c] @ axis)[..., None] * axis; E = np.zeros(P.shape)
        for w, N, dN in vibration.TRI6 if Z.sh else vibration.TET10:
            J = np.einsum("enk,nl->ekl", P, dN); v = np.linalg.norm(np.cross(J[..., 0], J[..., 1]), axis=1) * Z.sh["thickness_mm"] if Z.sh else np.abs(det3(J))
            E += N[None, :, None] * ((w * w2 * m["density_t_mm3"] * v)[:, None] * np.einsum("n,enk->ek", N, V))[:, None]
        np.add.at(F, c, E)
    return F


def no_balance(S):  # why a run gets no equilibrium check, or None
    if S.get("analysis") == "transient": return "in motion the inertia of the part carries a share of the load, so supports and loads need not balance and the equilibrium check is left out"


def no_moments(out, eq):  # with large deflection the loads act where the part has moved to, which the sums about the undeformed shape do not know
    for e in eq.values():
        for k in ("reaction_point", "reaction_moment_at_point"): e.pop(k, None)
        e.update({k: None for k in ("applied_moment", "reaction_moment", "moment_residual", "moment_residual_pct", "moment_component_pct", "moment_residual_ref")})
    if eq: out["equilibrium_note"] = "large deflection: the forces are compared, with every pressure on its deformed face and the centrifugal force of the deformed shape; the moments are not, because the loads have moved with the part"


# --- numbers and verdict of a level -------------------------------------------------------------------------------------------------
def strain_limit(S, name):  # (the largest plastic strain the body may reach, whether a safety factor was asked for in its place). None: nothing judges it
    own = (next((p for p in S.get("mating_parts") or [] if p.get("name") == name), {}) if name != "PART" else S).get("criteria") or {}; cr = S.get("criteria") or {}
    sf = "sf_required" in own or "sf_required" in cr; lim = cr.get("plastic_strain_max")
    return lim if lim is not None else STRAIN_MAX if sf else None, sf


def sf_note(S, name, lim):  # said whenever a safety factor was asked for a body that may yield
    who = "the part" if name == "PART" else name
    return f"A safety factor on yield does not apply to {who}, because its material may yield here. It is judged by its largest plastic strain, up to {100 * lim:.3g} %" + ("." if (S.get("criteria") or {}).get("plastic_strain_max") is not None else " unless you set another limit.")


def level_info(E, S, tag, Z, xf, out_of):  # the key `nonlinear` of a level; out_of: {body: the nodes its criteria.exclude leaves out}
    names = [s["name"] for s in Z.stp]; o = {"steps": step_info(S, E.path("fea", tag), names, Z)}
    if "PE" in xf:
        own, told = {}, []
        for body, m in Z.mats:
            if not strength.yields(S, m): continue
            ip = np.nonzero(Z.bmask(body) & ~out_of[body])[0]; lim, sf = strain_limit(S, body)
            if not len(ip): E.die(5, "setup", f"Every place of {'the part' if body == 'PART' else body} is left out of the verdict, so no permanent strain is left to judge. Leave out less.", f"[{tag}] criteria.exclude leaves no node of {body} for the plastic strain")
            hi = [float(p[ip].max()) for p in xf["PE"]]; k = int(np.argmax(hi)); j = ip[int(np.argmax(xf["PE"][k][ip]))]
            own[body] = {"value": hi[k], **({"limit": lim} if lim is not None else {}), "at": {"node": int(Z.used[j]), "xyz": [round(float(c), 3) + 0.0 for c in Z.X[j]], "step": names[k]}}
            if sf: own[body]["note"] = sf_note(S, body, lim); told.append(own[body]["note"])
        w = max(own, key=lambda b: own[b]["value"] / own[b].get("limit", 1.0))  # the body nearest to its limit speaks for all
        o.update(plastic_strain_max=own[w]["value"], plastic_strain_at={**own[w]["at"], **({"body": w} if w != "PART" else {})})
        if "limit" in own[w]: o["plastic_strain_limit"] = own[w]["limit"]
        if len(Z.mats) > 1 or told: o["plastic_bodies"] = own
    said = {}  # reason: the remote loads it holds for
    for l in (l for s in [*(S.get("steps") or [S]), S.get("preload") or {}] for l in s.get("loads") or [] if l.get("type") == "remote"):
        if (w := coupling_why(S, l)) and (n := supports.load_words(l, E.rlabel)) not in said.setdefault(w, []): said[w].append(n)
    if notes := [n for n in (*(told if "PE" in xf else ()), Z.held, bolts_note(S), many_rows(S), *(f"The face under the {n} is held rigid, {w}." + ("" if large(S) else ' ("coupling": "distributing" gives it the fixed pattern.)') for w, r in said.items() for n in r), *pattern_yields(E, S, tag, Z, xf)) if n]: o["notes"] = notes
    return o


def pattern_yields(E, S, tag, Z, xf):  # a loaded face that yields under the fixed pattern of a distributing coupling: allowed, but the part next to it is weaker in the model than with a stiff part attached
    o = []
    for n in dict.fromkeys(remotes(S, "distributing")) if "PE" in xf else ():
        m = np.any([Z.rm(l["region"]) for s in [*(S.get("steps") or [S]), S.get("preload") or {}] for l in s.get("loads") or [] if l.get("type") == "remote" and l.get("name", l["region"]) == n], 0)
        if (v := max(float(p[m].max()) for p in xf["PE"])) > 1e-4: o.append(f"The face under the load {E.rlabel(n)} yields itself: up to {100 * v:.2g} % strain stays there. It moves further than a face that a stiff part holds. (\"coupling\": \"kinematic\" holds it rigid.)"); E.log("fea", f"[{tag}] WARNING: {o[-1]}")
    return o


def bolts_note(S):
    if large(S) and any(c.get("type") in ("bolt", "pin") for c in S.get("connections") or []): return "With large deflection, bolts and pins keep the axis they start with. Where the part turns more than a few degrees there, their forces are not reliable."


NEAR = 0.9  # from this share of its limit on, a plastic strain of a run with contact and yielding is no pass: it can be 6 % low (measured on a ring around the contact, against 100 fixed increments)


def level_result(S, r):  # what criteria.T_max_C and criteria.plastic_strain_max say about a level
    o, n = thermal.level_result(S, r), r.get("nonlinear") or {}; lim, w = n.get("plastic_strain_limit", (S.get("criteria") or {}).get("plastic_strain_max") if "plastic_strain_max" in n else None), (n.get("plastic_strain_at") or {}).get("body", "PART")
    def judge(v, lim, at, note=None):
        p = {"value": v, "limit": lim, "pass": v <= lim, "at": at, **({"note": note} if note else {})}
        if p["pass"] and v >= NEAR * lim * (1 - 1e-9) and plastic(S) and any(c.get("type") == "contact" for c in S.get("connections") or []): p.update({"pass": None, "words": f"The largest plastic strain, {100 * v:.3g} %, is just under its limit of {100 * lim:.3g} %, and at a contact that yields it can come out about 6 % low. Apply the load in more steps, or make the part a little thicker."})
        return p
    own = {b: judge(x["value"], x["limit"], x["at"], x.get("note")) for b, x in (n.get("plastic_bodies") or {}).items() if "limit" in x}
    if lim is not None: o["plastic"] = {**(own.get(w) or judge(n["plastic_strain_max"], lim, n["plastic_strain_at"])), "at": n["plastic_strain_at"], **({"body": w} if w != "PART" else {})}
    for b, x in (r.get("parts") or {}).items():
        if b in own: x["plastic"] = {k: own[b][k] for k in ("value", "limit", "pass")}; x["pass"] = own[b]["pass"]
    return o


def change(S, co, fi, ch):  # the coarse to fine change of plastic strain probes: below 1e-4 the change is given in % of 1e-4, so a spot that only just yields does not hold up the check
    o = {n: 100 * (fi["probes"][n] - co["probes"][n]) / max(abs(co["probes"][n]), 1e-4) for n in ch if S.get("probes", {}).get(n, {}).get("field") == "PE"}
    lim, a, b = (fi.get("nonlinear") or {}).get("plastic_strain_limit", (S.get("criteria") or {}).get("plastic_strain_max")), *((r.get("nonlinear") or {}).get("plastic_strain_max") for r in (co, fi))
    if None not in (lim, a, b): o["plastic_strain"] = 100 * (b - a) / max(a, lim / 10, 1e-4)  # the judged strain (criteria.exclude left out) is always checked; far below its limit the change counts in % of a tenth of the limit
    return o


# --- report -------------------------------------------------------------------------------------------------------------------------
def material_text(m, S):  # what follows the name of the material
    if h := m.get("hyperelastic"): return f"rubber, {h['model'].replace('_', '-').title()} " + ", ".join(f"{k.replace('_per_MPa', '').replace('_MPa', '')} {v} {'MPa' if k.endswith('_MPa') and 'per' not in k else '1/MPa' if 'per' in k else ''}".rstrip() for k, v in h["constants"].items()) + ("" if any(k.startswith("D") for k in h["constants"]) else ", nearly incompressible (nu 0.475)")
    if o := m.get("orthotropic"): return f"orthotropic, E {o['E_MPa']} MPa, nu12, nu13, nu23 {o['nu']}, G12, G13, G23 {o['G_MPa']} MPa, " + (("direction 1 radial, 2 around, 3 along the axis " + str(d["axis"]) + " through " + str(d.get("center", [0, 0, 0])) if "axis" in d else f"direction 1 along {d['x']}, 2 towards {d['y']}") if (d := m.get("direction")) else "directions 1, 2, 3 along x, y, z")
    o = f"E {m.get('E_MPa')} MPa, nu {m.get('nu')}"
    if plastic(S) and (cs := curves(m, S)): o += ", " + " and ".join(f"yields at {c[0][0]:.5g} MPa and reaches {c[-1][0]:.5g} MPa at a plastic strain of {c[-1][1]:g}" + (f" at {t:g} C" if t is not None else "") for c, t in (cs if len(cs) < 3 else [cs[0], cs[-1]])) + f" ({m.get('hardening', 'isotropic')} hardening)"
    return o


def run_text(S):
    o = []
    if plastic(S): o.append("plasticity")
    if large(S): o.append("large deflection" + (" (rubber always uses it)" if rubber(S) else "") + ": loads and stiffness follow the deformed shape, stresses are true stresses")
    o = ["Nonlinear: " + " and ".join(o) + "."] if o else []
    if plastic(S) and (w := list(dict.fromkeys(m.get("name") or "unnamed" for m in materials(S) if len(curves(m, S)) > 1 and "plastic_curve" not in m["by_temperature"][0]))):
        o.append(f"Assumed for {', '.join(w)}: the curve after yield is the one at 20 C, scaled by the yield strength when hot. That is safe for structural steel to about 400 C and not proven for other metals; a measured curve per temperature replaces it.")
    if rubber(S): o.append("In rubber, trust the von Mises stress or an average over a face, not one stress component at one point: its pressure part swings from node to node.")
    if S.get("analysis") == "transient":
        t, r = S["time"], rayleigh(S)
        o.append(f"Motion over time: 0 to {t['end_s']:g} s from rest, time step up to {t['dt_s']:.4g} s on the coarse mesh and smaller in step with the elements on the fine one, {len(thermal.times(S))} result times. " + (f"Damping C = alpha M + beta K, alpha {r[0]:.4g} 1/s, beta {r[1]:.4g} s." if r else "No damping."))
    return o
