"""Bolts and fillet welds, checked by hand formulas from the forces the solve gives: the force and moment a support puts on the part, or the force in a bolt
that is a connection of the model. Setup blocks "bolts" and "welds" (CONTRACT.md "Bolts and welds"), read after the solve, so a new size, class or
throat is judged from the stored result. Nothing here changes the stress of the part. Lengths mm, forces N, stresses MPa.

Bolt group: the plate is rigid and the bolts are equal, so the force is shared evenly and the moment about the middle of the group by distance.
Weld group: the same with the throat area along the lines (the elastic method).

Sources, every page opened 2026-12-22 (the examples are in tests/test_joints.py):
  [1] Shigley's Mechanical Engineering Design, slides of chapter 8, https://www.mechfamily-ju.com/storage/images/files/file_1732477195pB8xc.pdf:
      bolt load C P + Fi, load factor (Sp At - Fi)/(C P), separation Fi/(P (1 - C)), stiffness of bolt and members, bolt group in shear
  [2] NASA-STD-5020B, https://standards.nasa.gov/sites/default/files/standards/NASA/B/0/2021-08-06-nasa-std-5020b_final.pdf: tension and shear together
      (Eq. 20 shank, Eq. 22 threads in the shear plane; the preload is left out), separation and slip with the lowest preload (Eq. 19, 84, 86)
  [3] Sandia, Guideline for Bolted Joint Design and Analysis, https://www.osti.gov/servlets/purl/929124: a torque wrench on dry bolts gives the preload within 35 %
  [4] EN 1993-1-8 as worked in https://www.ct.upt.ro/studenti/cursuri/neagu/Application7.pdf (bolts) and .../Application6.pdf (welds: resultant on the
      throat against fu/(sqrt(3) beta_w)); the partial factor 1.25 is not in the factors here, it belongs to the required factor
  [5] Strengths: https://www.engineeringtoolbox.com/metric-bolts-minimum-ultimate-tensile-proof-loads-d_2026.html, .../us-bolts-tensile-proof-load-d_2066.html,
      stainless https://roymech.org/Useful_Tables/Screws/Strength.html
  [6] Shigley, slides of chapter 9, https://web.itu.edu.tr/~halit/Makel/Ch_9_slides_m.pdf: weld groups under a force and a moment
  [7] Weld metal 0.60 of the electrode's tensile strength: https://wiredwhite.com/calcs/fillet-weld-strength-calculator/"""
import math, re
import numpy as np
import connections, contract, edges, nonlinear, strength

KINDS = ("bolts", "welds", "seats", "grips")  # seats: what each head and nut presses on, grips: whether the parts pressed together slide or come apart. Both are there without a block in the setup

METRIC = {1.6: .35, 2: .4, 2.5: .45, 3: .5, 3.5: .6, 4: .7, 5: .8, 6: 1, 7: 1, 8: 1.25, 10: 1.5, 12: 1.75, 14: 2, 16: 2, 18: 2.5, 20: 2.5, 22: 2.5, 24: 3, 27: 3, 30: 3.5, 33: 3.5, 36: 4, 39: 4}  # coarse pitch
INCH = {"#4": (.112, 40), "#6": (.138, 32), "#8": (.164, 32), "#10": (.19, 24), "#12": (.216, 24), "1/4": (.25, 20), "5/16": (.3125, 18), "3/8": (.375, 16), "7/16": (.4375, 14), "1/2": (.5, 13), "9/16": (.5625, 12),
        "5/8": (.625, 11), "3/4": (.75, 10), "7/8": (.875, 9), "1": (1.0, 8), "1 1/8": (1.125, 7), "1 1/4": (1.25, 7), "1 3/8": (1.375, 6), "1 1/2": (1.5, 6)}  # diameter, coarse threads per inch
KSI = 6.894757
CLASS = {"4.6": (400, 225), "4.8": (420, 310), "5.6": (500, 280), "5.8": (520, 380), "6.8": (600, 440), "8.8": (800, 580), "9.8": (900, 650), "10.9": (1000, 830), "12.9": (1200, 970),
         "A2-50": (500, 210), "A4-50": (500, 210), "A2-70": (700, 450), "A4-70": (700, 450), "A2-80": (800, 600), "A4-80": (800, 600)}  # tensile strength, proof strength (stainless: the 0.2 % limit)
GRADE = {"2": ((.75, 74, 55), (1.5, 60, 33)), "5": ((1.0, 120, 85), (1.5, 105, 74)), "8": ((1.5, 150, 120),)}  # SAE: up to this diameter (in), tensile, proof (ksi)
BOLT = {"name", "support", "connection", "contact", "at", "axis", "size", "class", "preload_N", "preload_scatter", "friction", "grip_mm", "thread_in_grip_mm", "member_E_MPa", "bolt_E_MPa", "joint_constant", "shear_planes", "threads_in_shear", "sf_required"}
WELD = {"name", "support", "lines", "throat_mm", "leg_mm", "fu_MPa", "beta_w", "electrode_MPa", "strength_MPa", "sf_required"}
SCATTER, PRELOAD = 0.35, 0.75  # under the nominal preload with a torque wrench [3]; share of the proof load a bolt is tightened to when nothing is said
ELECTRODE = {"E60": 414, "E70": 483, "E80": 552}  # weld metal by its AWS class: tensile strength in ksi
_f = lambda v: float(f"{v:.6g}")
_n = lambda v: "-" if v is None else f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}"  # a force in text


def size(s):  # "M8", "M10x1.25", "3/8", "3/8-24", "#10-32", "1/2-13 UNC" -> (diameter, pitch, inch?) in mm, or None
    t = " ".join(str(s).upper().replace('"', "").replace("UNC", "").replace("UNF", "").replace("X", " X ").split())
    if m := re.fullmatch(r"M ?(\d+(?:\.\d+)?)(?: X (\d+(?:\.\d+)?))?", t):
        d = float(m[1]); p = float(m[2]) if m[2] else METRIC.get(d); return (d, p, False) if p and 0 < p < d / 3 else None
    if m := re.fullmatch(r"(#\d+|\d+(?:[ -]\d+/\d+)?|\d+/\d+)(?: ?- ?(\d+))?", t):
        k = re.sub(r"(\d)-(\d+/)", r"\1 \2", m[1]); d = INCH.get(k)
        if d and (n := int(m[2]) if m[2] else d[1]) and d[1] <= n <= 80: return d[0] * 25.4, 25.4 / n, True
    return None


def areas(d, p, inch):  # stress area, area at the bottom of the thread, shank area [1]
    a = lambda x: math.pi / 4 * x * x
    return a(d - (0.9743 if inch else 0.9382) * p), a(d - (1.299038 if inch else 1.226869) * p), a(d)


def grade(c, d):  # a class as text, or {"tensile_MPa", "proof_MPa"} -> (tensile, proof strength, its name), or None
    if isinstance(c, dict): return (float(c["tensile_MPa"]), float(c["proof_MPa"]), "own values") if _pos(c.get("tensile_MPa")) and _pos(c.get("proof_MPa")) and c["proof_MPa"] <= c["tensile_MPa"] else None
    t = str(c).upper().replace("CLASS", "").strip()
    if t in CLASS: return (830 if t == "8.8" and d > 16 else CLASS[t][0], 600 if t == "8.8" and d > 16 else CLASS[t][1], f"class {t}")
    g = re.sub(r"SAE|GRADE|GR\.?|J429", "", t).strip()
    return next(((s * KSI, p * KSI, f"SAE grade {g}") for m, s, p in GRADE.get(g, ()) if d <= m * 25.4 + 1e-6), None)


def library():  # what the page offers: sizes with coarse thread, classes, the proof load of each pair (N) and the assumptions made when nothing is said
    sizes = [f"M{d:g}" for d in METRIC] + list(INCH); classes = [*CLASS, *(f"SAE {g}" for g in GRADE)]; proof = {}
    for s in sizes:
        z = size(s); proof[s] = {c: round(g[1] * areas(*z)[0], 1) for c in classes if (g := grade(c, z[0]))}
    return {"sizes": [{"size": s, "d_mm": round(size(s)[0], 4)} for s in sizes], "classes": classes, "proof_N": proof, "preload": PRELOAD, "scatter": SCATTER, "electrodes": ELECTRODE}


def _num(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
def _pos(v): return _num(v) and v > 0
def _vec(v): return isinstance(v, (list, tuple)) and len(v) == 3 and all(map(_num, v))
def _list(v): return v if isinstance(v, list) else [] if v is None else [v]


def share(P, w, c, F, M):
    """Traction at each point of a rigid group (weights w: 1 per bolt, or area) under the force F and the moment M about its centre c: F/sum(w) plus omega x r,
    omega from the moments of inertia of the group. Returns (tractions, the part of M the points cannot carry: about the line they lie on)."""
    r = P - c; I = sum(q * ((x @ x) * np.eye(3) - np.outer(x, x)) for q, x in zip(w, r)); L, V = np.linalg.eigh(I); on = L > 1e-9 * max(L[-1], 1e-30)
    om = V[:, on] @ ((V[:, on].T @ M) / L[on]) if on.any() else np.zeros(3)
    return F / np.sum(w) + np.cross(om, r), M - V[:, on] @ (V[:, on].T @ M)


def stiffness(d, At, inch, l, Eb, Em, lt=None):  # (kb, km): bolt with its thread partly in the grip l, members of one material [1]; the bolt length is the grip, a nut and two threads
    if lt is None:
        L = l + 0.875 * d + 2 * 0.15 * d; LT = 2 * d + ((6.35 if L <= 152.4 else 12.7) if inch else 6 if L <= 125 else 12 if L <= 200 else 25); lt = l - min(max(L - LT, 0), l)
    Ad = math.pi / 4 * d * d
    return Ad * At * Eb / (Ad * lt + At * (l - lt)), 0.5774 * math.pi * Em * d / (2 * math.log(5 * (0.5774 * l + 0.5 * d) / (0.5774 * l + 2.5 * d)))


def together(T, V, Tu, Vu, threads, keep=0.0):  # the factor on the outside load at which tension and shear together break the bolt [2]; keep: a bolt force that does not grow with the load
    T = max(T, 0.0)
    if T <= 0 and V <= 0: return None
    a, b = (2.0, 1.2) if threads else (1.5, 2.5); g = lambda x: ((keep + x * T) / Tu) ** a + (x * V / Vu) ** b - 1
    if g(0) >= 0: return 0.0
    lo, hi = 0.0, min(([(Tu - keep) / T] if T > 0 else []) + ([Vu / V] if V > 0 else []))
    for _ in range(60): m = (lo + hi) / 2; lo, hi = (m, hi) if g(m) < 0 else (lo, m)
    return lo


def factors(q, P, V, Fb=None):  # one bolt: the four factors on the outside load (None: this load cannot do that). P: outside tension, V: shear, Fb: the bolt force a model with the bolt in it gives
    n = {}; Fi, Fm, C = q["preload_N"], q["preload_min_N"], q["C"]; lim = q["proof_MPa"] * q["At_mm2"]; grow = (C * P if P else 0.0) if Fb is None else Fb - Fi  # a pin (shear only) has no C
    n["bolt load"] = max(lim - Fi, 0.0) / grow if grow > 1e-9 * lim else None  # the bolt reaches its proof load
    n["tension and shear"] = together(P if Fb is None else grow, V, q["tensile_MPa"] * q["At_mm2"], q["shear_N"], q["threads"], 0.0 if Fb is None else Fi)
    if q["clamped"] is None and Fb is None:
        n["separation"] = Fm / ((1 - q["C_sep"]) * P) if P > 1e-9 * lim and Fi > 0 and q["C_sep"] < 1 else None
        if q["mu"]: n["slip"] = q["mu"] * Fm / s if (s := V + q["mu"] * P) > 1e-9 * lim else None
    return n


def _least(n): return min(((v, k) for k, v in n.items() if v is not None), default=(None, None))


def _bolt(b, SU, fi):
    d, p, inch = size(b["size"]); fu, sp, nm = grade(b["class"], d); At, Ar, Ad = areas(d, p, inch); cn = {c.get("name"): c for c in SU.get("connections") or []}
    names = _list(b.get("connection")); model = [cn.get(x, {}) for x in names]; say = []; note = []; threads = b.get("threads_in_shear", True); planes = b.get("shear_planes", 1)
    Fi = b["preload_N"] if "preload_N" in b else model[0].get("preload_N", 0.0) if model else PRELOAD * sp * At
    if "preload_N" not in b and not model: say.append(f"preload {_n(Fi)} N = {100 * PRELOAD:g} % of the proof load, because none is given")
    sc = b.get("preload_scatter", SCATTER) if Fi > 0 else 0.0
    if Fi > 0: say.append(f"separation and slip use the lowest preload, {100 * sc:g} % under the nominal one" + (" (torque wrench on dry bolts)" if "preload_scatter" not in b else "") if sc else "separation and slip use the nominal preload (preload_scatter 0)")
    al = 0.6 if not threads or fu < 950 else 0.5; C = Cs = None; k = {}
    if not model:
        if "joint_constant" in b: C = Cs = b["joint_constant"]; say.append(f"the bolt takes {C:g} of the outside tension (joint_constant)")
        elif Fi <= 0: C, Cs = 1.0, 0.0; say.append("no preload: the bolt takes the whole outside tension")
        elif "grip_mm" in b:
            Em = b.get("member_E_MPa") or SU["material"].get("E_MPa") or 2e5; kb, km = stiffness(d, At, inch, b["grip_mm"], b.get("bolt_E_MPa", 193000.0 if str(b["class"]).upper()[:2] in ("A2", "A4") else 206800.0), Em, b.get("thread_in_grip_mm"))
            C = Cs = kb / (kb + km); k = {"kb_N_mm": _f(kb), "km_N_mm": _f(km)}; say.append(f"the bolt takes {C:.3g} of the outside tension, from the stiffness of bolt and clamped parts (grip {b['grip_mm']:g} mm, E {Em:g} MPa)")
        else: C, Cs = 1.0, 0.0; say.append("no grip_mm: the whole outside tension counts on the bolt and again against the clamp force (safe side)")
    say.append(f"shear strength {al:g} x tensile strength on the {'thread' if threads else 'shank'} area, {planes} shear plane{'s' if planes > 1 else ''}")
    q = {"preload_N": Fi, "preload_min_N": (1 - sc) * Fi, "C": C, "C_sep": Cs, "proof_MPa": sp, "tensile_MPa": fu, "At_mm2": At, "shear_N": planes * al * fu * (At if threads else Ad), "threads": threads, "mu": b.get("friction"), "clamped": b.get("contact")}
    rows, left = {}, None
    if names:
        res = fi.get("connections") or {}; at = [None] * len(names); say.append("tension and shear in each bolt come from the solved model" + (": the bolt is a spring along its axis there, so shear shows up in the contact or pins that carry it" if any(m.get("type") == "bolt" for m in model) else ""))
        for sn in dict.fromkeys(s for x in names for s in res.get(x) or {} if s != "preload"):
            rows[sn] = []
            for x in names:
                r = (res.get(x) or {}).get(sn)
                if r is None: continue
                f = None if "axial_N" in r else r["force"]; T, V = (r["axial_N"], r["shear_N"]) if f is None else (0.0, float(np.linalg.norm(f)))  # a pin carries shear only
                rows[sn].append({"bolt": x, "bolt_load_N": _f(T), "shear_N": _f(V), "factors": factors(q, 0.0, V, T if f is None else None)})
        if b.get("contact"):
            c = res.get(b["contact"]) or {}; N0 = (c.get("preload") or {}).get("normal_N"); mu = b.get("friction")
            for sn, rs in rows.items():
                r = c.get(sn)
                if r is None or not N0: continue
                lost = N0 - r["normal_N"]; n = {"separation": (1 - sc) * N0 / lost if lost > 1e-6 * N0 else None}
                if mu: n["slip"] = mu * (1 - sc) * N0 / s if (s := r["shear_N"] + mu * max(lost, 0.0)) > 1e-6 * N0 else None
                rs.append({"bolt": f"contact {b['contact']}", "clamp_N": _f(r["normal_N"]), "clamp_preload_N": _f(N0), "shear_N": _f(r["shear_N"]), "factors": n})
    else:
        re_ = fi.get("reactions") or {}; sup = _list(b["support"]); ax = b.get("axis"); nv = fi.get("support_normals") or {}
        one = "at" not in b; at = [r["at"] for x in sup for r in list((re_.get(x) or {}).values())[:1]] if one else b["at"]
        if ax is None:
            v = sum((np.array(nv[x]) for x in sup if nv.get(x)), np.zeros(3)); L = np.linalg.norm(v)
            if L < 0.9 * len(sup): return None, f"the direction of the bolts is not clear from the support: give \"axis\", from the part into what it is bolted to"
            ax = (v / L).round(9).tolist(); say.append(f"bolt direction {[round(x, 3) + 0.0 for x in ax]} = out of the held face")
        a = np.array(ax, float); a /= np.linalg.norm(a); X = np.array(at, float); c = X.mean(0)
        if not one: say.append(f"rigid plate: the {len(X)} bolts share the force evenly and the moment by their distance from the middle of the group")
        else: say.append("one bolt in each support; the moment at a single bolt is not checked")
        for sn in dict.fromkeys(s for x in sup for s in re_.get(x) or {}):
            rs = [r[sn] for x in sup if (r := re_.get(x)) and sn in r]
            if one: S = np.array([r["force"] for r in rs], float)
            else:
                F = sum(np.array(r["force"]) for r in rs); M = sum(np.array(r["moment"]) + np.cross(np.array(r["at"]) - c, r["force"]) for r in rs); S, lo = share(X, np.ones(len(X)), c, F, M); m = np.linalg.norm(lo)
                if m > 0.01 * np.linalg.norm(M) and m > 1e-3 * d * np.linalg.norm(F): left = max(left or (0, ""), (float(m), sn))
            rows[sn] = [{"bolt": i + 1, "at": [_f(x) for x in P], "tension_N": _f(T), "shear_N": _f(V), "bolt_load_N": _f(Fi + C * max(T, 0.0)), "factors": factors(q, T, V)} for i, (P, f) in enumerate(zip(X, S)) for T in [float(f @ a)] for V in [float(np.linalg.norm(f - T * a))]]
    if not any(rows.values()): return None, "the solve gave no force for it"
    sf, gov, sn, r = min(((*_least(x["factors"]), s, x) for s, xs in rows.items() for x in xs), key=lambda t: math.inf if t[0] is None else t[0])
    if left: note.append(f"the bolts lie on one line, and a moment of {_n(left[0])} N mm about that line (case {left[1]}) is not judged: the plates must carry it. Add the other bolts, or model the joint with bolts and contacts")
    if Fi > sp * At: note.append(f"the preload {_n(Fi)} N is over the proof load {_n(sp * At)} N")
    if any(x.get("clamp_N", 1) <= 0 for xs in rows.values() for x in xs): note.append("the clamped faces are open in a load case")
    say.append("not checked: bearing and tear-out of the plate at the hole, stripping of the thread, prying, bending of the bolt, fatigue, heat")
    out = {"size": str(b["size"]), "class": nm, "count": len(at), "proof_MPa": _f(sp), "tensile_MPa": _f(fu), "stress_area_mm2": _f(At), "proof_load_N": _f(sp * At), "preload_N": _f(Fi), "shear_strength_N": _f(q["shear_N"]), **({"joint_constant": _f(C)} if C is not None else {}), **k}
    if (mx := max((x["bolt_load_N"] for xs in rows.values() for x in xs if "bolt_load_N" in x), default=None)) is not None: out["proof_used_pct"] = _f(100 * mx / (sp * At))
    return {**out, "sf": sf, "governs": gov, "step": sn, "worst": r, "judged": not left, "over": Fi > sp * At, "cases": rows, "sources": [1, 2, 3, 4, 5], "assumptions": say, "notes": note}, None


def points(lines):  # weld lines as (start, end) pairs; a circle becomes 72 pieces of the same total length
    out = []
    for l in lines:
        if isinstance(l, dict):
            c = l["circle"]; o, n, r = np.array(c["center"], float), np.array(c["axis"], float), c["r"]; n /= np.linalg.norm(n); u = np.cross(n, np.eye(3)[int(np.argmin(np.abs(n)))]); u /= np.linalg.norm(u); v = np.cross(n, u)
            t = np.linspace(0, 2 * np.pi, 73); r = r * (np.pi / 72) / np.sin(np.pi / 72); P = o + r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)
        else: P = np.array(l, float)
        out += list(zip(P[:-1], P[1:]))
    return np.array(out)


def group(seg, throat):  # points and weights that give area, centre and inertia of straight weld lines exactly (Simpson: the inertia is quadratic along a line)
    a, b = seg[:, 0], seg[:, 1]; A = throat * np.linalg.norm(b - a, axis=1); P = np.concatenate([a, (a + b) / 2, b]); w = np.concatenate([A / 6, 4 * A / 6, A / 6])
    return P, w, (w[:, None] * P).sum(0) / w.sum()


def weld_strength(w, m):  # (shear strength on the throat, where it comes from)
    if "strength_MPa" in w: return w["strength_MPa"], "given"
    if "electrode_MPa" in w: return 0.6 * w["electrode_MPa"], f"0.60 x electrode strength {w['electrode_MPa']:g} MPa"
    fu = w.get("fu_MPa") or m.get("Sut_MPa"); bw = w.get("beta_w") or (0.8 if fu <= 360 else 0.85 if fu <= 430 else 0.9 if fu <= 510 else 1.0)
    return fu / (math.sqrt(3) * bw), f"tensile strength of the {'joined steel' if 'fu_MPa' in w else 'part'} {fu:g} MPa / (1.732 x {bw:g})"


def _weld(w, SU, fi):
    a = w.get("throat_mm") or math.sqrt(0.5) * w["leg_mm"]; seg = points(w["lines"]); P, q, c = group(seg, a); R, why = weld_strength(w, SU["material"]); re_ = fi.get("reactions") or {}; sup = _list(w["support"]); rows, left = {}, None
    for sn in dict.fromkeys(s for x in sup for s in re_.get(x) or {}):
        rs = [r[sn] for x in sup if (r := re_.get(x)) and sn in r]; F = sum(np.array(r["force"]) for r in rs); M = sum(np.array(r["moment"]) + np.cross(np.array(r["at"]) - c, r["force"]) for r in rs)
        t, lo = share(P, q, c, F, M); m = np.linalg.norm(lo); s = np.linalg.norm(t, axis=1); i = int(np.argmax(s))
        if m > 0.01 * np.linalg.norm(M) and m > 1e-3 * a * np.linalg.norm(F): left = max(left or (0, ""), (float(m), sn))
        rows[sn] = {"stress_MPa": _f(s[i]), "at": [_f(x) for x in P[i]], "direct_MPa": _f(np.linalg.norm(F) / q.sum()), "sf": R / s[i] if s[i] > 1e-9 * R else None}
    if not rows: return None, "the solve gave no force for its support"
    sn, r = min(rows.items(), key=lambda t: math.inf if t[1]["sf"] is None else t[1]["sf"]); L = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1); note = []
    if left: note.append(f"the weld is one straight line, and a moment of {_n(left[0])} N mm about it (case {left[1]}) would bend its root: not judged. Weld the other side too, or give all lines")
    if a < 3: note.append(f"throat {a:.3g} mm: EN 1993-1-8 counts no fillet weld under 3 mm")
    if not isinstance(w["lines"][0], dict) and L.sum() < max(30, 6 * a): note.append(f"length {L.sum():.3g} mm: EN 1993-1-8 counts no weld shorter than 30 mm or 6 throats")
    say = [f"throat {a:.4g} mm" + ("" if "throat_mm" in w else f" = 0.707 x leg {w['leg_mm']:g} mm"), f"shear strength {R:.4g} MPa: {why}", "the resultant of all stress on the throat counts as shear (safe side)", "rigid parts: force shared by throat area, moment by distance from the middle of the weld",
           "the lines count at full length and full throat", "not checked: the parts beside the weld, fatigue, weld defects, softening by the heat (aluminum)"]
    return {"throat_mm": _f(a), "length_mm": _f(L.sum()), "area_mm2": _f(q.sum()), "strength_MPa": _f(R), "sf": r["sf"], "governs": "weld throat", "step": sn, "stress_MPa": r["stress_MPa"], "at": r["at"], "judged": not left, "cases": rows, "sources": [4, 6] + ([7] if "electrode_MPa" in w else []), "assumptions": say, "notes": note}, None


SOURCES = {1: "Shigley ch. 8", 2: "NASA-STD-5020B", 3: "Sandia bolted joint guideline (SAND2008-0371)", 4: "EN 1993-1-8", 5: "ISO 898-1 / SAE J429 / ISO 3506-1 strengths", 6: "Shigley ch. 9", 7: "AISC 360 weld metal"}


def _beside(fi, q, F):
    """How many times the pressure under the head the stress at the edge of its hole is, both from the tightening alone (edges.seat). 1 when the body has its largest stress somewhere else: then the washer does not lower it."""
    b = (fi.get("parts") or {}).get(q["body"]) or {}; at = b.get("at") or {}; s = ((b.get("steps") or {}).get("preload") or {}).get("stress_max_MPa") or (b.get("stress_max_MPa") if at.get("step") == "preload" else None); x = at.get("xyz"); p = F.get("preload")
    if not s or not p or x is None or "at" not in q or np.linalg.norm(np.cross(np.subtract(x, q["at"]), q["axis"])) > 1.25 * q["r_head_mm"]: return 1.0
    return max(s / edges.seat_pressure(p, q["r_hole_mm"], q["r_head_mm"]), 1.0)


def _hold(SU, fi, names, need, slides=True):
    """Contacts that carry together, with their forces from the solve: (the part of the present tightening of the bolts they need so that they neither slide nor come apart under `need` times the load, how many times the load
    does it now or None, which of the two, its load case). Friction holds friction x what still presses; a load that takes `off` from that takes as many times more as it grows, one that presses counts once."""
    mu = {c["name"]: c.get("friction") or 0.0 for c in SU.get("connections") or []}; C = {n: (fi.get("connections") or {}).get(n) or {} for n in names}; low = (0.0, None, "", None)
    N0 = {n: (r.get("preload") or {}).get("normal_N") or 0.0 for n, r in C.items()}; P, G = sum(N0.values()), sum(mu[n] * v for n, v in N0.items())
    if not P > 0: return low  # nothing presses any of them; one that carries nothing beside others that do changes nothing
    for s in dict.fromkeys(s for r in C.values() for s in r if s != "preload"):
        if any("normal_N" not in (r.get(s) or {}) for r in C.values()): continue
        off = sum(N0[n] - r[s]["normal_N"] for n, r in C.items()); T = sum(abs(r[s].get("shear_N") or 0.0) for r in C.values()); g = sum(mu[n] * (N0[n] - r[s]["normal_N"]) for n, r in C.items())
        ways = [(need * off / P, P / off, "separation")] if off > 0.01 * P else []
        if slides and G > 0 and T > 0.01 * G: ways.append(((need * (T + g) if g > 0 else need * T + g) / G, G / (T + g) if g > 0 else (G - g) / T, "slip" if g < 0.95 * (T + g) else "separation"))  # hardly any push along the faces: they open
        for x, sf, how in ways: low = (max(x, low[0]), *((sf, how, s) if low[1] is None or sf < low[1] else low[1:]))
    return low


def _pull(SU, fi, name): return max((((fi.get("connections") or {}).get(name) or {}).get("preload") or {}).get("axial_N") or 0.0, 0.0)  # how far the bolt is tightened
def _up(N): s = 100 if N >= 1000 else 10 if N >= 100 else 1; return math.ceil(N / s - 1e-3) * s


def _grip(SU, fi, L, name, need):
    """How far the bolt has to be tightened (N) so that the parts it presses together neither slide nor come apart under `need` times the load; the other bolts there change by the same share. 0 where nothing asks for it.
    Where the engine could not say which contacts the bolt presses (slip.of_mesh), every contact of the bodies under its head and nut, L of bolt_seats, counts."""
    J = fi.get("clamped"); R = SU.get("regions") or {}; on = {q["body"] for q in L}
    if J is None or any(j["bolts"] is None for j in J): J = [{"contacts": [c["name"]], "slides": True} for c in SU.get("connections") or [] if c.get("type") == "contact" and on & {connections.body_of(R, c.get(k)) for k in ("a", "b")}]
    return _pull(SU, fi, name) * max((_hold(SU, fi, j["contacts"], need, j["slides"])[0] for j in J if name in j.get("bolts", (name,))), default=0.0)


def _ends(SU, fi):
    """What is under each bolt head and nut that sits on a flat ring (engine.bolt_seats), {bolt: rows}: the needed factor and the yield strength there, None for a body that is not judged by its yield, and the bolt's largest force over the load cases, the tightening among them."""
    out = {}; mate = {m["name"]: m for m in SU.get("mating_parts") or []}; need0 = (SU.get("criteria") or {}).get("sf_required")
    for name, L in (fi.get("bolt_seats") or {}).items():
        F = {s: max(r["axial_N"], 0.0) for s, r in ((fi.get("connections") or {}).get(name) or {}).items() if "axial_N" in r}
        if not F: continue
        step = max(F, key=F.get); load = max(F[step] - F.get("preload", F[step]), 0.0)  # what the load adds to the tightening
        for q in L:
            own = mate.get(q["body"]) or SU; m = own.get("material") or {}; y = None if strength.ruled(m) else strength.of(SU, m); need = (own.get("criteria") or {}).get("sf_required") or need0
            out.setdefault(name, []).append({"q": q, "yield": y, "need": need, "force": F[step], "step": step, "load": load, "beside": _beside(fi, q, F), "grip": _grip(SU, fi, L, name, max(filter(None, (need, need0)), default=1.0))})
    return out


def _seats(E):
    """The mean pressure under each bolt head and nut against the yield strength of the body under it, at the largest force of the bolt (edges.seat). Only a body that yields and has a needed factor: a brittle one is not judged by yield, one that may yield is judged by its strain.
    When the parts need the bolt tightened further than it is (_grips), the washer that is advised is wide enough for that."""
    out = []
    for name, L in E.items():
        for e in L:
            q, y, need, F = e["q"], e["yield"], e["need"], e["force"]
            if not y or not need: continue
            s = edges.seat(F, q["r_hole_mm"], q["r_head_mm"], y, need, e["load"], q.get("r_room_mm"), e["beside"], e["grip"], max(F, _up(e["grip"]) + e["load"]) if e["grip"] > F - e["load"] else F); say = s["say"] if q["end"] == "head" else s["say"].replace("The bolt head", "The nut").replace("A head", "A nut"); h = s["help"]
            if q.get("asked_mm"): say += f" The {q['asked_mm']:g} mm that were set reach past the edge of the face, so only {2 * q['r_head_mm']:.4g} mm count."
            out.append({"name": f"{q['end'].capitalize()} of {name}", "bolt": name, "end": q["end"], "body": q["body"], "required": need, "pass": s["ok"], "sf": s["sf"], "governs": "seat pressure", "step": e["step"], "force_N": F, "pressure_MPa": s["pressure"], "yield_MPa": y, "say": say, **({"help": h["say"], "washer_mm": h["washer_mm"], "allowed_N": h["force_N"]} if h else {}), "notes": []})
    return out


def _tighter(SU, fi, E, bolts, share, need):
    """What makes a joint hold that slides or comes apart too early: ({bolt: N} it needs, {bolt: {end: washer in mm, None where none is wide enough}} for the seats that do not carry that, one sentence)."""
    to = {b: _up(_pull(SU, fi, b) * share) for b in bolts}; wide = {}
    for b in bolts:
        for e in E.get(b, []):
            if not e["yield"] or not e["need"]: continue
            q = e["q"]; h = edges.helps(to[b] + e["load"], q["r_hole_mm"], q["r_head_mm"], e["yield"] / e["beside"], e["need"], e["load"], q.get("r_room_mm"))
            if (h["force_N"] or 0) < to[b]: wide.setdefault(b, {})[q["end"]] = h["washer_mm"]
    N = list(to.values()); W = {x: [w[x] for w in wide.values() if x in w] for x in ("head", "nut")}; W = {x: None if None in v else max(v) for x, v in W.items() if v}
    if None in W.values(): return to, wide, f"It would take {max(N):,} N in {'the bolt' if len(N) < 2 else 'each bolt'}, and the face under the {' and '.join(x for x, v in W.items() if v is None)} does not carry that with any washer that fits: take more bolts, or a stronger material there."
    say = f"Tighten the bolt to at least {N[0]:,} N" if len(N) < 2 else f"Tighten each bolt to at least {N[0]:,} N" if len(set(N)) < 2 else f"Tighten every bolt {math.ceil(100 * (share - 1) - 1e-6)} % more"
    say += "" if not W else f", with washers of at least {W['head']} mm across under head and nut: with less the faces there do not carry it" if len(W) > 1 and len(set(W.values())) < 2 else f", with a washer of at least {' and '.join(f'{v} mm across under the {x}' for x, v in W.items())}: with less the face there does not carry it"
    d = {c["name"]: c.get("d_mm") for c in SU.get("connections") or []}; over = [b for b in bolts if (p := METRIC.get(d.get(b))) and to[b] > 1.02 * PRELOAD * grade("8.8", d[b])[1] * areas(d[b], p, False)[0]]
    return to, wide, say + ("." if not over else f". That is more than an M{d[over[0]]:g} of class 8.8 usually takes: use a larger or stronger bolt, or more of them.")


def _own(SU): return {b["contact"]: b.get("friction") for b in SU.get("bolts") or [] if b.get("contact")}  # contacts that a `bolts` block names: judged there
def _between(SU, name): return [connections.body_of(SU.get("regions") or {}, next(c for c in SU["connections"] if c["name"] == name).get(k)) for k in ("a", "b")]


def _needed(SU, names):  # the largest factor that the setup or a body at these contacts needs
    crit = {m["name"]: m.get("criteria") or {} for m in SU.get("mating_parts") or []}
    return max((v for v in ((SU.get("criteria") or {}).get("sf_required"), *(crit.get(b, {}).get("sf_required") for n in names for b in _between(SU, n))) if v), default=None)


def _unchecked(SU, fi):
    """The contacts that carry a load and are not judged by _grips, because the engine could not say which bolt presses them (slip.of_mesh): one entry for two bodies."""
    own = _own(SU); out = {}
    for j in fi.get("clamped") or []:
        if j["bolts"] is not None: continue
        for n in j["contacts"]:
            need = _needed(SU, [n]); sf = _hold(SU, fi, [n], need)[1] if need and not own.get(n) else None
            if sf is not None and sf <= 100: b = _between(SU, n); out.setdefault(frozenset(b), {"contacts": [], "between": b})["contacts"].append(n)
    return [{**x, "say": contract.slide_unsaid(x)} for x in out.values()]


def _grips(SU, fi, E):
    """Whether the parts that bolts of the model press together slide on each other or come apart before `sf_required` times the load, from the forces of the solve with the whole tightening. Only joints slip.slides finds:
    contacts that a bolt presses, and sliding only where nothing but friction holds. One that a `bolts` block names is judged there."""
    own = _own(SU); out = []
    for j in fi.get("clamped") or []:
        names = j["contacts"]; need = _needed(SU, names)
        if j["bolts"] is None or not need or all(n in own for n in names) and (not j["slides"] or all(own[n] for n in names)): continue
        share, sf, how, step = _hold(SU, fi, names, need, j["slides"])
        if sf is None or sf > 100: continue
        x = {"name": " and ".join(names), "contacts": names, "bolts": j["bolts"], "required": need, "pass": sf >= 0.999 * need, "sf": _f(sf), "governs": how, "step": step, "notes": []}
        x["say"] = f"The parts {'slide on each other' if how == 'slip' else 'come apart'} at {sf:.2f} times the load; {need:g} is needed." if sf < 1 else f"The parts {'hold against sliding' if how == 'slip' else 'stay together'} only up to {sf:.2f} times the load; {need:g} is needed." if not x["pass"] else f"The parts {'do not slide on each other' if how == 'slip' else 'stay together'} up to {sf:.2f} times the load; {need:g} is needed."
        if not x["pass"]: to, wide, h = _tighter(SU, fi, E, j["bolts"], share, need); x.update(help=h, tighten_N=to, washers_mm=wide)
        out.append(x)
    return out


def run(SU, fi):
    """The results block "joints" from the fine level (reactions, connections, support_normals), or None when the setup has no bolts and no welds and no bolt of the model sits on a flat ring."""
    # CalculiX turns a loaded face as a rigid body with its real angle also without large deflection, so the moment at the support drifts from the one of the loads: 1.1 % at 2 degrees
    out = {}; gap = max((e.get("moment_residual_pct") or 0 for e in (fi.get("equilibrium") or {}).values()), default=0) if nonlinear.on(SU) and not nonlinear.large(SU) else 0
    for k, f in (("bolts", _bolt), ("welds", _weld)):
        for i, b in enumerate(SU.get(k) or []):
            r, why = f(b, SU, fi); need = b.get("sf_required") or (SU.get("criteria") or {}).get("sf_required") or 1.5; h = {"name": b.get("name") or f"{k[:-1]} {i + 1}", "required": need}
            if r is None: out.setdefault(k, []).append({**h, "sf": None, "pass": None, "notes": [f"Not judged: {why}"]}); continue
            if nonlinear.on(SU): r["assumptions"].insert(0, "the forces are those of the nonlinear solve with the whole load of each case on")
            if gap > 2: r["notes"].append(f"the moment at the supports is up to {gap:.2g} % off the one of the loads, because the part turns far for a run without large deflection: set nonlinear.large_deflection")
            if b.get("connection") and (w := nonlinear.bolts_note(SU)): r["notes"].append(w.rstrip("."))
            j = r.pop("judged"); bad = r.pop("over", False) or r["sf"] is not None and r["sf"] < need; r["sf"] = r["sf"] if r["sf"] is None else float(r["sf"])
            out.setdefault(k, []).append({**h, "pass": False if bad else True if j else None, **{**r, "sources": [SOURCES[s] for s in r["sources"]]}})
    if SU.get("analysis", "static") == "static":
        E = _ends(SU, fi); out.update({k: v for k, v in (("seats", _seats(E)), ("grips", _grips(SU, fi, E))) if v})
    if out: ps = [x["pass"] for v in out.values() for x in v]; out["pass"] = False if False in ps else None if None in ps else True
    if SU.get("analysis", "static") == "static" and (u := _unchecked(SU, fi)): out = {"pass": None, **out, "unchecked": u}  # said, and no part of the verdict
    return out or None


def by_friction(SU, j):
    """The bolted joints of `joints` whose forces depend on where the friction acts, for contract.friction_path: those that friction or the tightening holds together (_grips), those read from connections of the model (every factor: bolt load, tension and shear, separation, slip),
    and those at a support when the setup holds the part at more than one. The only support takes the whole load whatever the friction does."""
    return [*((j or {}).get("grips") or []), *(x for b, x in zip(SU.get("bolts") or [], (j or {}).get("bolts") or []) if b.get("connection") or len(SU.get("bcs") or []) > 1)]


def word(p): return "FAIL" if p is False else "PASS" if p else "not judged"


def head(x, k, case=str):  # one joint in one sentence: for the log, the report and the MCP reply. case: what a reader is told for a load case (record.py)
    if k in ("seats", "grips"): return f"{x['name']} ({case(x['step'])}): {x['say']}{' ' + x['help'] if x.get('help') else ''} {word(x['pass'])}"
    s = "no load on it" if x["sf"] is None and x["pass"] else f"safety factor {x['sf']:.3g} against {x['governs']}, required {x['required']:g}" if x["sf"] is not None else "no safety factor"
    if k == "bolts" and "size" in x:
        w = x["worst"]; v = [f"bolt {w['bolt']}" if isinstance(w["bolt"], int) else str(w["bolt"])] + [f"{t} {_n(w[f])} N" for f, t in (("tension_N", "outside tension"), ("shear_N", "shear"), ("bolt_load_N", "bolt load"), ("clamp_N", "clamp force left")) if f in w]
        s += f" ({x['count']} x {x['size']} {x['class']}, preload {_n(x['preload_N'])} N; {case(x['step'])}, {', '.join(v)}" + (f"; highest bolt load {x['proof_used_pct']:.3g} % of proof" if "proof_used_pct" in x else "") + ")"
    elif "throat_mm" in x: s += f" (throat {x['throat_mm']:.3g} mm, {x['length_mm']:.4g} mm long; {case(x['step'])}, {x['stress_MPa']:.4g} MPa against {x['strength_MPa']:.4g} MPa)"
    return f"{k.capitalize()} \"{x['name']}\": {s}: {word(x['pass'])}" + "".join(f". {n}" for n in x["notes"])


def report_lines(j, case=str):
    if not j: return []
    if not any(j.get(k) for k in KINDS): return ["", *(x["say"] for x in j.get("unchecked") or [])]
    t = ["", "## Bolts and welds", "", "Hand formulas on the forces of the fine solve, beside the safety factor of the part.", ""]
    for k in KINDS:
        for x in j.get(k) or []:
            t += [f"- {head(x, k, case)}".rstrip(".") + "."]
            if "cases" not in x: continue
            if k == "bolts":
                ns = list(dict.fromkeys(n for xs in x["cases"].values() for r in xs for n in r["factors"])); g = lambda v: "-" if v is None else f"{v:.3g}"
                t += ["", "| Load case | Bolt | Outside tension (N) | Shear (N) | Bolt load (N) | " + " | ".join(f"Factor: {n}" for n in ns) + " |", "|---" * (5 + len(ns)) + "|"]
                t += [f"| {case(s)} | {r['bolt']} | {_n(r.get('tension_N'))} | {_n(r['shear_N'])} | {_n(r.get('bolt_load_N'))} | " + " | ".join(g(r["factors"].get(n)) for n in ns) + " |" for s, xs in x["cases"].items() for r in xs] + [""]
            else: t += ["", "| Load case | Highest stress (MPa) | At x, y, z (mm) | Factor |", "|---|---|---|---|"] + [f"| {case(s)} | {r['stress_MPa']:.4g} | {', '.join(f'{v:.4g}' for v in r['at'])} | {'-' if r['sf'] is None else format(r['sf'], '.3g')} |" for s, r in x["cases"].items()] + [""]
            t += [f"  Assumed: {'; '.join(x['assumptions'])}.", f"  Formulas and strengths: {', '.join(x['sources'])}.", ""]
    t += [f"- {x['say']}" for x in j.get("unchecked") or []]
    return t[:-1] if t[-1] == "" else t


def text_lines(j):  # the lines of the MCP reply
    return [l for k in KINDS for x in (j or {}).get(k) or [] for l in (head(x, k), *([f"  assumed: {'; '.join(x['assumptions'])}. Formulas: {', '.join(x['sources'])}"] if "assumptions" in x else []))] + [x["say"] for x in (j or {}).get("unchecked") or []]


def problems(S, an, typo=lambda k, w: None):
    """The faults of the blocks "bolts" and "welds" of a setup, one sentence each."""
    e = []; dic = lambda v: [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []; loose = {b.get("name") or b.get("region") for b in dic(S.get("bcs")) if set(contract.STIFFNESS) & set(b) or not {1, 2, 3} <= {x for x in _list(b.get("dofs")) if isinstance(x, int)}} if nonlinear.large(S) else ()
    m = S.get("material") if isinstance(S.get("material"), dict) else {}
    sup = {b.get("name") or b.get("region") for b in dic(S.get("bcs")) if isinstance(b.get("name") or b.get("region"), str) and ("dofs" in b or "coupling" in b)}; cn = {c.get("name"): c.get("type") for c in dic(S.get("connections")) if isinstance(c.get("name"), str)}; pre = any(t == "bolt" for t in cn.values())
    for k, known in (("bolts", BOLT), ("welds", WELD)):
        if k not in S: continue
        if not isinstance(S[k], list) or not S[k] or not all(isinstance(x, dict) for x in S[k]): e.append(f'{k} must be a list of blocks, e.g. ' + ('[{"name": "base", "support": "BASE", "at": [[x, y, z], ...], "size": "M8", "class": "8.8"}]' if k == "bolts" else '[{"name": "foot", "support": "BASE", "leg_mm": 5, "lines": [[[x, y, z], [x, y, z]]]}]')); continue
        if an not in ("static", "thermal_stress"): e.append(f"{k} are checked from the support forces of a static or thermal_stress analysis, not of {an}"); continue
        for i, b in enumerate(S[k]):
            wh = f"{k[:-1]} {b.get('name') or i + 1}"; n0 = len(e)
            for x in b:
                if x not in known: e.append(f"{wh}: unknown key {x!r}" + (f"; did you mean {t!r}?" if (t := typo(x, known)) else f"; it takes {', '.join(sorted(known))}"))
            if "name" in b and not (isinstance(b["name"], str) and b["name"].strip()): e.append(f"{wh}: name must be text")
            for x in ("sf_required", "grip_mm", "member_E_MPa", "bolt_E_MPa", "throat_mm", "leg_mm", "fu_MPa", "beta_w", "electrode_MPa", "strength_MPa"):
                if x in b and not _pos(b[x]): e.append(f"{wh}: {x} must be a number > 0")
            s, c = _list(b.get("support")), _list(b.get("connection"))
            if bool(s) == bool(c) or k == "welds" and not s: e.append(f'{wh}: say which force it carries: "support": the name of a support (or a list)' + (', or "connection": the name of a bolt or pin connection' if k == "bolts" else "")); continue
            if bad := [x for x in s if x not in sup]: e.append(f"{wh}: no support is named {', '.join(map(repr, bad))}; the supports are {', '.join(sorted(sup)) or 'without a name: give each bc a name'}")
            if bad := [x for x in s if x in sup and x in loose]: e.append(f"{wh}: with large_deflection (or rubber) the part can move at support {', '.join(map(repr, bad))}, and its force then no longer acts where the {k} are drawn: hold it in directions 1, 2 and 3 without a stiffness, or leave the {k} out")
            if bad := [x for x in c if cn.get(x) not in ("bolt", "pin")]: e.append(f"{wh}: no bolt or pin connection is named {', '.join(map(repr, bad))}")
            if k == "welds":
                if ("throat_mm" in b) == ("leg_mm" in b): e.append(f"{wh}: give throat_mm (the a dimension) or leg_mm (the z dimension), one of them")
                L = b.get("lines"); ok = lambda l: _vec(l["circle"].get("center")) and _vec(l["circle"].get("axis")) and any(l["circle"]["axis"]) and _pos(l["circle"].get("r")) if isinstance(l, dict) and isinstance(l.get("circle"), dict) else isinstance(l, list) and len(l) > 1 and all(map(_vec, l)) and all(p != q for p, q in zip(l, l[1:]))
                if not isinstance(L, list) or not L or not all(map(ok, L)): e.append(f'{wh}: lines must be a list of weld lines, each [[x, y, z], [x, y, z], ...] in mm, or {{"circle": {{"center": [x, y, z], "axis": [x, y, z], "r": mm}}}}')
                if sum(x in b for x in ("fu_MPa", "electrode_MPa", "strength_MPa")) > 1: e.append(f"{wh}: give one of fu_MPa, electrode_MPa and strength_MPa")
                elif not {"fu_MPa", "electrode_MPa", "strength_MPa"} & set(b) and not (_pos(m.get("Sut_MPa")) and _pos(m.get("E_MPa")) and m["E_MPa"] > 180000): e.append(f"{wh}: the strength of the weld is not known: give electrode_MPa (E70: 483), fu_MPa of the joined steel, or strength_MPa, the shear strength of the weld itself (needed for anything but steel, where the heat softens the metal)")
                continue
            z = size(b.get("size"))
            if not z: e.append(f"{wh}: size {b.get('size')!r} is not known; use M8, M10x1.25, 3/8-16, 1/4-28 or #10-32 (M1.6 to M39, #4 to 1 1/2)"); continue
            g = grade(b.get("class"), z[0])
            if not g: e.append(f"{wh}: class {b.get('class')!r} is not known; use {', '.join(CLASS)}, SAE 2, SAE 5, SAE 8 or {{\"tensile_MPa\": ..., \"proof_MPa\": ...}}")
            if s and "at" in b and not (isinstance(b["at"], list) and b["at"] and all(map(_vec, b["at"]))): e.append(f"{wh}: at must be the bolt positions [[x, y, z], ...] in mm")
            if s and "at" not in b and len(s) == 1: e.append(f"{wh}: give at, the bolt positions [[x, y, z], ...] in mm (without it every support counts as one bolt, and one support alone is hardly one bolt; for a single bolt give its one position)")
            if c and ("at" in b or "axis" in b): e.append(f"{wh}: at and axis belong to a support; a connection knows its place")
            if "axis" in b and not (_vec(b["axis"]) and any(b["axis"])): e.append(f"{wh}: axis must be [x, y, z], from the part into what it is bolted to")
            if "preload_N" in b and not (_num(b["preload_N"]) and b["preload_N"] >= 0): e.append(f"{wh}: preload_N must be a number >= 0")
            elif c and "preload_N" in b: e.append(f"{wh}: the preload is the preload_N of the connection; leave it out here")
            if "preload_scatter" in b and not (_num(b["preload_scatter"]) and 0 <= b["preload_scatter"] < 1): e.append(f"{wh}: preload_scatter must be from 0 to below 1 (0.35 = 35 % under the nominal preload)")
            if "joint_constant" in b and not (_num(b["joint_constant"]) and 0 < b["joint_constant"] <= 1): e.append(f"{wh}: joint_constant must be above 0 and at most 1")
            if "thread_in_grip_mm" in b and not (_num(b["thread_in_grip_mm"]) and _pos(b.get("grip_mm")) and 0 <= b["thread_in_grip_mm"] <= b["grip_mm"]): e.append(f"{wh}: thread_in_grip_mm must be from 0 to grip_mm")
            if "friction" in b and not (_num(b["friction"]) and 0 < b["friction"] < 1.5): e.append(f"{wh}: friction must be a number above 0, e.g. 0.15 (oiled steel) to 0.3 (blasted)")
            if b.get("shear_planes", 1) not in (1, 2) or isinstance(b.get("shear_planes"), bool): e.append(f"{wh}: shear_planes must be 1 or 2")
            if "threads_in_shear" in b and not isinstance(b["threads_in_shear"], bool): e.append(f"{wh}: threads_in_shear must be true or false")
            if "contact" in b and (cn.get(b["contact"]) if isinstance(b["contact"], str) else None) != "contact": e.append(f"{wh}: contact must name the contact connection the bolts press together")
            elif "contact" in b and not c: e.append(f"{wh}: contact goes with \"connection\": bolts that are in the model")
            if "friction" in b and (c and "contact" not in b or "preload_N" in b and b["preload_N"] == 0): e.append(f"{wh}: friction needs a clamp force: " + ("give the contact the bolts press together" if c else "preload_N is 0"))
            if g and len(e) == n0 and _num(b.get("preload_N")) and b["preload_N"] > g[1] * areas(*z)[0]: e.append(f"{wh}: preload_N {b['preload_N']:g} is over the proof load {_n(g[1] * areas(*z)[0])} N of {b['size']} {g[2]}")
    return e
