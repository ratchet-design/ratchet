"""Which strength a stress is judged against. The material decides: a ductile one yields (von Mises stress against `yield_MPa`), a brittle one
(`"brittle": true`) breaks: its largest tension against the tensile strength `Sut_MPa`, its largest compression against the compressive strength
`Suc_MPa` (maximum normal stress theory; Shigley, Mechanical Engineering Design, section 5-8).

One call per body: `equivalent(S, material)` -> one stress per node, `limit(material)` -> the strength; the safety factor is limit / equivalent.
For a brittle material the equivalent stress is max(s1, -s3 x Sut / Suc), so both ratios are read against Sut. Without `Suc_MPa` the compression is held against
Sut too: a brittle material carries more in compression than in tension, so that errs to the safe side, and `words` says it. The rule leaves out the
interaction of tension and compression in the same point (Mohr); `words` says so in the report.

A fibre material (`orthotropic`) breaks at another stress in every direction, so it is judged in its own directions (`axes`) by `strength_MPa`:
maximum stress (each stress against its own strength) and Tsai-Wu (all of them together), and the lower factor counts:
  F1 s1 + F2 s2 + F3 s3 + F11 s1^2 + F22 s2^2 + F33 s3^2 + F44 t23^2 + F55 t13^2 + F66 t12^2 + 2 F12 s1 s2 + 2 F13 s1 s3 + 2 F23 s2 s3 = 1
  Fi = 1 / Xt - 1 / Xc,  Fii = 1 / (Xt Xc),  F44, F55, F66 = 1 / S^2,  Fij = -sqrt(Fii Fjj) / 2 (Tsai's value; it needs no test with two loads)
Source of both rules: https://en.wikipedia.org/wiki/Tsai-Wu_failure_criterion (orthotropic form, after Tsai and Wu 1971, Tsai 1984) and the Abaqus Analysis
User's Manual, "Plane stress orthotropic failure measures" (http://abaqusdocs.eait.uq.edu.au/v6.9ef/books/usb/pt05ch19s02abm04.html), which also gives the
factor: the number that all stresses are multiplied by to lie on the failure surface. With the load times L, a = the squares and b = the linear part:
a L^2 + b L = 1, so 1 / L = (b + sqrt(b^2 + 4 a)) / 2. That grows in step with the load, so the equivalent stress is `limit` / L.
A sheet is in plane stress: only the directions 1, 2 and 12 are judged there.
"""
import numpy as np

import viz

KEYS = ("yield_MPa", "Sut_MPa", "Suc_MPa", "brittle", "strength_MPa", "own", "source", "source_date", "saved_by")  # material keys that judge or describe and never change a stress
VIBRATION = ("harmonic", "random", "shock")


def brittle(m): return (m or {}).get("brittle") is True


def fibre(m): return isinstance((m or {}).get("orthotropic"), dict)


def ruled(m): return brittle(m) or fibre(m)  # judged by a rule of its own, not by von Mises against yield


SHEET = ("1_tension", "1_compression", "2_tension", "2_compression", "12_shear")  # strength_MPa of a fibre material: what a sheet needs
SOLID = (*SHEET, "3_tension", "3_compression", "13_shear", "23_shear")


def _ok(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < float("inf")


def gaps(m, sheet=False):  # the strengths a fibre material still needs to be judged
    s = m.get("strength_MPa"); return [k for k in (SHEET if sheet else SOLID) if not _ok(s.get(k) if isinstance(s, dict) else None)]


def limit(m, sheet=False):  # None: nothing to judge by. A fibre material has one strength per direction: the smallest in the plane 1-2 is the one its equivalent stress is given for. sheet: a shell
    if fibre(m): return None if gaps(m, sheet) else min(m["strength_MPa"][k] for k in SHEET)
    return None if "hyperelastic" in (m or {}) else (m or {}).get("Sut_MPa" if brittle(m) else "yield_MPa")  # a rubber tears instead of yielding


def missing(m, wh="material"):  # why criteria cannot judge a body of this material, one sentence for the engine, the setup check and the tools (a fibre material: _fibre_problems)
    if "hyperelastic" in m: return f"criteria: {wh} is a rubber, which tears instead of yielding, so it has no safety factor. Leave criteria out and compare the stresses with the maker's data"
    return f"criteria needs {wh}.{'Sut_MPa > 0 (the tensile strength: the material is brittle)' if brittle(m) else 'yield_MPa > 0'}"


def turns(S):  # large deflection (rubber brings it along): the directions of a fibre material turn with the part, and the stresses are given in the fixed axes
    return (S.get("nonlinear") or {}).get("large_deflection") is True or any("hyperelastic" in (p.get("material") or {}) for p in [S, *(S.get("mating_parts") or [])] if isinstance(p, dict) and isinstance(p.get("material") or {}, dict))


def yields(S, m):  # may a body of this material yield in the setup S: it has a plastic curve and the run follows it (only thermal_stress reads the rows by temperature)
    return S.get("analysis", "static") in ("static", "thermal_stress", "transient") and bool((S.get("nonlinear") or {}).get("plasticity")) and any("plastic_curve" in r for r in (m or {}, *(((m or {}).get("by_temperature") or []) if S.get("analysis") == "thermal_stress" else [])))


def of(S, m):  # limit(m) for a body of the setup S, None where nothing can be judged there, and for a body that may yield: its largest plastic strain judges it (nonlinear.level_result)
    return None if fibre(m) and turns(S) or yields(S, m) else limit(m, bool(S.get("shell")))


def limit_name(m): return "tensile strength" if brittle(m) else "smallest strength" if fibre(m) else "yield"


def normals(X, T):  # the normal at every node of a sheet: X (n, 3), T: its 6-node triangles as rows of X (corners, then the middles of 01, 12, 20)
    N = np.zeros_like(X)
    for i, (r, s) in enumerate(((0, 0), (1, 0), (0, 1), (.5, 0), (.5, .5), (0, .5))):
        t = 1 - r - s; d = [np.tensordot(X[T], np.array(q, float), (1, 0)) for q in ((1 - 4 * t, 4 * r - 1, 0, 4 * (t - r), 4 * s, -4 * s), (1 - 4 * t, 0, 4 * s - 1, -4 * r, 4 * r, 4 * (t - s)))]
        np.add.at(N, T[:, i], np.cross(*d))
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-300)[:, None]


class Axes:  # the material's directions 1, 2, 3 (rows of R) at every node, in the order of the stress rows
    def __init__(self, R, sheet): self.R, self.sheet = R, sheet
    def __getitem__(self, i): return Axes(self.R[i], self.sheet)


def axes(m, X, T=None):  # Axes at the points X, None for a material without directions. T: the triangles of a sheet (normals)
    if not fibre(m): return None
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1), 1e-300)[..., None]; d = m.get("direction") or {"x": [1, 0, 0], "y": [0, 1, 0]}; full = lambda v: np.tile(unit(np.asarray(v, float)), (len(X), 1))
    if "axis" in d:
        c = full(d["axis"]); r = X - np.asarray(d.get("center", [0, 0, 0]), float); r = r - (r * c).sum(1)[:, None] * c; z = np.linalg.norm(r, axis=1) < 1e-9 * (np.abs(X).max() + 1); r[z] = np.cross(c[z], np.eye(3)[np.argmin(np.abs(c[0]))])  # on the axis itself every direction is radial
        a = unit(r)
    else: a = full(d["x"]); c = full(np.cross(d["x"], d["y"]))
    if T is not None:  # direction 1 is laid into the sheet, direction 3 where 1 stands on it (within 0.1 degrees); 3 becomes the normal
        n = normals(X, T); p, q = (v - (v * n).sum(1)[:, None] * n for v in (a, c)); a = unit(np.where((np.linalg.norm(p, axis=1) < np.sin(np.radians(0.1)))[:, None], q, p)); c = n
    return Axes(np.stack([a, np.cross(c, a), c], 1), T is not None)


def plies(S, at):  # (n, 6) global stresses -> (n, 6) in the material's directions: 1 2 3 12 13 23
    M = S[:, [0, 3, 5, 3, 1, 4, 5, 4, 2]].reshape(-1, 3, 3); P = at.R @ M @ at.R.transpose(0, 2, 1)
    return np.stack([P[:, 0, 0], P[:, 1, 1], P[:, 2, 2], P[:, 0, 1], P[:, 0, 2], P[:, 1, 2]], 1)


NAMES = ("1", "2", "3", "12", "13", "23")


def _used(P, m, sheet):  # (each stress / its own strength (n, 6), 1 / the Tsai-Wu factor (n,))
    s = {k: m["strength_MPa"].get(k) or np.inf for k in SOLID}; on = [0, 1, 3] if sheet else range(6); u, a, b, g = np.zeros_like(P), 0.0, 0.0, {}
    for i in on:
        x = P[:, i]
        if i > 2: S_ = s[NAMES[i] + "_shear"]; u[:, i] = np.abs(x) / S_; a = a + (x / S_) ** 2; continue
        t, c = s[NAMES[i] + "_tension"], s[NAMES[i] + "_compression"]; u[:, i] = np.where(x > 0, x / t, -x / c); g[i] = x / (t * c) ** 0.5; b = b + x * (1 / t - 1 / c)
    g = list(g.values()); a = a + sum(x * x for x in g) - sum(x * y for k, x in enumerate(g) for y in g[k + 1:])
    return u, (b + np.sqrt(b * b + 4 * np.maximum(a, 0.0))) / 2


def _ratio(m): return m["Sut_MPa"] / (m.get("Suc_MPa") or m["Sut_MPa"])


def equivalent(S, m, at=None):  # S (n, 6): xx yy zz xy yz zx -> (n,) the stress to hold against limit(m). at: axes(m, ...) of the same rows, for a fibre material
    if fibre(m):
        u, w = _used(plies(S, at), m, at.sheet); return limit(m, at.sheet) * np.maximum(u.max(1), w)
    if not brittle(m): return viz.mises(S)
    p = viz.principal_stresses(S)
    return np.maximum(np.maximum(p[:, 2], 0.0), -p[:, 0] * _ratio(m))


def side(S, X, T):  # a sheet has a stress on each side, and the one its rule holds counts: the function that gives it from the stresses at the nodes X (T: their triangles) or at the rows i of X, None for von Mises
    m = S.get("material") or {}; at = axes(m, X, T) if of(S, m) else None
    return (lambda s, i=slice(None): equivalent(s, m, at and at[i])) if ruled(m) and of(S, m) else None


def both_sides(S):  # a sheet needs the stress of both sides: `stress` in job.res is that of the side with the larger von Mises stress
    m = S.get("material") or {}; return bool(S.get("shell") and ruled(m) and of(S, m) and S.get("analysis", "static") == "static")


def states(SA, m, at=None):  # the same (stress, displacement) states with the equivalent stress as a plain tension, so its von Mises stress is that number: what judges von Mises judges the rule
    if not ruled(m): return SA
    out = []
    for s, u in SA: q = np.zeros_like(s); q[:, 0] = equivalent(s, m, at); out.append((q, u))
    return out


def detail(SA, msk, k, node, m, at=None):  # what the verdict of a rule of its own rests on: state k and row `node` hold the governing point, msk = the judged nodes
    if fibre(m):
        P = plies(SA[k][0][[node]], at[[node]]); u, w = _used(P, m, at.sheet); i = int(np.argmax(u[0])); d, x = NAMES[i], float(P[0, i]); g = "shear" if i > 2 else "tension" if x > 0 else "compression"; q = lambda v: float(f"{1 / v:.6g}") if v > 0 else None
        return {"rule": "fibre", "sheet": at.sheet, "governs": g, "direction": d, "criterion": "tsai_wu" if w[0] > u[0, i] * (1 + 1e-6) else "max_stress", "ply_stress_MPa": float(f"{x:.6g}"), "ply_strength_MPa": m["strength_MPa"][f"{d}_{g}"], "sf_max_stress": q(u[0, i]), "sf_tsai_wu": q(w[0]),
                "ply_stresses_MPa": {n: round(float(v), 6) + 0.0 for n, v in zip(NAMES, P[0]) if not at.sheet or n in ("1", "2", "12")}}
    p = [viz.principal_stresses(s) for s, _ in SA]; a = p[k][node]; r = _ratio(m); top = max(np.abs(q[msk]).max() for q in p); f = lambda x: float(f"{x:.6g}") if abs(x) > 1e-6 * top else 0.0
    return {"rule": "brittle", "governs": "compression" if -a[0] * r > max(a[2], 0.0) else "tension", "s1_MPa": f(a[2]), "s3_MPa": f(a[0]),
            "tension_max_MPa": f(max(0.0, max(q[msk, 2].max() for q in p))), "compression_max_MPa": f(max(0.0, max(-q[msk, 0].min() for q in p)))}


def verdict(m, d):  # the keys the safety factor carries so a reader knows its rule. strength_MPa = the strength used (yield_MPa keeps the same number for readers from before the rule)
    if fibre(m): return {**(d or {}), "rule": "fibre", "ply_strengths_MPa": {k: m["strength_MPa"][k] for k in SOLID if k in m["strength_MPa"]}}
    if not brittle(m): return {"rule": "yield"}
    return {**{k: v for k, v in (d or {}).items() if k != "rule"}, "rule": "brittle", "Sut_MPa": m["Sut_MPa"], "Suc_MPa": m.get("Suc_MPa")}


def name(sf): return {"brittle": "tensile strength", "fibre": "smallest strength of the fibre material"}.get((sf or {}).get("rule"), "yield")


def rule_words(d): return {"brittle": "stress by the brittle rule", "fibre": "stress by the fibre rule"}.get((d or {}).get("rule"), "von Mises stress")  # what the judged stress of a body is


def says(d):  # "tension in direction 2": what governs a fibre material
    return f"{d['governs']} in direction {d['direction']}" if len(d["direction"]) < 2 else f"shear between directions {d['direction'][0]} and {d['direction'][1]}"


def words(sf):  # one or two sentences for the report and the chat, "" for a ductile material
    if (sf or {}).get("rule") == "fibre":
        n = lambda v: f"{v:.2f}" if v else "above 1000"; t = "Fibre material, so the stresses are turned into its own directions and judged there instead of by von Mises: "
        if "direction" in sf: t += f"{says(sf)} governs, {abs(sf['ply_stress_MPa']):.4g} MPa against {sf['ply_strength_MPa']:g} MPa. Factor {n(sf['sf_max_stress'])} for each stress alone, {n(sf['sf_tsai_wu'])} for all together (Tsai-Wu); the lower one counts. The criteria stress is the smallest strength, {sf['strength_MPa']:g} MPa, divided by that factor."
        return t + (" A sheet is judged in its plane on both sides; peeling between its layers is not judged." if sf.get("sheet") else "")
    if (sf or {}).get("rule") != "brittle": return ""
    t = "Brittle material, so the largest normal stress is judged instead of von Mises against yield: "
    if "tension_max_MPa" in sf: t += f"largest tension {sf['tension_max_MPa']:.4g} MPa against the tensile strength {sf['Sut_MPa']:g} MPa, largest compression {sf['compression_max_MPa']:.4g} MPa " + (f"against the compressive strength {sf['Suc_MPa']:g} MPa" if sf["Suc_MPa"] else f"against the tensile strength too, which is on the safe side: the compressive strength is not given") + f". {sf['governs'].capitalize()} governs" + (f"; the stress judged is that compression x {sf['Sut_MPa']:g} / {sf['Suc_MPa']:g}." if sf["governs"] == "compression" and sf["Suc_MPa"] else ".")
    return t + " Assumed: no notch relief, and tension and compression in the same point do not weaken each other."


def material_text(m):
    if fibre(m): return ", strengths " + ", ".join(f"{k.replace('_', ' ')} {m['strength_MPa'][k]:g}" for k in SOLID if k in m["strength_MPa"]) + " MPa" if isinstance(m.get("strength_MPa"), dict) and m["strength_MPa"] else ""
    return ("" if not brittle(m) else ", brittle, tensile strength " + (f"{m['Sut_MPa']:g} MPa" if m.get("Sut_MPa") else "not given") + (f", compressive strength {m['Suc_MPa']:g} MPa" if m.get("Suc_MPa") else ", compressive strength not given"))


def _fibre_problems(S, m, wh, an, judged, probe):
    s = m.get("strength_MPa"); e = []; sheet = bool(S.get("shell"))
    if s is not None:
        if not isinstance(s, dict): return [f"{wh}.strength_MPa must be a list of named strengths: {', '.join(SOLID)}"]
        if bad := [k for k in s if k not in SOLID]: e.append(f"{wh}.strength_MPa: unknown {', '.join(map(str, bad))}; it takes {', '.join(SOLID)}")
        if bad := [k for k in s if k in SOLID and not _ok(s[k])]: e.append(f"{wh}.strength_MPa: {', '.join(bad)} must be > 0 (MPa, a compressive strength too)")
        if e: return e
    if not judged: return e
    if an in VIBRATION: e.append(f"{wh}: a fibre material has no safety factor in a {an} analysis (its strength depends on tension or compression, and {'an RMS' if an == 'random' else 'a peak'} value there has no sign). Leave criteria out and read a stress probe")
    if turns(S): e.append(f"{wh}: a fibre material has no safety factor with nonlinear.large_deflection or beside rubber, because its directions turn with the part. Switch large_deflection off, or leave criteria out")
    if miss := gaps(m, sheet): e.append(f"{wh}: a fibre material breaks at another stress in every direction, so a safety factor needs {wh}.strength_MPa with {', '.join(miss)} (MPa)" + ("" if sheet or set(miss) & set(SHEET) else ". A thin part meshed as a shell needs only the directions 1, 2 and 12"))
    if probe and not (probe.get("field") == "S" and probe.get("comp") in ("mises", "s1") and probe.get("reduce") == "max"): e.append('criteria.stress_probe: for a fibre material it says only where to look, so it must be {"field": "S", "comp": "mises" or "s1", "reduce": "max"}')
    return e


def probe_problem(m, name, p):  # the stress that is judged against yield must be the highest von Mises stress; a brittle or a fibre material has its own sentence in problems()
    if ruled(m) or p.get("field") == "S" and p.get("comp") == "mises" and p.get("reduce") in ("max", "maxabs"): return None
    return f'criteria.stress_probe \'{name}\' must be the highest von Mises stress: {{"field": "S", "comp": "mises", "reduce": "max"}}. Other stresses can stay as probes, they are only shown.'


def problems(S, m, wh, an, judged, probe=None):  # what a material with a rule of its own cannot do, one sentence each (contract.check_setup)
    e = []
    if fibre(m): e = _fibre_problems(S, m, wh, an, judged, probe)
    elif "strength_MPa" in m: e = [f"{wh}.strength_MPa is only read with {wh}.orthotropic"]
    if "brittle" in m and not isinstance(m["brittle"], bool): return e + [f"{wh}.brittle must be true or false"]
    if not brittle(m): return e
    if bad := [k for k in ("plastic_curve", "hyperelastic", "orthotropic") if k in m]: e.append(f"{wh}: a brittle material cannot have {' or '.join(bad)}")
    if (S.get("nonlinear") or {}).get("plasticity") is True and wh == "material": e.append("nonlinear.plasticity needs a material that yields; this one is brittle")
    if not judged: return e
    if an in VIBRATION: e.append(f"{wh}: a brittle material has no safety factor in a {an} analysis (a tension has no {'RMS' if an == 'random' else 'peak'} value there that keeps its direction). Leave criteria out and read a stress probe")
    if not (isinstance(m.get("Sut_MPa"), (int, float)) and m["Sut_MPa"] > 0): e.append(f"{wh}: a brittle material is judged by its tensile strength, so it needs Sut_MPa > 0 (and Suc_MPa, the compressive strength, when known)")
    if probe and not (probe.get("field") == "S" and probe.get("comp") in ("mises", "s1") and probe.get("reduce") == "max"): e.append('criteria.stress_probe: for a brittle material it says only where to look, so it must be {"field": "S", "comp": "mises" or "s1", "reduce": "max"}')
    return e
