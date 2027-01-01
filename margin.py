"""A verdict although the highest stress has not settled between the meshes: a part that is safe by a wide margin passes, one that is too weak by a wide margin fails.

At a sharp inside corner or at the edge of a held face the stress of an elastic model has no end: it grows as h^-p with the element size h, so no mesh settles
it. In one elastic body p is at most 0.5 (a crack; a held edge and an open corner are milder), whatever the meshes show so far, because the smooth part of the
stress hides the growth on a coarse mesh. The stress at a much smaller size is therefore at most (h / h_end)^p times the measured one. h_end is far below what a
real edge has: 0.1 mm (a broken edge of a machined part is rounded by 0.1 to 0.5 mm), and at least 20 times below the finest mesh. The part passes when every
safety factor still holds there. The numbers of the result stay the measured ones. CONTRACT.md "Safe by a wide margin" has the rule for each case.

The other side has the same width, down to the same h_end, with the change the meshes did show as p: a finer mesh can lower a stress only by what the meshes disagree
on, and a sharp corner only raises it. The part fails when one safety factor stays under its required value even with the stress that much lower, and was under it on every mesh."""
import math

import contract, nonlinear, strength

STEEP, TIMES, EDGE_MM = 0.5, 20.0, 0.1
HEAD = {True: "Safe by a wide margin.", False: "Too weak by a wide margin."}  # the report and the log say it before the sentence
BRITTLE = 0.1  # a brittle material (a fibre one too) does not even out a peak by yielding, and cracks start at flaws of a few hundredths of a millimetre: its edge is taken ten times sharper


def end_size(h, brittle=False): return min(h / TIMES, EDGE_MM) * (BRITTLE if brittle else 1)

def exponent(change_pct, rf): return abs(math.log(1 + change_pct / 100)) / math.log(rf) if math.isfinite(change_pct) and change_pct > -100 else float("inf")  # of stress ~ h^-p; a stress that fell counts like one that grew: it is not settled either way

def _change(a, b, steps=None):  # coarse to fine in %, the worst load case when there are several
    if steps and all(steps): return contract.case_change(*steps)[0]
    return 100 * (b / a - 1) if a and b else 0.0 if not a and not b else float("inf")

def _floor3(x): d = 10 ** (2 - math.floor(math.log10(x))) if x > 0 else 1; return math.floor(x * d + 1e-9) / d  # 3 digits, never rounded up

def _ceil3(x): d = 10 ** (2 - math.floor(math.log10(x))) if x > 0 else 1; return math.ceil(x * d - 1e-9) / d  # 3 digits, never rounded down

def _elastic(SU):  # the growth law is that of an elastic body: a yielding or rubber body has another one
    return not nonlinear.plastic(SU) and not nonlinear.rubber(SU)


def width(h, ps, brittle=False): return (h / end_size(h, brittle)) ** max(ps)  # how many times the stress can still change below the finest elements, for the exponents ps: both sides use it


def judge(SU, co, fi, passes, h, rf, tol, sf, parts=None, fat=None, fdl=None, checks=(), worse=1.0, bkl=None, endless=()):
    """None, or results.json `wide_margin`: the run did not converge, and the verdict is the same whatever a finer mesh would show. `pass` true: only stresses are unsettled and
    every safety factor holds at the end size. `pass` false: one is under its required value on every mesh, by more than the meshes disagree.
    co, fi: the two levels of the last pass, h its finest element size; worse: how much higher the stress of an earlier run on the same mesh size was; bkl: the buckling verdict.
    endless: the bodies whose highest stress sits on a sharp contact edge, so it never counts as settled, however little it changed."""
    ch = (passes[-1] if passes else {}).get("change_pct") or {}; P = SU.get("probes") or {}
    if not ch: return None
    is_s = lambda n: n == "verdict" or (P.get(n) or {}).get("field") == "S"
    late = [(n, c) for q in passes[-2:] for n, c in (q.get("change_pct") or {}).items()]; seen = [exponent(c, rf) for n, c in late if is_s(n)]
    rows, mat = [], {"PART": SU.get("material"), **{m["name"]: m.get("material") for m in SU.get("mating_parts") or []}}
    row = lambda what, value, req, change, ps, m, settled=False, levels=(), at=None: rows.append({"thread": bool((at or {}).get("thread")), "what": what, "value": value, "required": req, "change_pct": round(change, 3), "settled": settled and math.isfinite(change), "ps": ps, "brittle": strength.ruled(m), "levels": levels})
    if sf and sf.get("value"):
        c = _change(co.get("stress"), fi.get("stress"), (co.get("stress_steps"), fi.get("stress_steps")))
        row("safety factor", sf["value"], sf["required"], c, [*seen, exponent(c, rf)], mat["PART"], abs(c) < tol and worse <= 1 and "PART" not in endless, [sf["value"] * fi["stress"] / s for q in passes for s in q.get("stress_MPa") or [co.get("stress")] if s and fi.get("stress")], fi.get("stress_at"))
    for n, b in (parts or {}).items():
        if (n == "PART" and sf) or b.get("pass") is None or b.get("sf") is None: continue
        a = (co.get("parts") or {}).get(n) or {}; st = lambda x: {k: v["stress_max_MPa"] for k, v in (x.get("steps") or {}).items()}
        c = _change(a.get("stress_max_MPa"), b["stress_max_MPa"], (st(a), st(b))); row(f"safety factor of {n}", b["sf"], b["required"], c, [exponent(c, rf)], mat.get(n), abs(c) < tol and worse <= 1 and n not in endless, at=b.get("at"))
    c0 = max((c for n, c in ch.items() if is_s(n)), key=abs, default=0.0)
    for what, x in (("fatigue safety factor", fat), ("safety factor of the printed layers", fdl)):  # both fall in step with the stress; their own spots are not compared between the meshes, so they always need the margin
        if x: row(what, x["n_min"], x["required"], c0, [*seen, exponent(c0, rf)], mat["PART"], at=fi.get("stress_at"))
    if weak := _too_weak(rows, h, rf, [exponent(c, rf) for n, c in late], worse, bkl, ch): return weak
    if SU.get("analysis", "static") not in ("static", "thermal_stress") or not _elastic(SU) or sf and not sf.get("value"): return None
    moves = {n: c for n, c in ch.items() if abs(c) >= tol and (P.get(n) or {}).get("field") == "U"}
    if any(abs(c) >= tol and (not is_s(n) and n not in moves or not math.isfinite(c) or any(k["probe"] == n for k in checks)) for n, c in ch.items()): return None  # a temperature or a value held against a target has no such margin
    ps_ = [exponent(c, rf) for n, c in late if n in moves]  # a displacement nothing is held against: a body that still gives way more or less moves its stresses with it, so its change widens the margin and no stress counts as settled
    if any((p.get("ratio") or 0) < 0.5 for p in fi.get("contact_patches") or []): return None  # one row of points in contact: the pressure can still grow as 1/h
    for r in rows:
        r["settled"] = r["settled"] and not moves; r["exponent"] = max(STEEP, *r["ps"], *ps_); r["times"] = 1.0 if r["settled"] else width(h, [STEEP, *r["ps"], *ps_], r["brittle"]) * max(1.0, worse); r["value_end"] = r["value"] / r["times"]
    if not rows or any(not math.isfinite(r["value_end"]) or r["value_end"] < r["required"] for r in rows): return None
    w = min((r for r in rows if not r["settled"]), key=lambda r: r["value_end"] / r["required"], default=None)
    return _result(True, w, rows, h, _floor3, lambda w: words(w, abs(w["change_pct"]) >= tol or not moves, max(map(abs, moves.values()), default=0))) if w else None



def could_tell(value, required, change_pct, h, rf):
    """True when the next finer mesh may bring a verdict judge() cannot give yet for an elastic part whose highest stress sits at a sharp edge. h: the finest element size so far; the stress there is taken to grow once more by change_pct."""
    holds = lambda h_: value / width(h_, [STEEP, exponent(change_pct, rf)]) >= required
    weak = lambda h_, g: value / g < required and value / g * width(h_, [0.0, exponent(change_pct, rf)]) < required
    return not (holds(h) or weak(h, 1.0)) and (holds(h / rf) or weak(h / rf, 1 + change_pct / 100))


def _too_weak(rows, h, rf, every, worse, bkl, ch):
    """The fail side of judge(): the same width, with the changes that were seen (every probe's, so an unsettled displacement or contact widens it too) and no steeper law, because a sharp corner never lowers a stress.
    A stress at the rim of a hole whose wall holds a bolt fails nothing before it has settled: the model pulls on the plain wall there, which gives a rim no real thread has."""
    rows = [dict(r) for r in rows if r["settled"] or not r["thread"]]
    if bkl and bkl.get("value") and bkl["value"] > 0: c = max(ch.values(), key=abs); rows.append({"what": "buckling factor", "value": bkl["value"], "required": bkl["required"], "change_pct": round(c, 3), "settled": False, "ps": every, "brittle": False, "levels": (), "thread": False})
    out = []
    for r in rows:
        ps = [0.0, *r["ps"], *every]; r["exponent"] = max(ps); r["times"] = (1.0 if r["settled"] else width(h, ps, r["brittle"]) if math.isfinite(max(ps)) else math.inf) * max(1.0, 1 / worse); r["value_end"] = r["value"] * r["times"]
        if all(x < r["required"] for x in (r["value"], *r["levels"])) and math.isfinite(r["value_end"]) and _ceil3(r["value_end"]) < r["required"]: out.append(r)
    return _result(False, min(out, key=lambda r: r["value_end"] / r["required"]), out, h, _ceil3, weak_words) if out else None


def _result(ok, w, rows, h, rnd, say):
    end = end_size(h, any(r["brittle"] for r in rows))
    for r in rows: r["exponent"], r["times"], r["value_end"] = round(r["exponent"], 3), round(r["times"], 2), rnd(r["value_end"])
    return {"pass": ok, "end_mm": float(f"{end:.3g}"), "times": w["times"], "value": w["value_end"], "required": w["required"], "what": w["what"], "change_pct": w["change_pct"],
            "rows": [{k: v for k, v in r.items() if k not in ("ps", "brittle", "levels", "thread")} for r in rows], "words": say(w)}


def words(w, stress=True, moved=0.0):  # stress: it has not settled; moved: how much a displacement still changed, in %
    who = "Peak stress and deflection" if stress and moved else "Deflection" if moved else "Peak stress"; much = " and ".join(f"{x:.2g}%" for x in (abs(w["change_pct"]) if stress else 0, moved) if x)
    return f"{who} still changed {much or '0%'} on the finer mesh. Pass even at {w['times']:.3g} times the stress: {w['what']} {w['value_end']:g}, needs {w['required']:g}."

def weak_words(w):
    if w["settled"]: return f"The mesh has not settled everywhere, but the {w['what']} has, and it is too low: {w['value_end']:g}, needs {w['required']:g}."
    b = w["what"] == "buckling factor"
    return (f"{'The result' if b else 'Peak stress'} still changed {abs(w['change_pct']):.2g}% on the finer mesh. Fail even at "
            f"{format(w['times'], '.3g') + ' times the factor' if b else format(100 / w['times'], '.2g') + '% of the stress'}: {w['what']} {w['value_end']:g}, needs {w['required']:g}.")
