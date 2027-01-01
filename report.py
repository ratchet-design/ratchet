"""The front part of the report page: what a person who did not make the part wants to know, in the units of the reader. front() reads results.json, setup.json and
the drawing files and gives strings ready to show: the title block, one line per load case, what holds and what loads the part, and further tables. Each table is one
small function of BLOCKS that returns None when the result has nothing for it, so a new kind of result needs one function more. The engine's own report.md stays as it is.
route() answers the page (CONTRACT.md, "The report"). A picture in other units, and the one of the loads and supports, is drawn when it is first asked for and kept
in pics/ until the result changes."""
import base64, contextlib, hashlib, json, re, subprocess, sys, threading, time
from pathlib import Path
from urllib.parse import parse_qs
import contract, dims, events, examples, oskit, picwait, record, settings, setuppic, strength, units

TITLE = "title.json"  # what belongs to this part and not to the user: {"project", "revision", "date", "remarks"}
ANALYSES, TIGHT, step_name = contract.ANALYSIS_NAMES, contract.TIGHT, contract.step_name
near_zero, few, size, read = record.near_zero, record.few, record.size, contract.rj  # one rule for round-off, here and in the calculation record
PIC = re.compile(r"/api/parts/([^/]+)/report/pics/(mm|inch|inch_psi)/([A-Za-z0-9_.-]+)\.png")
DRAW = threading.Lock()  # one picture process at a time


class Ctx:
    """What every table reads: r = results.json, su = setup.json, fine = its finest level, s = the unit system, dfm = the manufacturing check when it is about the part as it is."""
    def __init__(self, pd, s, dfm=None):
        self.pd, self.s, self.dfm = Path(pd), s, dfm; self.su = read(self.pd / "setup.json") or {}; self.r = contract.older(read(self.pd / "results.json"), self.su) or {}
        lv = self.r.get("levels") or {}; self.fine = lv.get("fine") or lv.get("coarse") or {}; self.kind = self.r.get("analysis") or self.su.get("analysis") or "static"
        self.marks = setuppic.marks(self.su, s); self._frames = None

    def show(self, v, kind): return units.show(v, kind, self.s)
    def say(self, v, kind): return units.say(v, kind, self.s)
    def point(self, p): k, u = units.unit("len", self.s)[1], units.unit("len", self.s)[0]; return "–" if not p else ", ".join(f"{a} {units.num(x * k)}" for a, x in zip("xyz", p)) + f" {u}"
    def place(self, region): w = setuppic.where(region, self.su.get("regions"), self.s); return w[:1].upper() + w[1:]
    def probe(self, name):
        su = {**self.su, "regions": {k: self.cut(v) for k, v in (self.su.get("regions") or {}).items()}, "probes": {k: {**p, "region": self.cut(p.get("region"))} if isinstance(p, dict) else p for k, p in (self.su.get("probes") or {}).items()}}
        return setuppic.measured(name, su, self.s).replace(", the zone ", ", ")
    def cut(self, spec):
        """A box with only the axes that take something of the part away; one that holds the whole part stays as it is."""
        if not (isinstance(spec, dict) and isinstance(spec.get("box"), dict) and (B := (read(self.pd / "cad" / "props.json") or {}).get("bbox"))): return spec
        box = {a: v for a, v in spec["box"].items() if v[0] > B[0]["xyz".index(a)] + 1e-6 or v[1] < B[1]["xyz".index(a)] - 1e-6}
        return {**spec, "box": box} if box else spec
    def head(self, text, kind): u = units.unit(kind, self.s)[0]; return {"t": f"{text} ({u})" if u else text, "num": True}

    def frames(self):
        """{load case: its extremes}, from the drawing files; {} when there are none. A result of an old engine keeps only the ranges, with the zones left out of the verdict in
        them, so only its displacement counts."""
        if self._frames is None:
            self._frames = {}
            try:
                import surface, views
                if f := views.path(self.pd, "fine"): self._frames = {fr.get("label") or "static": fr.get("extremes") or {k: {"max": {"value": v[1]}} for k, v in (fr.get("ranges") or {}).items() if k == "move" and v} for fr in surface.read_header(f)["frames"]}
            except (OSError, ValueError, KeyError, StopIteration): pass
        return self._frames

    def top(self, case, field):
        fr = self.frames(); e = next(iter(fr.values())) if len(fr) == 1 else fr.get(case or "static") or {}
        return ((e.get(field) or {}).get("max") or {}).get("value")


def table(title, columns, rows, note=""):
    if not rows: return None
    keep = [i for i in range(len(columns)) if i == 0 or any(r[i] not in ("–", "") for r in rows)]  # a column of nothing but dashes says nothing
    return {"title": title, "columns": [columns[i] if isinstance(columns[i], dict) else {"t": columns[i], "num": False} for i in keep], "rows": [[r[i] for i in keep] for r in rows], "note": note}


def verdict(ok, R, sf=None): return (contract.verdict(ok, R, sf) or "–").capitalize()


def probe_kind(c, name):
    f = ((c.su.get("probes") or {}).get(name) or {}).get("field", "")
    return {"U": "len", "S": "stress", "T": "temp", "TEMP": "temp", "A": "accel", "F": "freq"}.get(f) or ("freq" if re.fullmatch(r"f\d+", name) else "ratio")


# ---------------------------------------------------------------- one line per load case
def loads_text(c, case):
    """What acts in a case: "L1 Force 2,000 N, +X on TIP". With more than three loads their number and the total force."""
    here = [m for m in c.marks if m["kind"] == "load" and (not m["cases"] or case in m["cases"])]
    if not here:  # a part that only gets warm: the temperatures are what acts
        warm = [setuppic.support_text({"temperature_C": m["item"]["temperature_C"]}, c.s) + f" on {m['where']}" for m in c.marks if m["kind"] == "support" and m["item"].get("temperature_C") is not None]
        return "; ".join(warm) or "No load"
    if len(here) > 3:
        eq = (c.fine.get("equilibrium") or {}).get(case or "static") or {}; f = eq.get("applied_force"); tags = [m["tag"] for m in here]
        return f"{len(here)} loads ({tags[0]} to {tags[-1]})" + (f", {c.say(size(f), 'force')} together" if f and size(f) else "")
    out = []
    for m in here:  # the mark shows the largest of the cases; this line shows the case's own number
        ld = m["own"].get(case, m["item"])
        out.append(f"{m['tag']} {setuppic.load_text(ld, c.s)}" + (f" on {m['where']}" if m["where"] else ""))
    return "; ".join(out)


def judged(c):
    """The one place the stress of the safety factor is read at, "" when that is the whole part. A box names only the axes that take something of the part away."""
    regs = c.su.get("regions") or {}; at = ((c.su.get("probes") or {}).get((c.r.get("sf") or {}).get("probe")) or {}).get("region"); spec = regs.get(at, at) if isinstance(at, str) else at
    if spec is None or spec in ("ALL", "PART"): return ""
    if isinstance(spec, dict) and isinstance(spec.get("box"), dict) and (B := (read(c.pd / "cad" / "props.json") or {}).get("bbox")):
        if all(v[0] <= B[0]["xyz".index(a)] + 1e-6 and v[1] >= B[1]["xyz".index(a)] - 1e-6 for a, v in spec["box"].items()): return ""
        return setuppic.where(c.cut(spec), regs, c.s)
    return setuppic.place(at, regs, c.s)


def static_cases(c):
    names = [n for n, _ in setuppic.cases(c.su)]; sf = c.r.get("sf") or {}; per = c.fine.get("stress_steps") or {}; y = sf.get("yield_MPa"); gov = (sf.get("at") or {}).get("step") or sf.get("step")
    if "preload" in (c.fine.get("equilibrium") or {}) and "preload" not in names: names.insert(0, "preload")  # the state the tightened bolts make: often the highest stress
    combos = c.r.get("combinations") or []; rows, any_sf = [], False; every = names + [x.get("name") for x in combos]
    zone = judged(c)  # the factor's stress is read on a zone: it is not the peak
    peaks = {n: next((v for v in (per.get(n), sf.get("stress_MPa") if len(names) == 1 or (n or "static") == gov else None, c.top(n, "stress")) if v is not None), None) for n in every}
    big = max((abs(v) for v in peaks.values() if v is not None), default=0)
    for n in every:
        peak = peaks[n]; peak = 0.0 if peak is not None and abs(peak) < 1e-4 * big else peak  # solver round-off beside a loaded case reads 0
        f = sf.get("value") if (n or "static") == gov and len(names) > 1 or len(names) == 1 else y / peak if y and peak and (sf.get("rule") not in ("brittle", "fibre") or n in per) else None; any_sf |= f is not None
        combo = next((x for x in combos if x.get("name") == n), None)
        if n == "preload": rows.append([TIGHT, ", ".join(f"{m['tag']} {m['what']}" for m in c.marks if m["kind"] == "connection" and m["item"].get("preload_N")) or "–", c.show(peak, "peak"), units.factor(f) if f is not None else "–", c.show(c.top(n, "move"), "len")]); continue
        said = " + ".join(f"{units.num(k)} × {st}" for st, k in combo["factors"].items()).replace("+ -", "- ") if combo else loads_text(c, n)
        rows.append([n or "Load case 1", said, c.show(peak, "peak"), units.factor(f) if f is not None else "–", c.show(c.top(n, "move"), "len")])
    need = units.num(sf["required"]) if any_sf and sf.get("required") else ""; note = ""
    if sf.get("rule") == "brittle" and need: note = f"Brittle material: tension and compression are each held against their own strength; the lower safety factor counts, needs {need}. Here the {sf.get('governs')} decides. A push stands in the peak stress as the tension that is as close to breaking."
    elif sf.get("rule") == "fibre" and need and sf.get("direction"): note = f"Fibre material: judged per direction and combined (Tsai-Wu); the lower safety factor counts, needs {need}. Here {strength.says(sf)} decides. The peak stress is the pull in the weakest direction that is as close to breaking."
    elif sf.get("by") == "pressure" and any_sf: note = f"The mean contact pressure at the sharp contact edge decides, not the {'stress judged' if zone else 'peak stress'}."
    if zone: note += f" Only the stress in {zone} is judged."
    if rows and all(r[2] == "–" for r in rows): return table("Load cases", ["Load case", "Loads", c.head("Largest deflection", "len")], [[r[0], r[1], r[4]] for r in rows], "This result is from an older version of Ratchet, which kept no peak stress for each load case. Check again to see them.")
    if len(names) > 1 and not contract.separate_cases(c.su): note += " Each load case starts from the state the last one left."
    if sf.get("exclude"): note += " Left out of the peak: " + ", ".join(setuppic.where(x.get("region") if isinstance(x, dict) and "region" in x else x, c.su.get("regions"), c.s) for x in sf["exclude"]) + "."
    return table("Load cases", ["Load case", "Loads", c.head("Stress judged" if zone else "Peak stress", "stress"), {"t": "Safety factor", "num": True}, c.head("Largest deflection", "len")], rows, note.strip())


def heat_cases(c):
    h, t = c.fine.get("history") or {}, c.fine.get("temperature") or {}; lim = (c.r.get("temperature") or {}).get("limit"); rows = []
    steps = [n for n, _ in setuppic.cases(c.su)]; when = (t.get("at") or {}).get("time_s")
    cold = min(h["T_min_C"]) if h.get("T_min_C") else next(((e.get("T") or {}).get("min", {}).get("value") for e in c.frames().values()), None)
    stress = c.kind == "thermal_stress"; sf = c.r.get("sf") or {}
    cols = ["Load case", "Loads", c.head("Hottest", "temp"), c.head("Coldest", "temp")] + ([c.head("Peak stress", "stress"), {"t": "Safety factor", "num": True}, c.head("Largest deflection", "len")] if stress else [c.head("Limit", "temp")])
    peak = sf.get("stress_MPa"); peak = max((v for v in (c.top(n, "stress") for n in c.frames()) if v is not None), default=None) if peak is None else peak; move = max((v for v in (c.top(n, "move") for n in c.frames()) if v is not None), default=None)
    rows.append([", ".join(x for x in steps if x) or ("Over time" if h.get("times_s") else "Steady"), loads_text(c, steps[0] if steps else None), c.show(t.get("value"), "temp"), c.show(cold, "temp")]
                + ([c.show(peak, "peak"), units.factor(sf["value"]) if sf.get("value") is not None else "–", c.show(move, "len")] if stress else [c.show(lim, "temp")]))
    return table("Load cases", cols, rows, f"The hottest of the moments the run keeps is {units.say(when, 'time')}." if when else "")


AXES = ("X", "Y", "Z", "turning about X", "turning about Y", "turning about Z")


def mode_rows(c):
    out = []
    for m in c.fine.get("modes") or []:
        p = m.get("effective_mass_pct") or []; k = max(range(len(p)), key=lambda i: p[i], default=None); lin = max(range(min(3, len(p))), key=lambda i: p[i], default=None)
        k = lin if lin is not None and p[lin] >= 1 else k
        out.append([str(m["mode"]), units.show(m["f_Hz"], "freq"), AXES[k] if k is not None and p[k] >= 1 else "–", units.show(p[k], "pct") if k is not None and p[k] >= 1 else "–"])
    if not out: out = [[k[1:], units.show(v, "freq"), "–", "–"] for k, v in (c.fine.get("probes") or {}).items() if re.fullmatch(r"f\d+", k)]
    return out


def modal_cases(c):
    rows = mode_rows(c); known = any(r[2] != "–" for r in rows)
    return table("Natural frequencies", [{"t": "Mode", "num": True}, c.head("Frequency", "freq")] + (["Moves along", {"t": "Share of the mass (%)", "num": True}] if known else []), rows if known else [r[:2] for r in rows])


def lowest_bf(probes):
    """The buckling factor that governs, as engine.lowest_buckle: one near zero is a rigid-body mode, a negative one needs the reversed load."""
    return min((v for k, v in (probes or {}).items() if re.fullmatch(r"bf\d+", k) and v >= 0.01), default=None)


def buckle_cases(c):
    b, rows = c.fine.get("probes") or {}, []
    first = lowest_bf(b)
    at, kept = (c.r.get("preload") or {}).get("buckles_at"), ""
    if c.su.get("preload"): kept = "The preload stays as it is while the load grows" + (f"; alone it would buckle the part at {units.num(at)} times its size." if at else ".")
    kept = " ".join(x for x in (kept, contract.pressure_note(c.su, c.r)) if x)
    for k, v in b.items():
        if re.fullmatch(r"bf\d+", k): rows.append([k[2:], loads_text(c, None) if not rows else "", units.num(v), "governs" if v == first else "only if the load is reversed" if v < 0 else ""])
    return table("Load cases", [{"t": "Mode", "num": True}, "Loads", {"t": "Buckles at this many times the load", "num": True}, ""], rows, kept)


def shaken_cases(c):
    sf = c.r.get("sf") or {}; rows, k = [], {"harmonic": "peak at the worst frequency", "random": f"{(c.fine.get('judged') or {}).get('sigma') or (c.su.get('criteria') or {}).get('sigma') or 3:g} sigma", "shock": "all modes combined"}[c.kind]; j = c.fine.get("judged") or {}
    peaks = c.fine.get("peaks") or []; rnd, shock = c.fine.get("random") or {}, c.fine.get("shock") or {}
    for p in peaks: rows.append([c.probe(p["probe"]), units.say(p["amplitude"], probe_kind(c, p["probe"]), c.s), units.say(p["f_Hz"], "freq")])
    for n, p in (rnd.get("probes") or {}).items(): rows.append([c.probe(n), units.say(p.get("sigma"), probe_kind(c, n), c.s), units.say(p.get("f0_Hz"), "freq")])
    if not rows: rows = [[c.probe(n), units.say(v, probe_kind(c, n), c.s), ""] for n, v in (c.fine.get("probes") or {}).items() if not re.fullmatch(r"f\d+", n)]
    if j: rows.insert(0, ["Stress behind the safety factor", c.say(j["stress_MPa"], "peak"), units.say(float(j["case"][2:-3]), "freq") if j["case"].startswith("f=") else ""])
    note = (f"The first row holds the {c.say(j['steady_MPa'], 'peak')} of the preload, the others are the shaking alone." if j.get("steady_MPa") is not None else "") + (f" Safety factor {units.factor(j['sf'])} against yield, but no needed value is set." if j.get("sf") and not sf else "")
    used = (rnd or shock).get("effective_mass_pct"); note += f" The modes used carry {units.num(used, 3)} % of the mass." if used is not None else ""; note = note.strip()
    at = {"harmonic": "At", "random": "Mean frequency", "shock": ""}[c.kind]
    return table(f"Response, {k}", ["Measured", {"t": "Value", "num": True}] + ([{"t": at, "num": True}] if at else []), rows if at else [r[:2] for r in rows], note)


def frame_cases(c):
    fr, rows = c.su.get("frame") or {}, []; steps = [n for n in c.r.get("steps") or {"static": 1}]
    for n in steps:
        m = [(v["sf"], x["name"], v["vm_MPa"]) for x in c.r.get("members") or [] for k, v in x["steps"].items() if k == n and v.get("sf") is not None]; w = min(m, default=None)
        f = (c.r.get("equilibrium") or {}).get(n, {}).get("applied_force"); st = (c.r.get("steps") or {}).get(n) or {}
        rows.append([step_name(n), f"{c.say(size(f), 'force')}, {setuppic.direction(f)}" if f and size(f) else "–", w[1] if w else "–", c.show(w[2], "peak") if w else "–", units.factor(w[0]) if w else "–", c.show(st.get("max_disp_mm"), "len")])
    return table("Load cases", ["Load case", "Total load", "Worst member", c.head("Peak stress", "stress"), {"t": "Safety factor", "num": True}, c.head("Largest deflection", "len")], rows,
                 f"Safety factor against yield, {units.num(c.r['sf']['required'])} needed." if (c.r.get("sf") or {}).get("required") else "")


def motion_cases(c):
    """Motion over time is one case: the largest stress and movement of the whole time, and when they were there."""
    fr, sf = c.frames(), c.r.get("sf") or {}
    def most(field): return max(((v, n) for n in fr if (v := c.top(n, field)) is not None), default=(None, ""))
    (peak, at), (move, when) = most("stress"), most("move"); peak = sf.get("stress_MPa", peak); at = (sf.get("at") or {}).get("step") or at
    said = ", ".join(f"the largest {w} is at {str(x).replace('t=', '')}" for w, x in (("stress", at), ("deflection", when)) if str(x).startswith("t="))
    return table("Load cases", ["Load case", "Loads", c.head("Peak stress", "stress"), {"t": "Safety factor", "num": True}, c.head("Largest deflection", "len")],
                 [["Over time", loads_text(c, None), c.show(peak, "peak"), units.factor(sf["value"]) if sf.get("value") is not None else "–", c.show(move, "len")]], f"{said[0].upper()}{said[1:]}." if said else "")


CASES = {"transient": motion_cases, "modal": modal_cases, "buckle": buckle_cases, "thermal": heat_cases, "thermal_stress": heat_cases, "harmonic": shaken_cases, "random": shaken_cases, "shock": shaken_cases, "frame": frame_cases}


# ---------------------------------------------------------------- further tables, each only when the result has it
def limits(c):
    """Every limit the run was judged by."""
    r, rows = c.r, []; sf = r.get("sf") or {}
    def least(name, v, need, ok, sf=None): rows.append([name, units.factor(v, need), f"at least {units.num(need)}", verdict(ok, r, sf)])
    low = contract.lowest(r.get("parts"), sf.get("value"), sf.get("required")); of = low.get("of")  # in an assembly the body nearest to its limit counts
    if sf.get("value") is not None and sf.get("required") is not None: least(("Breaking" if ((r["parts"][of] if of else sf).get("rule") in ("brittle", "fibre")) else "Yield") + ", safety factor" + (f", {contract.body_title(of, r['parts'][of])}" if of else ""), low["sf"], low["need"] if of else sf["required"], contract.held(r)[of][1] if of else sf.get("pass"), low["sf"]); rows[-1][-1] = "Not proven" if rows[-1][-1] == "Pass" and contract.left_open(r, "sf") else rows[-1][-1]
    if (f := r.get("fatigue") or {}).get("n_min") is not None and f.get("required") is not None: least("Fatigue, safety factor", f["n_min"], f["required"], f.get("pass"))
    if (f := r.get("fdm") or {}).get("n_min") is not None and f.get("required") is not None: least("Between printed layers, safety factor", f["n_min"], f["required"], f.get("pass"))
    b = r.get("buckling") or {}
    for name, v in (("Buckling, load factor", b), ("Buckling of the frame, load factor", b.get("global")), ("Buckling of one member, load factor", b.get("member"))):
        if isinstance(v, dict) and v.get("value") is not None and b.get("required") is not None: least(name, v["value"], b["required"], v["value"] >= b["required"]); rows[-1][-1] = "Not proven" if v is b and b.get("pass") is None and b.get("words") else rows[-1][-1]
    if (t := r.get("temperature") or {}).get("limit") is not None: rows.append(["Temperature", c.say(t["value"], "temp"), f"at most {c.say(t['limit'], 'temp')}", "Not proven" if t.get("pass") and contract.left_open(r, "temperature") else verdict(t.get("pass"), r)])
    for x in r.get("checks") or []:
        if "max" in x: k = {"U": "len", "S": "stress", "RF": "force", "BF": "force", "T": "temp"}.get(x.get("field")); u = (lambda v: c.say(v, k)) if k else units.num; rows.append(["The farthest it moves" if k == "len" else x["probe"].replace("_", " "), u(x["fea"]), f"at most {u(x['max'])}", "Not proven" if x["pass"] and contract.left_open(r, x["probe"]) else verdict(x["pass"], r)])
    if (p := r.get("plastic") or {}).get("limit") is not None: rows.append(["Plastic strain", units.say(100 * p["value"], "pct"), f"at most {units.say(100 * p['limit'], 'pct')}", verdict(p.get("pass"), r) if p.get("pass") is not None else "Not proven"])
    for x in (r.get("keep_away") or {}).get("rows") or []: rows.append([f"Frequency, away from {units.num(x['hz'])} Hz", f"{units.show(x['nearest_Hz'], 'freq')} Hz, {units.say(x['off_pct'], 'pct')} away" if x.get("nearest_Hz") is not None else "–", f"at least {units.say(x['pct'], 'pct')} away", verdict(x["pass"], r) if x["pass"] is not None else "Not proven"])
    for kind, one in (("bolts", "Bolts"), ("welds", "Weld")):
        for j in (r.get("joints") or {}).get(kind) or []: rows.append([f"{'' if one[:4].lower() in str(j['name']).lower() else one + ' '}{j['name'][:1].upper() + j['name'][1:] if one[:4].lower() in str(j['name']).lower() else j['name']}, safety factor", units.factor(j["sf"], j.get("required")) if j.get("sf") is not None else "–", f"at least {units.num(j['required'])}" if j.get("required") is not None else "–", "Not judged" if j.get("pass") is None else "Pass" if j["pass"] else "Fail"])  # a hand formula: it does not wait for the mesh
    if j := low_seat(r): rows.append([f"Pressure under the {j['end']} of {j['bolt']}, safety factor", units.factor(j["sf"], j["required"]), f"at least {units.num(j['required'])}", "Pass" if j["pass"] else "Fail"])  # of all heads and nuts the lowest: each has its line in seats()
    if j := low_seat(r, "grips"): rows.append([f"Against {'sliding' if j['governs'] == 'slip' else 'coming apart'} at {j['name']}, safety factor", units.factor(j["sf"], j["required"]), f"at least {units.num(j['required'])}", "Pass" if j["pass"] else "Fail"])
    if (d := c.dfm or {}).get("pass") is not None: rows.append([re.sub(r"^\S+ make rules?", "Make rules", contract.make_rules(d)), f"{len(d.get('violations') or []) or ('some' if d['pass'] is False else 0)} broken", "none broken", "Pass" if d["pass"] else "Fail"])
    return table("Limits", ["Limit", {"t": "Result", "num": True}, "Allowed", "Verdict"], rows)


def body_word(c, n):
    p = (c.r.get("parts") or c.fine.get("parts") or {}).get(n) or {}
    return p.get("title") or (read(c.pd / "brief.json") or {}).get("title") or "The main part" if n == "PART" else contract.body_title(n, p)


def bodies(c):
    ps = c.r.get("parts") or c.fine.get("parts") or {}; many = any(p.get("steps") for p in ps.values()); held = contract.held(c.r, ps); main = body_word(c, "PART")
    rows = [[body_word(c, n), str(p.get("material") or "–"), c.say(p.get("mass_kg"), "mass"), c.show(p.get("stress_max_MPa"), "peak"), *([step_name((p.get("at") or {}).get("step")) or "–"] if many else []), units.factor(p["sf"]) if p.get("sf") is not None else "–", units.num(held[n][0]) if held[n][0] is not None else "–", c.show(p.get("umag_max_mm"), "len"), "Not proven" if held[n][1] and contract.left_open(c.r, f"body {n}") else verdict(held[n][1], c.r, p.get("sf"))]
            for n, p in ps.items()]
    return table("Every body", ["Body", "Material", {"t": "Mass", "num": True}, c.head("Peak stress", "stress"), *(["In load case"] if many else []), {"t": "Safety factor", "num": True}, {"t": "Needed", "num": True}, c.head("Largest deflection", "len"), "Verdict"], rows,
                 " ".join(x for x, on in (("A body that may yield is held to its plastic strain, see Yielding.", any(p.get("plastic") for p in ps.values())), (f"{main}: the table of load cases is about it alone.", "PART" in ps), ("The peak stress of a brittle material is the one its rule holds against the tensile strength.", any(p.get("rule") == "brittle" for p in ps.values())), ("The peak stress of a fibre material is the pull in its weakest direction that is as close to breaking.", any(p.get("rule") == "fibre" for p in ps.values()))) if on))


def bolts(c):
    """joints.py: the worst bolt of every group, from the hand formulas."""
    rows = []; k = units.unit("force", c.s)[1]; force = lambda v: f"{v * k:,.0f}" if v is not None and abs(v * k) >= 1000 else c.show(v, "force")  # to the whole newton, as the record has them
    for j in (c.r.get("joints") or {}).get("bolts") or []:
        w = j.get("worst") or {}; at = w.get("at")
        rows.append([j["name"], f"{j.get('count') or 1} × {j.get('size')}, {j.get('class') or ''}".rstrip(", "), c.point(at) if isinstance(at, (list, tuple)) else str(w.get("bolt") or "–"), step_name(j.get("step")) or "–",
                     force(w.get("tension_N")), force(w.get("shear_N")), force(j.get("preload_N")), str(j.get("governs") or "–").capitalize(), units.factor(j["sf"]) if j.get("sf") is not None else "–"])
    return table("Bolts, by hand formulas", ["Bolts", "Size", "Worst bolt at", "Load case", c.head("Tension", "force"), c.head("Shear", "force"), c.head("Preload", "force"), "Decided by", {"t": "Safety factor", "num": True}], rows, joint_note(c, "bolts") if rows else "")


def welds(c):
    rows = [[j["name"], c.show(j.get("throat_mm"), "len"), c.show(j.get("length_mm"), "len"), step_name(j.get("step")) or "–", c.show(j.get("stress_MPa"), "peak"), c.show(j.get("strength_MPa"), "stress"), units.factor(j["sf"]) if j.get("sf") is not None else "–"] for j in (c.r.get("joints") or {}).get("welds") or []]
    return table("Fillet welds, by hand formulas", ["Weld", c.head("Throat", "len"), c.head("Length", "len"), "Load case", c.head("Stress in the throat", "stress"), c.head("Strength", "stress"), {"t": "Safety factor", "num": True}], rows, joint_note(c, "welds") if rows else "")


def low_seat(r, kind="seats"): return min((x for x in (r.get("joints") or {}).get(kind) or [] if x.get("sf") is not None), key=lambda x: x["sf"] / x["required"], default=None)


def seats(c):
    """joints._seats: the mean pressure under every bolt head and nut on a flat ring."""
    rows = [[f"{x['end'].capitalize()} of {x['bolt']}", contract.case_name(x["step"], c.su), c.show(x["force_N"], "force"), c.show(x["pressure_MPa"], "peak"), c.show(x["yield_MPa"], "stress"), units.factor(x["sf"]) if x.get("sf") is not None else "–"] for x in (c.r.get("joints") or {}).get("seats") or []]
    j = low_seat(c.r)
    return table("Under the bolt heads and nuts", ["Seat", "Load case", c.head("Force of the bolt", "force"), c.head("Mean pressure", "stress"), c.head("Yields at", "stress"), {"t": "Safety factor", "num": True}], rows, own_units(c, " ".join(filter(None, (j["say"], j.get("help"))))) if j else "")


def grips(c):
    """joints._grips: how many times the load the parts between the bolts stand before they slide or come apart."""
    L = (c.r.get("joints") or {}).get("grips") or []; j = low_seat(c.r, "grips")
    rows = [[x["name"], ", ".join(x["bolts"]), contract.case_name(x["step"], c.su), "They slide" if x["governs"] == "slip" else "They come apart", units.factor(x["sf"])] for x in L]
    return table("Parts pressed together by bolts", ["Contact", "Bolts", "Load case", "What happens first", {"t": "Safety factor", "num": True}], rows, own_units(c, " ".join(filter(None, (j["say"], j.get("help"))))) if j else "")


def joint_note(c, kind):
    """The notes and assumptions of the formulas, with their numbers in the user's units."""
    t = " ".join(dict.fromkeys(x[:1].upper() + x[1:].rstrip(".") + "." for j in c.r["joints"][kind] for x in (j.get("notes") or []) + (j.get("assumptions") or [])))
    t = re.sub(r"\[(-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\]", lambda m: f"({', '.join(f'{float(x):g}' for x in m.groups())})", t)  # a direction: (0, 0, -1)
    t = re.sub(r"^Throat [\d.]+ mm\. |(?<=\. )Throat [\d.]+ mm\. ", "", t); t = re.sub(r"\bPreload [\d,.]+ N = ", "Preload: ", t); t = re.sub(r"\bShear strength [\d,.]+ MPa: ", "Shear strength: ", t)  # numbers of the table
    return own_units(c, t)


_N = r"-?\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?"
_OURS = re.compile(rf"(?<![\w.])({_N}(?:(?: to | and | -> | → | x | × |, (?:[XYZ] )?|-|–){_N})*) (N|mm|MPa|°C)(?![\w·*/²³]| mm)")


_FACES = re.compile(r"(\bFaces? \d+(?:, \d+)*(?![\d.]| (?:N|mm|MPa|°C)\b))")  # the numbers of faces are no sizes: "Faces 1, 2, 0.5 mm on Faces 7, 8"


def own_units(c, t):  # the numbers of a sentence of ours in the user's units, every one of a list or a range: "0, -5, -5 mm", "40-50 mm"
    if c.s == "mm": return t
    def turn(m): kind = {"N": "force", "mm": "len", "MPa": "stress", "°C": "temp"}[m[2]]; return re.sub(rf"(?<!\d){_N}", lambda x: c.show(float(x[0].rstrip(",").replace(",", "")), kind) + ("," if x[0].endswith(",") else ""), m[1]) + " " + units.unit(kind, c.s)[0]
    return "".join(x if i % 2 else _OURS.sub(turn, x) for i, x in enumerate(_FACES.split(t)))


def triple(c, v, kind): return [c.show(x, kind) for x in v or [None] * 3]


def through(c): return max((abs(v[k]) for at in (c.fine.get("connections") or {}).values() if isinstance(at, dict) for v in at.values() if isinstance(v, dict) for k in ("axial_N", "normal_N", "shear_N") if isinstance(v.get(k), (int, float))), default=0)  # the largest force in a connection


def forces(c, title, rows, note=""):
    """rows: (name, case, force [3], moment [3] or None)."""
    many = len({n for _, n, *_ in rows}) > 1 or any(contract.case_name(n, c.su) == "Preload" for _, n, *_ in rows); u = [units.unit(k, c.s)[0] for k in ("force", "moment")]
    tf, tm = max([size(f) for _, _, f, _ in rows] + [through(c)]), max((size(m) for *_, m in rows if m), default=0); tm = max(tm, 10 * tf); rows = [(n, k, f, near_zero(m, tm) if m else m) for n, k, f, m in rows]  # a moment is nothing when the force makes it over a thousandth of a millimetre
    turn = any(m and any(m) for *_, m in rows)
    return table(title, ["At"] + (["Load case"] if many else []) + [{"t": f"F{a} ({u[0]})", "num": True} for a in "XYZ"] + ([{"t": f"M{a} ({u[1]})", "num": True} for a in "XYZ"] if turn else []),
                 [[n] + ([contract.case_name(k, c.su)] if many else []) + triple(c, near_zero(f, tf), "force") + (triple(c, m, "moment") if turn else []) for n, k, f, m in rows], note)


def reactions(c):
    """What the supports push back with: levels.<tag>.reactions, or of a frame the forces at its held nodes."""
    if c.kind == "frame": rows = [(f"node {n}", k, v[:3], v[3:]) for k, at in (c.r.get("reactions") or {}).items() for n, v in at.items()]
    else: rows = [(c.place(n), k, v["force"], v.get("moment")) for n, at in (c.fine.get("reactions") or {}).items() for k, v in at.items()]
    if not rows:
        held = [m for m in c.marks if m["kind"] == "support"]
        rows = [(held[0]["where"] if len(held) == 1 else "all supports together", k, v["reaction_force"], None) for k, v in (c.fine.get("equilibrium") or {}).items() if v.get("reaction_force") and size(v["reaction_force"])]
    shell = "held rotation of a shell" in (c.fine.get("equilibrium_note") or "")  # engine.py: the moments it has then lack the shell's own
    if shell: rows = [(n, k, f, None) for n, k, f, _ in rows]
    return forces(c, "Forces at the supports", rows, "Force of each support on the part." + (" A held edge of a thin wall also takes a moment, which is not shown." if shell else ""))


def held(c, loose):
    """How each bolt is held; loose: only the bolts that are not seated in their hole, a warning for page 1."""
    tag = lambda k: next((x["tag"] for x in c.marks if x["kind"] == "connection" and x["item"].get("name") == k), f"'{k}'")
    return [re.sub(r", so the bolt holds on to all of that area[^.]*", "", v.replace(f"'{k}'", tag(k), 1)) for k, v in (c.fine.get("bolts_held") or {}).items() if ("not seated" in v) == loose]


def connections(c):
    rows, top = [], through(c)
    for m in (c.su.get("connections") or []):
        for k, v in ((c.fine.get("connections") or {}).get(m.get("name")) or {}).items():
            f = v.get("force"); axial = v.get("axial_N", v.get("normal_N")); shear = v.get("shear_N")
            if axial is None and f and m.get("type") != "bonded": shear = size(f)  # glued faces have no axis
            rows.append([next((x["tag"] for x in c.marks if x["kind"] == "connection" and x["item"].get("name") == m.get("name")), m["name"]), setuppic.connection_text(m, c.s), contract.case_name(k, c.su), *(c.show(x if x is None else near_zero([x], top)[0], "force") for x in (axial, shear, size(f) if f else None))])
    return table("Forces in the connections", ["Connection", "Kind", "Load case", c.head("Along its axis", "force"), c.head("Across", "force"), c.head("Whole force", "force")], rows, " ".join([*held(c, False), *([f"{TIGHT}: the state before the loads act."] if any(r[2] == TIGHT for r in rows) else [])]))


def by_time(c):
    """The lowest and highest value of every probe over the time, and when."""
    h = c.fine.get("history") or {}; ts, rows, seen = h.get("times_s") or [], [], []
    for n, v in (h.get("probes") or {}).items():
        if (same := {k: x for k, x in ((c.su.get("probes") or {}).get(n) or {}).items() if k != "time"}) and same in seen: continue  # one place read at two moments is one row
        seen.append(same); k, w = probe_kind(c, n), [(x, t) for x, t in zip(v, ts) if x is not None]
        if w: (lo, a), (hi, b) = min(w), max(w); rows.append([c.probe(n), c.say(lo, k), units.say(a, "time"), c.say(hi, k), units.say(b, "time")])
    return table("Over time", ["Measured", *({"t": t, "num": True} for t in ("Lowest", "at", "Highest", "at"))], rows)


def yielding(c):
    """How far the metal yields."""
    n = c.fine.get("nonlinear") or {}; v, at = n.get("plastic_strain_max"), n.get("plastic_strain_at") or {}
    if v is None: return None
    each = n.get("plastic_bodies") or {at.get("body", "PART"): {"value": v, "at": at}}; st = n.get("steps") or {}; own = st.get(at.get("step")) or (next(iter(st.values())) if len(st) == 1 else {}); k = own.get("increments")
    return table("Yielding", [{"t": "Largest plastic strain", "num": True}, *(["Body"] if len(each) > 1 else []), {"t": "Allowed", "num": True}, "Load case", "Place"],
                 [[units.say(100 * b["value"], "pct") if b["value"] > 1e-6 else "None: it does not yield", *([name] if len(each) > 1 else []), units.say(100 * b["limit"], "pct") if b.get("limit") is not None else "–", b["at"].get("step") or "–", c.point(b["at"].get("xyz")) if b["value"] > 1e-6 else "–"] for name, b in each.items()],
                 f"Plastic path followed in {k} step{'s' * (k != 1)}." if k else "")


def zones(c):
    z = [*((c.r.get("sf") or {}).get("zones") or []), *(x for v in (c.r.get("parts") or {}).values() for x in v.get("zones") or [])]
    return table("Left out of the verdict", ["Zone", c.head("Reach around it", "len"), {"t": "Share of the volume (%)", "num": True}, c.head("Peak stress inside", "stress")],
                 [[c.place(x.get("name") or x.get("region")), c.show(x.get("distance_mm"), "len"), units.show(x["volume_pct"], "pct") if x.get("volume_pct") else "–", c.show(x.get("peak_MPa"), "peak")] for x in z])


def others(c):
    """The further analyses of the part (analyses/<name>/), one line each."""
    rows = []
    for f in sorted(c.pd.glob("analyses/*/results.json")):
        r = read(f) or {}; p = ((r.get("levels") or {}).get("fine") or {}).get("probes") or {}; k = r.get("analysis"); sf = r.get("sf") or {}; low = contract.lowest(r.get("parts"), sf.get("value"), sf.get("required"))
        f1 = next((v for n, v in p.items() if re.fullmatch(r"f\d+", n) and v > 0.5), None); bf = lowest_bf(p)
        said = f"first natural frequency {units.say(f1, 'freq')}" if k == "modal" and f1 else f"buckles at {units.num(bf)} times the load" if k == "buckle" and bf else f"safety factor {units.factor(low['sf'])}" + (f" in {low['of']}" if "of" in low else "") if sf.get("value") is not None else ""
        if said: rows.append([ANALYSES.get(k, str(k)), said[0].upper() + said[1:], "Not proven" if contract.not_proven(r) else verdict(r.get("pass"), r)])
    return table("Further analyses", ["Analysis", "Result", "Verdict"], rows)


def known(c):
    """An example part (examples.py) knows the textbook answer: beside it stands what this run found."""
    if not examples.unchanged(c.pd, c.su): return None
    ex, rows = read(c.pd / "example.json"), []
    for a in ex["answers"]:
        v = at_path(c, a["at"]); k = a["kind"]
        if v is not None: off = abs(v / a["value"] - 1) * 100; rows.append([a["what"], c.say(a["value"], k), c.say(v, k), few(off)])
    return table("The known answer", ["Quantity", {"t": "Textbook", "num": True}, {"t": "This run", "num": True}, {"t": "Apart", "num": True}], rows, ex["source"])


def at_path(c, at):
    """The number an answer names, as in tests/reference: {"probe": name}, {"connection", "step", "key"} or {"result": [keys]}."""
    v, keys = (c.fine, ["probes", at["probe"]]) if "probe" in at else (c.fine, ["connections", at["connection"], at["step"], at["key"]]) if "connection" in at else (c.r, at["result"])
    for k in keys: v = v.get(k) if isinstance(v, dict) else v[k] if isinstance(v, list) and isinstance(k, int) and k < len(v) else None
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def mesh(c):
    """Both meshes side by side: element size, nodes and every value that was read on both, with its change and the change the setup allows."""
    lv = c.r.get("levels") or {}; co, fi = lv.get("coarse") or {}, c.fine; two = "fine" in lv and bool(co); last = ((c.r.get("mesh_passes") or {}).get("passes") or [{}])[-1]
    if not fi.get("nodes"): return None
    ch, at = c.r.get("change_pct") or {}, c.r.get("change_at") or {}; tol = (c.su.get("convergence") or {}).get("tol_pct", 2)
    def value(l, k):
        if k == "verdict": return l.get("stress")
        if k == "lowest_bf": return lowest_bf(l.get("probes"))
        if k == "plastic_strain": return (l.get("nonlinear") or {}).get("plastic_strain_max")
        v = ((l.get("steps") or {}).get(at.get(k)) or {}).get(k); return (l.get("probes") or {}).get(k) if v is None else v
    named = {"verdict": "Stress behind the safety factor", "lowest_bf": "Lowest buckling factor", "plastic_strain": "Largest plastic strain"}
    rows = [["Element size", c.say(last.get("coarse_mm"), "len") if last.get("coarse_mm") else "–", c.say(last.get("fine_mm"), "len") if last.get("fine_mm") else "–", "", ""], ["Nodes", f"{co['nodes']:,}" if co.get("nodes") else "–", f"{fi['nodes']:,}", "", ""]]
    for k in [*ch, *(k for k in fi.get("probes") or {} if k not in ch and not ("lowest_bf" in ch and re.fullmatch(r"bf\d+", k)))]:
        a, b, kind = value(co, k), value(fi, k), "stress" if k == "verdict" else "ratio" if k in named else probe_kind(c, k)
        if not isinstance(b, (int, float)) and k not in ch: continue  # a value that was compared keeps its row, also where its number is not on record
        off = ch.get(k); off = 100 * (b / a - 1) if off is None and a and b is not None and kind != "temp" else off
        rows.append([named.get(k) or (f"Mode {k[1:]}" if re.fullmatch(r"f\d+", k) and k not in (c.su.get("probes") or {}) else c.probe(k)), c.say(a, kind) if a is not None else "–", c.say(b, kind) if b is not None else "–", few(abs(off)) if off is not None and two else "–", f"{units.num(tol)}%" if k in ch else "–"])
    cols = ["", {"t": "First mesh", "num": True}, {"t": "Finer mesh", "num": True}, {"t": "Change", "num": True}, {"t": "Allowed", "num": True}]
    if not two: cols, rows = ["", {"t": "Mesh", "num": True}], [[r[0], r[2]] for r in rows]
    return table("Mesh", cols, rows, " ".join(mesh_words(c)))


def mesh_words(c):
    """What the two meshes do not show, in sentences; [] when the change is inside its limit."""
    out = []; lv = c.r.get("levels") or {}
    sf = c.r.get("sf") or {}; probe = sf.get("probe"); ch = c.r.get("change_pct") or {}; key = probe if probe in ch else "verdict" if "verdict" in ch else None  # "verdict": the engine's name for the stress the factor uses
    v = ch.get(key) if key else max((abs(x) for x in ch.values() if isinstance(x, (int, float))), default=None)
    if v is not None:
        if c.r.get("converged") is False: out.append("The change is more than the setup allows: read the numbers with care.")
        if not key and probe and sf.get("value") is not None: out.append("The stress behind the safety factor was not one of the values compared.")
    elif c.fine.get("nodes") and not set(c.fine.get("probes") or {}) & set((lv.get("coarse") or {}).get("probes") or {}): out.append("No value was compared on two meshes, so a finer mesh may change it.")
    return out


def sure(c):
    """What limits the trust in the numbers and what was assumed, in sentences."""
    out = []
    out += contract.edge_words(c.r)
    if w := (c.r.get("wide_margin") or {}).get("words"): out.append(w)
    if w := c.r.get("rim_only"): out.append(w)
    out += dict.fromkeys(w for w in (contract.near_limit(c.r), *contract.side_notes(c.r)) if w)
    out += [contract.slide_unsaid(x, lambda n: body_word(c, n)) for x in (c.r.get("joints") or {}).get("unchecked") or []]
    b = c.r.get("balance") or {}
    e = [b.get("pct")] if b.get("pct") is not None else [] if b else [x.get("force_residual_pct") for x in (c.fine.get("equilibrium") or c.r.get("equilibrium") or {}).values() if isinstance(x, dict) and x.get("force_residual_pct") is not None]
    if b and not e: out.append(f"The balance of the forces is not judged: {b.get('why')}.")
    if w := contract.unbalanced(c.r): out.append(w)
    elif e: out.append(f"Loads and support forces cancel to {units.num(max(e), 2)}%." if max(e) >= 0.001 else "Loads and support forces cancel.")
    ck = [x for x in c.r.get("checks") or [] if x.get("pass") is not None and "max" not in x]
    if ck: out.append(f"{sum(bool(x['pass']) for x in ck)} of {len(ck)} hand calculations agree.")
    out += (c.fine.get("nonlinear") or {}).get("notes") or []  # what the user has to know about a nonlinear run
    if w := contract.other_version(c.r): out.append(w)
    return out


# the chapters of the proof, in the order a checker asks; "" is page 1
BLOCKS = {"": (limits,), "Loads and supports": (reactions,), "Mesh": (mesh, known), "Results": (by_time, yielding, bodies, others), "Joints": (bolts, welds, seats, grips, connections), "Assumptions and limits": (zones,)}


def results(c, t):
    """The numbers of page 1 that no limit names: [name, value] of the one load case, of several the worst."""
    if not t: return []
    if c.kind in ("harmonic", "random", "shock"): return [[r[0], r[1]] for r in t["rows"][:1]]
    if c.kind == "modal": return [["Lowest natural frequency", c.say(min((m["f_Hz"] for m in c.fine.get("modes") or [] if m["f_Hz"] > 0.5), default=None) or float(t["rows"][0][1].replace(",", "")), "freq")]]
    out = []
    for i, col in enumerate(t["columns"]):
        if not col["num"] or col["t"] in ("Safety factor", "Mode"): continue
        L = [(float(r[i].replace(",", "")), r[i]) for r in t["rows"] if re.fullmatch(r"-?[\d,]+(\.\d+)?(e[+-]?\d+)?", r[i])]
        if L: name, unit = re.fullmatch(r"(.*?)(?: \(([^()]+)\))?", col["t"]).groups(); out.append([name, (min if name == "Coldest" or c.kind == "buckle" else max)(L)[1] + (f" {unit}" if unit else "")])
    return out


def checked(c, cases):
    """Page 1: the results no limit names, and in one line each what held, pushed and joined the part and what it is made of."""
    def line(kind): L = [m for m in c.marks if m["kind"] == kind]; return f"{len(L)} places ({L[0]['tag']} to {L[-1]['tag']})" if len(L) > 3 else "; ".join(m["what"] + (f" on {m['where']}" if m["where"] else "") for m in L)
    names = [n for n, _ in setuppic.cases(c.su)]; ps = c.r.get("parts") or {}; mat = c.su.get("material") or (c.su.get("frame") or {}).get("material") or {}; mat = mat if isinstance(mat, dict) else {"name": mat}
    y = (c.r.get("sf") or {}).get("yield_MPa") or mat.get("yield_MPa"); made = ", ".join(dict.fromkeys(str(p["material"]) for p in ps.values() if p.get("material"))) if len(ps) > 1 else ""
    made = made if "," in made else ", ".join(x for x in (mat.get("name"), f"{strength.name(c.r['sf']) if c.r.get('sf') else 'yield'} {c.say(y, 'stress')}" if y else "") if x)
    push = f"{len(names)} load cases: {', '.join(step_name(n) for n in names)}" if len(names) > 1 else loads_text(c, names[0] if names else None)
    res = results(c, cases)
    for row in res:  # the table of load cases is about the main part alone: page 1 says the highest of all bodies, and whose it is
        key, kind = {"Peak stress": ("stress_max_MPa", "stress"), "Largest deflection": ("umag_max_mm", "len")}.get(row[0], ("", "")); L = {n: p[key] for n, p in ps.items() if p.get(key) is not None}
        if len(L) > 1: n = max(L, key=L.get); row[:] = [f"{row[0]}, {body_word(c, n)}" if len({c.say(v, kind) for v in L.values()}) > 1 else row[0], c.say(L[n], kind)]
    return {"results": res, "facts": [[k, v] for k, v in (("Held", line("support")), ("Pushed", push), ("Joined", line("connection")), ("Material", made)) if v and v != "No load"], "note": re.sub(r" ?Only the stress in [^\n]*? is judged\.", "", (cases or {}).get("note", "")).strip() if (worst(c) or {}).get("text", "").startswith("Judged only") else (cases or {}).get("note", ""), "warn": [] if contract.near_stop(c.r) == "seat" and contract.not_proven(c.r) else held(c, True)}  # not proven because of it: the verdict says it


def worst(c):
    """Where the stress of the safety factor stands."""
    sf = c.r.get("sf") or {}; of = contract.lowest(c.r.get("parts"), sf.get("value"), sf.get("required")).get("of"); at = (((c.r.get("parts") or {}).get(of) or {}) if of else sf).get("at") or {}
    if not at.get("xyz"): return None
    n = at.get("step"); many = len(setuppic.cases(c.su)) > 1
    only, top, low = "", max((v for n_ in c.frames() if (v := c.top(n_, "stress")) is not None), default=0), min((e["sf"]["min"]["value"] for e in c.frames().values() if (e.get("sf") or {}).get("min")), default=None)
    if not of and (zone := judged(c)):  # the picture shows the whole part, the verdict reads one place of it
        only = f"Judged only at {zone.removeprefix('the zone ')}. "
        if top > (sf.get("stress_MPa") or 0) * 1.02: only += f"Elsewhere the stress reaches {c.say(top, 'peak')}" + (f", safety factor {units.factor(low)}" if low is not None and low < sf.get("value", 0) else "") + ". "
    return {"text": f"{only}Worst {'judged ' if only else ''}place: {c.point(at['xyz'])}" + (f", {body_word(c, of)}" if of else "") + (f", {'' if step_name(n).lower().startswith('load case') else 'load case '}{step_name(n)}" if n and many else "") + ".", "step": n or ""}


# ---------------------------------------------------------------- the whole front part
def mass_kg(c):
    """The mass of the shape the result solved, the number the page shows: the result's own, else its volume times the material's density
    (the CAD step's, where the setup names no density)."""
    ps = c.r.get("parts") or c.fine.get("parts") or {}
    if len(ps) > 1: return sum(m) if None not in (m := [p.get("mass_kg") for p in ps.values()]) else None  # an assembly weighs what its parts weigh together; with one unknown the list of parts names the others
    if c.r.get("mass_kg") is not None: return c.r["mass_kg"]
    v, rho = c.r.get("volume_mm3"), (c.su.get("material") or {}).get("density_t_mm3")
    if v and rho: return v * rho * 1000
    cad = read(c.pd / "cad" / "props.json") or {}
    return v * cad["mass_kg"] / cad["volume_mm3"] if v and cad.get("mass_kg") and cad.get("volume_mm3") else None


def title(pd, c):
    own, brief = read(Path(pd) / TITLE) or {}, read(Path(pd) / "brief.json") or {}; mat = c.su.get("material") or (c.su.get("frame") or {}).get("material") or {}; f = Path(pd) / "results.json"
    solver = c.r.get("solver") or {}; name = mat.get("name") if isinstance(mat, dict) else mat
    return {"part": brief.get("title") or Path(pd).name, "id": Path(pd).name, "company": settings.value("company")[0] or "", "logo": f"/api/report/logo?{g.stat().st_mtime_ns}" if (g := logo()) else "", "author": settings.value("author")[0] or "", "project": own.get("project") or "", "remarks": own.get("remarks") or "", "revision": own.get("revision") or "",
            "date": own.get("date") or (day(f) if f.exists() else ""), "material": name or (f"not named, yield {c.say(y, 'stress')}" if isinstance(mat, dict) and (y := mat.get("yield_MPa")) else ""), "mass": c.say(m, "mass") if (m := mass_kg(c)) else "", "mass_first": bool(c.su.get("mating_parts")) and len(c.r.get("parts") or c.fine.get("parts") or {}) < 2,  # the mass of the first part alone
            "analysis": ANALYSES.get(c.kind, c.kind) + (", fatigue" if c.r.get("fatigue") else ""), "solver": "Beam theory (Euler-Bernoulli)" if c.kind == "frame" else f"{'CalculiX' if solver.get('ran') == 'calculix' else solver.get('name', '')} {solver.get('version') or ''}".strip()}


def day(f):
    import datetime
    return datetime.date.fromtimestamp(f.stat().st_mtime).isoformat()


def version(c, on):
    """(which step of the part's history this result belongs to, the table of its sizes). on: the result is of the part as it stands now; without that nobody can say, so nothing is said."""
    if not on: return "", None
    L = events.lines(c.pd); st = events._stacks(L)[1]; E = {e["id"]: (i, e) for i, e in enumerate((e for e in L if e.get("status") == "done" and (e["before"] or e["after"]) and not {"undo", "to"} & {*e}), 1)}
    said = lambda e: own_units(c, str(e["what"])).replace(" -> ", " → "); mine = [E[i] for i in st if i in E]; step = f"{mine[-1][0]}, {said(mine[-1][1])}" if mine else "Start, nothing changed yet" if E else ""
    try: D = dims.read(c.pd)
    except dims.DimsError: D = []
    if D: return step, table("Sizes", ["Size", {"t": "Value", "num": True}], [[d["label"], c.say(d["value"], "len") if d["unit"] == "mm" else f"{units.num(d['value'])} {d['unit']}".strip()] for d in D])
    return step, table("What was changed on the shape", ["Step", "Change"], [[str(i), said(e)] for i, e in mine if {"params", "files"} & {*e["before"], *e["after"]}])


def front(pd, s, dfm=None, on=False):
    c = Ctx(pd, s, dfm)
    if not c.r: return None
    def may(f, *a):
        try: return f(c, *a)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError): return None  # a result of another version: the engine's record below still has the numbers
    step, sizes = version(c, on); cases = CASES.get(c.kind, static_cases)(c); blocks = [{**b, "chapter": ch} for ch, L in [*BLOCKS.items(), ("Part", (lambda c: sizes,))] for f in L if (b := may(f))]
    drawn = bool(c.su.get("frame")) or (c.pd / "viz" / "fine.json").exists(); enc = c.pd.name
    trust, f = [own_units(c, w) for w in sure(c)], next((b for b in blocks if b["title"] == "Forces at the supports"), None)
    if f and (L := [w for w in trust if w.startswith("Loads and support forces cancel")]): f["note"] = " ".join([f["note"], *L]).strip(); trust = [w for w in trust if w not in L]  # said beside the forces, not in a chapter of its own
    return {"part": enc, "units": s, "names": units.NAMES, "pictures": s if s == "mm" or redraws(pd) else "mm", "title": {**title(pd, c), "step": step}, "pass": c.r.get("pass"), "cases": cases, "checked": may(checked, cases), "worst": may(worst),
            "setup": {"picture": f"/api/parts/{enc}/report/pics/{s}/setup.png" if drawn else None,
                      "marks": [{"tag": m["tag"], "kind": m["kind"], "what": m["what"], "where": m["where"] or ("all supports" if m["kind"] == "load" else ""), "cases": [step_name(n) for n in m["cases"]]} for m in c.marks]},
            "blocks": blocks, "sure": trust, "bodies": {n: body_word(c, n) for n in c.r.get("parts") or {}}, "own": own_pictures(pd, c.r)}


def save(pd, body):
    """Company, logo, author and units belong to the user (settings.json, logo.png), project, revision, date and remarks to the part. ValueError says what is wrong."""
    if not isinstance(body, dict) or not body or set(body) - {"company", "author", "units", "project", "revision", "date", "remarks", "logo"}: raise ValueError("Send company, logo, project, author, revision, date, remarks or units.")
    own = read(Path(pd) / TITLE) or {}
    for k in ("project", "revision", "date"):
        if k in body:
            v = settings.words(80 if k == "project" else 40)(body[k] or "") if body[k] else ""
            if k == "date" and v and not re.fullmatch(r"\d{4}-\d\d-\d\d", v): raise ValueError("date is a day like 2026-12-22.")
            own[k] = v
    if "remarks" in body:
        v = body["remarks"] or ""
        if not isinstance(v, str) or len(v) > 4000: raise ValueError("remarks is a text of up to 4000 characters.")
        own["remarks"] = v.replace("\r\n", "\n").strip()
    if "logo" in body: save_logo(body["logo"])
    if mine := {k: body[k] or None for k in ("company", "author", "units") if k in body}: settings.save(mine)
    if {"project", "revision", "date", "remarks"} & {*body}: oskit.save(Path(pd) / TITLE, json.dumps({k: v for k, v in own.items() if v}, indent=1, ensure_ascii=False))


OWN = threading.Lock()


def result_key(r): return hashlib.sha1(json.dumps(r.get("levels"), sort_keys=True).encode()).hexdigest()[:12]


def own_pictures(pd, r):
    """The user's own pictures of the report: [{"file", "caption", "old"}]. old: a view of a result that is no longer this part's."""
    return [{"file": p["file"], "caption": p.get("caption") or "", "old": bool(p.get("of")) and p["of"] != result_key(r)} for p in (read(Path(pd) / TITLE) or {}).get("pictures") or [] if (Path(pd) / "report-pics" / p["file"]).is_file()]


def picture_in(data):
    """("png" or "jpg", its bytes) of a data URL. ValueError: it is neither."""
    m = re.fullmatch(r"data:image/(?:png|jpeg);base64,([A-Za-z0-9+/=]+)", str(data)); raw = b""
    try: raw = base64.b64decode(m[1], validate=True) if m else b""
    except ValueError: pass
    kind = "png" if raw.startswith(b"\x89PNG\r\n\x1a\n") else "jpg" if raw.startswith(b"\xff\xd8\xff") else ""
    if not kind: raise ValueError("Send a PNG or JPEG picture.")
    return kind, raw


def logo():
    """The company's logo, on the report of every part: a file beside settings.json, or None."""
    return next((f for k in ("png", "jpg") if (f := settings.path().with_name(f"logo.{k}")).is_file()), None)


def save_logo(data):
    """A data URL replaces it, "" takes it out."""
    kind, raw = picture_in(data) if data else ("", b""); home = settings.path().parent
    if len(raw) > 700_000: raise ValueError("The logo is larger than 700 kB.")
    if raw: home.mkdir(parents=True, exist_ok=True); (home / f"logo.{kind}").write_bytes(raw)
    for k in ("png", "jpg"):
        if k != kind: (home / f"logo.{k}").unlink(missing_ok=True)


def change_own(pd, body, r):
    """{"data", "caption", "view"} adds a picture (view: it shows this result), {"file", "caption"} names it, {"remove"} takes it out. ValueError says what is wrong."""
    pd = Path(pd); own = read(pd / TITLE) or {}; L = own.get("pictures") or []; caption = " ".join(str(body.get("caption") or "").split())[:200]
    if "data" in body:
        kind, raw = picture_in(body["data"])
        if len(L) >= 30: raise ValueError("A report holds up to 30 pictures. Remove one first.")
        name = f"{max([int(p['file'].split('.')[0]) for p in L] or [0]) + 1}.{kind}"; (pd / "report-pics").mkdir(exist_ok=True); (pd / "report-pics" / name).write_bytes(raw)
        L.append({"file": name, "caption": caption, **({"of": result_key(r)} if body.get("view") else {})})
    else:
        p = next((p for p in L if p["file"] == body.get("remove", body.get("file"))), None)
        if not p: raise ValueError("There is no such picture.")
        if "remove" in body: L.remove(p); (pd / "report-pics" / p["file"]).unlink(missing_ok=True)
        else: p["caption"] = caption
    oskit.save(pd / TITLE, json.dumps({**{k: v for k, v in own.items() if k != "pictures"}, **({"pictures": L} if L else {})}, indent=1, ensure_ascii=False))


def redraws(pd):
    """Whether the result pictures can be drawn in other units: a result of an old engine has no extremes to write on them."""
    try: return b'"extremes"' in (Path(pd) / "viz" / "fine.json").read_bytes()
    except OSError: return False


KEPT = set()  # old pictures that no drawing replaced: not tried at every look


def looks(f):
    """Whether a stored picture has today's colours and scales."""
    with open(f, "rb") as h: return setuppic.LOOK.encode() in h.read(1024)


def picture(pd, s, name):
    """The file of a picture in these units, drawn now when it is missing or older than the result; the stored one when it cannot be drawn. None: no such picture."""
    pd = Path(pd); stored, src = pd / "pics" / f"{name}.png", pd / "viz" / "fine.json"
    if name.startswith("fine-"): picwait.wait(pd, stored.name)
    if name != "setup" and (s == "mm" and not stored.exists() or not name.startswith("fine-")):
        return next((f for f in (stored, pd / ".mcp" / "prev" / "pics" / stored.name) if f.exists()), None)  # prev: the last result, set aside while its rerun runs
    out = pd / "pics" / f"{name}.png" if s == "mm" else pd / "pics" / s / f"{name}.png"; old = lambda: not out.exists() or any(f.exists() and f.stat().st_mtime > out.stat().st_mtime for f in (src, *([pd / "setup.json"] if name == "setup" else []))) or name != "setup" and (str(out), out.stat().st_mtime) not in KEPT and not looks(out)
    if old() and (name == "setup" or redraws(pd)):
        with DRAW, picwait.lock(pd, picwait.SETUP) if (name, s) == ("setup", "mm") else contextlib.nullcontext() as f:
            end = time.monotonic() + 10  # the loaded drawing process may be drawing it right now; the lock is free when that one ends or dies
            while f and old() and not oskit.try_lock(f) and time.monotonic() < end: time.sleep(0.02)
            if old():
                cmd = [sys.executable, str(Path(__file__).with_name("setuppic.py" if name == "setup" else "pics.py")), str(pd)] + ([s] if name == "setup" else ["fine", s])
                try: subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                except (OSError, subprocess.TimeoutExpired): pass
                if name != "setup" and out.exists() and not looks(out): KEPT.add((str(out), out.stat().st_mtime))  # it could not be drawn again: it stays as it is
    return out if out.exists() else stored if stored.exists() else None


def route(h, method, u, con):
    if method == "GET" and (m := PIC.fullmatch(u.path)):
        if pd := h.part(m[1]):
            f = picture(pd, m[2], m[3])
            if f: h.send(200, oskit.patient(f.read_bytes), "image/png")
            else: h.send(404, {"error": "There is no such picture."})
        return True
    if method == "GET" and (m := re.fullmatch(r"/api/parts/([^/]+)/report/own/(\d+\.(?:png|jpg))", u.path)):
        if pd := h.part(m[1]):
            f = Path(pd) / "report-pics" / m[2]
            if f.is_file(): h.send(200, oskit.patient(f.read_bytes), "image/png" if f.suffix == ".png" else "image/jpeg")
            else: h.send(404, {"error": "There is no such picture."})
        return True
    if method == "POST" and (m := re.fullmatch(r"/api/parts/([^/]+)/report/own", u.path)):
        if not (pd := h.part(m[1])) or (body := h.json_body(16_000_000)) is None: return True
        r = read(Path(pd) / "results.json") or {}
        try:
            with OWN: change_own(pd, body, r)
        except ValueError as ex: h.send(400, {"error": str(ex)}); return True
        except OSError: h.send(500, {"error": "The picture could not be written."}); return True
        h.send(200, {"own": own_pictures(pd, r)}); return True
    if method == "GET" and u.path == "/api/report/logo":
        if f := logo(): h.send(200, oskit.patient(f.read_bytes), "image/png" if f.suffix == ".png" else "image/jpeg")
        else: h.send(404, {"error": "There is no logo."})
        return True
    if not (m := re.fullmatch(r"/api/parts/([^/]+)/report", u.path)) or method not in ("GET", "POST"): return False
    if not (pd := h.part(m[1])): return True
    if method == "POST":
        if (body := h.json_body()) is None: return True
        try: save(pd, body)
        except ValueError as ex: h.send(400, {"error": str(ex)}); return True
        except OSError: h.send(500, {"error": "The title block could not be written."}); return True
    s = (parse_qs(u.query).get("units") or [settings.value("units")[0]])[0]
    if s not in units.SYSTEMS: h.send(400, {"error": "units is one of " + ", ".join(units.SYSTEMS)}); return True
    d = front(pd, s, con.dfm_of(pd), con.studio.current(con, pd)); h.send(200, d) if d else h.send(404, {"error": "This part has no result yet."}); return True
