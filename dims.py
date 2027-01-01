"""The dimensions a parametric part declares, read in this one place (CONTRACT.md, "Dimensions").

cad/part.py lists them as a literal, DIMS = [{...}, ...], and builds from them; cad/params.json holds the values that differ from the
list. The list is read with ast.literal_eval, so reading it runs no code and needs no CAD kernel."""
import ast, json, math, re
from pathlib import Path

AXES = 3
KINDS = {"linear": "", "radius": "R", "diameter": "Ø"}  # how a dimension is drawn on the part, and the sign before its value when it names none


class DimsError(ValueError):
    """A value that is refused, or a list that cannot be read: one plain sentence for the user."""


def fmt(v): return f"{v:.6g}"
def num(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def sizes(lo, hi, r):
    """The sizes from lo to hi one can buy or make: every multiple of the step r, or those of the list r. ValueError in one sentence when there is none or r cannot be read."""
    if num(r) and r > 0 and (hi - lo) / r <= 1e5: V = [round(i * r, 4) for i in range(math.ceil(lo / r - 1e-6), math.floor(hi / r + 1e-6) + 1)]
    elif isinstance(r, list) and r and all(map(num, r)): V = sorted({round(float(v), 4) for v in r if lo - 1e-6 <= v <= hi + 1e-6})
    else: raise ValueError("needs a step above 0 that is not too fine for its range, or a list of sizes.")
    if not V: raise ValueError(f"has no size to choose from between {fmt(lo)} and {fmt(hi)}. Widen the range or round it another way.")
    return V


def params(pd):
    try: P = json.loads((Path(pd) / "cad" / "params.json").read_text(encoding="utf-8"))
    except (OSError, ValueError): return {}
    return P if isinstance(P, dict) else {}


def declared(src):
    """The DIMS list of a part.py's source text; [] when it has none. DimsError names the first thing wrong with the list."""
    try: tree = ast.parse(src)
    except SyntaxError as ex: raise DimsError(f"cad/part.py cannot be read (line {ex.lineno}: {ex.msg}), so its dimensions are not known.")
    node = next((n.value for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DIMS" for t in n.targets)), None)
    if node is None: return []
    try: rows = ast.literal_eval(node)
    except ValueError: raise DimsError("DIMS in cad/part.py must be a plain list of values, with no calculations or names in it.")
    if not isinstance(rows, list) or not all(isinstance(d, dict) for d in rows): raise DimsError("DIMS in cad/part.py must be a list of objects.")
    out, seen = [], set()
    for d in rows:
        n = d.get("name")
        if not isinstance(n, str) or not n.isidentifier() or n in seen: raise DimsError(f"DIMS in cad/part.py: {n!r} is not a usable name (letters, digits and _, each name once).")
        seen.add(n)
        if bad := [k for k in ("value", "min", "max", "step") if not num(d.get(k))]: raise DimsError(f"DIMS in cad/part.py: {n} needs a number for {', '.join(bad)}.")
        if not (d["min"] <= d["value"] <= d["max"] and d["min"] < d["max"] and d["step"] > 0): raise DimsError(f"DIMS in cad/part.py: {n} needs min <= value <= max, min < max and a step above 0.")
        h = d.get("handle")
        if h is not None:
            f, v = (h.get("faces"), h.get("dir")) if isinstance(h, dict) else (None, None)
            if not (isinstance(f, list) and len(f) in (1, 2) and all(isinstance(i, int) and not isinstance(i, bool) for i in f)): raise DimsError(f"DIMS in cad/part.py: the handle of {n} needs faces: one face id, or the two faces that share an edge.")
            if not (isinstance(v, list) and len(v) == AXES and all(map(num, v)) and any(v)): raise DimsError(f"DIMS in cad/part.py: the handle of {n} needs dir: three numbers, not all 0.")
            s = h.get("scale", 1)
            if not num(s) or not s: raise DimsError(f"DIMS in cad/part.py: the handle of {n} needs a scale other than 0.")
            m = math.sqrt(sum(x * x for x in v)); h = {"faces": f, "dir": [x / m for x in v], "scale": s}
        k, w = d.get("kind", "linear"), d.get("between")
        if k not in KINDS: raise DimsError(f"DIMS in cad/part.py: the kind of {n} must be one of {', '.join(KINDS)}.")
        if w is not None and not (isinstance(w, list) and len(w) == 2 and all(isinstance(i, int) and not isinstance(i, bool) for i in w)): raise DimsError(f"DIMS in cad/part.py: between of {n} needs two face ids.")
        out.append({"name": n, "label": str(d.get("label") or n), "symbol": str(d.get("symbol", KINDS[k])), "kind": k, "between": w, "unit": str(d.get("unit", "mm")), "default": d["value"], "min": d["min"], "max": d["max"], "step": d["step"], "handle": h})
    return out


def read(pd):
    """The part's dimensions with their values now: [{name, label, symbol, kind, between, unit, value, default, min, max, step, handle}], [] for a part without a list."""
    try: src = (Path(pd) / "cad" / "part.py").read_text(encoding="utf-8")
    except OSError: return []
    P = params(pd)
    return [{**d, "value": P[d["name"]] if num(P.get(d["name"])) else d["default"]} for d in declared(src)]


def values(pd):
    """{name: number}: every declared dimension's value now, or for a part without a list the numbers in cad/params.json."""
    return {d["name"]: d["value"] for d in read(pd)} or {n: v for n, v in params(pd).items() if num(v)}


def check(pd, new):
    """Refuses (DimsError, one sentence) a value outside its limits and a name the part does not have. A part without a list takes any number by name."""
    for n, v in new.items():
        if not num(v): raise DimsError(f"{n} must be a number.")
    D = {d["name"]: d for d in read(pd)}
    if not D: return
    for n, v in new.items():
        d = D.get(n)
        if d is None: raise DimsError(f"This part has no dimension named {n}; it has {', '.join(D)}.")
        if not d["min"] <= v <= d["max"]: raise DimsError(f"{d['label']} ({n}) must be between {fmt(d['min'])} and {fmt(d['max'])} {d['unit']}, so {fmt(v)} {d['unit']} was not applied.".replace("  ", " ").replace(" ,", ","))


OWN_WORDS = re.compile(r"(?:ValueError|AssertionError): (.+)", re.S)
KERNEL = re.compile(r"OCP|BRep|Standard_|TopoDS|gp_|ShapeFix|Null|Traceback|object|NoneType")
BROKEN = {"mesh": "the mesh could not be made", "faces": "a face that a load or support sits on is gone", "cad": "its geometry has a fault"}


def trouble(pd, new, error):
    """Why the part could not be updated with the dimensions `new`, as one plain sentence naming them and the reason. `error` is the text live.update gave."""
    try: D = {d["name"]: d for d in read(pd)}
    except DimsError: D = {}
    said = " and ".join(f"{D[n]['label'] if n in D else n} {fmt(v)} {D[n]['unit'] if n in D else ''}".strip() for n, v in (new or {}).items() if num(v)); e = str(error or "")
    if "failed with these parameters" in e or "could not be exported" in e:
        m = OWN_WORDS.search(e); why = m[1].strip() if m else ""
        if re.search(r"fillet|chamfer", e, re.I): why = "the radius is larger than the edges next to it allow"
        elif not why or len(why) > 160 or KERNEL.search(why): why = "the faces no longer fit together"
        return f"{said or 'This value'} does not give a valid shape: {why.rstrip('.')}."
    if said and (m := re.match(r"\[(\w+)\]", e)) and m[1] in BROKEN: return f"{said} gives a shape that cannot be solved: {BROKEN[m[1]]}."
    return re.sub(r"^(?:\[\w+\]\s*|ERROR:\s*)+", "", e).strip() or "The part could not be updated."
