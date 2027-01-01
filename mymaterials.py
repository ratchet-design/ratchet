"""My materials: the user's own entries, in materials.json of the data folder. materials.py reads them beside its library, so a setup, the page
and the AI client use the name of one like a library name. Each entry keeps the source the user gave, the day it was saved and who sent it
("page" or "chat"). A setup that names one gets a copy of the numbers with `own`, `source` and `source_date`: a part keeps the numbers it was
solved with when the entry changes or goes, and takes them along in its zip. A library name cannot be used, so a name means one thing."""
import datetime, json

import contract, oskit

FILE = "materials.json"
FIELDS = ("E_MPa", "nu", "yield_MPa", "Sut_MPa", "Suc_MPa", "brittle", "density_t_mm3", "z_strength_MPa", "conductivity_W_mK", "expansion_per_K", "specific_heat_J_kgK",
          "damping_ratio", "plastic_curve", "hardening", "by_temperature", "hyperelastic", "orthotropic", "strength_MPa")
STAMP = ("own", "source", "source_date", "saved_by")  # what an entry says about its numbers
_memo = {}


class Refused(ValueError):
    """The one sentence the user reads."""


def path(): return contract.data_home() / FILE


def load():  # {name: entry}; the file is read again only when it changed. A file that cannot be read is no reason to stop a run, and save() does not write over it
    p = path()
    try: st = p.stat(); k = (str(p), st.st_mtime_ns, st.st_size)
    except OSError: return {}
    if _memo.get("k") != k:
        try: d = json.loads(p.read_text(encoding="utf-8"))["materials"]; d = d if isinstance(d, dict) and all(isinstance(v, dict) for v in d.values()) else None
        except (OSError, ValueError, KeyError, TypeError): d = None
        _memo.update(k=k, d=d)
    return _memo["d"] or {}


def _key(s): import materials; return materials._key(s)


def find(name):  # the saved name `name` stands for (case and punctuation ignored, as in the library), or None
    k = _key(name) if isinstance(name, str) else ""
    return next((n for n in load() if _key(n) == k), None) if k else None


def filled(name):  # the numbers of an entry as they go into a setup
    return {k: v for k, v in json.loads(json.dumps(load()[name])).items() if k in FIELDS + STAMP}


_NOTE = " (this setup differs in "


def into(name, m):  # the material `m` of a setup that names the entry `name`: numbers it already took stay as they are, its own numbers win and the source says so
    f = filled(name); took = m.get("own") is True
    if took and (m.get("source_date"), str(m.get("source")).split(_NOTE)[0]) != (f.get("source_date"), f.get("source")): return m  # the entry was changed later: this part keeps what it has
    diff = [k for k in m if k in FIELDS and m[k] != f.get(k)]
    return {**({} if took else f), **m, "own": True, "source_date": f.get("source_date"), "source": f"{f.get('source')}" + (f"{_NOTE}{', '.join(diff)})" if diff else "")}


def _checked(name, m):
    import materials
    _num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if bad := [k for k in m if k not in FIELDS]: raise Refused(f"unknown field {', '.join(map(json.dumps, bad))}; a material takes {', '.join(FIELDS)} (mm, N, MPa, t/mm3; heat in W, J, kg, K)")
    e = []; contract._check_material(e, m, name, "thermal_stress")
    if e: raise Refused("; ".join(e))
    model = "hyperelastic" in m or "orthotropic" in m
    if not model:
        if not (_num(m.get("E_MPa")) and m["E_MPa"] > 0): raise Refused("E_MPa (stiffness) must be a number > 0, in MPa: steel 200000, aluminum 69000")
        if not (_num(m.get("nu")) and 0 <= m["nu"] < 0.5): raise Refused("nu (Poisson's ratio) must be a number from 0 to below 0.5: most metals 0.3")
        k = "Sut_MPa" if m.get("brittle") is True else "yield_MPa"
        if not (_num(m.get(k)) and m[k] > 0): raise Refused(f"{k} must be a number > 0 (MPa): the safety factor is " + ("the tensile strength over the largest tension, because the material is brittle" if k == "Sut_MPa" else "yield over the stress. A material that breaks without yielding takes \"brittle\": true and Sut_MPa in its place"))
    if "brittle" in m and not isinstance(m["brittle"], bool): raise Refused("brittle must be true or false")
    if model and m.get("brittle"): raise Refused("a brittle material cannot be hyperelastic or orthotropic")
    d = m.get("density_t_mm3")
    if d is not None and not 0 < d < 1e-7: raise Refused(f"density_t_mm3 must be in t/mm3, so steel is 7.85e-9 (g/cm3 x 1e-9); got {d:g}")
    if _num(m.get("yield_MPa")) and _num(m.get("Sut_MPa")) and m["Sut_MPa"] < m["yield_MPa"]: raise Refused("Sut_MPa (tensile strength) cannot be lower than yield_MPa")
    return m


def doubts(m):  # what is allowed but looks like a unit mix-up, for the reply
    import strength  # here: strength needs viz
    out = []
    if isinstance(E := m.get("E_MPa"), (int, float)) and E < 500: out.append(f"E is {E:g} MPa, softer than most plastics: check that it is not in GPa")
    if m.get("brittle") and not m.get("Suc_MPa"): out.append("no compressive strength (Suc_MPa): compression is held against the tensile strength, which is on the safe side")
    if "orthotropic" in m and (g := strength.gaps(m)): out.append(f"no strength for {', '.join(g)}: no safety factor for a solid part of it" + ("" if strength.gaps(m, True) else " (a sheet solved as a shell has all it needs)"))
    if not m.get("density_t_mm3"): out.append("no density: no mass, own weight or vibration with it")
    return out


def _write(change):  # read, change, write under a lock, so the page and the AI client do not lose each other's entry
    p = path(); p.parent.mkdir(parents=True, exist_ok=True)
    with oskit.open_lock(p.with_suffix(".lock")) as f:
        oskit.lock(f, 0.05); _memo.clear(); d = load()
        if p.exists() and _memo.get("d") is None: raise Refused(f"{p} cannot be read as a list of materials. Repair or move the file; nothing was changed")
        d = dict(d); out = change(d)
        oskit.save(p, json.dumps({"version": 1, "materials": d}, indent=1, ensure_ascii=False)); _memo.clear()
    return out


def draft(name, m, source, change=False):  # (saved name, the whole entry before it is saved): every check, nothing written
    import materials
    name = " ".join(str(name or "").split()); source = " ".join(str(source or "").split())
    if not _key(name) or len(name) > 60: raise Refused("the material needs a name of 1 to 60 characters, with letters or digits in it")
    if lib := materials.library_name(name): raise Refused(f"{name!r} is the library material {lib}. Give yours another name, for example \"{name} (my supplier)\"")
    if not source or len(source) > 300: raise Refused("say where the numbers come from (source, at most 300 characters): the data sheet with its date, a test report, a supplier")
    if not isinstance(m, dict): raise Refused("material must be an object with the numbers")
    was = find(name)
    if was and not change: raise Refused(f"you already have a material named {was!r}. To change it, send change = true; the parts that used it keep their numbers")
    if change and not was: raise Refused(f"you have no material named {name!r} to change" + (f"; yours: {', '.join(load())}" if load() else ""))
    old = {k: v for k, v in load()[was].items() if k in FIELDS} if was else {}
    return was or name, _checked(name, {k: v for k, v in {**old, **m}.items() if v is not None})  # a field sent as null goes


def save(name, m, source, change=False, by="page"):
    """Saves a new entry, or changes one (change = true: only the fields sent change, null removes one). Returns the entry."""
    def put(d):
        n, x = draft(name, m, source, change)
        d[n] = {**x, "own": True, "source": " ".join(str(source).split()), "source_date": datetime.date.today().isoformat(), "saved_by": by}
        return {"name": n, **d[n]}
    return _write(put)


def delete(name):
    def cut(d):
        n = find(name)
        if not n: raise Refused(f"you have no material named {name!r}" + (f"; yours: {', '.join(d)}" if d else ""))
        return {"name": n, **d.pop(n)}
    return _write(cut)


def text(m):  # "your value, 2026-12-22 | data sheet ..." : the words for an own number wherever a library entry shows its source
    return f"your value, {m.get('source_date', 'no date')} | {m.get('source', 'no source')}"


def rows():  # for the page's picker, in the shape of a library row
    g = lambda v, k: v.get(k)
    return [{"key": n, "name": n, "family": n, **{k: g(v, k) for k in ("E_MPa", "nu", "yield_MPa", "Sut_MPa", "Suc_MPa", "density_t_mm3", "z_strength_MPa")}, "brittle": bool(v.get("brittle")), "verified": False,
             "own": True, **{k: v.get(k) for k in ("source", "source_date", "saved_by")}, "material": {k: v[k] for k in FIELDS if k in v}} for n, v in load().items()]


def route(h, method, u, con):  # POST /api/materials {name, material, source, change} and POST /api/materials/delete {name}; GET /api/materials is the console's list, own entries at its end
    if method != "POST" or u.path not in ("/api/materials", "/api/materials/delete"): return False
    if (b := h.json_body()) is None: return True
    try:
        if u.path.endswith("/delete"): x = delete(b.get("name"))
        else: x = save(b.get("name"), b.get("material"), b.get("source"), b.get("change") is True)
    except Refused as ex: h.send(422, {"error": str(ex)[:1].upper() + str(ex)[1:] + "."}); return True
    h.send(200, {"material": x, "doubts": doubts(x), "materials": con.material_library()}); return True
