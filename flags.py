"""What the engine doubts about its own result, in words for a person.
The engine notes it per level: `plausibility` [{code, msg, ...}] and `tie_warnings`, and per bolt in `bolts_held`. Their msg is written for the log and the report; the page and an AI show these texts.
"""
import re
from contract import WARN_ONLY

REAL = ("buckle",)  # fails the result with a number that is right: the part buckles under this load
FREE = "Hold every part with a support, or join it to a held one."

# code: (what happened, what to do or to know). {name} is the body, contact or joint the engine names, {modes} the modes
TEXT = {
    "displacement": ("Something moved further than the whole model is long, so these numbers mean nothing.", "Look for a loose part, a joint or contact across a gap, or a very weak spring. Check the size and unit of the load."),
    "too_much_load": ("The load is far too large for this part, so these numbers mean nothing.", "Check the size and unit of each load. If they are right, look for a loose part, or a joint or contact across a gap."),
    "no_load_path": ("Almost no load reaches the part, so these numbers mean nothing.", "Check the size and face of the load, that every part is held, and that each contact closes."),
    "buckle_rigid": ("Something can move freely, so this is not a buckling load.", FREE),
    "modal_rigid": ("Something can move freely, so these are not natural frequencies.", FREE),
    "buckle": ("The part buckles before it carries the full load.", "Make it thicker or shorter, hold it at more places, or lower the load."),
    "buckle_reversed": ("It would buckle if the load turned around.", "Check that this load can never act the other way."),
    "free_body": ("Only contact holds {name}, so it can slip or turn away.", "Give it a support or a joint if it should stay in place."),
    "contact_open": ("{Name} never closes, so it carries no force.", "That is right for a stop. If it should carry load, the gap or the load is wrong."),
    "mesh_inverted": ("The mesh is too coarse at some thin or curved places, so numbers there are less exact.", "Use smaller elements there."),
    "mode_local": ("{Modes} only a tiny spot, most likely a fault of the mesh, not of the part.", "Use smaller elements there, or repair a sliver or very thin wall in CAD."),
    "temperature_range": ("A temperature lies outside everything the setup gives, because the mesh is too coarse there.", "Use smaller elements where the temperature changes fast."),
    "time_step": ("The time step is too long for how fast this changes, so the numbers are less exact.", "Use a shorter time step and smaller elements, then compare."),
    "few_modes": ("The natural frequencies used miss part of the movement, so the stress can be too low.", "Use more natural frequencies."),
    "bolt_loose": ("Bolt {name} is not seated: the stress there can be wrong, and the face under its head is not checked.", "Pick the whole face around the hole for its {ends}."),
    "tie": ("Part of {name} is not joined, because the faces do not meet there.", "Load passes only where they meet. Check that the faces touch over their full size, or allow a larger gap for this joint."),
}


def of(level):
    """[{code, void, text, do}] of one level, those that make its numbers worthless first. text: what happened, do: what to do. Several flags of one kind are one row."""
    out = {}
    for f in (level or {}).get("plausibility") or []:
        c = f.get("code"); msg = str(f.get("msg") or ""); k = "too_much_load" if c == "displacement" and "far too large" in msg else c
        o = out.setdefault((k, None if c == "mode_local" else msg), {"code": c, "msg": msg, "key": k, "modes": []})
        if f.get("mode"): o["modes"].append(f["mode"])
    for t in (level or {}).get("tie_warnings") or []: out[("tie", t)] = {"code": "tie", "msg": t, "key": "tie", "modes": []}
    for n, t in ((level or {}).get("bolts_held") or {}).items():
        if "not seated" in t: out[("bolt_loose", n)] = {"code": "bolt_loose", "msg": t, "key": "bolt_loose", "modes": []}   # connections.held
    return sorted((_row(o) for o in out.values()), key=lambda r: not r["void"])


def _row(o):
    c, msg = o["code"], o["msg"]; void = c not in (*WARN_ONLY, *REAL, "tie", "bolt_loose")
    if c in ("load_held", "bond_gap", "friction_soft", "sheet_thickness"): text, _, do = msg.partition(". "); text += "."; do = do and do.rstrip(".") + "."  # the engine says these to a person already
    elif o["key"] not in TEXT: text, do = "The solver doubts this result" + (", so its numbers mean nothing." if void else "."), msg
    else: text, do = TEXT[o["key"]]
    m = re.match({"free_body": r"body (.+?) has no support", "contact_open": r"contact (.+?) carries no", "tie": r"(.+?) \(\d+/\d+ ", "bolt_loose": r"(?:The b|B)olt '(.+?)' is not"}.get(c, r"(?!)"), msg)
    name = m and m[1].replace("_", " ") or {"free_body": "one body", "contact_open": "one contact", "tie": "a bonded joint"}.get(c, ""); ms = sorted(set(o["modes"])); big = "The contact " + name if m and c == "contact_open" else name[:1].upper() + name[1:]
    if c == "bond_gap": do = do.replace(" (tol_mm)", "")  # the key is for the one who edits the setup
    if c == "bolt_loose": do = do.replace("{ends}", (re.search(r"picked for its (.+?)(?:\. | (?:is|are) not )", msg) or [0, "head"])[1])
    text = text.replace("{name}", name).replace("{Name}", big).replace("{Modes}", "One mode moves" if not ms else f"Mode {ms[0]} moves" if len(ms) == 1 else f"Modes {', '.join(map(str, ms[:-1]))} and {ms[-1]} move")
    return {"code": c, "void": void, "text": text, "do": do}


def told(level):
    """What a run with yielding or large deflection says about itself, as rows for the page. The report and an AI read the notes themselves."""
    rows = [re.sub(r'\s*\("coupling[^)]*\)', "", str(n)).partition(". ") for n in ((level or {}).get("nonlinear") or {}).get("notes") or []]
    return [{"code": "nonlinear", "void": False, "text": t.rstrip(".") + ".", "do": d} for t, _, d in rows]


def held(level):
    """The loads of a level that a support takes in part before they reach the part (engine: held_pct, held_by), for the rows of the page."""
    return [{k: l.get(k) for k in ("region", "step", "held_pct", "held_by")} for l in (level or {}).get("loads") or [] if isinstance(l, dict) and l.get("held_pct")]


def void(level):
    """The reason this level's numbers mean nothing, {code, void, text, do}, else None."""
    return next((r for r in of(level) if r["void"]), None)


def words(r): return f"{r['text']} {r['do']}".strip()


def numbers(level, *keys):
    """The named numbers of a level, none of them when they mean nothing."""
    return {} if void(level) else {k: (level or {}).get(k) for k in keys}
