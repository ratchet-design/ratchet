"""Making a part lighter (topology optimisation): what may be asked, the part made ready for the job (jobs.py <part_dir> topology), and the part put
back when the job gives no lighter one. The MCP tool optimize_topology and Studio's "Remove material" both start here."""
import shutil
from pathlib import Path
import contract, dims, events, oskit

KEYS = {"volume_fraction", "keep", "filter_mm", "er", "max_iter", "penalty", "xmin", "cyclic", "extrude", "mirror", "coarse_start"}
BACK = ".mcp/lighten.json"  # {"step", "process"}: the step the part goes back to and how it was made, written before the first file changes and gone once the lighter part stands
MADE = ("cad/domain.py", "cad/domain.step", "cad/recon.npz", "cad/params.json", "cad/features.json", "recon.json", "dfm.json")  # what an earlier rebuild left


def num(v, lo=None, hi=None, integer=False):
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and v - v == 0 and (not integer or isinstance(v, int))
    return ok and (lo is None or v >= lo) and (hi is None or v <= hi)


def check(T, S):
    """Raises ValueError with one sentence when the topology block T does not fit the setup S; the engine and topo.py check the rest."""
    if not isinstance(T, dict): raise ValueError("topology must be a JSON object with volume_fraction set to the target the user gave, e.g. {\"volume_fraction\": <the user's target>, \"keep\": [\"BOSSES\"]}")
    if (bad := contract.formula_string(T)) is not None: raise ValueError(f"string values starting with '=' are not allowed ({bad!r}); use numbers")
    if set(T) - KEYS: raise ValueError(f"unknown topology key(s) {sorted(set(T) - KEYS)}; allowed: {', '.join(sorted(KEYS))}")
    vf = T.get("volume_fraction")
    if not num(vf) or not 0 < vf < 1: raise ValueError("topology.volume_fraction is required: the share of the design domain's volume to keep, between 0 and 1. The target must come from the user; do not assume one.")
    if "filter_mm" in T and not num(T["filter_mm"], 1e-6, 1000): raise ValueError("topology.filter_mm must be a number above 0 (default 2 x mesh.size_mm)")
    if "er" in T and not (num(T["er"]) and 0 < T["er"] < 1): raise ValueError("topology.er must be between 0 and 1 (default 0.02)")
    if "max_iter" in T and not num(T["max_iter"], 1, 200, True): raise ValueError("topology.max_iter must be an integer from 1 to 200 (default 120)")  # ponytail: 200 caps the compute of one job
    if "penalty" in T and not num(T["penalty"], 1, 10): raise ValueError("topology.penalty must be a number from 1 to 10 (default 3)")
    if "xmin" in T and not (num(T["xmin"]) and 0 < T["xmin"] < 1): raise ValueError("topology.xmin must be between 0 and 1 (default 0.01)")
    if not isinstance(T.get("coarse_start", False), bool): raise ValueError("topology.coarse_start must be true or false (default false)")
    regions = S.get("regions") or {}
    if "keep" in T and not (isinstance(T["keep"], list) and all((isinstance(k, str) and k in regions) or (isinstance(k, dict) and k) for k in T["keep"])):  # inline regions too, as the setup reference says; the engine checks their shape
        raise ValueError(f"topology.keep must be a list of region names defined in the setup's regions ({', '.join(regions) or 'none defined'}) or inline regions such as {{\"box\": {{\"y\": [86, 90]}}}}")
    if "extrude" in T and T["extrude"] not in ("x", "y", "z"): raise ValueError("topology.extrude must be x, y or z")
    if "cyclic" in T:
        c = T["cyclic"]
        if not (isinstance(c, dict) and c.get("axis") in ("x", "y", "z") and num(c.get("n"), 2, 64, True) and ("center" not in c or (isinstance(c["center"], list) and len(c["center"]) == 3 and all(num(v) for v in c["center"])))): raise ValueError('topology.cyclic must be {"axis": "x"|"y"|"z", "n": integer 2 to 64, "center": [x, y, z] (optional)}')
    if "mirror" in T:
        for mr in (T["mirror"] if isinstance(T["mirror"], list) else [T["mirror"]]):
            if not (isinstance(mr, dict) and mr.get("axis") in ("x", "y", "z") and (("at" not in mr) or num(mr["at"]))): raise ValueError('topology.mirror must be {"axis": "x"|"y"|"z", "at": number} or a list of those')


def check_process(T, process):
    import dfm
    if process not in dfm.PROCESSES: raise ValueError(f"process must be one of {', '.join(dfm.PROCESSES)}")
    if not (T.get("extrude") or process == "profile_2d" or process.startswith("am_")): raise ValueError(f"process {process} is machined from stock, so the layout must be a 2D profile: add topology.extrude (the axis the profile is extruded along), or choose profile_2d or an additive process (am_*). Otherwise the rebuild would be a faceted mesh.")


def built(pd):
    """The part is a lighter one that recon.py rebuilt."""
    return (Path(pd) / "cad" / "recon.npz").is_file()


def shape(pd):
    """The STEP file the material is taken from: cad/part.step for a part its own cad/part.py draws (a script, or an upload with direct edits), so nothing
    that was changed is lost; inputs/part.step for an upload as it came and for a part that recon.py rebuilt, which starts again from where it started."""
    up, cad, src = pd / "inputs" / "part.step", pd / "cad" / "part.step", pd / "cad" / "part.py"
    t = src.read_text(encoding="utf-8", errors="replace").strip() if src.is_file() else ""
    if up.is_file() and (t in ("", contract.STEP_STUB.strip()) or "from recon import" in t): return up
    at = max((f.stat().st_mtime for f in (src, pd / "cad" / "params.json", up) if f.is_file()), default=0)
    if not cad.is_file() or cad.stat().st_mtime < at - 2: raise events.Refused("The part was changed after its last run. Run it once more, then remove material.")
    return cad


def ready(pd, T, process, who, what, test=None):
    """The part as the topology job needs it: its setup with T in it, the shape the material is taken from as the part, `process` in the brief. One event
    of `who`. test() runs on the new setup before a rebuild is taken away; when it raises, nothing was changed."""
    import areas  # loads numpy, which jobs.py does without
    pd = Path(pd); f, so = pd / "setup.json", pd / "setup-static.json"
    # a lighter part starts again from the shape and the face ids it came from (setup-static.json), not from the ids recon.py gave the rebuilt one
    SO = (events._read(so) if built(pd) else None) or {"setup": areas.moved(s_ := events._read(f), areas.of(pd, s_)), "faces": events._read(pd / "cad" / "faces.json"), "remapped_sha": None}
    was = {p: p.read_bytes() if p.exists() else None for p in (f, so)}
    with events.locked(pd):
        solid = shape(pd); step = events.step(pd)
        if who == "ai" and solid == pd / "cad" / "part.step": events.unlocked(pd, [d["name"] for d in dims.read(pd)])  # its dimensions end with this step
        events._save(f, {**SO["setup"], "topology": T}); events._save(so, {**SO, "remapped_sha": None})
        try:
            if test: test()
        except BaseException:
            for p, b in was.items(): p.unlink(missing_ok=True) if b is None else oskit.save(p, b)
            raise
        B = events._read(pd / "brief.json") or {}; events._save(pd / BACK, {"step": step, "process": B.get("process_key")})
        if solid != pd / "inputs" / "part.step":  # part of this one event, so Undo and back() bring the upload back with the edits made on it
            (pd / "inputs").mkdir(exist_ok=True); oskit.save(pd / "inputs" / "part.step", solid.read_bytes())
        for n in MADE: (pd / n).unlink(missing_ok=True)
        for d in ("fea/topo", "export"): shutil.rmtree(pd / d, ignore_errors=True)
        (pd / "cad").mkdir(exist_ok=True); (pd / "cad" / "part.py").write_text(contract.STEP_STUB, encoding="utf-8")
        events._save(pd / "brief.json", {**B, "process_key": process})
        events.record(pd, who, what)


def back(pd, what="Removing material gave no lighter part; the part is as it was"):
    """Puts the part back to where it stood before ready(). False when no topology job is unfinished."""
    f = Path(pd) / BACK; d = events._read(f)
    if not d: return False
    events.go_to(pd, d["step"], "engine", what); f.unlink(missing_ok=True); return True  # the process it had comes back with the step; the note goes only once the part is back


def done(pd): (Path(pd) / BACK).unlink(missing_ok=True)
