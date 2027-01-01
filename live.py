"""Warm update process: the repeat-update path of a part whose setup is already made (one dimension changed, the setup kept).

A first run of a part pays for a new Python process, the build123d import (2.5 to 3 s), one STEP read in inspect_part and a second one in the job.
An update pays for none of them. This process stays loaded (build123d, gmsh, numpy, the compiled engine), rebuilds the geometry in itself
(cad/part.py with the changed cad/params.json, or the STEP file that replaced inputs/part.step) and runs engine.py's `preview` mode in itself.
inspect_part does not run: the engine carries the setup's face ids over to the new geometry, or stops with an error (engine.sync_faces).

Server side (mcp_server.update_part): request(job) returns the reply. Worker side: `python live.py serve`, started by request() on the first
update and ended by itself after IDLE_S without one, so an idle server holds no CAD kernel in memory.
Job:   {"part": part dir, "params": {name: value} or None, "nodes": preview node count or None, "size_mm": element size or None, "viz": bool,
        or {"part", "edit": {"face", "by", "diameter" or "radius"}}: a direct edit of an uploaded part is worked out (stepedit.propose) and nothing is written or solved,
        "drag": true while the user still drags: the solve runs in a side folder (.mcp/live), so the part keeps its last released geometry, and the geometry is not measured,
        "quiet": true when only the numbers are wanted: the surface the page shows stays}
Reply: {"rc": 0, or the engine's exit code (5 refused or invalid, 2 failure), "level": fea/preview/level.json, "error": text, "log": the run's
        log lines, "times": seconds per stage, "mem": peak MB of this process and of ccx, "params": the dimensions solved}; no "geometry" key when the geometry could not be built
Each solved level also leaves its surface in .mcp/live.bin (surface.py)."""
import importlib.machinery, sys, os, json, time, gc, hashlib, subprocess, threading, traceback, types
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import oskit  # first: puts the environment's DLL folders on PATH
import cadload, cadreads, contract, dims, events, flags
STOPPED = "The live result stopped on a fault of Ratchet, not of your part. Change a value to try again, or restart Ratchet."

ROOM_S = 5  # a check that waits lets a live update finish for this long, then the update makes room: a warm one takes 1 to 2 s, a large part with contact minutes
IDLE_S = float(os.environ.get("RATCHET_LIVE_IDLE_S") or 900)  # the worker ends after this long without an update
AHEAD_S = min(300, IDLE_S)  # and one loaded ahead of its use (wake) after this long when nobody opens a part
SHAPE_BYTES, SHAPE_S = 1_000_000, 10  # an uploaded STEP file up to this size (about a second) is read by the worker (shape), for this long at most: a live update waits meanwhile
START_S = 120  # the worker's own start: imports, one STEP write and read, one gmsh session
ENGINE = os.path.join(HERE, "engine.py")
# Node counts of a static solid model while the user changes it: a drag and the first answer of its release, and the refined level after a release. Against a uniform fine
# mesh on six parts whose peak settles, the peak stress is within 8% at QUICK_NODES (2% at the engine's 7,000, at about twice the solve time) and within 5% once refined, whichever of the two it starts from. The refined
# checked peak was up to 27% above the quick one on the test parts, so the page names no range for the quick one (tests/reference/live_levels.json). A peak at a clamped edge has no such limit: it rises with every finer mesh.
QUICK_NODES, FINE_NODES = 3500, 21000


class Refused(Exception):
    """The update cannot be done as asked (exit 5): the words are for the user."""


# ---------------------------------------------------------------- worker side
_ANCHORS = {}  # {part cad folder: the last gmsh-made preview mesh of the part} (engine.meshbody moves it onto the next geometry instead of meshing again)
ANCHORS_KEPT = 3  # parts whose anchor mesh stays; the one opened longest ago goes first
_MESHES = {}  # the last meshes of bodies with a STEP file of their own (the mating parts of a joint), by file, its time and size, and the mesh setup: an unchanged one is not meshed again (engine.meshwith keeps at most 8)
_GEO = {}  # the last geometry() of a part.py part: what it was built from, and its answer; the same sources and the same written files give the same answer without a build
_NO_BREP = set()  # the external meshers (name, version) that took a STEP file where they had refused the BREP file of a drag
BUILD_TRIES = 5  # build(): a params.json that keeps changing while part.py runs is built this often, then the last build counts
LOG_BYTES = 8 << 20  # live.log above this goes to live.log.1 when a worker starts
FULL_GC_EVERY = 16  # replies between full garbage collection passes; the others collect the young generations only
_CODE = [None, None]  # engine.py's mtime and its compiled source


def engine_code():
    m = os.path.getmtime(ENGINE)
    if _CODE[0] != m: _CODE[:] = m, importlib.machinery.SourceFileLoader("engine", ENGINE).get_code("engine")  # from __pycache__ when it is there: compiling costs 0.15 s and leaves 25 MB behind
    return _CODE[1]


def load():
    """Everything an update needs, loaded once: the CAD kernel, the mesher, the engine's modules, and the first-use cost of the STEP writer and reader."""
    import tempfile
    import meshers, solvers
    ext = meshers.external()[0]
    if ext:  # its program loads next to the rest and stays for all updates
        try: meshers.start(ext)
        except meshers.Failed: pass  # the first update asks again and says why
    if sv := solvers.external()[0]: sv.start()
    import numpy, gmsh, scipy.sparse, scipy.sparse.linalg  # noqa: F401  (scipy: the mesh move's first use costs 0.7 s)
    build123d = cadload.kernel()
    import export, viz, connections, cut, facematch, surface, views  # noqa: F401
    engine_code()
    d = tempfile.mkdtemp(prefix="ratchet-live-"); f = os.path.join(d, "w.step")
    try:
        build123d.export_step(build123d.Box(1, 1, 1), f); build123d.import_step(f)
        g = viz.load_step(f, [], ids=False); g.finalize()
    finally:
        import shutil; shutil.rmtree(d, ignore_errors=True)


def file_sha(f): return hashlib.sha1(oskit.read(f)).hexdigest()


def jread(f):
    try: return oskit.load(f)
    except (OSError, ValueError): return None


def jwrite(f, d):
    b = json.dumps(d, indent=2).encode()
    with open(f + ".new", "wb") as h: h.write(b)
    oskit.patient(os.replace, f + ".new", f); oskit.remember(f, b)


def build(cadd, reads=None):
    """What cad/part.py makes of cad/params.json now, and the dimensions it was given. A value changed while it ran is built at once: the newest one counts. reads: a dict that gets the files it was built from (cadreads.py)."""
    src = os.path.join(cadd, "part.py"); cwd = os.getcwd(); os.chdir(cadd)  # part.py reads params.json (and anything else of its own) from cad/
    try:
        for i in range(BUILD_TRIES):
            v = dims.values(os.path.dirname(cadd))
            with cadreads.Reading(cadd) as r: part = cadload.run(src)["part"]
            if dims.values(os.path.dirname(cadd)) == v or i == BUILD_TRIES - 1:  # still changing after BUILD_TRIES builds: this build counts, the next update brings the newer value
                if reads is not None: reads.update(r.files() or {})
                return part, v
    finally: os.chdir(cwd)


def between(pd, params):
    """The STEP file of the part at other dimensions, in a side folder: the engine follows a large change through these (engine.carry_in_steps)."""
    from build123d import export_step
    top = os.path.join(pd, ".mcp", "between"); cadd = os.path.join(top, "cad"); os.makedirs(cadd, exist_ok=True); copy_new(os.path.join(pd, "cad"), cadd, skip=("part.step", "params.json"))
    if edited(pd): copy_new(os.path.join(pd, "inputs"), os.path.join(top, "inputs"))
    jwrite(os.path.join(cadd, "params.json"), {**dims.params(pd), **params}); f = os.path.join(cadd, "part.step"); export_step(build(cadd)[0], f); return f


def copy_new(a, b, skip=()):
    """Copies the files of folder a into b where b's copy is another one (size or time)."""
    import shutil
    if not os.path.isdir(a): return
    os.makedirs(b, exist_ok=True)
    for n in os.listdir(a):
        f, g = os.path.join(a, n), os.path.join(b, n)
        if n in skip or n.endswith((".new", ".tmp", ".new.step")) or not os.path.isfile(f): continue
        s = os.stat(f)
        if not os.path.exists(g) or (os.stat(g).st_size, os.stat(g).st_mtime_ns) != (s.st_size, s.st_mtime_ns): shutil.copy2(f, g)


def edited(pd):
    """True for an uploaded part with direct edits: its cad/part.py reads inputs/part.step."""
    import stepedit
    try: return stepedit.is_edit(open(os.path.join(pd, "cad", "part.py"), encoding="utf-8").read())
    except OSError: return False


def side_folder(pd):
    """The folder a drag is solved in: the part's sources and setup as they are now. The face table and the preview's mesh size stay the drag's own from one
    value to the next, and start again from the part's when the part itself got new ones."""
    import shutil
    d = os.path.join(pd, ".mcp", "live"); own = ("faces.json", "facemap.json"); mk = os.path.join(d, "from.json"); os.makedirs(d, exist_ok=True)
    copy_new(os.path.join(pd, "cad"), os.path.join(d, "cad"), skip=("part.step", "cad.key", *own)); copy_new(os.path.join(pd, "inputs"), os.path.join(d, "inputs"), skip=() if edited(pd) else ("part.step",))
    if not os.path.exists(os.path.join(pd, "cad", "params.json")): jwrite(os.path.join(d, "cad", "params.json"), {})
    for n in ("setup.json", "brief.json"):
        if (s := stat_of(os.path.join(pd, n))) and s != stat_of(os.path.join(d, n)): shutil.copy2(os.path.join(pd, n), os.path.join(d, n))
    was = {n: os.stat(f).st_mtime_ns if os.path.exists(f := os.path.join(pd, *n.split("/"))) else 0 for n in ("cad/faces.json", "cad/facemap.json", "fea/preview/level.json")}
    if jread(mk) != was:
        for n in was:
            f, g = os.path.join(pd, *n.split("/")), os.path.join(d, *n.split("/")); os.makedirs(os.path.dirname(g), exist_ok=True)
            if was[n]: shutil.copyfile(f, g)
            elif os.path.exists(g): os.remove(g)
        jwrite(mk, was)
    lf = os.path.join(d, "log.jsonl")
    if os.path.exists(lf) and os.path.getsize(lf) > 1 << 20: os.remove(lf)
    return d


def quick(pd, job):
    """True for an update that may use the quick mesh: a drag, or a job whose first answer is refined at once, on a static solid model (the only one the engine refines), with no mesh asked for. Not a quiet one: its numbers go into a chart beside the finer ones."""
    su = jread(os.path.join(pd, "setup.json")) or {}
    return bool(job.get("drag") or job.get("refine") is True) and not (job.get("quiet") or job.get("nodes") or job.get("size_mm") or any(os.environ.get(k) for k in ("RATCHET_PREVIEW_NODES", "RATCHET_PREVIEW_MM"))) and su.get("analysis", "static") == "static" and not su.get("shell")


def take_drag(pd, brep=None):
    """The release after a drag: the shape the drag solved last (.mcp/live) is the part's now, so its preview level is the part's too. The engine reads those
    stresses only when the mesh and the job text come out the same (zones.kept), and solves in every other case. True when there is such a level. brep: the
    BREP file of the released shape (geometry), which a drag that wrote no STEP file is compared with."""
    import shutil, solvers, viz, zones
    a, b = os.path.join(pd, ".mcp", "live"), os.path.join(pd, "fea", "preview"); s = os.path.join(a, "fea", "preview"); f = os.path.join(a, "cad", viz.LIVE_BREP)
    try:
        if not os.path.exists(os.path.join(s, zones.STAMP)) or (oskit.read(f) != brep if os.path.exists(f) else viz.step_key(os.path.join(a, "cad", "part.step")) != viz.step_key(os.path.join(pd, "cad", "part.step"))): return False
        zones.forget(b); solvers.clear(b); copy_new(s, b, skip=(zones.STAMP,)); shutil.copy2(os.path.join(s, zones.STAMP), b); return True  # the stamp last: a copy that stops halfway has none
    except OSError: return False


def step_bytes(part):
    """The STEP file of a part, not on the disk yet. The STEP writer numbers the links of an assembly with a count that runs on through this process, so the same shape would be another file (viz.step_key) at every
    rebuild. The count starts at 1 in each file, as in a process that writes one."""
    import io, re
    from build123d import export_step
    f = io.BytesIO(); export_step(part, f); b = f.getvalue(); k = b"NEXT_ASSEMBLY_USAGE_OCCURRENCE('"; n = iter(range(1, b.count(k) + 1))
    return re.sub(rb"(= ?" + re.escape(k) + rb")\d+'", lambda m: m[1] + b"%d'" % next(n), b) if k in b else b


def plain(pd):
    """True when the setup of the folder uses the part as one whole solid. With mating parts, a picked solid, a sheet or split planes the geometry is read again as a STEP file."""
    su = jread(os.path.join(pd, "setup.json")) or {}
    return not any(su.get(k) for k in ("mating_parts", "part_solid", "shell")) and not (su.get("mesh") or {}).get("split_planes")


def brep_bytes(part):
    """The BREP file of a part that is one solid with only planes, cylinders, cones, balls and rings, else None. Such a shape goes through a STEP file unchanged: the same faces in the same order. The
    STEP writer turns some others into another kind of face (an extruded arc into a cylinder), so those are always read from the STEP file."""
    import io, stepedit
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools
    from OCP.TopTools import TopTools_FormatVersion
    s = getattr(part, "wrapped", None)
    if s is None or len(v := stepedit.solids_of(s)) != 1: return None
    f = stepedit.faces_of(s)
    if len(f) != len(stepedit.faces_of(v[0])) or len(stepedit.edges_of(s)) != len(stepedit.edges_of(v[0])): return None  # loose faces or lines beside the solid
    if any(BRepAdaptor_Surface(x, False).GetType().name not in ("GeomAbs_Plane", "GeomAbs_Cylinder", "GeomAbs_Cone", "GeomAbs_Sphere", "GeomAbs_Torus") for x in f): return None
    b = io.BytesIO(); BRepTools.Write_s(s, b, False, False, TopTools_FormatVersion.TopTools_FormatVersion_VERSION_1); return b.getvalue()


def put_back(pj, old):
    """cad/params.json as it was before the update (old: its bytes; b"": there was none), written whole, and known to this process's file cache."""
    if old: oskit.save(pj, old); oskit.remember(pj, old)
    elif os.path.exists(pj): os.remove(pj); oskit.remember(pj, b"")


def geometry(pd, params, measure=True, laps=None, brep=None):
    """cad/part.step and cad/props.json of the part as it stands now, written the way the engine's CAD child writes them (engine.CAD_CHILD: the part
    is exported, and the volume and box are measured on the exported file read back). Returns "rebuilt" or "kept" (the same STEP upload as before), and
    the dimensions it was built from. measure=False, while a drag goes on: the file is not read back, so props.json has no volume, box or mass until the release.
    laps: a dict that gets the seconds of each stage. brep: a dict that gets the shape of a part that is one plain solid (brep_bytes): "data", the bytes of its BREP file.
    With measure=False that file is written instead of the STEP file, and brep gets its name ("file"), "shape" and "step", which writes the STEP file after all."""
    import viz, export
    from build123d import import_step
    laps = {} if laps is None else laps; lap = time.perf_counter()
    def done(k): nonlocal lap; t = time.perf_counter(); laps["geometry." + k] = t - lap; lap = t
    cadd = os.path.join(pd, "cad"); src = os.path.join(cadd, "part.py"); step = os.path.join(cadd, "part.step"); up = os.path.join(pd, "inputs", "part.step")
    pj, kf = os.path.join(cadd, "params.json"), os.path.join(cadd, "cad.key"); quick_f = os.path.join(cadd, viz.LIVE_BREP)
    try: stub = open(src, encoding="utf-8").read() == contract.STEP_STUB
    except OSError: stub = None  # no cad/part.py: the part is its cad/part.step
    if stub is None and not os.path.exists(step): raise Refused("this part has no geometry yet: upload a STEP file and call inspect_part first")
    key, old_params, t0, vals, reads, recon = None, None, time.time(), {}, {}, None
    if stub is None or stub:
        if params: raise Refused("this part is a STEP file, so it has no parameters to change: upload the changed STEP file to the same part (create_upload with its part_id), then call update_part without params")
        if stub is None: return "kept", {}
        if not os.path.exists(up): raise Refused("no STEP file uploaded for this part")
        key = {"src": file_sha(up)}
        if os.path.exists(step) and os.path.exists(os.path.join(cadd, "props.json")) and jread(kf) == {**key, "step": viz.step_key(step)}: return "kept", {}
        try: part = import_step(up)
        except Exception as ex: raise Refused(f"the uploaded STEP file could not be read as a solid ({type(ex).__name__}: {ex}); the last good geometry is kept")
    else:
        if params:
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in params.values()): raise Refused("params must be numbers by name, e.g. {\"t\": 6.0}")
            old_params = open(pj, "rb").read() if os.path.exists(pj) else b""
            cur = jread(pj) or {}
            jwrite(pj, {**cur, **params})
        sig = geo_sig(pd, src, pj, (bool(measure), brep is not None))
        if _GEO.get("sig") == sig and {f: stat_of(f) for f in _GEO["files"]} == _GEO["files"]:  # built from the same sources, and the files it wrote are still those
            done("kept"); (brep if brep is not None else {}).update(_GEO["brep"]); return _GEO["out"]
        _GEO.clear()
        try:
            recon = cadreads.recon_reads(cadd); part, vals = build(cadd, reads); n, was = len(part.solids()), (jread(os.path.join(cadd, "props.json")) or {}).get("solids")
            if params and was and n > was: raise ValueError(f"the part falls into {n} pieces")
        except BaseException as ex:  # a part.py may call sys.exit; the parameters go back, so the folder still describes the last good cad/part.step
            if old_params is not None: put_back(pj, old_params)
            if isinstance(ex, export.Bad): raise Refused(str(ex))
            raise Refused("cad/part.py failed with these parameters (the last good geometry and parameters are kept): " + " | ".join(traceback.format_exception_only(type(ex), ex)).strip()[-600:])
    done("build"); n = len(part.solids())
    try: data = brep_bytes(part) if brep is not None and stub is False else None  # before the STEP writer and the measuring touch the shape
    except Exception: data = None  # the STEP writer says what is wrong with the shape
    if data is not None: brep["data"] = data
    if data is not None and not measure:
        def as_step(): oskit.write(step, step_bytes(part)); return step
        if os.path.exists(step): os.remove(step)  # of the value before
        oskit.write(quick_f, data); brep.update(file=quick_f, shape=part.wrapped, step=as_step); jwrite(os.path.join(cadd, "props.json"), {"solids": n, "volume_mm3": None, "bbox": None}); done("write_brep")
        if os.path.exists(kf): os.remove(kf)
        remembered(pd, src, pj, sig, reads, (quick_f, os.path.join(cadd, "props.json"), kf, os.path.join(pd, "recon.json")), vals, brep)
        return "rebuilt", vals
    tmp = os.path.join(cadd, "part.new.step")
    try:
        oskit.write(tmp, text := step_bytes(part)); done("write_step"); props = {"solids": n, "volume_mm3": None, "bbox": None}
        if measure: q = import_step(tmp); b = q.bounding_box(); props = {"solids": len(q.solids()), "volume_mm3": export.volume_of(q), "bbox": [[b.min.X, b.min.Y, b.min.Z], [b.max.X, b.max.Y, b.max.Z]]}
    except Exception as ex:
        if os.path.exists(tmp): os.remove(tmp)
        if old_params is not None: put_back(pj, old_params)
        raise Refused(f"the geometry could not be exported ({type(ex).__name__}: {ex}); the last good geometry is kept")
    with oskit.cad_lock(pd): oskit.patient(os.replace, tmp, step); oskit.remember(step, text); jwrite(os.path.join(cadd, "props.json"), props)
    if side(pd) and os.path.exists(quick_f): os.remove(quick_f)  # of the value before
    done("measure")
    rj = os.path.join(pd, "recon.json")  # a recon part.py rewrites recon.json with its in-memory volume; it takes the written STEP's volume, as in engine.CAD_CHILD
    try:
        if measure and os.path.getmtime(rj) >= t0 - 0.5:
            with open(rj, encoding="utf-8") as f: R = json.load(f)
            v0 = R.get("volume_mm3")
            if v0 and props["volume_mm3"] > 0:
                k = props["volume_mm3"] / v0; R.update(volume_mm3=props["volume_mm3"], **{n: R[n] * k for n in ("volume_fraction", "mass_kg") if isinstance(R.get(n), (int, float))})
                with open(rj, "w", encoding="utf-8") as f: json.dump(R, f, indent=1)
    except (OSError, ValueError): pass
    try:
        if key is None and measure: key = cadreads.recon_key(cadd, recon) or ({"reads": reads, "app": contract.version()} if reads else None)
        if key is not None:
            with oskit.cad_lock(pd): jwrite(kf, {**key, "step": viz.step_key(step)})  # a later engine run of this part does not read the same upload or run the same script again (engine.cad_current)
        elif os.path.exists(kf): os.remove(kf)
    except OSError: pass
    if stub is False: remembered(pd, src, pj, sig, reads, (step, os.path.join(cadd, "props.json"), kf, os.path.join(pd, "recon.json")), vals, brep)
    return "rebuilt", vals


def side(pd): return os.path.basename(os.path.dirname(pd)) == ".mcp"  # a side folder of a part, whose files are this process's own


def remembered(pd, src, pj, sig, reads, wrote, vals, brep):
    """Keeps the answer of a build for the next geometry() of the same sources (_GEO)."""
    if not reads: return  # part.py says which files it read (cadreads): only then is the build known by its sources
    cadd = os.path.dirname(src)
    files = {os.path.normcase(os.path.abspath(f if os.path.isabs(f) else os.path.join(cadd, f))) for f in reads} - {os.path.normcase(os.path.abspath(pj))}  # params.json is known by its bytes
    _GEO.update(sig=geo_sig(pd, src, pj, sig[3]), files={f: stat_of(f) for f in sorted(files | set(wrote))}, out=("rebuilt", vals), brep=dict(brep or {}))


def stat_of(f):
    try: s = os.stat(f); return s.st_mtime_ns, s.st_size
    except OSError: return None


def geo_sig(pd, src, pj, measure):
    try: pb = open(pj, "rb").read()
    except OSError: pb = None
    return os.path.abspath(pd), stat_of(src), pb, measure



def run_engine(pd, mode, warm):
    """engine.py's main() for `pd` inside this process: its module code runs in a fresh namespace each time, so no state of one run reaches the next.
    Returns (exit code, the namespace)."""
    argv = sys.argv; sys.argv = [ENGINE, pd, mode]; m = sys.modules["engine_live"] = types.ModuleType("engine_live"); ns = m.__dict__; ns.update(__file__=ENGINE, WARM={"lib": True, "cad": True, **warm}); rc = 0  # a module of its own: the heat code gets the engine as sys.modules[__name__]
    try:
        exec(engine_code(), ns); ns["main"]()
    except SystemExit as ex: rc = ex.code if isinstance(ex.code, int) else 0 if ex.code is None else 2
    except BaseException:
        rc = 2; msg = "ERROR: " + ns.get("FAULT", "The run stopped."); note = "unexpected failure: " + " | ".join(traceback.format_exc().strip().splitlines()[-4:])
        try: ns["log"]("engine", note); ns["log"]("engine", msg)
        except Exception: print(note, flush=True)
    finally:
        sys.argv = argv
        try: ns["write_times"](mode)
        except Exception: pass
        sys.modules.pop("engine_live", None)
    return rc, ns


def anchors(key):
    """_ANCHORS with room for the part `key`: the anchor meshes of parts opened longer ago go, so that at most ANCHORS_KEPT stay."""
    if key in _ANCHORS: _ANCHORS[key] = _ANCHORS.pop(key)  # the newest last
    while len(_ANCHORS) >= ANCHORS_KEPT and any(k != key for k in _ANCHORS): _ANCHORS.pop(next(k for k in _ANCHORS if k != key))
    return _ANCHORS


def take_queue():
    """The engine queue, as engine.queue() takes it: one engine run at a time on this computer. The open file is the lock."""
    lk = oskit.lock_path(); f = oskit.open_lock(lk); oskit.lock(f)
    try:
        with open(lk + ".run", "w", encoding="utf-8") as h: h.write(str(time.time()))
    except OSError: pass
    return f


def peak_mb():
    try:
        import psutil; m = psutil.Process().memory_info()
        return round(getattr(m, "peak_wset", m.rss) / 2 ** 20, 1)
    except Exception: return None


def dragged(pd):
    with events.locked(pd): return events.dragging(pd)


def update(job, send):
    import areas, meshers, solvers, surface, views, viz, zones, numpy as np
    t0 = time.perf_counter(); tm, laps = {}, {}; pd = part = os.path.abspath(job["part"]); drag = bool(job.get("drag")); surf = {}
    if drag: pd = os.path.join(part, ".mcp", "live")
    ll = []  # this update's log lines (engine.log)
    lock = take_queue(); tm["queue_s"] = time.perf_counter() - t0; os.environ["ENGINE_LOCK_HELD"] = "1"; send(("turn", None))
    try:
        t = time.perf_counter()
        at_event = events.last_id(part); sure = drag or bool(job.get("params")) or events.stands(part)  # sure: the shape read below is the one of that event
        if drag: side_folder(part)
        few = quick(part, job); step = os.path.join(part, "cad", "part.step"); was = viz.step_key(step) if few and not drag and os.path.exists(step) else None
        ext = meshers.external()[0]; brep = {} if few and plain(pd) and (ext is None or (ext.name, ext.version) not in _NO_BREP) else None
        try: geo, vals = geometry(pd, job.get("params") or None, measure=not drag or bool(job.get("quiet")) or not os.path.exists(os.path.join(pd, "fea", "preview", "level.json")), laps=laps, brep=brep)  # the first preview of a part takes its mesh size from the volume
        except (Refused, dims.DimsError) as ex: return {"rc": 5, "error": str(ex), "level": None, "log": [], "times": tm}
        tm["geometry_s"] = time.perf_counter() - t; sure = sure and (drag or bool(job.get("params")) or events.stands(part) and not any(map(events._shape, (x for x in events.lines(part, at_event) if x.get("status") == "done"))))
        brep = brep or {}; own = few and not drag and take_drag(part, brep.get("data")); same = few and not drag and (own or viz.step_key(step) == was and os.path.exists(os.path.join(part, "fea", "preview", zones.STAMP))); ext = solvers.external()[0]
        def solved(tag, v, p): t_ = time.perf_counter(); surf[tag] = (v, p, v["setup"].get("analysis", "static") == "static" and surface.of_level(v["mesh"], v["surf"], p["ids"], p["S"], p["excluded"])); tm["surface_s"] = tm.get("surface_s", 0) + time.perf_counter() - t_
        def leave(lv):  # the level's surface with its numbers, for the page
            t_ = time.perf_counter(); tag = "refined" if lv.get("refined") else "preview"
            if tag not in surf or job.get("quiet"): return
            v, p, st = surf.pop(tag); su = v["setup"]; s_ = time.perf_counter() - t0 - tm["queue_s"]; f = os.path.join(part, ".mcp", "live.bin")
            head = {"level": "refined" if lv.get("refined") else "live", "drag": drag, "event": at_event, "params": vals, "at": time.time(), "analysis": su.get("analysis", "static"), "flags": flags.of(lv), "held": flags.held(lv), "areas": areas.of(pd, jread(os.path.join(pd, "setup.json")) or {}), "density_t_mm3": (su.get("material") or {}).get("density_t_mm3"), **{k: lv.get(k) for k in ("nodes", "elements", "mass_kg")}, **({"made_by": by} if (by := solvers.made_by(lv)) else {}), **flags.numbers(lv, "probes", "sf"), **({"coarse": True} if lv.get("too_coarse") else {}), **({"stiff": True} if lv.get("too_stiff") else {}), **{k: v for k, v in flags.numbers(lv, "steps", "stress_steps", "parts", "buckle", "fatigue", "temperature", "pulled").items() if v}}; bad = flags.void(lv)  # numbers that mean nothing are not sent at all
            if tag == "preview": views.took(part, su, s_)
            head.update(views.update(part)); head.update({"judged_MPa": lv["stress"]} if not bad and lv.get("stress") and lv.get("sf") else {})  # the stress its safety factor stands on: the drawing shows the skin only
            if st:
                P, S, T, F, topo, top = st; more = {}
                if "fatigue" in p: i_, n_ = p["fatigue"]; q_ = v["mesh"][0][surface.structure(*v["mesh"], v["surf"])[0]]; more["fatigue_n"] = np.minimum(n_, 10)[np.minimum(np.searchsorted(i_, q_), len(i_) - 1)]
                surface.write(f, {**head, "topology": topo, "max_MPa": None if bad else top}, P, S, T, F, **more)
                if not drag and not bad:
                    try: import cut; cut.keep(part, head["at"], v, p)
                    except Exception as e: print("section cut not kept:", repr(e), file=sys.stderr)   # the answer itself is good
            else:
                mesh, V, shown = views.level(v, lv); surface.write(f, {**head, "max_MPa": None if bad else max((x["ranges"]["stress"][1] for x in V if x["ranges"].get("stress")), default=None), "series": [] if bad else views.series({"levels": {"fine": lv}}, su, [{"label": x["label"], **views.what(x["label"])} for x in V])}, mesh, V, shown, pack=views.block)
            tm["surface_s"] = tm.get("surface_s", 0) + time.perf_counter() - t_
        def first(lv):  # the numbers leave before the drawing is written; a refined level (job "refine") follows as a second message, its level marked "refined"
            k = "refined_result_s" if lv.get("refined") else "first_result_s"; leave(lv); tm[k] = time.perf_counter() - t0; send(("level", {"level": lv, "t_s": round(tm[k], 4)}))
        t = time.perf_counter()
        # without a cad/part.py nothing here wrote cad/props.json, so the engine itself checks that it still fits cad/part.step
        rc, ns = run_engine(pd, "preview", {"cad": os.path.exists(os.path.join(pd, "cad", "part.py")), "nodes": QUICK_NODES if few else job.get("nodes"), "size_mm": job.get("size_mm"), "on_level": first, "viz": job.get("viz", True), "refine": lambda: not dragged(part) and (FINE_NODES if few and not drag else job.get("refine")), "anchors": anchors(os.path.join(part, "cad")), "meshes": _MESHES, "anchor_key": os.path.join(part, "cad"), "params": vals, "same": same, "beside": not drag and not job.get("quiet"), "kept": f"solver {ext.name} {ext.version}" if ext else "solver ccx", "between": lambda p: between(pd, p), "on_surface": solved, "said": ll, "no_brep": _NO_BREP, **({"cache": False} if drag else {}),
            **({"cad_file": brep["file"], "shape": brep["shape"], "as_step": brep["step"]} if brep.get("file") else {}), **({"drag_cad": f_, "drag_key": viz.step_key(f_)} if own and os.path.exists(f_ := os.path.join(part, ".mcp", "live", "cad", viz.LIVE_BREP)) else {})})
        tm["engine_s"] = time.perf_counter() - t; tm["total_s"] = time.perf_counter() - t0
        ccx = (ns.get("PEAK") or [0])[0]
        if rc == 0 and not drag and sure: views.keep_live(part, at_event)
        return {"rc": rc, "geometry": geo, "params": vals, "event": at_event, "sure": sure, "level": jread(os.path.join(pd, "fea", "preview", "level.json")) if rc == 0 else None, "refined": jread(os.path.join(pd, "fea", "refined", "level.json")) if rc == 0 and os.path.exists(os.path.join(pd, "fea", "refined", "level.json")) else None, "error": None if rc == 0 else (ll[-1] if ll else STOPPED), "log": ll,
                "times": {**{k: round(v, 4) for k, v in tm.items()}, "stages": {k: round(v, 4) for k, v in {**laps, **(ns.get("TIMES") or {})}.items()}}, "mem": {"worker_peak_mb": peak_mb(), "ccx_peak_mb": round(ccx / 2 ** 20, 1) if ccx else None}}
    finally:
        os.environ.pop("ENGINE_LOCK_HELD", None); lock.close()


def edit(job):
    """A direct edit of an uploaded part, worked out in this process: {"rc": 0, "edit": stepedit.propose's answer} or {"rc": 5, "error": the sentence}."""
    import stepedit, export
    try: return {"rc": 0, "edit": stepedit.propose(os.path.abspath(job["part"]), **job["edit"])}
    except (export.Bad, dims.DimsError) as ex: return {"rc": 5, "error": str(ex)}


def shaped(pd):
    """The shape of a part whose STEP file was just uploaded: {"rc": 0} once cad/part.step, props.json and cad.key are written, {"rc": 5} when the file cannot be used."""
    try: geometry(pd, None); return {"rc": 0}
    except Refused as ex: return {"rc": 5, "error": str(ex)}


def serve():
    import meshers
    from multiprocessing.connection import Client
    c = Client(("127.0.0.1", int(os.environ["RATCHET_LIVE_PORT"])), authkey=bytes.fromhex(os.environ["RATCHET_LIVE_KEY"]))
    try:
        load(); c.send(("ready", {"mesher": meshers.lend() if meshers.external()[0] else None}))
        idle, t, n = AHEAD_S if os.environ.get("RATCHET_LIVE_AHEAD") else IDLE_S, time.monotonic(), 0
        while True:
            if not c.poll(0.25):
                if (ago := meshers.lent_ago()) < 1: idle, t = IDLE_S, time.monotonic()  # a check uses this worker's mesher
                if ago and (time.monotonic() - t > idle or oskit.room_asked()): break
                continue
            try: job = c.recv()
            except (EOFError, OSError): break
            idle, t = IDLE_S, time.monotonic()
            if "open" in job: continue  # a part was opened: this worker is needed soon
            gc.disable()  # no garbage collection pass while an update runs (a full pass over the kept anchor mesh costs tens of ms): it runs after the reply
            try: r = shaped(job["shape"]) if "shape" in job else edit(job) if "edit" in job else update(job, c.send)
            except BaseException: traceback.print_exc(); r = {"rc": 2, "error": STOPPED, "level": None, "log": [], "times": {}}
            c.send(("done", r)); gc.enable(); n += 1; gc.collect(2 if n % FULL_GC_EVERY == 0 else 1); t = time.monotonic()  # a full pass over the anchor mesh only now and then
    except (EOFError, OSError): pass  # the server is gone
    finally:  # os._exit: no interpreter teardown (it can hang on the solver's threads); what is open is closed here
        try: c.close()
        except OSError: pass
        for f in (sys.stdout, sys.stderr):
            try: f.flush()
            except (OSError, ValueError): pass
        os._exit(0)


# ---------------------------------------------------------------- server side
_W = {"p": None, "c": None, "part": None, "mesher": None, "early": False}  # early: wake() may start it
HALT = set()  # the part dirs whose update the user stopped (studio.halt): request() ends it within half a second
_LOCK = threading.Lock()  # one update at a time: the worker serves one, and the engine queue allows one


def serving():
    """The part dir the worker is updating now, or None."""
    return _W["part"]


def stop():
    """Ends the worker and whatever it started (its ccx). The next request starts a new one."""
    p, c = _W["p"], _W["c"]; _W.update(p=None, c=None, mesher=None)
    if c is not None:
        try: c.close()
        except OSError: pass
    if p is not None and p.poll() is None: oskit.kill_tree(p.pid)


def _worker(ahead=False):
    if _W["p"] is not None and _W["p"].poll() is None and _W["c"] is not None: return _W["c"]
    stop()
    from multiprocessing.connection import Listener
    key = os.urandom(16); ls = Listener(("127.0.0.1", 0), authkey=key); box = []
    env = dict(os.environ, RATCHET_LIVE_PORT=str(ls.address[1]), RATCHET_LIVE_KEY=key.hex(), PYTHONUNBUFFERED="1"); env.pop("ENGINE_LOCK_HELD", None); env.pop("RATCHET_MESHER", None)
    if ahead: env["RATCHET_LIVE_AHEAD"] = "1"
    home = contract.data_home(); home.mkdir(parents=True, exist_ok=True); lg = home / "live.log"
    try:
        if lg.stat().st_size > LOG_BYTES: os.replace(lg, home / "live.log.1")  # the last one is kept, older ones go
    except OSError: pass
    with open(lg, "ab") as out:
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "serve"], env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, cwd=HERE, **oskit.new_group(first=True))
    def accept():
        try: box.append(ls.accept())
        except Exception: pass
    th = threading.Thread(target=accept, daemon=True); th.start(); t_end = time.time() + START_S
    while th.is_alive() and p.poll() is None and time.time() < t_end: th.join(0.05)
    ls.close()
    try:
        if not box or not box[0].poll(max(0.0, t_end - time.time())): raise EOFError
        kind, d = box[0].recv()
    except (EOFError, OSError):
        for c in box:
            try: c.close()
            except OSError: pass
        oskit.kill_tree(p.pid); raise RuntimeError("The live result could not start. Restart Ratchet; if it stays so, please report it with the log.")  # what it printed is in live.log
    _W.update(p=p, c=box[0], mesher=d.get("mesher"))
    return box[0]


def wake(part=False):
    """Starts the worker in the background when none runs and memory is free, so that it is loaded by the time somebody opens a part or changes a dimension. part: one is open now,
    so a worker that waits already stays its whole time. The app's server alone asks for it."""
    def go():
        if not _LOCK.acquire(blocking=part): return  # an update, or another wake(), starts it
        try:
            if (p := _W["p"]) is None or p.poll() is not None:
                if oskit.roomy(): _worker(ahead=not part)
            elif part: _W["c"].send({"open": True})
        except (RuntimeError, OSError): pass  # the first update tries again and says why
        finally: _LOCK.release()
    if _W["early"]: threading.Thread(target=go, daemon=True).start()


def lent():
    """The environment of a job started by this server: with a warm worker the check uses the worker's mesher (meshers.lend) and knows whom it can ask for memory (oskit.free_up); the page's own checks have their pictures' process loaded (picwait.soon)."""
    p, at = _W["p"], _W["mesher"]; env = {**os.environ, "RATCHET_LOOK": "1"} if _W["early"] else dict(os.environ)
    if p is not None and p.poll() is None: env.update({"RATCHET_LIVE": json.dumps(oskit.process(p.pid))}, **({"RATCHET_MESHER": at} if at else {}))
    return env


def request(job, on_level=None, timeout=600):
    """Runs one update in the worker (started when needed) and returns its reply; on_level(level, seconds) is called when the first numbers are out, and once more with the refined level (level["refined"]) when the job asked for one ("refine": true, or a node budget).
    The reply carries "worker_start_s" when this call had to start the worker, and "room_for" (the part folder of the check) when the update was ended because a check waited for the engine (oskit.wanted)."""
    with _LOCK:
        for again in (True, False):
            t = time.perf_counter(); fresh = _W["p"] is None or _W["p"].poll() is not None
            try: c = _worker()
            except RuntimeError as ex: return {"rc": 2, "error": str(ex), "level": None, "log": [], "times": {}}
            start_s = round(time.perf_counter() - t, 3) if fresh else None; got = False; turn = None; _W["part"] = os.path.abspath(job["part"])
            try:
                c.send(job); t_end = time.time() + timeout
                while True:
                    if _W["part"] in HALT: stop(); return {"rc": 2, "error": "Stopped.", "halted": True, "level": None, "log": [], "times": {}}
                    if not c.poll(max(0.0, min(0.5, t_end - time.time()))):
                        if turn and time.monotonic() - turn > ROOM_S and (w := oskit.wanted()) and w[0] > ROOM_S:
                            stop(); return {"rc": 2, "error": "A check needed the solver, so this quick result was not finished.", "room_for": w[1], "level": None, "log": [], "times": {}}
                        if time.time() < t_end: continue
                        stop(); return {"rc": 2, "error": f"The live result took longer than {timeout:g} s and was stopped. Set a larger element size, or run the check.", "late": True, "level": None, "log": [], "times": {}}
                    kind, d = c.recv(); got = True
                    if kind == "turn": turn = time.monotonic()
                    if kind == "level":
                        if on_level: on_level(d["level"], d["t_s"])
                    elif kind == "done":
                        if start_s is not None: d["worker_start_s"] = start_s
                        return d
            except (EOFError, OSError):
                stop()
                if again and not got and not fresh: continue  # the worker ended itself (idle) as this update was sent: once more on a new one
                return {"rc": 2, "error": STOPPED, "level": None, "log": [], "times": {}}
            finally: _W["part"] = None


def shape(pd):
    """The CAD step of a small uploaded STEP file in the worker, which has the CAD kernel loaded (loading it takes a process of its own a second): True when the shape is written, so the engine run
    after it finds it current. False for anything else, and the engine does the step itself and says what is wrong: another kind of part, a large file (a live update would wait behind it), no worker that is loaded and free, or a file it cannot use."""
    pd = os.path.abspath(pd)
    try:
        with open(os.path.join(pd, "cad", "part.py"), encoding="utf-8") as f: stub = f.read() == contract.STEP_STUB
        if not stub or os.path.getsize(os.path.join(pd, "inputs", "part.step")) > SHAPE_BYTES: return False
    except (OSError, ValueError): return False
    if not _LOCK.acquire(blocking=False): return False  # it loads, or an update runs in it
    try:
        p, c = _W["p"], _W["c"]
        if p is None or c is None or p.poll() is not None: return False
        try:
            c.send({"shape": pd})
            if c.poll(SHAPE_S): return c.recv()[1]["rc"] == 0
        except (EOFError, OSError): pass
        stop()  # it died of the file or takes too long; what it had not finished goes
        try: os.remove(os.path.join(pd, "cad", "part.new.step"))
        except OSError: pass
    finally: _LOCK.release()
    wake(True); return False


def lowest(lv, pd):
    """A level's safety factor: in an assembly that of the body nearest to what it needs (contract.lowest)."""
    return contract.lowest(lv.get("parts"), lv.get("sf"), ((jread(os.path.join(str(pd), "setup.json")) or {}).get("criteria") or {}).get("sf_required"))


def said(lv, pd):
    """What the history keeps of a level: its numbers, or why it has none that count."""
    bad = flags.void(lv); more = [p["mass_kg"] for n, p in (lv.get("parts") or {}).items() if n != "PART" and p.get("mass_kg")]  # the other bodies: the step names the mass of the whole
    return {"void": flags.words(bad)} if bad else {"probes": lv.get("probes"), "mass_kg": lv["mass_kg"] + sum(more) if more and lv.get("mass_kg") else lv.get("mass_kg"), **lowest(lv, pd)}


def asked(e):
    """The parameters change `e` asked for, or None."""
    a = e.get("after") if isinstance(e, dict) else None
    return a.get("params") if isinstance(a, dict) else None


def run_change(pd, e, on_level=None, last=True, **job):
    """Updates the part after change `e` (events.change; None: as it stands) and logs what came of it: the numbers, or why there are none. Dimensions
    the geometry could not be built with go back (events.failed). last=False: a fault (rc 2) is not logged, the caller asks again. Returns the worker's reply."""
    r = request({"part": str(pd), "viz": False, **job}, on_level); lv = r.get("refined") or r.get("level") or {}
    # changed again before the worker read the part: the numbers belong to the later change, whose own update may have been the quick one only (the AI's)
    L = events.lines(pd)
    if e and r["rc"] == 0 and not r.get("sure", True): events.result(pd, e["id"], {"ok": None, "overtaken": True})  # a new shape was being written: its own event brings its numbers
    elif e and r["rc"] == 0 and any(x["id"] > e["id"] and x["id"] <= r["event"] and x.get("status") == "done" and (x["before"] or x["after"]) for x in L if "of" not in x):
        events.result(pd, e["id"], {"ok": None, "overtaken": True}); st = events._stacks(L)[1]
        if r.get("refined") and st and st == events._stacks([x for x in L if x["id"] <= r["event"]])[1]: events.result(pd, st[-1], {"ok": True, "level": "refined", **said(lv, pd)})
    elif e and r["rc"] == 0: events.result(pd, e["id"], {"ok": True, "level": "refined" if r.get("refined") else "live", **said(lv, pd)})
    elif e and r["rc"] == 5 and "geometry" not in r: events.failed(pd, e, dims.trouble(pd, asked(e), r["error"]))
    elif e and r.get("halted"): events.result(pd, e["id"], {"ok": None, "overtaken": True})
    elif e and (last or r["rc"] == 5 or r.get("late")): events.result(pd, e["id"], {"ok": False, "error": dims.trouble(pd, asked(e), r["error"])})
    return r


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]: serve()
