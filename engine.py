"""Deterministic engine: cad/part.py + setup.json -> CAD, mesh, two-level CalculiX static, probes, convergence, checks, SF, results.json, report.md.
Usage: python engine.py <part_dir> [full|faces|mesh|preview|coarse|check|shape <step> <out.json>]   Exit: 0 pass, 1 check/SF/convergence failed, 2 tool failure, 5 invalid setup.json or part.py missing."""
import sys, os, re, glob, importlib, json, subprocess, datetime, time, math, traceback, hashlib, threading, tempfile, shutil, ast, queue as queue_mod
def _crash(et, ev, tb):  # an exception nobody caught (import time, main thread, worker thread) is a tool failure: exit 2 (a failure on our side), never Python's default 1 (= solved, a check failed)
    try: traceback.print_exception(et, ev, tb); sys.stdout.flush(); sys.stderr.flush()
    finally: os._exit(2)
if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr): _s.reconfigure(encoding="utf-8", errors="replace")  # region, load and material names reach a redirected stdout: UTF-8 whatever the Windows code page (the console and job_status read it as UTF-8)
    sys.excepthook = _crash
    threading.excepthook = lambda a: None if a.exc_type is SystemExit else _crash(a.exc_type, a.exc_value, a.exc_traceback)
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
import oskit  # first: puts the environment's DLL folders on PATH, or numpy's BLAS/LAPACK dies (oskit.fix_dll_path)
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import estimate, flags, joints as joints_, margin as margin_, split as split_
import arrays, combine, connections, mymaterials, nonlinear, prebuckle, rawout, viz, solvers, meshers, strength, supports, thermal, trust, vibration, zones
import areas, cadreads, contract, assembly, dims, edges, record, slip
from record import rlabel
from contract import QUEUE_WAIT_MSG, QUEUE_TURN_MSG, RUN_LIMIT_S, RunLimitHit, ccx_exe, splice_report, LOAD_KEYS, LOAD_COMMON, BC_KEYS, WARN_ONLY
from solvers import ccx_errors, ccx_untied

P = sys.argv[1].rstrip("/\\")
WARM = globals().get("WARM") or {}  # set by live.py when it runs this file inside its warm update process: {"cad": True} = cad/part.step and props.json are already written, "size_mm"/"nodes" = the preview mesh, "same": True = this shape has a preview level whose mesh is kept, "kept": the solver's name = the stresses stored for this very job text, mesh and solver are read again, "cad_file": a drag's shape as a BREP file instead of cad/part.step, "shape": the same shape in memory, "as_step": writes its STEP file, "no_brep": the meshers that need one, "drag_cad", "drag_key": the BREP file the released drag was meshed from and its key
AX = {"x": 0, "y": 1, "z": 2}
from connections import FACES, OPP, MID  # C3D10 face k = 1..4 by corner nodes, the corner opposite to each, and gmsh's tet10 midside column per corner edge (before the C3D10 swap)

def _build_dn_flat():  # precomputed tet10 shape-function derivatives at all 15 Jacobian sample points: (10, 45)
    a, b = 0.5854101966, 0.1381966011  # the 4 integration points CalculiX uses for C3D10, plus corners, edge midpoints and centroid
    pts = [np.eye(4)[i] for i in range(4)] + [(np.eye(4)[i] + np.eye(4)[j]) / 2 for i, j in MID] + [np.full(4, .25)] + [np.roll([a, b, b, b], i) for i in range(4)]
    dL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)  # dL_i / d(xi, eta, zeta)
    out = np.zeros((len(pts), 10, 3))
    for pi, L in enumerate(pts):
        for i in range(4): out[pi, i] = (4 * L[i] - 1) * dL[i]
        for (i, j), k in MID.items(): out[pi, k] = 4 * (L[j] * dL[i] + L[i] * dL[j])
    return out.transpose(1, 0, 2).reshape(10, -1).copy(), len(pts)

_DN_FLAT, _N_JPTS = _build_dn_flat()

from arrays import det3 as _det3

def inverted(P):  # P: (elements, 10, 3) in gmsh tet10 order -> bool per element: nonpositive or degenerate Jacobian anywhere it is sampled (CalculiX C3D10 requires strictly positive det(J))
    bad, curved = np.zeros(len(P), bool), np.zeros(len(P), bool); (i, j), k = np.array(list(MID)).T, list(MID.values()); top = [list(MID).index((0, n)) for n in (1, 2, 3)]
    for at in range(0, len(P), 4096):  # small enough to stay in the cache, each coordinate in one row
        Q = np.ascontiguousarray(P[at:at + 4096].transpose(1, 2, 0)); E = Q[j] - Q[i]; l2 = (E * E).sum(1); a, b, c = E[top]; h = l2.max(0)
        vol6 = (a[1] * b[2] - a[2] * b[1]) * c[0] + (a[2] * b[0] - a[0] * b[2]) * c[1] + (a[0] * b[1] - a[1] * b[0]) * c[2]
        bad[at:at + 4096] = vol6 <= 1e-6 * h * np.sqrt(h)  # catches negative-volume, zero-volume, and coplanar sliver tets (%.9g rounding in .inp flips slivers nonpositive)
        # A straight-sided tet10 has constant Jacobian (= vol6) everywhere; only curved elements (midside off straight edge) can invert internally
        d = Q[k] - 0.5 * (Q[i] + Q[j]); curved[at:at + 4096] = ((d * d).sum(1) > 1e-18 * l2).any(0)
    ci = np.nonzero(curved & ~bad)[0]
    if len(ci):
        Pc = np.ascontiguousarray(P[ci].transpose(0, 2, 1))
        J = (Pc.reshape(-1, 10) @ _DN_FLAT).reshape(len(ci), 3, _N_JPTS, 3).transpose(0, 2, 1, 3)  # one product, not one per element: thousands of small ones wake the BLAS threads each time, which took minutes on a busy computer
        bad[ci] = (_det3(J) <= 0).any(axis=1)
    return bad
KINDS = {"plane", "cylinder", "ellipse", "point", "box", "faces", "and", "or", "not"}
COMPS = {"U": ("ux", "uy", "uz", "umag"), "S": ("sxx", "syy", "szz", "sxy", "syz", "szx", "mises", "s1", "s3")}
REDUCE = ("mean", "max", "min", "maxabs", "value")
BS = 1e-3  # buckle step load scale: ccx 2.20 silently drops buckling factors below 1, so the step carries loads x BS and the factors are scaled back
def path(*a): return os.path.join(P, *a)
BAD_NAME = re.compile(r"[\x00-\x1f\x7f,/\\=]")  # what can inject: a control character (newline, CR, tab, NUL) adds deck lines, a comma splits a keyword line, = starts a parameter, / and \ leave a folder
def name_ok(n): return isinstance(n, str) and bool(n.strip()) and len(n) <= 80 and not BAD_NAME.search(n)  # spaces, parentheses and the like are fine: names go to the deck as written and CalculiX drops blanks and upper-cases them itself
def name_clash(S):  # CalculiX reads 'Fixed Support', 'FixedSupport' and 'fixed support' as one name: two names of one kind that are equal after removing blanks and upper-casing would merge their sets, materials or connections
    mps = [x.get("name") for x in S.get("mating_parts") or [] if isinstance(x, dict)]
    kinds = {"region": list(S.get("regions") or {}), "body": ["PART"] + mps, "connection": [x.get("name") for x in S.get("connections") or [] if isinstance(x, dict)], "bc": [x.get("name") for x in S.get("bcs") or [] if isinstance(x, dict)],
             "load": [x.get("name") for x in S.get("loads") or [] if isinstance(x, dict)] + [l.get("name") for s_ in [S.get("preload"), *(S.get("steps") or [])] if isinstance(s_, dict) for l in s_.get("loads") or [] if isinstance(l, dict)]}
    out = []
    for k, ns in kinds.items():
        seen = {}
        for n in dict.fromkeys(n for n in ns if isinstance(n, str) and n.strip()): seen.setdefault("".join(n.split()).upper(), []).append(n)
        out += [f"{k} names {' and '.join(map(repr, g))} are the same name to CalculiX (blanks and case are ignored): rename one" for g in seen.values() if len(g) > 1]
    return out
def safe_rel(p):  # a setup file path (mating part step) that stays inside the part folder, symlinks included
    if not isinstance(p, str) or not p or "\x00" in p or "\n" in p or os.path.isabs(p) or re.match(r"[A-Za-z]:|[\\/]", p): return False
    root = os.path.realpath(P); return os.path.commonpath([root, os.path.realpath(os.path.join(root, p))]) == root and os.path.realpath(os.path.join(root, p)) != root
GLOCK, MEM = threading.Lock(), threading.Condition()  # gmsh is not thread-safe; MEM guards the RAM budget for concurrent ccx runs
CPU = THREADS = contract.cores()  # the user's core limit (settings.py) and a container's are in it
def _cores():  # physical cores: ccx gains nothing from hyper-threads (contact deck on 8 cores / 16 threads: 163 s with 8 threads, 213 s with 16; two runs at once: 236 s with 4 each, 252 s with 8 each), and every assembly thread holds its own copy of the matrix
    return max(1, min(CPU, oskit.physical_cores() or CPU))
CORES = _cores()
def _cgroup_mem():  # (limit, used) from Linux cgroup v2 or v1 when container memory is capped, else (None, None)
    for lim_p, cur_p in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                         ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            raw = open(lim_p, encoding="utf-8").read().strip()
            if raw.isdigit():
                lim = int(raw)
                if 0 < lim < (1 << 60):
                    cur = int(open(cur_p, encoding="utf-8").read().strip())
                    try: cur -= int(re.search(r"^(?:total_)?inactive_file (\d+)", open(os.path.join(os.path.dirname(cur_p), "memory.stat"), encoding="utf-8").read(), re.M)[1])  # files kept in memory, given back when a program needs the room
                    except (OSError, TypeError): pass
                    return lim, max(cur, 0)
        except (OSError, ValueError): pass
    return None, None
def _vm(field):  # this computer's RAM from psutil (Windows, macOS, Linux): "available" or "total" bytes, None when psutil cannot say
    try:
        import psutil; return int(getattr(psutil.virtual_memory(), field))
    except Exception: return None
def mem_free():  # bytes still free for ccx: the OS figure (a Linux cgroup cap lowers it), None when unknown
    host = _vm("available")
    lim, cur = _cgroup_mem()
    cg = max(lim - cur, 0) if lim is not None else None
    return min((v for v in (host, cg, _user_mem()) if v is not None), default=None)
def mem_total():
    host = _vm("total")
    lim, _ = _cgroup_mem()
    return min((v for v in (host, lim, _user_mem()) if v is not None), default=None)
def _user_mem():  # the user's memory limit in bytes (settings.py), or None
    gb = float(os.environ.get("RATCHET_MEMORY_GB") or 0)
    return int(gb * 1e9) if gb > 0 else None
def free_up(need):  # before a mesh or a solve that takes this many bytes: when they are not free, the programs that only wait for the next change of a part end first
    free = mem_free()
    if need and free is not None and need > free and not WARM: oskit.free_up()  # the live worker itself (WARM) does not ask: it is the one
ABORT, PROCS = threading.Event(), set()  # a level that fails sets ABORT; the other level stops at its next mesh/solve and its running ccx is killed
def abort():
    ABORT.set()
    with MEM: MEM.notify_all()  # wake a level waiting for RAM so it sees ABORT
    for p_ in list(PROCS):  # with the programs it started: they would solve on and hold the files of the part
        if p_.returncode is None: oskit.kill_tree(p_.pid)
GMSH_PROCS = []  # gmsh worker processes (mesh_workers): killed by stop_now, so a stopped run leaves no mesher behind
def end_mesh():
    meshers.stop()
    for p_ in GMSH_PROCS:
        try: oskit.kill_tree(p_.pid)
        except Exception: pass
def stop_now(ex):  # a level failed (node cap, OOM, ccx error, bad setup): end the whole run at once. The other level may be deep in a gmsh mesh that its thread would hold the exit for, so its ccx and gmsh workers are killed and the process exits (the queue lock goes with it)
    abort(); end_mesh()
    if isinstance(ex, SystemExit): code = ex.code if isinstance(ex.code, int) else 2  # die() already logged
    else: traceback.print_exception(type(ex), ex, ex.__traceback__); code = 2  # a crash is a tool failure (2), never 1 (solved, a check failed)
    sys.stdout.flush(); sys.stderr.flush(); os._exit(code)
def check_abort():
    if ABORT.is_set(): raise SystemExit(2)  # says nothing: the level that failed has said why, and the last ERROR line is the one that is shown
SOLVED = {}  # per level, the node count its ccx already finished in this run (a buckle rescale solves it again: no second memory warning)
BUDGET, RUN, PEAK = [0.8 * (mem_free() or 0)], [0], [0]  # RAM left for solver jobs, solver jobs running, largest ccx resident size seen (bytes, for the next run's estimate)
CONTACT_T = {}  # {node count: seconds} of every solve of this run whose setup has contact (contact_time)
WAIT_S = contract.WAIT_S
USED_MEM = {}  # {solver: {node count: bytes}}: what each solve of this run really took (solve_memory)
SPENT = [0.0]  # seconds the run took whose stresses this one judges again (zones.start): its meshes count into WAIT_S
FINER = os.environ.pop("RATCHET_FINER", "") == "1"  # the user asked for the one finer mesh the last check left out for its time: it goes on from the meshes that are solved (zones.start) and stops before the one after it
REREAD = os.environ.pop("RATCHET_REREAD", "") == "1"  # jobs.extra_analyses runs the frequencies beside every full check, mostly with the setup of the last time: the solved levels are read again then too
KEEPS = ("static", *vibration.KINDS, *(["modal"] if REREAD else []))  # the analyses whose solved levels a full check may read again (zones.start)
PATIENT = [False]  # the finer mesh of a contact check is solved however long it takes: one mesh coarser was tried already (Later)
PEEL = [False]  # a level needed surface-to-surface contact (level_solve): the next one starts with it
XPEAK, EXT_OFF = [0], [None]  # the same peak of the external solver; why it is not used any more in this run (pick_solver)
NODES, MESHED = {}, {"coarse": threading.Event(), "fine": threading.Event()}  # node count of each level once meshed (with mating parts); MESHED[tag] is set when it is known
INV = {}  # {level: [curved tet10 inverted and straightened, tet10 elements, *places of the rounds that stay cut (cut_rounds)]} of each level's meshing (plausibility mesh_inverted)
BENT = {}  # {mesh tag: (node ids, xyz)} of the midside nodes meshwith set straight, where they were on the CAD: a round or oval region is told by its radius, which a straightened node has left
MESHER = {}  # {level: {body: (the external mesher, None) or (None, why Gmsh)}}: which program meshed each body (meshers.info: the level's `mesher`)
QUAL = {}  # {level: [per-tet10 shape quality arrays]} of each level's meshing (tet_quality; the level's mesh_quality)
def tet_quality(C):  # C (n, 4, 3): the corner nodes of n tet10 elements. 1 for a regular tet, 0 when flat, negative when inverted; 0 for a degenerate element
    out = np.zeros(len(C))
    for i in range(0, len(C), 4096):  # small enough to stay in the cache, each coordinate in one row
        Q = np.ascontiguousarray(C[i:i + 4096].transpose(1, 2, 0)); a, b, c = E = Q[1:] - Q[0]
        s = ((E * E).sum((0, 1)) + ((b - a) ** 2).sum(0) + ((c - a) ** 2).sum(0) + ((c - b) ** 2).sum(0)) / 6  # the mean of the six squared edges
        vol6 = (b[1] * c[2] - b[2] * c[1]) * a[0] + (b[2] * c[0] - b[0] * c[2]) * a[1] + (b[0] * c[1] - b[1] * c[0]) * a[2]; den = s * np.sqrt(s)
        np.divide(np.sqrt(2) * vol6, den, out=out[i:i + 4096], where=den > 0)
    return out
def dfm_thinnest():  # the thinnest wall the DFM check reports (its min_wall violation in dfm.json), or None. DFM lists only walls under its limit
    try: V = [v for v in (json.load(open(path("dfm.json"), encoding="utf-8")).get("violations") or []) if v.get("rule") == "min_wall" and isinstance(v.get("value"), (int, float))]
    except (OSError, ValueError, TypeError, AttributeError): V = []
    return min(V, key=lambda v: v["value"]) if V else None
def mesh_quality(tag, size):  # a level's mesh_quality output: tet10 shape quality (min and mean over its elements), and the thinnest DFM wall in element sizes (thin_wall under 3)
    q = np.concatenate(QUAL.get(tag) or [np.zeros(0)])
    d = {"elements": int(q.size), "quality_min": round(float(q.min()), 3) if q.size else None, "quality_mean": round(float(q.mean()), 3) if q.size else None}
    w = dfm_thinnest()
    if w is not None: d.update(wall_mm=w["value"], wall_elements=round(w["value"] / size, 2), thin_wall=w["value"] / size < 3)
    return d
FULL = [False]  # a two-level run: the coarse level waits for the fine node count before its ccx when the fine level may be over the node cap
# ponytail: one RAM estimate per job (solvers.ccx_bytes; two levels run in parallel only when both fit the budget, else they queue); splitting linear load steps into parallel jobs would help on machines with RAM to spare
def jwrite(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    oskit.write(p, json.dumps(d, indent=2))
def put(p, d):  # a file of the part's shape: other processes write and read it too, so it is whole at every moment
    with oskit.cad_lock(P): jwrite(p + ".new", d); b = oskit.read(p + ".new"); oskit.patient(os.replace, p + ".new", p); oskit.remember(p, b)
CHECK = sys.argv[2:3] == ["check"]  # check mode: validate a setup from stdin, print only, write nothing
# progress: jobs.py gives this run its share of the job's progress as RATCHET_PROGRESS_SPAN="<job part dir>|lo,hi,step,steps" (popped here, so the
# gmsh workers and ccx do not inherit it). Each level reports its own fraction; the run's pct is the mean over its levels, mapped into lo..hi.
_SPAN = os.environ.pop("RATCHET_PROGRESS_SPAN", None)
PROG = None if not _SPAN or CHECK else (_SPAN.rsplit("|", 1)[0], *(int(x) for x in _SPAN.rsplit("|", 1)[1].split(",")))
LEVEL_FRAC, PROG_LOCK = {}, threading.Lock()
MESH_FRAC = {1: 0.1, 2: 0.2, 3: 0.3}  # gmsh's 1D, 2D, 3D meshing; the solve takes 0.3 to 0.9, post-processing 0.95
PASS = [1, 1, None, []]  # [this mesh pass, most passes the run may take, fine element size mm of this pass, the faces that alone get smaller elements in it (peak_face)]: set by main(); the progress label names them once a run may take more than one pass
LEVEL_TEXT = {}  # tag: that level's latest words
def progress(tag, frac, label, phase):  # tag: the level (coarse, fine); frac: 0-1 of that level's work
    if PROG is None: return
    LEVEL_TEXT[tag] = label
    if tag == "coarse" and "fine" in LEVEL_FRAC: label = LEVEL_TEXT["fine"]  # both meshes solve at once: once the finer one reports, its words stay
    d, lo, hi, st, n = PROG
    if PASS[3]: label += f" (the highest stress has not settled: a finer mesh at face {', '.join(map(str, PASS[3]))})"
    elif PASS[1] > 1 and PASS[2]: label += f" (pass {PASS[0]} of {PASS[1]}, element size {PASS[2]:.3g} mm; each pass re-meshes finer to check the result has settled)"  # e.g. "Solving the stresses at 46,142 mesh points (pass 2 of 3, element size 1.6 mm)"
    with PROG_LOCK:
        LEVEL_FRAC[tag] = max(LEVEL_FRAC.get(tag, 0.0), min(frac, 1.0))
        f = sum(LEVEL_FRAC.values()) / len(LEVEL_FRAC)
        if PASS[0] > 1: f = 0.9 + 0.09 * f  # a later pass is a surprise on top of a run that was nearly done: the percent (which never drops) creeps from 90 to 99 instead of restarting
        contract.write_progress(d, lo + (hi - lo) * f, label, phase, st, n)
def first_value(out):  # the highest stress of the coarser mesh, for the page to show while the finer one is still being solved (server.py progress_of). Never a verdict; a check does not fail over it
    s = out.get("stress")
    if not isinstance(s, (int, float)) or not math.isfinite(s): return
    try: oskit.save(os.path.join(PROG[0], ".mcp", "first.json"), json.dumps({"stress": float(s), "at": time.time()}))
    except OSError: pass
DOING = ["Solving the stresses"]  # the words of the solve in the progress line, by analysis (level_deck_job)
def solve_progress(tag, out_f, nodes, sv, txt=None):  # what the solver sv printed so far (txt, or the file out_f), as a share of its work
    try: txt = open(out_f, encoding="utf-8", errors="replace").read() if txt is None else txt
    except OSError: return
    frac, words = sv.progress(txt, os.path.dirname(out_f))
    progress(tag, 0.3 + 0.6 * frac, f"{DOING[0]} at {nodes:,} mesh points" + (f": {words[:60]}" if words else ""), "solve")
def log(step, msg, **extra):  # extra: structured fields for the log.jsonl line (ev, note); the message and the printed line do not change
    if CHECK: print("ERROR: " + msg.removeprefix("invalid setup.json: "), flush=True); return
    os.makedirs(P, exist_ok=True)
    with open(path("log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "step": step, "msg": msg, **extra}) + "\n")
    if "said" in WARM: WARM["said"].append(f"[{step}] {msg}")
    print(f"[{step}] {msg}", flush=True)
LEVEL_TAG = re.compile(r"^\[(?:coarse|fine|preview|refined|mesh|check)(?:/\w+)?\]\s*")
class NoMesh(SystemExit): pass  # gmsh gave up on the shape at this size: the live levels (preview_build) and the full check try again with smaller elements, everywhere else it ends the run like die()
class NoRoom(SystemExit): pass  # the memory of this PC ran out during a mesh or a solve
class TooLong(SystemExit): pass  # the run time limit was reached
class Later(SystemExit): pass  # the finer mesh of a check with contact would take too long: the solved one becomes the finer of the two (main)
class Crossing(NoMesh): pass  # facets of two faces go through each other with both surface meshers: three sizes are enough to know that the shape itself is the reason, and gmsh can hang on such a shape
TRYING = [False]  # what is built now may fail: the run goes on without it
def die(code, step, msg, note=None, end=SystemExit):
    """Ends the run. msg is for a person on the page: what happened, then what to do, without the name of a solver, a file or a setup key. note has
    those details (mesh level, file, key) as a log line of its own before it, for the log and the AI client."""
    if ABORT.is_set(): raise end(code)  # this level was stopped because the other one failed: what it runs into now is not the reason
    if note and not CHECK: log(step, note)
    msg = LEVEL_TAG.sub("", msg); log(step, msg if CHECK or TRYING[0] else "ERROR: " + msg.removeprefix("ERROR: ")); raise end(code)  # the ERROR line is the cause that is shown (console.fail_cause), whatever the other thread still says after it
AGAIN = "Close other programs or set a larger element size, then try again."
SHELL_HELD = "a held rotation of a shell also carries a moment, which CalculiX does not print"
NOT_HELD = "Most often a part is not held. Check that every part is held in all directions, or change the element size slightly, then try again."
def why_nothing(sv, short=""):  # what a solve without an error and without a usable result most likely had. short: the memory it needed and what was free, when that was too little
    if short: return f"Most often the memory was full: {short}. " + AGAIN + " If it comes back, check that every part is held in all directions."
    return "Most often the memory was full. " + AGAIN if sv.ran == "calculix" and contract.old_fast() else NOT_HELD
NO_RESULT = "The solve ended without a complete result, most often because the memory or disk was full. " + AGAIN
FAULT = "The run stopped on a fault of Ratchet, not of your part. Try again, or report it with the log."
def own_words(text):  # ": the reason" when a script of the part refuses a value in words of its own, else ""
    m = re.findall(r"^(?:ValueError|AssertionError): (.{4,160})$", text.strip(), re.M); return ": " + m[-1].strip().rstrip(".") if m and not dims.KERNEL.search(m[-1]) else ""
def no_mesh(ex):  # the mesher gave up
    t = str(ex); f = re.search(r"[Ss]urfaces? (\d+)", t)
    if re.search(r"self[- ]?intersect|overlapping facets", t, re.I): return f"{'Face ' + f[1] if f else 'A face'} crosses itself, so no mesh can be made. Repair it in your CAD and bring the part in again."
    if "PLC" in t: return "Faces of this shape run into each other, so no mesh can be made. Set a smaller element size, or repair the shape in your CAD."
    return "No mesh could be made: the elements are probably too large for a thin or curved place. Set a smaller element size."
def no_area(kind, nm): return f"The {kind} on {nm} has no whole face to act on. Pick whole faces for it."
def no_check(what, ex): return f"The {what} check did not finish" + (f": {ex}" if isinstance(ex, ValueError) else "") + ". Nothing is judged without it: correct its values, or take the check out."
def stop_words(msg, contacts, known):  # the solver ended with an error
    if not known: return msg[0].upper() + msg[1:] + "."
    if contacts: return "The solve stopped early, most often because a part can slide or turn freely on another: join it firmly or hold it."
    return "The solve stopped with an error. Check that every part is held in all directions, or change the element size slightly."
def cancel(sl, bodies):
    """Whether the loads of all steps add up to nothing at every point. sl: per step (nodal lines "node, direction, value", surface and body lines "element, side, value, ...")."""
    for cl, dl in sl:
        at = {}
        for ls in (bodies.gather(cl), dl):
            for l in ls:
                p = [x.strip() for x in l.split(",")]
                try: at.setdefault((*p[:2], *p[3:]), []).append(float(p[2]))
                except (IndexError, ValueError): return False
        if any(abs(sum(v)) > 1e-9 * max(map(abs, v)) for v in at.values()): return False
    return True
T0 = [time.time()]  # when this run got the queue (queue() resets it)
# --- stage timing: wall seconds per stage of this run, summed per name ("<level>.<stage>" for a level's stages; the levels run side by side, so their
# stages add up to more than the run), written to fea/timing-<mode>.json when the process ends (write_times)
TIMES, _TLK, _TW0 = {}, threading.Lock(), time.time()
LAPS = []  # a Full check that refines: what TIMES and NODES said at the end of each pass, so the file can also give the seconds pass by pass ("passes")
def tadd(name, dt):
    with _TLK: TIMES[name] = TIMES.get(name, 0.0) + dt
class stage:
    def __init__(self, name): self.name = name
    def __enter__(self): self.t = time.perf_counter(); return self
    def __exit__(self, *a): tadd(self.name, time.perf_counter() - self.t)
def write_times(mode):  # start_s: from the start of the process, or the order to a loaded one (check.py), to the end of this module's imports; total_s: to now
    try:
        import psutil; t_proc = globals().get("ASKED") or psutil.Process().create_time()
    except Exception: t_proc = _TW0
    with _TLK: st = {k: round(v, 4) for k, v in TIMES.items()}
    laps = [*LAPS, (st, dict(NODES))]; per = [{"nodes": n, "stages": {k: round(v - was.get(k, 0), 4) for k, v in t.items() if v - was.get(k, 0) > 5e-5}} for (was, _), (t, n) in zip([({}, {}), *laps], laps)]  # the last pass also holds what comes after the levels (fatigue, pictures)
    try: jwrite(path("fea", f"timing-{mode}.json"), {"mode": mode, "ccx": ccx_exe(), "threads": THREADS, "nodes": dict(NODES), "t_proc": round(t_proc, 3), "start_s": round(_TW0 - t_proc, 4), "total_s": round(time.time() - t_proc, 4), "stages": st, **({"passes": per} if LAPS else {})})
    except Exception: pass
def queue():  # one engine run at a time on the server, so two parts cannot both fill the RAM; held until the process exits
    # ponytail: one lock file (oskit.lock_path, topo.py takes the same one), per-RAM scheduling across parts if several parts run at once
    T0[0] = time.time()
    if os.environ.get("ENGINE_LOCK_HELD"): return None  # jobs.py, our parent, already holds the lock for this job (wait_turn)
    lk = oskit.lock_path(); f = oskit.open_lock(lk)
    if not oskit.try_lock(f): log("queue", QUEUE_WAIT_MSG, ev="queue-wait"); oskit.lock(f); log("queue", QUEUE_TURN_MSG, ev="queue-turn")
    T0[0] = time.time()
    try: open(lk + ".run", "w", encoding="utf-8").write(str(T0[0]))  # when the run holding the queue started (console.queue_info, the queued runs' estimate); no part or account in it
    except OSError: pass
    return f

DENS = {"6061": 2.70e-9, "6082": 2.70e-9, "7075": 2.81e-9, "2024": 2.78e-9, "5052": 2.68e-9, "ti-6al-4v": 4.43e-9, "ti6al4v": 4.43e-9, "304": 8.00e-9, "316": 8.00e-9, "4130": 7.85e-9, "4340": 7.85e-9, "1018": 7.87e-9, "1045": 7.85e-9, "a36": 7.85e-9, "steel": 7.85e-9, "aluminum": 2.70e-9, "aluminium": 2.70e-9}  # t/mm3, standard grades (ponytail: extend as briefs need)
def brief_rho(P):  # density of the brief's named standard material, else None
    try: m = str(json.load(open(os.path.join(P, "brief.json"), encoding="utf-8")).get("material", "")).lower()
    except (OSError, ValueError): return None
    return next((v for k, v in DENS.items() if k in m), None)

# --- CAD: run part.py in a subprocess, export STEP
CAD_CHILD = """import sys, json, os
sys.path.insert(0, sys.argv[4])
import cadload; cadload.kernel()
import export
from build123d import export_step
import time; t0 = time.time()
def plain(t, x, tb): print('@@BAD@@' + str(x), file=sys.stderr) if t is export.Bad else sys.__excepthook__(t, x, tb)  # a geometry the app refuses in its own words: no traceback
sys.excepthook = plain
import cadreads
with cadreads.Reading(os.getcwd()) as reads: p = cadload.run(sys.argv[1])['part']
export_step(p, sys.argv[2])
from build123d import import_step
q = import_step(sys.argv[2])  # props come from the STEP just written (the file every export and the mass shown use), not from the in-memory part; read before @@STEP@@, when the parent renames the file away
print('@@STEP@@', flush=True)  # the engine can start meshing now; the props below finish while it does
b = q.bounding_box()
vq = export.volume_of(q)
with open(sys.argv[3], 'w') as f: json.dump({'solids': len(q.solids()), 'volume_mm3': vq, 'bbox': [[b.min.X, b.min.Y, b.min.Z], [b.max.X, b.max.Y, b.max.Z]], 'reads': reads.files()}, f)
# a recon part.py rewrites ../recon.json with its in-memory volume; this run's file takes the written STEP's volume (props.json), so one mass everywhere
rj = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), '..', 'recon.json')
try:
    if os.path.getmtime(rj) >= t0 - 0.5:
        R = json.load(open(rj)); v0 = R.get('volume_mm3')
        if v0 and vq > 0:
            k = vq / v0; R.update(volume_mm3=vq, **{n: R[n] * k for n in ('volume_fraction', 'mass_kg') if isinstance(R.get(n), (int, float))}); json.dump(R, open(rj, 'w'), indent=1)
except (OSError, ValueError): pass
os._exit(0)  # no interpreter teardown
"""
def cad_file(): return WARM.get("cad_file") or path("cad", "part.step")  # the file the Part's geometry is read from: a drag has it as BREP, which is written and read faster than a STEP file (live.geometry)
def step_key(stepf=None): return viz.step_key(stepf or cad_file())  # what a STEP file's geometry is known by: the sha1 of its DATA section (the header carries the export time)
def file_sha(f_): return hashlib.sha1(open(f_, "rb").read()).hexdigest()
def cad_source(src, step):  # the one file a part's geometry is read from when no script of its own builds it: cad/part.step itself for a STEP-only part, inputs/part.step for an uploaded part (its cad/part.py is the stand-in that only reads that file, contract.STEP_STUB). None for any other part.py: it can read other files (params.json)
    if not os.path.exists(src): return step
    try: return path("inputs", "part.step") if open(src, encoding="utf-8").read() == contract.STEP_STUB else None
    except (OSError, ValueError): return None
def cad_key(src, step):  # the source half of cad/cad.key as the part stands now ({"src": hash of the uploaded STEP, None when the source is cad/part.step itself}), or None for a part whose own script builds it (cadreads.py)
    s = cad_source(src, step)
    if s is None or not os.path.exists(s): return None
    return {"src": None if os.path.abspath(s) == os.path.abspath(step) else file_sha(s)}
def cad_current(src, step):  # cad/part.step and cad/props.json are already what cad() would write, so the same STEP is not read a second time: the warm update worker (live.py) wrote them, or the part's geometry is one STEP file that an earlier run read, wrote out and measured (cad/cad.key holds that source file's hash and the key of the cad/part.step made from it; an upload replaces the source, so the key no longer fits)
    if not (os.path.exists(WARM.get("cad_file") or step) and os.path.exists(path("cad", "props.json"))): return False
    if WARM.get("cad"): return True
    k = cad_key(src, step)
    try:
        with open(path("cad", "cad.key"), encoding="utf-8") as f: was = json.load(f)
        if k is not None: return was == {**k, "step": step_key(step)}
        if "recon" in was: return was == {**(cadreads.recon_key(path("cad"), was["recon"]) or {}), "step": step_key(step)}  # a part that recon.py rebuilt
        return "reads" in was and was.get("app") == contract.version() and was["step"] == step_key(step) and cadreads.same(was["reads"], path("cad"))  # the part's own script: every file it read is what it was
    except (OSError, ValueError, KeyError, TypeError, AttributeError): return False
def cad(rho=None):  # returns finish(): joins the child and writes props.json; cad/part.step is in place as soon as the child has exported it, so meshing overlaps the volume and bbox
    src, step = path("cad", "part.py"), path("cad", "part.step"); t_cad = time.perf_counter()
    def measured():  # props.json gets this run's mass (the density is the setup's)
        pj = oskit.load(path("cad", "props.json")); vol = pj.get("volume_mm3"); pj["mass_kg"] = rho * vol * 1000 if rho and vol else None  # no volume: a drag's geometry, measured on release (live.geometry)
        put(path("cad", "props.json"), pj)
        if vol: log("cad", f"cad/part.step measured: {pj['solids']} solid(s), volume {vol:.6g} mm3, mass " + (f"{pj['mass_kg']:.4g} kg" if rho else "n/a"))
    if cad_current(src, step):
        tadd("cad_step", time.perf_counter() - t_cad); log("cad", "cad/part.step is current: not read again")
        return measured
    ksrc, krec = cad_key(src, step), cadreads.recon_reads(path("cad"))  # hashed before the child reads the source: a file replaced while it runs no longer fits the key
    if not os.path.exists(src) and not os.path.exists(step): die(5, "cad", "The part has no shape yet. Bring in a CAD file, or build one.", "cad/part.py missing")
    own = tempfile.mkdtemp(prefix="ratchet-cad-")  # built and measured here: another process may be building the same part. A failed part.py leaves the last good STEP and props in place
    if not os.path.exists(src):  # a part saved with only its STEP file is analysed from that STEP (the stand-in script lives outside the part, so the part stays STEP-only)
        src = os.path.join(own, "part.py")
        with open(src, "w", encoding="utf-8") as f: f.write(f"from build123d import import_step\npart = import_step({os.path.abspath(step)!r})\n")
    tmp, tmpj = os.path.join(own, "part.step"), os.path.join(own, "props.json")
    err, to, out = tempfile.TemporaryFile("w+"), [], []
    pr = subprocess.Popen([sys.executable, "-c", CAD_CHILD, os.path.abspath(src), os.path.abspath(tmp), os.path.abspath(tmpj), os.path.dirname(os.path.abspath(__file__))], cwd=path("cad"), stdout=subprocess.PIPE, stderr=err, text=True, encoding="utf-8", errors="replace")
    CAD_LIMIT_S = float(os.environ.get("CAD_TIMEOUT_S") or 120)  # the CAD step's own limit (a test sets it short)
    tm = threading.Timer(CAD_LIMIT_S, lambda: (to.append(1), pr.kill())); tm.daemon = True; tm.start()
    def bad():
        tm.cancel(); pr.kill(); pr.wait(); shutil.rmtree(own, ignore_errors=True)
        if to: die(2, "cad", f"Building the shape took longer than {CAD_LIMIT_S:g} s and was stopped. This PC may be busy: try again in a moment.", f"part.py timed out after {CAD_LIMIT_S:g} s")
        err.seek(0); said = err.read()
        if "@@BAD@@" in said: die(5, "cad", said.split("@@BAD@@")[-1].strip())
        die(2, "cad", "The shape could not be built" + own_words("".join(out)) + ("; the last good one is kept" if os.path.exists(step) else "") + ". Take back the last change of the shape, or ask your AI to correct it.", "part.py failed" + (" (last good cad/part.step kept)" if os.path.exists(step) else "") + ": " + " | ".join((said or "".join(out)).strip().splitlines()[-6:]))
    for ln in pr.stdout:
        if ln.strip() == "@@STEP@@": break
        out.append(ln)
    else: bad()
    if not os.path.exists(tmp): bad()
    with oskit.cad_lock(P): shutil.copyfile(tmp, step + ".new"); oskit.patient(os.replace, step + ".new", step)
    tadd("cad_step", time.perf_counter() - t_cad)
    log("cad", "cad/part.step written; meshing starts while its volume is measured")  # the CAD line comes before the mesh lines that overlap the measurement
    def finish():
        with stage("cad_props_wait"): pr.stdout.read(); pr.wait()
        tm.cancel()
        if pr.returncode or not os.path.exists(tmpj):
            if os.path.exists(path("cad", "props.json")): os.remove(path("cad", "props.json"))  # the mass of the shape before this one
            bad()
        with open(tmpj, encoding="utf-8") as f: pj = json.load(f)
        reads = pj.pop("reads", None); put(path("cad", "props.json"), pj)
        shutil.rmtree(own, ignore_errors=True); measured()
        try:
            made = cadreads.recon_key(path("cad"), krec)
            if ksrc is not None: put(path("cad", "cad.key"), {**ksrc, "step": step_key(step)})  # the next run of this part does not read the same STEP again (cad_current)
            elif made: put(path("cad", "cad.key"), {**made, "step": step_key(step)})
            elif reads and os.path.abspath(src) == os.path.abspath(path("cad", "part.py")): put(path("cad", "cad.key"), {"reads": reads, "app": contract.version(), "step": step_key(step)})
            elif os.path.exists(path("cad", "cad.key")): os.remove(path("cad", "cad.key"))
        except OSError: pass
    return finish

def load(split, step=None, ids=True):  # the one import+split used by both `faces` and the full run, so face ids match. The Part's faces answer to the ids of cad/faces.json, also after a geometry change gave them other gmsh numbers (cad/facemap.json, sync_faces); ids=False: gmsh's own numbers of this import
    try: return viz.load_step(step or cad_file(), split, ids)
    except viz.FaceMapError as ex: die(5, "faces", str(ex))

# --- several solids in one STEP, and mating parts (assembly.py)
SOLIDS = {}  # this run: "note" (results.json `solids`), and with part_solid the Part's own "volume_mm3" and "mass_kg"
def solids_said(SU, survey=False):  # after cad/props.json is written: how many solids the STEP has, whether they touch, what the model does with them. survey (inspect_part): the pairs that touch too
    SOLIDS.pop("note", None)
    try: n = oskit.load(path("cad", "props.json")).get("solids")
    except (OSError, ValueError): return
    try:
        with GLOCK:
            SOLIDS["note"] = assembly.notice(P, SU, n)
            said = assembly.say(assembly.survey(P, SU)) if survey and (n or 0) + len(assembly.files(P, SU)) > 2 else []
    except Exception as ex_: log("cad", f"the solids of the STEP were not compared: {type(ex_).__name__}: {ex_}"); return
    if (SOLIDS.get("note") or {}).get("note"): log("cad", SOLIDS["note"]["note"])
    for l_ in said[:40]: log("faces", l_)
def solids_ready(SU, fin, mode):  # before the levels: every picked solid as a STEP file of its own; and the end of cad() says what the STEP holds (not in the live update's preview: the run before it said so)
    SOLIDS.clear()
    try:
        with GLOCK: b_ = assembly.bodies(P, SU); vol = assembly.volume(b_["PART"]) if b_["PART"] else None
    except (assembly.AssemblyError, viz.FaceMapError) as ex: die(5, "setup", str(ex))
    rho = SU["material"].get("density_t_mm3")
    if vol: SOLIDS.update(volume_mm3=vol, mass_kg=rho * vol * 1000 if rho else None)
    def done():
        fin()
        if mode == "full" and assembly.running(P): SOLIDS["later"] = t_ = threading.Thread(target=lambda: (assembly.arrived(P), solids_said(SU)), daemon=True); t_.start()  # it is said as soon as it is known, and nothing waits for the survey before the results are written
        elif mode != "preview": solids_said(SU)
    return done
def cad_stands():  # cad/part.step is the geometry of the part's sources as they are now, as far as their times tell
    try: return os.path.getmtime(path("cad", "part.step")) >= max([os.path.getmtime(f_) for n_ in ("part.py", "params.json", "domain-params.json") if os.path.exists(f_ := path("cad", n_))] or [0])
    except OSError: return False
def surfaces_only():  # cad/part.step holds faces and no solid: only a thin sheet can be calculated from it
    try: return oskit.load(path("cad", "props.json")).get("solids") == 0
    except (OSError, ValueError, AttributeError): return False
def bonds_ready(SU):  # bonded faces that do not touch end the run before the first mesh
    if no_ := assembly.apart(SU, P): die(5, "setup", " ".join(no_))
def solids_apart(stepf):  # why one body's mesh has double nodes: its STEP holds solids that touch. "" for one solid
    try:
        with GLOCK: A = assembly.survey(P, {})
    except Exception: return ""
    f_ = "PART" if stepf is None else os.path.splitext(os.path.basename(stepf))[0]; n = sum(s_["file"] == f_ for s_ in A["solids"])
    return "" if n < 2 else f": {'cad/part.step' if stepf is None else os.path.basename(stepf)} has {n} solids that touch, and the setup does not say how to treat them. " + ("Pick the Part with part_solid, make the others mating parts with solid" if stepf is None else "Pick one with solid, make the others mating parts of their own") + ", and connect them (inspect_part lists the solids and proposes the connections)"

def surface_kind(g, t, pm):
    """'SurfaceOfExtrusion' when the face is straight along one fixed direction (zero minimum curvature, same direction at every sample), else 'Freeform'."""
    try:
        dirs = []
        for fu in (0.2, 0.5, 0.8):
            for fv in (0.2, 0.5, 0.8):
                k = g.model.getPrincipalCurvatures(t, [pm[0][0] + fu * (pm[1][0] - pm[0][0]), pm[0][1] + fv * (pm[1][1] - pm[0][1])])
                kmax, kmin = sorted((abs(k[0][0]), abs(k[1][0])), reverse=True)
                if kmin > 1e-6 * max(kmax, 1e-3): return "Freeform"
                d = list(k[3][:3]) if abs(k[1][0]) <= abs(k[0][0]) else list(k[2][:3]); n_ = math.hypot(*d)
                if n_ < 1e-12: return "Freeform"
                dirs.append([x / n_ for x in d])
        return "SurfaceOfExtrusion" if all(abs(sum(a * b for a, b in zip(dirs[0], d))) > 0.999 for d in dirs) else "Freeform"
    except Exception: return "Freeform"


def cyl_axis(g, t, pm, f):
    """A CAD cylinder's axis (a point on it nearest the face's area centroid, and its direction) and how much of the circle the face spans
    (sweep_deg: 180 = one half of a split hole), so no list passes the area centroid (off the axis by 2r/pi for a half) as the hole's centre."""
    r, mid = f["radius"], [(a + b) / 2 for a, b in zip(*pm)]
    k = g.model.getPrincipalCurvatures(t, mid)
    a = list(k[3][:3]) if abs(k[1][0]) <= abs(k[0][0]) else list(k[2][:3]); na = math.hypot(*a)
    if na < 1e-12: return {}
    a = [x / na for x in a]; P = list(g.model.getValue(2, t, mid)); n = list(g.model.getNormal(t, mid)); nn = math.hypot(*n); n = [x / nn for x in n]
    dot = lambda u, v: sum(x * y for x, y in zip(u, v))
    def off(C, Q):  # distance from Q to the line through C along a
        d = [q - c for q, c in zip(Q, C)]; t_ = dot(d, a); return math.dist(d, [t_ * x for x in a])
    qs = [list(g.model.getValue(2, t, [pm[0][0] + fu * (pm[1][0] - pm[0][0]), mid[1]])) for fu in (0.1, 0.9)]
    C = min(([p + s_ * r * m for p, m in zip(P, n)] for s_ in (1, -1)), key=lambda C_: sum(abs(off(C_, q) - r) for q in qs))
    if any(abs(off(C, q) - r) > 1e-3 * max(r, 1) for q in qs): return {}  # the samples do not sit on one circle: no axis to report
    c0 = f["centroid"]; t0 = dot([x - y for x, y in zip(c0, C)], a); ap = [C[i] + t0 * a[i] for i in range(3)]
    sw = None
    du, dv = pm[1][0] - pm[0][0], pm[1][1] - pm[0][1]  # an OCC cylinder: u is the angle, v the length along the axis
    if 0 < du <= 2 * math.pi + 1e-6 and dv > 0 and abs(r * du * abs(dv) - f["area_mm2"]) <= 0.02 * f["area_mm2"]: sw = math.degrees(du)
    rd = lambda v: [0.0 if abs(x) < 1e-9 else round(x, 6) for x in v]
    return {"axis_point": rd(ap), "axis_dir": rd(a), **({"sweep_deg": round(sw, 3)} if sw else {})}


def drifting(g):
    """The faces gmsh holds whose area and centroid its integral does not give to seven digits (precise_faces): the ones with an edge or a surface that is not a line, a circle or a plane, cylinder, cone, ball or ring."""
    free = {t for _, t in g.model.getEntities(1) if g.model.getType(1, t) not in ("Line", "Circle")}
    return {t for _, t in g.model.getEntities(2) if g.model.getType(2, t) not in ("Plane", "Cylinder", "Cone", "Sphere", "Torus") or free & {abs(int(c)) for c in g.model.getAdjacencies(2, t)[1]}}


def precise_faces(out, step, only):
    """gmsh's face area and centroid are OCC's default GProp integral, which drifts on planar faces bounded by splines (the two caps of
    one extruded profile came out 0.3 % apart). Re-measure such a face (only: their numbers) with the adaptive integral (eps 1e-7), matched to the gmsh face by its
    default-integral area and centroid (the same numbers); an unmatched face keeps the gmsh values. Read with the kernel alone: build123d takes two seconds to load."""
    if not only: return
    from OCP.GProp import GProp_GProps
    from OCP.BRepGProp import BRepGProp
    from OCP.STEPControl import STEPControl_Reader
    import stepedit
    rd = STEPControl_Reader()
    if int(rd.ReadFile(step)) != 1: raise RuntimeError("the STEP file could not be read")
    rd.TransferRoots(); occ = []
    for f in stepedit.faces_of(rd.OneShape()):
        g0 = GProp_GProps(); BRepGProp.SurfaceProperties_s(f, g0); c0 = g0.CentreOfMass(); c0 = c0.X(), c0.Y(), c0.Z()
        if not any(abs(g0.Mass() - r["area_mm2"]) <= 1e-6 * max(r["area_mm2"], 1e-9) for r in out if r["id"] in only): continue
        g1 = GProp_GProps(); BRepGProp.SurfaceProperties_s(f, g1, 1e-7); c1 = g1.CentreOfMass(); occ.append((g0.Mass(), c0, g1.Mass(), [c1.X(), c1.Y(), c1.Z()]))
    for f in (r for r in out if r["id"] in only):
        hit = [o for o in occ if abs(o[0] - f["area_mm2"]) <= 1e-6 * max(f["area_mm2"], 1e-9) and math.dist(o[1], f["centroid"]) <= 1e-6 * max(1.0, max(map(abs, f["centroid"])))]
        if len(hit) == 1 and hit[0][2] > 0 and abs(hit[0][2] / f["area_mm2"] - 1) < 0.05:
            f["area_mm2"], f["centroid"] = hit[0][2], [0.0 if abs(c_) < 1e-9 else c_ for c_ in hit[0][3]]


def face_rows(g):  # one row per CAD face of the model gmsh holds; "id" is gmsh's number of the face in this import
    out = []
    for _, t in g.model.getEntities(2):
        typ = g.model.getType(2, t); pm = g.model.getParametrizationBounds(2, t)
        n = [round(x, 6) for x in g.model.getNormal(t, [(a+b)/2 for a, b in zip(*pm)])] if typ == "Plane" else None  # not guaranteed outward
        bb = g.model.getBoundingBox(2, t)
        out.append({"id": t, "type": typ, "area_mm2": g.model.occ.getMass(2, t), "centroid": [0.0 if abs(c_) < 1e-9 else c_ for c_ in g.model.occ.getCenterOfMass(2, t)], "normal": n, "bbox": list(bb)})
        if typ == "Unknown":  # gmsh has no name for an extruded curve (a profile wall cut by a spline): name it from its curvature
            out[-1]["type"] = surface_kind(g, t, pm)
        if typ == "Cylinder":  # the CAD radius (1 / the larger principal curvature), so no view has to fit it from a mesh
            try:
                k = g.model.getPrincipalCurvatures(t, [(a+b)/2 for a, b in zip(*pm)]); kmax = max(abs(k[0][0]), abs(k[1][0]))
                if kmax > 1e-12: out[-1]["radius"] = round(1 / kmax, 6); out[-1].update(cyl_axis(g, t, pm, out[-1]))
            except Exception: pass
        if typ == "Torus":  # a rounding along a round edge. Not "radius": that one is a hole's or a shaft's, with an axis, and tables made before this have none here (facematch would take the face for another)
            try:
                k = g.model.getPrincipalCurvatures(t, [(a+b)/2 for a, b in zip(*pm)]); kmax = max(abs(k[0][0]), abs(k[1][0]))
                if kmax > 1e-12: out[-1]["round_mm"] = round(1 / kmax, 6)
            except Exception: pass
    return out


class Shape:
    """A shape in memory (OCP) that answers what face_rows asks of gmsh, so a drag needs no file and no import for its face table. gmsh numbers the faces of a file in the order of OCC's own map, which is the order here."""
    def __init__(self, shape):
        import stepedit
        self.f = stepedit.faces_of(shape); self.model = self.occ = self; self.su, self.pr = {}, {}
    def getEntities(self, _): return [(2, i + 1) for i in range(len(self.f))]
    def getType(self, _, t):
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        return BRepAdaptor_Surface(self.f[t - 1], False).GetType().name.removeprefix("GeomAbs_")
    def getParametrizationBounds(self, _, t):
        from OCP.BRepTools import BRepTools
        a, b, c, d = BRepTools.UVBounds_s(self.f[t - 1]); return [a, c], [b, d]
    def at(self, t, uv):
        from OCP.BRep import BRep_Tool
        from OCP.GeomLProp import GeomLProp_SLProps
        if t not in self.su: self.su[t] = GeomLProp_SLProps(BRep_Tool.Surface_s(self.f[t - 1]), 2, 1e-7)
        self.su[t].SetParameters(*uv); return self.su[t]
    def getValue(self, _, t, uv): p = self.at(t, uv).Value(); return [p.X(), p.Y(), p.Z()]
    def getNormal(self, t, uv):  # as gmsh gives it: turned round on a reversed face
        p = self.at(t, uv); n = p.D1U().Crossed(p.D1V()); s = (-1 if self.f[t - 1].Orientation().name == "TopAbs_REVERSED" else 1) / n.Magnitude(); return [s * n.X() + 0.0, s * n.Y() + 0.0, s * n.Z() + 0.0]
    def getPrincipalCurvatures(self, t, uv):
        from OCP.gp import gp_Dir
        p, a, b = self.at(t, uv), gp_Dir(), gp_Dir(); p.CurvatureDirections(a, b); return [p.MaxCurvature()], [p.MinCurvature()], [a.X(), a.Y(), a.Z()], [b.X(), b.Y(), b.Z()]
    def getBoundingBox(self, _, t):
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        b = Bnd_Box(); BRepBndLib.Add_s(self.f[t - 1], b, False); p, q = b.CornerMin(), b.CornerMax(); return p.X(), p.Y(), p.Z(), q.X(), q.Y(), q.Z()
    def props(self, t):
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps
        if t not in self.pr: self.pr[t] = GProp_GProps(); BRepGProp.SurfaceProperties_s(self.f[t - 1], self.pr[t])
        return self.pr[t]
    def getMass(self, _, t): return self.props(t).Mass()
    def getCenterOfMass(self, _, t): c = self.props(t).CentreOfMass(); return [c.X(), c.Y(), c.Z()]


def face_rows_ocp(shape):
    """face_rows of a shape in memory, or None when it has a face that is no plane, cylinder, cone or ball: the box of any other one comes out a little different in gmsh's version of OCC, so gmsh reads such a shape."""
    s = Shape(shape); return face_rows(s) if all(s.getType(2, t) in ("Plane", "Cylinder", "Cone", "Sphere") for _, t in s.getEntities(2)) else None


def fresh_rows(step=None):  # face_rows of the part's STEP (or of `step`), in an import of its own
    with GLOCK:
        g = load([], ids=False, step=step)
        try: return face_rows(g)
        finally: g.finalize()


def cad_rows():  # face_rows of the Part as it is now, under gmsh's own numbers
    if WARM.get("cad_file") and WARM.get("shape") is not None and (rows := face_rows_ocp(WARM["shape"])) is not None: return rows
    return fresh_rows()


def rounded_rows(): return [{**f_, "radius": r_} if (r_ := f_.get("radius") or f_.get("round_mm")) else f_ for f_ in faces_now()]  # with the radius of every rounded face, of a rounding along a round edge too: where the mesh has to be finer


def faces_table():  # cad/faces.json as it stands (the ids every setup and result of this part uses), or None
    try: v = json.load(open(path("cad", "faces.json"), encoding="utf-8")); return v if isinstance(v, list) and v else None
    except (OSError, ValueError): return None
def facemap():  # cad/facemap.json: {"key": step_key of the cad/part.step the faces table was made from, "next": the first id this part never used, "map": {gmsh face number: id} (empty: the numbers are the ids), "lost": {id: why the last geometry change retired it}}
    try: v = json.load(open(path("cad", "facemap.json"), encoding="utf-8")); return v if isinstance(v, dict) else {}
    except (OSError, ValueError): return {}
BACK = [None]  # the name of the face table faces_back put back: commit_faces notes it, so the numbers are put back once
def faces_back():  # after an Undo or a jump in History the faces are matched from the table of that step, not from the one of the shape that is gone: the setup came back too, and it names them by the numbers of then (events.py, "face numbers"). The table goes to disk before anything reads it
    import events
    BACK[0] = None
    if not (t := events.faces_back(P)): return
    BACK[0] = t["from"]
    for f_, d_ in ((path("cad", "faces.json"), t["faces"]), (path("cad", "facemap.json"), t["facemap"])): put(f_, d_)
def carry_ids(old, rows):  # the ids of the faces table `old` for `rows` (face_rows of cad/part.step, gmsh numbers), as facematch.match gives them: {"map": {gmsh number: id}, "kept", "lost": {id: reason}, "next"}. A table made from this very STEP (the stamp in cad/facemap.json fits) keeps its map as it is; any other geometry is matched face by face, by what each face is
    import facematch
    fm = facemap(); mp = {int(k): int(v) for k, v in (fm.get("map") or {}).items()} or {r["id"]: r["id"] for r in rows}
    if fm.get("key") == step_key() and {r["id"] for r in rows} == set(mp) and set(mp.values()) == {f_["id"] for f_ in old}:
        return {"map": mp, "kept": {v: k for k, v in mp.items()}, "lost": {}, "next": max([int(fm.get("next") or 1)] + [v + 1 for v in mp.values()])}
    return facematch.match(old, rows, fm.get("next"))
def cad_params():  # the numbers in cad/params.json this geometry was built from
    if WARM.get("params") is not None: return WARM["params"]
    try: return dims.values(P)
    except dims.DimsError: return {}
def commit_faces(rows, m, keep=False):  # rows (face_rows of cad/part.step, gmsh numbers) become cad/faces.json under the ids of m (carry_ids; None: the numbers are the ids), and cad/facemap.json records how gmsh's numbers map to them. faces.json first: a stop between the two leaves a table without its stamp, which the next run matches again. keep: the table on disk already describes these faces (the same geometry), so only the record is written
    mp = {int(k): int(v) for k, v in m["map"].items()} if m else {r["id"]: r["id"] for r in rows}
    for r in rows: r["id"] = mp[r["id"]]
    rows.sort(key=lambda r: r["id"])
    fm = {"key": step_key(), "next": max([int(m["next"]) if m else 1] + [r["id"] + 1 for r in rows]), "map": {} if all(k == v for k, v in mp.items()) else {str(k): v for k, v in sorted(mp.items())}, "lost": {str(k): v for k, v in (m["lost"] if m else {}).items()}}
    if BACK[0]: fm["from"] = BACK[0]
    if (pr := cad_params()): fm["params"] = pr  # the dimensions this table was made at: sync_faces goes from them to the next ones in smaller steps when one step is too large to match
    if (A := areas.stamps(contract.rj(path("setup.json")), facemap(), None if keep else faces_table() or [])): fm["areas"] = A  # where each circle and box lay on its face before the shape changed (areas.py)
    for f_, d_ in ((path("cad", "faces.json"), rows), (path("cad", "facemap.json"), fm))[keep:]: put(f_, d_)


DRAW_S = 30  # the fine picture of a new shape is given up after this many seconds, for a coarser one
MANY = 1500  # with more faces than this the fine one is not tried: it does not come in that time
def draw_cad(step, split=(), faces=0):
    """(points, triangles, gmsh's face numbers) of the geometry alone. In a process of its own (viz._tessellate_apart): a face gmsh cannot mesh must not end this run."""
    try: r = viz._tessellate_apart(step, split, None, (12, 60), DRAW_S) if faces <= MANY else None
    except subprocess.TimeoutExpired: r = None; faces = MANY + 1
    if faces > MANY: r = viz._tessellate_apart(step, split, None, (12, 60, 150), 240)  # a part with many small roundings on a busy PC: a coarser picture takes a fifth of the time, and the file is not at fault
    if r is None: raise RuntimeError("the file has no surface")
    return r


def save_drawing(out, V, tr, fd, ids={}):
    """draw_cad's shape in the format of viz/<tag>.json (fields {}), so the console can show a model before any FEA."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with oskit.cad_lock(P):
        with open(out + ".new", "w", encoding="utf-8") as f: json.dump({"tag": "cad", "units": "mm, MPa", "vertices": np.round(V, 4).ravel().tolist(), "triangles": tr.ravel().tolist(), "face_ids": [ids.get(i, i) for i in fd.tolist()], "fields": {}, "ranges": {}, "excluded": []}, f, separators=(",", ":"))
        oskit.patient(os.replace, out + ".new", out)
    return len(fd)


def faces_json(split):
    faces_back(); g = load(split, ids=False); pool = ThreadPoolExecutor(1); drawn = pool.submit(draw_cad, path("cad", "part.step"), split, len(g.model.getEntities(2))); pool.shutdown(wait=False); out = face_rows(g); only = drifting(g); g.finalize(); old, m = faces_table(), None
    if old:  # the part was inspected before: a face keeps its id where it is provably the same face (facematch), so a setup made for the geometry before still names the faces it meant. An id that cannot be proven is retired (validate refuses a setup that uses it), never given to another face
        try: m = carry_ids(old, out)
        except Exception as ex_: die(2, "faces", f"the faces of the new geometry could not be compared with the last ones: {ex_}")
        if m["lost"]: log("faces", f"{len(m['lost'])} face id(s) of the geometry before are not in this one and are retired: " + "; ".join(list(m["lost"].values())[:5]))
    try: precise_faces(out, path("cad", "part.step"), only)
    except Exception as ex_: log("faces", f"precise face areas skipped: {ex_}")  # never fatal: the gmsh values stay
    try: log("faces", f"{save_drawing(path('viz', 'cad.json'), *drawn.result(), {int(k): int(v) for k, v in m['map'].items()} if m else {})} triangles -> viz/cad.json")  # the drawing carries the ids too
    except Exception as ex_:  # never fatal, like viz; the drawing of an older shape would show the wrong part, so it goes and the page says that there is none (studio/store.js, noPicture)
        try: os.remove(path("viz", "cad.json"))
        except OSError: pass
        log("faces", f"viz/cad.json failed: {ex_}")
    commit_faces(out, m)  # after the drawing: a face table without one says that there is none
    log("faces", f"{len(out)} faces -> cad/faces.json")


def carry_in_steps(old, rows, need, m, depth=4):
    """The faces the setup uses are not all found after one large change of the dimensions: the same matching once more over the geometries between the last
    dimensions and the new ones, halving a step until every used face is found in it. Returns m unchanged when that proves no more, or cannot be done."""
    import facematch
    a, b = facemap().get("params"), WARM.get("params")
    if not a or not b or a == b: return m
    def at(t):  # the faces of the part at a share t of the way
        f = WARM["between"]({k: v if k not in a else a[k] + t * (v - a[k]) for k, v in b.items()})
        return fresh_rows(f)
    def go(have, t0, t1, end, d, nxt):  # `have` (rows under the part's ids) at t0 -> the match onto `end` at t1
        r = facematch.match(have, end, nxt)
        if d == 0 or not any(i in r["lost"] for i in need): return r
        tm = (t0 + t1) / 2; mid = at(tm); r1 = go(have, t0, tm, mid, d - 1, nxt)
        if any(i in r1["lost"] for i in need): return r1
        r2 = go([{**x, "id": r1["map"][x["id"]]} for x in mid], tm, t1, end, d - 1, r1["next"])
        r2["lost"] = {**r1["lost"], **r2["lost"]}; return r2
    try: r = go(old, 0.0, 1.0, rows, depth, facemap().get("next"))
    except Exception as ex_: log("faces", f"the change could not be followed in smaller steps ({type(ex_).__name__}: {ex_})"); return m
    if any(i in r["lost"] for i in need): return m
    r["kept"] = {v: k for k, v in r["map"].items() if any(o["id"] == v for o in old)}; r["lost"] = {i: w for i, w in r["lost"].items() if i in {o["id"] for o in old}}
    log("faces", "a large change of the dimensions, followed in smaller steps"); return r


def follow(SU):
    """The setup with every circle and box where it belongs on the faces of now (areas.py): a dimension can move the face, and the numbers in setup.json stay as they were typed."""
    if not (L := areas.of(P, SU)): return SU
    if no_ := next((x for x in L if x["why"]), None): die(5, "areas", areas.lost(no_))
    log("faces", "moved with the face: " + ", ".join(sorted({record.rlabel(x["now"]) for x in L}))); return areas.moved(SU, L)


def sync_faces(SU):
    """After cad(), before anything is meshed: keep the Part's face ids on the same physical faces. cad/part.step may hold a new geometry
    (a parameter changed, a new STEP was put in place) while the setup and cad/faces.json name faces by the ids of the geometry before.
    gmsh numbers the faces of every import on its own, so equal numbers prove nothing: the faces are matched by what they are (facematch)
    and the ids carried over (cad/facemap.json, which load() applies). The run stops when a face the setup uses has no proven match: it
    never solves with a region on another face. A part that was never inspected has no table: the first run of a setup that names a face
    makes one from this geometry, where gmsh's numbers are the ids, so the next change of the shape has something to compare with."""
    faces_back(); old = faces_table()
    if old and facemap().get("key") == step_key(): return  # the table was made from this very geometry
    import facematch
    if not old:
        if facematch.face_refs(SU):
            with stage("faces_sync"): rows = cad_rows()
            commit_faces(rows, None)
        return
    with stage("faces_sync"):
        rows = cad_rows(); need = facematch.face_refs(SU); m = carry_ids(old, rows)
        if any(i in m["lost"] for i in need) and WARM.get("between"): m = carry_in_steps(old, rows, need, m)
        try: facematch.require(m["lost"], need)
        except facematch.FaceMatchError as ex: die(5, "faces", str(ex))  # cad/faces.json and cad/facemap.json stay as they were
        if facematch.unchanged(old, rows, m): return commit_faces(rows, m, keep=True)  # the same geometry (a part inspected before this record existed, the same STEP exported again): the table stays as inspect_part wrote it
        commit_faces(rows, m)
    nm = sum(1 for k, v in m["map"].items() if int(k) != int(v) and v in m["kept"])
    log("faces", f"the geometry changed: {len(m['kept'])} of {len(old)} faces keep their ids" + (f" ({nm} of them under another gmsh number)" if nm else "") + (f"; {len(m['lost'])} retired (not used by the setup)" if m["lost"] else "") + (f"; {len(rows) - len(m['kept'])} new" if len(rows) > len(m["kept"]) else ""))


# --- setup validation (exit 5)
MESH_ONLY = [False]  # Build mesh (mode mesh): only what the mesh depends on is read and checked; loads, supports and connections are not needed to mesh

def validate(S):
    e, R, held_ = [], S.get("regions", {}), []
    def refuse(msgs):
        for x in dict.fromkeys(msgs): log("setup", f"invalid setup.json: {x}")  # a load listed in several steps reports once
        sys.exit(5)
    try: import events; FACES = (events.faces_back(P) or {}).get("faces") or json.load(open(path("cad", "faces.json"), encoding="utf-8")); FIDS = {f["id"] for f in FACES}  # known after inspect_part: unknown face ids and planes off the part are refused here, before a run is queued
    except (OSError, ValueError, TypeError, KeyError): FIDS = FACES = None
    try: BB = oskit.load(path("cad", "props.json"))["bbox"]
    except (OSError, ValueError, TypeError, KeyError): BB = None
    def rchk(spec, stack=(), body=None):
        nm = f"region {stack[-1]}" if stack else "a selected region"
        if spec is None: return e.append("no face selected yet; pick the face in the 3D view")
        if isinstance(spec, str):
            if spec == "ALL": return
            if spec not in R: return e.append(f"unknown region {spec!r} (defined regions: {', '.join(sorted(R)) or 'none'}, or ALL)")
            if spec in stack: return e.append(f"region cycle at {spec!r}")
            return rchk(R[spec], stack + (spec,), body)
        if not isinstance(spec, dict): return e.append(f"{nm}: must be a region name or an object such as {{\"plane\": {{\"axis\": \"x\", \"at\": 0}}}}, got {spec!r}")
        body = spec.get("body", body)
        ks = [k for k in spec if k not in ("tol", "body")]
        if len(ks) != 1 or ks[0] not in KINDS: return e.append(f"{nm}: unknown kind {', '.join(ks) or '(none)'}; use one of {', '.join(sorted(KINDS))}")
        k, v = ks[0], spec[ks[0]]
        part = body in (None, "PART")
        if k in ("and", "or", "not"):
            if not v: e.append(f"{nm}: empty {k} list")
            for s_ in v: rchk(s_, stack, body)
        elif k == "faces":
            if not v: e.append(f"{nm}: empty faces list")
            if body in here and FIDS and (bad := [i for i in v if i not in FIDS]): e.append(f"{nm}: unknown face id(s) {bad}; the part's face ids are {min(FIDS)}..{max(FIDS)} (inspect_part lists them)")
        elif k == "point":
            if len(v) != 3: e.append(f"{nm}: point needs [x, y, z]")
        elif k == "box":
            if not v or any(a not in AX for a in v): e.append(f"{nm}: box needs x/y/z ranges")
        else:
            need = {"plane": ("axis", "at"), "cylinder": ("center", "axis", "radius"), "ellipse": ("center", "axis", "a", "b")}[k]
            miss = [n for n in need if n not in v]
            if miss: e.append(f"{nm}: {k} missing {miss}")
            elif v["axis"] not in AX: e.append(f"{nm}: {k} axis must be x, y or z")
            elif k == "plane" and part and BB and isinstance(v["at"], (int, float)):
                i = AX[v["axis"]]; lo, hi = BB[0][i], BB[1][i]; tl = spec.get("tol") or 1e-6 * math.dist(BB[0], BB[1])
                if not lo - tl <= v["at"] <= hi + tl: e.append(f"{nm}: plane {v['axis']}={v['at']:g} is outside the part ({v['axis']} {round(lo, 6) + 0:g} to {round(hi, 6) + 0:g}), so it has no nodes")  # CAD round-off (-3.3e-15) reads as 0
    try:
        contract.upper_all(S)
        import materials
        none_ = [] if S.get("analysis") == "frame" else contract.no_material(S)
        for _, x_, say_ in none_:  # one line for a missing material: a stand-in takes its place, so the rest is still checked and nothing below repeats it
            x_["material"] = materials.fill("A36")
            if not MESH_ONLY[0]: e.append(say_)
        m, mh = S.get("material", {}), S.get("mesh", {})
        here = {None, "PART"} | {x.get("name") for x in S.get("mating_parts", []) if x.get("solid") and not x.get("step")}  # the bodies whose faces are numbered with the part's STEP
        mat_ok = True  # an unknown material name is the one problem; its E/nu/density lines would only repeat it
        try:
            if "material" in S:
                nm_ = m if isinstance(m, str) else m.get("name") if isinstance(m, dict) else None
                if (ech_ := materials.echo(nm_)) and not CHECK: log("setup", f"material {ech_}")  # the name the user gave and the library entry it became
                m = S["material"] = materials.fill(m)  # a name alone gets the library numbers; the user's numbers win
            for x_ in S.get("mating_parts", []):
                if isinstance(x_.get("material"), str) or "E_MPa" not in (x_.get("material") or {"E_MPa": 0}): x_["material"] = materials.fill(x_["material"])  # a mating part's name alone too
        except ValueError as x: e.append(str(x)); mat_ok = False
        for msg_, x_, k_, v_ in contract.unfinished(S):  # a load or a spring without a size: one sentence of its own, and a stand-in so that everything else is still checked
            held_.append((x_, k_, x_.get(k_, held_)))
            if not MESH_ONLY[0]: e.append(msg_)  # a mesh needs no loads
            x_[k_] = v_
        new_ = contract.check_setup(S)  # the keys of CONTRACT.md "More analyses"; its messages stand alone, the checks below would only repeat them in other words
        if contract.mistakes(new_): refuse(e + new_)
        e += new_  # only something still to do: what else is wrong is said now, at the edit that made it, and not at a later one
        OLD_ = ("static", "modal", "buckle", *vibration.KINDS)  # check_setup has checked the bc and load keys of the other analyses
        AN = S.get("analysis", "static"); VIB_, PRE_ = AN in vibration.MODAL, S.get("preload") is not None and AN != "buckle"; N_ = S.get("modes" if VIB_ else "buckle" if AN == "buckle" else "", 0)
        HEAT_, MECH_ = AN in thermal.ANALYSES, AN in ("static", "thermal_stress", "transient"); TIMED_ = HEAT_ or AN == "transient"
        if TIMED_ and mat_ok: thermal.fill(S)
        if mat_ok: nonlinear.fill(S)
        if AN not in OLD_ and not TIMED_: refuse(e + [f"analysis must be one of {', '.join(contract.ANALYSES)}, got {AN!r}"])
        if (VIB_ or AN == "buckle") and not (isinstance(N_, int) and N_ >= 1): e.append(f"{AN} needs {'modes' if VIB_ else 'buckle'} >= 1 (integer)")
        if AN == "modal": e += contract.material_gaps(S)  # check_setup asks it for the others
        steps = S.get("steps"); sn = [s.get("name") for s in steps or []]
        if steps is not None and (AN != "static" or S.get("loads") or not steps or not all(sn) or len(set(sn)) != len(sn)): e.append("steps need static analysis, no top-level loads, and unique names")
        sh = S.get("shell")
        if sh is not None:  # S6 shells: static (single or multi-step), modal, buckle, mesh.local; every feature not built for S6 is refused here
            fs_ = sh.get("faces") if isinstance(sh, dict) else None
            t_ = sh.get("thickness_mm") if isinstance(sh, dict) else None
            if not (fs_ == "all" or isinstance(fs_, list) and fs_ and all(isinstance(f, int) and not isinstance(f, bool) for f in fs_)) or not (isinstance(t_, (int, float)) and not isinstance(t_, bool) and t_ > 0): e.append('shell needs faces: [ids] or "all", and thickness_mm > 0')
            elif isinstance(fs_, list) and FIDS and (bad_s := [f for f in fs_ if f not in FIDS]): e.append(f"shell: unknown face id(s) {bad_s}; the part's face ids are {min(FIDS)}..{max(FIDS)}")
            for k_ in ("mating_parts", "connections", "fatigue", "topology", "optimize", "nonlinear", "fdm", "bolts", "welds"):  # fdm needs the tension on both sides of the sheet, bolts and welds the moment a held edge carries: a shell result has neither
                if S.get(k_): e.append(f"shell does not support {k_}")
            for l in S.get("loads", []) + (S.get("preload") or {}).get("loads", []) + [l_ for s_ in steps or [] if isinstance(s_, dict) for l_ in s_.get("loads", [])]:
                if isinstance(l, dict) and l.get("type") == "centrifugal" and l.get("body", "PART") != "PART": e.append("shell: a centrifugal load has no other body than PART")
            for b in S.get("bcs", []):
                if isinstance(b, dict) and (b.get("coupling") or "cyl" in b): e.append("shell does not support bc coupling or cyl")
        if AN == "thermal": pass
        elif mat_ok and not all(contract._num(m.get(k)) for k in ("E_MPa", "nu")): e.append("material needs numeric E_MPa and nu (e.g. steel E_MPa 200000, nu 0.3)")  # one line for a missing material, not its range lines too
        else:
            if mat_ok and not m["E_MPa"] > 0: e.append("material.E_MPa must be > 0")
            if mat_ok and not 0 <= m["nu"] < 0.5: e.append("material.nu must be in [0, 0.5)")
        if "size_mm" not in mh: e.append('mesh.size_mm is missing: add "mesh": {"size_mm": <element size in mm>} (the console\'s default is the bounding-box diagonal / 30, for a compact part the cube root of its volume / 10)')
        elif not mh.get("size_mm", 0) > 0: e.append("mesh.size_mm must be > 0")
        if not mh.get("refine", 1.5) > 1: e.append("mesh.refine must be > 1")
        if "auto_passes" in mh and not (isinstance(mh["auto_passes"], int) and not isinstance(mh["auto_passes"], bool) and 0 <= mh["auto_passes"] <= 4): e.append("mesh.auto_passes must be a whole number from 0 to 4 (extra mesh passes the engine may add on its own when the result is not converged; default 2, 0 = never)")
        if mh.get("curvature_pts", 0) < 0: e.append("mesh.curvature_pts must be >= 0")
        for r in mh.get("local", []):
            fs, bx, sz = r.get("faces"), r.get("box"), r.get("size_mm"); num = lambda v: isinstance(v, (int, float))
            okf = isinstance(fs, list) and bool(fs) and all(isinstance(f, int) for f in fs)
            okb = isinstance(bx, dict) and bool(bx) and all(k in ("x", "y", "z") and isinstance(v, list) and len(v) == 2 and all(map(num, v)) and v[0] < v[1] for k, v in bx.items())
            if not (okf != okb and num(sz) and sz > 0): e.append(f"bad mesh.local entry {r} (need faces: [ids] or box: {{axis: [min, max]}}, and size_mm > 0)")
        for s in mh.get("split_planes", []):
            if s.get("axis") not in AX or "at" not in s: e.append(f"bad split plane {s}")
        mps, cn = S.get("mating_parts", []), S.get("connections", []); bn = {"PART", "*"} | {mp.get("name") for mp in mps}
        for n_ in list(R) + [x_.get("name") for x_ in (*mps, *cn, *S.get("bcs", []), *S.get("loads", []), *(S.get("preload") or {}).get("loads", []), *[l_ for s_ in S.get("steps") or [] if isinstance(s_, dict) for l_ in s_.get("loads", [])]) if isinstance(x_, dict) and x_.get("name") is not None]:  # these names are written into the CalculiX deck (NSET, ELSET, SURFACE, MATERIAL, TIE names) or a mesh path: a newline, comma, space or slash could add deck lines or leave the part folder
            if not name_ok(n_): e.append(f"name {n_!r} is not allowed: a name is 1 to 80 characters with no control character (newline, tab), comma, = , / or \\")
        e += name_clash(S)
        def bchk(spec, where):  # body modifiers name a known body, at any depth; where names the region or connection that holds it
            if isinstance(spec, dict):
                if spec.get("body", "PART") not in bn: e.append(f"unknown body {spec['body']!r} in {where} (bodies: {', '.join(sorted(bn))})")
                for k_, v_ in spec.items():
                    if k_ in ("and", "or", "not"): [bchk(x, where) for x in v_]
        for mp in mps:
            mm = mp.get("material", {})
            if not mp.get("name") or mp["name"] in ("PART", "*", "EALL") or not (mp.get("step") or mp.get("solid")): e.append(f"mating part needs a unique name and a step file, or the number of a solid of the part's own STEP (\"solid\"): {mp}")
            elif not mp.get("step"): pass  # a solid of the part's own STEP: assembly.check
            elif not safe_rel(mp["step"]): e.append(f"mating part {mp['name']}: step {mp['step']!r} must be a file inside the part folder (no absolute path, no ..)")
            elif not os.path.exists(path(mp["step"])): e.append(f"mating part {mp['name']}: {mp['step']} not found")
            if AN != "thermal" and (not mm.get("E_MPa", 0) > 0 or not 0 <= mm.get("nu", -1) < 0.5): e.append(f"mating part {mp.get('name')}: material needs E_MPa > 0, nu in [0, 0.5)")
            if not mp.get("mesh_scale", 1.0) > 0: e.append(f"mating part {mp.get('name')}: mesh_scale must be > 0")
            if mp.get("criteria") and not MECH_: e.append(f"mating part {mp.get('name')}: criteria need stresses, so a static or thermal_stress analysis")
            for r in (mp.get("criteria") or {}).get("exclude", []): r = zones.entry(r)[0]; rchk(r, body=mp.get("name")); bchk(r, f"the criteria of mating part {mp.get('name')}")
        e += assembly.check(S, P)
        if len({mp.get("name") for mp in mps}) != len(mps): e.append("mating part names must be unique")
        for n, spec in R.items(): bchk(spec, f"region {n}")
        for n, spec in R.items(): rchk(n)
        cnn = [c.get("name") for c in cn]
        if cn and (AN != "static" and not TIMED_ and not PRE_ and any(c.get("type") != "bonded" for c in cn)): e.append("contact, bolt and pin connections need static analysis" + (' or a "preload" block, whose static step closes them before the vibration ("preload": {"loads": []} tightens the bolts only)' if VIB_ else ""))
        if AN == "transient" and not PRE_ and any(c.get("type") == "bolt" for c in cn): e.append('a bolt in a transient analysis is tightened before the motion starts: add "preload": {"loads": []}')
        if AN == "thermal_stress" and any(c.get("type") == "bolt" for c in cn): e.append("a thermal_stress analysis takes no bolt connection: the bolt spring does not expand with temperature, so its clamp force would be wrong. Model the bolt as a mating part with bonded or contact connections")
        if len({"".join(str(n).split()).upper() for n in cnn}) != len(cnn) or not all(cnn): e.append("connections need unique names (blanks and capitals make no difference)")  # as the solver reads them
        for c in cn:
            ty = c.get("type"); rk = {"bonded": ("a", "b"), "contact": ("a", "b"), "bolt": ("head", "thread"), "pin": ("a", "b")}.get(ty)
            if not rk: e.append(f"connection {c.get('name')}: unknown type {ty!r}"); continue
            for k_ in rk:
                if k_ not in c: e.append(f"connection {c['name']}: missing {k_!r}")
                else:
                    n0_ = len(e); rchk(c[k_]); e[n0_:] = [f"connection {c['name']} {k_}: {x}" for x in e[n0_:]]  # name the connection side, not the raw region
                    bchk(c[k_], f"connection {c['name']} {k_}")
            if ty == "bolt":
                miss_ = [k_ for k_ in ("d_mm", "preload_N") if k_ not in c]
                if miss_: e.append(f"bolt {c['name']}: {' and '.join(miss_)} missing")
                elif not (c["d_mm"] > 0 and c["preload_N"] > 0 and c.get("E_MPa", 1) > 0): e.append(f"bolt {c['name']}: d_mm and preload_N must be > 0")
                e += [f"bolt {c['name']}: {k_} is the outer diameter of the {w_}, or of the washer under it, in mm: larger than d_mm" for k_, w_ in (("head_mm", "head"), ("nut_mm", "nut")) if c.get(k_) is not None and not (contract._num(c[k_]) and c[k_] > c.get("d_mm", 0))]
                if c.get("nut") not in (None, "wall", "ring"): e.append(f"bolt {c['name']}: nut is \"wall\" (the wall of the hole holds the nut end) or \"ring\" (the flat ring under the nut)")
            if ty == "contact" and (not c.get("friction", 0) >= 0 or not (c.get("stiffness") is None or c["stiffness"] > 0)): e.append(f"contact {c['name']}: friction >= 0 and stiffness > 0")
            if ty == "pin" and (not c.get("dofs") or not set(c["dofs"]) <= {1, 2, 3} or not (c.get("k_N_per_mm") is None or c["k_N_per_mm"] > 0)): e.append(f"pin {c['name']}: dofs must be a subset of 1..3 and k_N_per_mm null or > 0")
            if ty == "bonded" and not c.get("tol_mm", 1) > 0: e.append(f"bonded {c['name']}: tol_mm must be > 0")
        free_ = AN == "modal" and not PRE_  # a part with no support is a normal vibration case: six rigid-body modes, then the first real one
        S.setdefault("bcs", [])  # the run reads it without asking: no support is also a normal thermal setup (heat may come and go through the air alone) and a mesh alone
        if free_ and not S["bcs"] and isinstance(N_, int) and 1 <= N_ < 7: e.append(contract.FREE_MODES)
        if not (S.get("bcs") if AN != "thermal_stress" else any("dofs" in b for b in S.get("bcs", []))) and AN != "thermal" and not free_ and not MESH_ONLY[0]: e.append("no bcs (rigid body motion)")  # Build mesh meshes the part before any support or load exists
        def offface(spec, seen=()):  # a support region that is one plane lying on no CAD face cuts through the solid: it holds only the nodes that happen to sit on it (a line), a singular support
            if isinstance(spec, str) and spec in R and spec not in seen: return offface(R[spec], seen + (spec,))
            pl = spec.get("plane") if isinstance(spec, dict) and set(spec) <= {"plane", "tol", "body"} and spec.get("body") in (None, "PART") else None
            if not (isinstance(pl, dict) and pl.get("axis") in AX and isinstance(pl.get("at"), (int, float)) and FACES and BB): return None
            i = AX[pl["axis"]]; tl = max(spec.get("tol") or 0, 1e-3 * math.dist(BB[0], BB[1]))
            if not BB[0][i] - tl <= pl["at"] <= BB[1][i] + tl: return None  # a plane that misses the part has no nodes; the region check says so
            bbs =[f.get("bbox") for f in FACES if isinstance(f, dict) and isinstance(f.get("bbox"), list) and len(f["bbox"]) == 6]
            if len(bbs) < len(FACES) or any(abs(b_[i] - pl["at"]) <= tl and abs(b_[i + 3] - pl["at"]) <= tl for b_ in bbs): return None
            return f"plane {pl['axis']}={pl['at']:g}"
        for b in S.get("bcs", []):
            rchk(b["region"]); bchk(b["region"], f"support {b.get('name') or rlabel(b['region'])}")
            if AN in OLD_ and (bad_b_ := [k for k in b if k not in BC_KEYS]): e.append(f"bc {b.get('name') or json.dumps(b['region'])}: unknown key {', '.join(map(json.dumps, bad_b_))}; a bc takes {', '.join(sorted(BC_KEYS))}")  # one key table (BC_KEYS), any other key is refused
            if not sh and (pw_ := offface(b["region"])): e.append(f"bc {b.get('name') or rlabel(b['region']) if not isinstance(b['region'], str) else b['region']}: {pw_} lies on no CAD face of the part (it cuts through the solid), so it holds only the mesh nodes that happen to sit on that plane, a line of nodes: a singular support whose stress grows without bound as the mesh refines. Hold a face instead (\"faces\": [ids] from inspect_part), or put the plane on a flat face")
            if HEAT_ and "dofs" not in b: continue
            if b.get("coupling") not in (None, "distributing", "kinematic"): e.append(f"bc coupling must be distributing or kinematic, got {b['coupling']!r}")
            ok = {1, 2, 3, 4, 5, 6} if b.get("coupling") or sh else {1, 2, 3}
            if not b["dofs"] or not set(b["dofs"]) <= ok: e.append(f"bc dofs {b['dofs']} not in {'1..6' if b.get('coupling') else '1..3 (add a coupling for rotations)'}")
            if b.get("coupling") and ("cyl" in b or not MECH_ and AN not in vibration.KINDS and not PRE_): e.append("coupling bcs cannot use cyl and need static analysis" + (' or a "preload" block' if VIB_ else ""))
            if "cyl" in b and (b["cyl"].get("axis") not in AX or len(b["cyl"].get("center", [])) != 3): e.append(f"bc cyl needs axis x|y|z and a 3D center, got {b['cyl']}")
        prl_ = (S.get("preload") or {}).get("loads", []); loads = S.get("loads", []) + [l for s in steps or [] for l in s.get("loads", [])] + prl_
        if AN == "buckle" and not S.get("loads") and not MESH_ONLY[0]: e.append(contract.BUCKLE_PRE if prl_ else "buckle needs loads")
        lab_ = [f"loads[{i}]" for i in range(len(S.get("loads", [])))] + [f"steps[{j}] loads[{i}]" for j, s in enumerate(steps or []) for i in range(len(s.get("loads", [])))] + [f"preload.loads[{i}]" for i in range(len(prl_))]
        for w_, ls_ in [("loads", S.get("loads", [])), *((f"steps[{j}]", s.get("loads", [])) for j, s in enumerate(steps or [])), ("preload", prl_)]:
            sp_ = [(l.get("body"), l.get("axis"), l.get("center", [0, 0, 0])) for l in ls_ if isinstance(l, dict) and l.get("type") == "centrifugal"]
            if any(a_ != b_ and (not mps or None in (a_[0], b_[0]) or a_[0] == b_[0]) for i, a_ in enumerate(sp_) for b_ in sp_[:i]): e.append(f"{w_}: a body can turn about one axis only at a time. Give its centrifugal loads the same body, axis and center, or put each one in a load case of its own")
        LKEYS = {"force": "vector", "distributed": "vector", "pressure": "p_MPa", "bearing": "force"}  # the one value key each load type needs (CONTRACT.md)
        for lb_, l in zip(lab_, loads):  # a missing key names the load and what it needs, not a raw KeyError
            wh_ = f"{lb_} ({l.get('type', '?')}{' on ' + json.dumps(l['region']) if 'region' in l else ''})" if isinstance(l, dict) else lb_
            if not isinstance(l, dict) or "type" not in l: e.append(f"{wh_}: needs \"type\" (force, pressure, distributed, remote, bearing, centrifugal, gravity or move)"); continue
            stat_ = MECH_ or lb_.startswith("preload"); whole_ = l["type"] in supports.NO_REGION or l["type"] == "base_accel" and AN in ("harmonic", "transient")  # no region
            if HEAT_ and l["type"] in thermal.LOADS:
                if "region" in l: rchk(l["region"]); bchk(l["region"], f"load {l.get('name') or lb_}")
                elif l.get("body") not in bn - {"*"}: e.append(f"{wh_}: body {l.get('body')!r} is not PART or a mating part")
                continue
            if not whole_ and "region" not in l: e.append(f"{wh_}: needs \"region\" (a region name or a region object)"); continue
            if AN in OLD_ and AN not in vibration.KINDS and l["type"] in LOAD_KEYS and (bad_l := [k for k in l if k not in LOAD_KEYS[l["type"]] | LOAD_COMMON]): e.append(f"{wh_}: unknown key {', '.join(map(json.dumps, bad_l))}; a {l['type']} load takes {', '.join(sorted(LOAD_KEYS[l['type']] | LOAD_COMMON))}")  # the one key table (LOAD_KEYS) names what each load type reads
            if (vk_ := LKEYS.get(l["type"])) and vk_ not in l and "depth" not in l:
                e.append(f"{wh_}: needs {json.dumps(vk_)}: " + ("a pressure in MPa (positive pushes into the surface)" if vk_ == "p_MPa" else "[Fx, Fy, Fz] in N")); continue
            if not whole_: rchk(l["region"]); bchk(l["region"], f"load {l.get('name') or lb_}")
            if l["type"] == "centrifugal":  # body load on every element (or one body): rotation about an axis, ccx *DLOAD CENTRIF
                ax_, ct_ = l.get("axis"), l.get("center", [0, 0, 0])
                if ("omega_rad_s" in l) == ("rpm" in l) or not isinstance(l.get("omega_rad_s", l.get("rpm")), (int, float)): e.append("centrifugal load needs exactly one of omega_rad_s or rpm (a number)")
                if not contract._dir(ax_) or not contract._vec(ct_): e.append("centrifugal load needs axis of 3 numbers (not all 0) and center of 3 numbers")
                if l.get("body", "PART") not in bn - {"*"}: e.append(f"centrifugal body {l['body']!r} is not PART or a mating part")
                if not stat_: e.append("centrifugal loads need static analysis" + (' or belong in "preload"' if VIB_ else ""))
                mt = {"PART": m, **{mp.get("name"): mp.get("material", {}) for mp in mps}}  # no "body" = every body
                if not all(mt[b].get("density_t_mm3", 0) > 0 for b in ([l["body"]] if "body" in l else mt) if b in mt): e.append("centrifugal needs density_t_mm3 > 0 on the material of every loaded body")
            elif l["type"] == "remote":
                if len(l.get("force", [0, 0, 0])) != 3 or len(l.get("moment", [0, 0, 0])) != 3 or len(l.get("at", [0, 0, 0])) != 3 or l.get("coupling", "distributing") not in ("distributing", "kinematic"): e.append("remote load needs force/moment/at of 3 numbers and coupling distributing or kinematic")
                if not stat_ and AN != "harmonic": e.append("remote loads need static analysis" + (' or belong in "preload"' if VIB_ else ""))
            elif l["type"] == "joint": e += split_.problems(P, wh_, l)
            elif whole_: pass  # base_accel: contract.check_setup has checked it
            elif l["type"] == "bearing" and len(l.get("force", [])) != 3: e.append("bearing load needs force of 3 numbers")
            elif l["type"] in ("force", "distributed") and not (isinstance(l["vector"], list) and len(l["vector"]) == 3 and all(isinstance(x, (int, float)) for x in l["vector"])): e.append(f"{wh_}: vector needs 3 numbers [Fx, Fy, Fz] in N")
            elif l["type"] not in ("force", "pressure", "distributed", "remote", "bearing", "centrifugal", "gravity", "move", "joint"): e.append(f"unknown load type {l['type']!r}; use one of force, pressure, distributed, remote, bearing, centrifugal, gravity, move")  # the valid types, as the unknown-region-kind message lists its kinds
        pr = S.get("probes", {}); pn = set(pr) | {f"{'f' if VIB_ else 'bf'}{k}" for k in range(1, (N_ if VIB_ or AN == "buckle" else 0) + 1)}
        for n, p in pr.items():
            if p.get("field") in ("F", "BF"):
                if VIB_ != (p["field"] == "F") or AN == "static" or not 1 <= p.get("mode", 0) <= N_: e.append(f"probe {n}: bad F/BF field or mode for {AN}")
                continue
            if AN not in ("static", *vibration.KINDS) and not TIMED_: e.append(f"probe {n}: only F/BF probes in {AN}"); continue
            rchk(p["region"])
            if TIMED_:  # field and comp are checked in contract.check_setup
                if p["reduce"] not in REDUCE: e.append(f"probe {n}: bad reduce")
                if "step" in p: e.append(f'probe {n}: a {AN} analysis has no steps; use "time"')
                continue
            if AN != "static": continue  # contract.check_setup has checked its field, component and reduce
            if p["field"] not in ("E", "PE") and (p["field"] not in COMPS or p["comp"] not in COMPS[p["field"]]): e.append(f"probe {n}: bad field/comp")
            if p["reduce"] not in REDUCE: e.append(f"probe {n}: bad reduce")
            if "step" in p and p["step"] not in sn + [c_.get("name") for c_ in S.get("combinations") or [] if isinstance(c_, dict)] + ([connections.PRE] if any(c.get("type") == "bolt" for c in cn) else []): e.append(f"probe {n}: unknown step {p['step']!r}")
        cv, cr = S.get("convergence", {}), S.get("criteria")
        e += [f"convergence probe {n!r} not in probes" for n in cv.get("probes", []) if n not in pn]
        for c in S.get("checks", []):
            if c["probe"] not in pn: e.append(f"check probe {c['probe']!r} not in probes")
            if "max" in c:  # a limit, not a known value: the largest the probe may read
                if isinstance(c["max"], bool) or not isinstance(c["max"], (int, float)) or not 0 < c["max"] < float("inf"): e.append(f"check {c['probe']}: max must be a number above 0")
                if "target" in c or "tol_pct" in c: e.append(f"check {c['probe']}: give either max, or target and tol_pct")
            elif not c.get("target") or not c.get("tol_pct", 0) > 0: e.append(f"check {c['probe']}: needs nonzero target and tol_pct > 0")
        # a buckle run takes criteria.buckle_required (the lowest positive buckling factor must reach it), as a frame does
        if cr and AN == "buckle":
            if set(cr) - {"buckle_required"}: e.append(f"criteria for a buckle analysis take only buckle_required (got {', '.join(sorted(set(cr) - {'buckle_required'}))})")
            if not (isinstance(cr.get("buckle_required"), (int, float)) and not isinstance(cr.get("buckle_required"), bool) and cr["buckle_required"] > 0): e.append("criteria.buckle_required must be a number > 0")
        elif cr and AN == "modal": pass  # contract.check_setup has checked criteria.keep_away
        elif cr and not MECH_ and not HEAT_ and AN not in vibration.KINDS: e.append("criteria only apply to static, buckle, modal, thermal, thermal_stress, transient, harmonic, random and shock analyses (buckle: criteria.buckle_required, modal: criteria.keep_away)")
        elif cr and ("stress_probe" in cr or not HEAT_ and ("sf_required" in cr or "plastic_strain_max" not in cr)):
            if cr.get("stress_probe") not in pr: e.append(f"criteria stress_probe {cr.get('stress_probe')!r} not in probes")
            elif msg_ := strength.probe_problem(m, cr["stress_probe"], pr[cr["stress_probe"]]): e.append(msg_)
            if not strength.ruled(m) and not (strength.limit(m) or 0) > 0: e.append(strength.missing(m))  # a brittle or a fibre one: strength.problems
            if not cr.get("sf_required", 0) > 0: e.append("criteria.sf_required must be > 0")
            for r in cr.get("exclude", []):
                r = zones.entry(r)[0]; rchk(r)  # with or without a distance around it
                # the verdict stress covers the Part only (every Mating Part node is left out already), so a mating-part region here changes nothing
                r_, seen_ = r, set()
                while isinstance(r_, str) and r_ in R and r_ not in seen_: seen_.add(r_); r_ = R[r_]
                if isinstance(r_, dict) and r_.get("body") not in (None, "PART", "*"):
                    e.append(f"criteria.exclude {rlabel(r)}: it is on mating part {r_['body']}, but these criteria cover the Part only, so excluding it changes nothing; put it in the criteria of that mating part")
        fa = S.get("fatigue")
        if fa and AN != "static": e.append("fatigue only applies to static analysis")
        elif fa:
            fs = fa.get("steps") or sn
            if sh is not None: pass  # refused above
            elif len(sn) < 2 or len(set(fs)) < 2 or not set(fs) <= set(sn): e.append(f"fatigue needs >= 2 different ones of the setup steps {sn}, got {fs}")
            if not all(isinstance(v_, (int, float)) and not isinstance(v_, bool) and math.isfinite(v_) and v_ > 0 for v_ in (fa.get("Sf_MPa"), fa.get("Sut_MPa"))): e.append("fatigue needs finite Sf_MPa > 0 and Sut_MPa > 0")  # an infinite strength would read every part as lasting forever
            if not fa.get("sf_required", 1) > 0: e.append("fatigue.sf_required must be > 0")
        fd = S.get("fdm")
        if fd and AN != "static": e.append("fdm only applies to static analysis")
        elif fd:
            import fdm
            try: fdm.params(S)
            except ValueError as x: e.append(str(x))
        for r in (S.get("topology") or {}).get("keep", []): rchk(r)
    except KeyError as ex: e.append(f"malformed setup: a required key {ex} is missing (see the setup reference in get_workflow)")
    except (TypeError, AttributeError) as ex: e.append(f"malformed setup: {type(ex).__name__} {ex}")
    if contract.draft(e) and not MESH_ONLY[0]: e += supports.held_setup(S, FACES, rlabel, [x_ for x_, _, _ in held_])  # a load whose every face a support holds in the load's direction; said also while something else is still missing
    if not e and not MESH_ONLY[0] and AN != "thermal": e += assembly.floating(S)
    if not e and not MESH_ONLY[0] and AN in thermal.ANALYSES: e += assembly.no_way_out(S)
    if contract.draft(e) and CHECK and cad_stands(): e += assembly.apart(S, P)  # a run measures them once its CAD is built (bonds_ready)
    if not S.get("shell") and AN != "frame" and cad_stands() and surfaces_only(): e.insert(0, contract.BARE)
    if e: refuse(e)
    for x_, k_, v_ in held_:
        if v_ is held_: del x_[k_]
        else: x_[k_] = v_
    for _, x_, _ in none_: x_["material"] = {}  # Build mesh: a mesh asks for no material, and the stand-in is not the part's

def eq_comp_pct(Ma, dM, scale=0.0):  # per-component moment residual in % of that applied component (None where the applied component is under 5% of |Ma|, or |Ma| is numerical noise under 1e-4 of scale = max(|Ma|, |Fa| * model diagonal)): the norm metric hides a residual in one weak component
    n = np.linalg.norm(Ma)
    return [float(100 * abs(d) / abs(m)) if n > 1e-4 * scale and n > 0 and abs(m) >= 0.05 * n else None for m, d in zip(Ma, dM)]


def curv_pts(cp, rf=1.0):  # Gmsh MeshSizeFromCurvature is an integer (elements per 2*pi); scale fine by rf and bump by at least +1 so floats like 1*1.3 never truncate back to coarse
    if not cp: return 0
    base = max(int(round(cp)), 1)
    return base if rf == 1.0 or base < 16 else max(int(round(base * rf)), base + 1 if rf > 1 else 16)  # Gmsh floors 1..16 at 16 per circle and 2 meshed coarser than 1: below 16 keep the value, size_mm refines


def peak_rss(pr_, peak, end):  # samples a running solver's memory (peak working set on Windows, resident size elsewhere) into peak until its job ends; ccx's is PEAK, which prev_peak() hands to the next run's estimate
    try:
        import psutil; p = psutil.Process(pr_.pid)
        while p.is_running() and (os.name == "nt" or p.status() != psutil.STATUS_ZOMBIE):  # Windows has no zombies, and there status() reads the list of all processes: 15 ms
            mi = p.memory_info(); peak[0] = max(peak[0], getattr(mi, "peak_wset", 0), mi.rss)
            if end.wait(0.25): break
    except Exception: pass


def lowest_buckle(bfs):  # the one answer to "which buckling factor governs": {"mode": k, "factor": b} for the lowest factor >= 0.01 (bf1 = index 0), None when no positive factor. A negative factor is the buckling mode of the REVERSED load and a factor near zero a rigid-body mode, so neither governs
    pos = [(k + 1, b) for k, b in enumerate(bfs or []) if b is not None and b >= 0.01]
    if not pos: return None
    k, b = min(pos, key=lambda x: x[1]); return {"mode": k, "factor": b}


def mode_spread(blocks):  # for each mode shape block (rows [node, ux, uy, uz]): (nodes moving over 10% of the mode's peak, all nodes, peak node). A mode that only a handful of nodes carry is local: usually a mesh artefact (an inverted or sliver element on a thin wall), not the part's mode
    out = []
    for b in blocks:
        u = np.linalg.norm(np.asarray(b, float)[:, 1:4], axis=1)
        out.append((int((u > 0.1 * u.max()).sum()) if u.size and u.max() > 0 else 0, int(u.size), int(b[int(np.argmax(u)), 0]) if u.size else None))
    return out

def mode_where(b, X, used, fn, size, local=None):  # where a local mode sits, in terms the user can act on: the peak node's xyz, the CAD faces (inspect_part ids) its moving nodes lie on, and a ready mesh.local entry (a box around the moving nodes, and the faces form)
    b = np.asarray(b, float)
    u = np.linalg.norm(b[:, 1:4], axis=1) if b.size else np.zeros(0)
    if not u.size or u.max() <= 0: return ""
    mv = b[u > 0.1 * u.max(), 0].astype(np.int64); pk = int(b[int(np.argmax(u)), 0])
    r_ = np.clip(np.searchsorted(used, mv), 0, len(used) - 1); r_ = r_[used[r_] == mv]
    if not len(r_): return ""
    P = X[r_]; pr = min(int(np.searchsorted(used, pk)), len(used) - 1); c = X[pr] if used[pr] == pk else P.mean(0)
    ms = {int(x) for x in mv}
    fc = sorted(((len(ms & set(ns)), t) for t, ns in (fn or {}).items() if isinstance(t, (int, np.integer))), reverse=True)
    fc = sorted(int(t) for n, t in fc[:4] if n)
    # a user mesh.local already covering the spot (its box holds the peak, or its faces are the mode's) sets the size there, so the
    # advice refines from it, and says the mode stayed after that refinement (likely a CAD sliver or thin wall, not a mesh-size matter)
    def covers(l):
        bx = l.get("box") if isinstance(l, dict) else None
        if isinstance(bx, dict) and all(isinstance(bx.get(a), (list, tuple)) and len(bx[a]) == 2 for a in "xyz"):
            return all(min(bx[a]) - 1e-6 <= c[i] <= max(bx[a]) + 1e-6 for i, a in enumerate("xyz"))
        return isinstance(l, dict) and isinstance(l.get("faces"), list) and bool(set(fc) & {f_ for f_ in l["faces"] if isinstance(f_, int)})
    have = [float(l["size_mm"]) for l in local or [] if isinstance(l, dict) and not l.get("auto") and isinstance(l.get("size_mm"), (int, float)) and l["size_mm"] > 0 and covers(l)]
    h0 = min([size] + have)
    s = max(round(h0 / 3, 2), 0.05); pad = max(h0, 1e-3)
    sp_ = viz.clusters(P, int(np.argmin(np.linalg.norm(P - c, axis=1))), 2 * size)  # one small box per spot the mode moves, not one box over all of them
    box = [{a: [round(float(P[ix, i].min() - pad), 2), round(float(P[ix, i].max() + pad), 2)] for i, a in enumerate("xyz")} for ix in sp_]
    loc = json.dumps([{"box": bx, "size_mm": s} for bx in box]) + (f" or [{{\"faces\": {fc}, \"size_mm\": {s}}}]" if fc else "")
    at_ = f"at ({c[0]:.4g}, {c[1]:.4g}, {c[2]:.4g}) mm" + (f" on CAD face{'s' if len(fc) > 1 else ''} {', '.join(map(str, fc))}" if fc else "")
    if h0 < size - 1e-9:
        return at_ + f"; a mesh.local of {h0:g} mm is already there and the mode stayed, so it is most likely a CAD sliver or thin wall, not a mesh size matter: fix it in CAD, or to check, add mesh.local {loc} (a third of that size); a factor that keeps falling as the mesh refines there is the artefact, not the part"
    return at_ + f"; add mesh.local {loc} there, or fix a sliver or thin wall in CAD"

def mode_wheres(mb, spr, X, used, fn, SU):  # mode_where for each local mode (blocks with 0 < nodes <= the local limit), "" for the rest
    return [mode_where(b_, X, used, fn, SU["mesh"]["size_mm"], (SU.get("mesh") or {}).get("local")) if 0 < n_ <= max(50, 0.001 * t_) else "" for b_, (n_, t_, _) in zip(mb, spr)]


def plausibility(diag, umax=None, free=(), contacts=None, load=0.0, stress=None, yld=None, bfs=None, inv=None, an="static", spread=None, where=None, peaks=None, near=None, freqs=None):  # freqs = modal frequencies f1..fN in Hz; where: per mode, mode_where text that locates a local mode # end-of-level sanity of a result (pure function of numbers): [{code, msg}] for each way a finished run can be nonsense; contacts = {name: [normal force per step]}, load = largest applied force (or moment / diag); bfs = buckling factors bf1..bfN (bf1 alone also works)
    f = []
    if free: f += [{"code": "free_body", "msg": f"body {n_} has no support, bonded tie or bolt to a held body; it is held only by contact pairs or pins, so it can drift or spin until contact closes and ccx may stop with no convergence (add a support, a zero-gap fit or a weak spring)"} for n_ in free]
    if umax is not None and umax > diag: f.append({"code": "displacement", "msg": f"largest displacement {umax:.4g} mm exceeds the model size {diag:.4g} mm: " + (f"the load is far too large for this part (its stress is {stress / yld:.3g} times the yield), so check its size and its unit (N, MPa); or " if stress and yld and stress > 10 * yld else "") + "a body has moved away (a contact that never closed, a weak spring, or a free body), so the stresses and contact forces mean nothing"})
    bl = [(k + 1, b) for k, b in enumerate(bfs or []) if b is not None]
    rig = [(k, b) for k, b in bl if abs(b) < 0.01]; pos = [(k, b) for k, b in bl if b >= 0.01]; neg = [(k, b) for k, b in bl if b <= -0.01]
    # a factor near zero (either sign) is a rigid-body mode; a negative factor is a buckling mode of the REVERSED load, never a rigid-body mode
    if rig: f.append({"code": "buckle_rigid", "mode": rig[0][0], "msg": f"buckling load factor bf{rig[0][0]} {rig[0][1]:.4g} is near zero: this is a rigid-body or free-body mode (a part with no support, or a mating part with no connection), not a buckling load (a flagged level fails the overall result)"})
    elif pos and min(b for _, b in pos) < 1:
        k, b = min(pos, key=lambda x: x[1]); f.append({"code": "buckle", "msg": f"lowest positive buckling load factor bf{k} {b:.4g} is below 1: the part buckles under the applied load (a flagged level fails the overall result)"})
    if neg and not rig and max(b for _, b in neg) > -1:
        k, b = max(neg, key=lambda x: x[1]); f.append({"code": "buckle_reversed", "msg": f"buckling load factor bf{k} {b:.4g} is negative and above -1: the part buckles only if the load is reversed, at {abs(b):.4g} times the applied load (a risk note: it does not fail the result; check the load can never reverse)"})
    fq = [(k + 1, v) for k, v in enumerate(freqs or []) if v is not None]
    # a modal frequency near zero is a rigid-body mode (the supports leave the part free to move): under 1e-3 of the highest extracted frequency plus a 0.01 Hz floor (the floor also catches a run where every mode is rigid); a NaN or negative one (a negative eigenvalue) is the same
    if fq:
        fmax_ = max([v for _, v in fq if np.isfinite(v)] or [0.0]); thr_ = 1e-3 * fmax_ + 0.01
        rg_ = [(k, v) for k, v in fq if not np.isfinite(v) or v < thr_]
        if rg_: f.append({"code": "modal_rigid", "mode": rg_[0][0], "msg": f"modal frequency f{rg_[0][0]} {rg_[0][1]:.4g} Hz is near zero: the part can move freely as a rigid body (no support, or a mating part with no connection), so this is not a vibration mode: add or fix supports (a flagged level fails the overall result)"})
    if load > 0:
        for n_, v_ in (contacts or {}).items():
            if v_ and max(abs(x) for x in v_) < 1e-4 * load: f.append({"code": "contact_open", "msg": f"contact {n_} carries no normal force in any step (largest {max(abs(x) for x in v_):.3g} N for an applied load of {load:.3g} N): it never closed (fine for a stop or overload pair; if it should carry load, the gap or the load is wrong)"})
    if stress is not None and yld and stress < 1e-4 * yld: f.append({"code": "no_load_path", "msg": f"governing stress {stress:.3g} MPa is under 1e-4 of the yield {yld:g} MPa: the applied load is not reaching the part (a contact that never closed, a body held by nothing, or a load on the wrong region)"})
    if inv and inv[1] and inv[0] > 0.01 * inv[1]: f.append({"code": "mesh_inverted", "msg": f"{inv[0]} of {inv[1]} curved tet10 elements ({100 * inv[0] / inv[1]:.1f}%) were inverted and their midside nodes set straight: a thin wall (or small fillets on curved faces) makes the mesh too coarse for its curved faces, so " + {"buckle": "the buckling factors and mode shapes there are less reliable", "modal": "the frequencies and mode shapes there are less reliable"}.get(an, "the stress there is less reliable")})  # > 1% of the elements; words for what the run reports
    elif inv and len(inv) > 2: f.append({"code": "mesh_inverted", "msg": f"the elements are too long for the round at {', '.join(inv[2:])}: they cut off more than a quarter of the thickness there, so the part is softer in the calculation than it is"})
    pre_ = "bf" if an == "buckle" else "f"
    for k, (n_, tot_, nd_) in enumerate(spread or []):  # a mode carried by a few nodes (at most 50, or 0.1% of the nodes on a big mesh)
        if tot_ and 0 < n_ <= max(50, 0.001 * tot_):
            v_ = (bfs or [])[k] if an == "buckle" and k < len(bfs or []) else None
            w_ = (where or [])[k] if k < len(where or []) else ""
            f.append({"code": "mode_local", "mode": k + 1, "node": nd_, "msg": f"mode {k + 1}{f' ({pre_}{k + 1} {v_:.5g})' if v_ is not None else ''} is local: only {n_} of {tot_} nodes move more than 10% of its peak (node {nd_}{', ' + w_.split(';')[0] if w_ else ''}). A mode confined to a few nodes is usually a mesh artefact (an inverted or sliver element, a thin wall meshed too coarsely), not a mode of the part: refine the mesh there ({w_.split('; ', 1)[1] if w_ and '; ' in w_ else 'mesh.local on those faces'}) before trusting {pre_}{k + 1}"})
    # a mode that peaks where a local mode peaks (within `near` mm, two mesh sizes) is driven by the same spot: flag it too, so no
    # factor is trusted that the same artefact carries. peaks = per mode the peak node's xyz (None when unknown)
    lm_ = {x["mode"] for x in f if x["code"] == "mode_local"}
    if lm_ and peaks and near:
        for k, pk in enumerate(peaks):
            if k + 1 in lm_ or pk is None: continue
            m_ = next((m for m in sorted(lm_) if m - 1 < len(peaks) and peaks[m - 1] is not None and math.dist(pk, peaks[m - 1]) <= near), None)
            if m_ is None: continue
            v_ = (bfs or [])[k] if an == "buckle" and k < len(bfs or []) else None
            w_ = (where or [])[m_ - 1] if m_ - 1 < len(where or []) else ""
            f.append({"code": "mode_local", "mode": k + 1, "node": spread[k][2] if k < len(spread or []) else None, "msg": f"mode {k + 1}{f' ({pre_}{k + 1} {v_:.5g})' if v_ is not None else ''} peaks at the same spot as local mode {m_} ({math.dist(pk, peaks[m_ - 1]):.2g} mm apart{', ' + w_.split(';')[0] if w_ else ''}): the same mesh artefact drives it, so it is not yet a mode of the part either; refine the mesh there ({w_.split('; ', 1)[1] if w_ and '; ' in w_ else 'mesh.local on those faces'}) before trusting {pre_}{k + 1}"})
    return f


def tri6(P):  # P (n, 6, 3): face nodes 1 2 3 then midsides 12 23 31 -> per face the area vector and the moment about the origin of the unit-normal traction, on the curved face (degree-4 Gauss rule, exact for the quadratic map)
    a, b = 0.091576213509771, 0.445948490915965; W = np.array([0.109951743655322] * 3 + [0.223381589678011] * 3) / 2
    F, M = np.zeros((len(P), 3)), np.zeros((len(P), 3))
    for w, (l2, l3) in zip(W, [(a, a), (a, 1 - 2 * a), (1 - 2 * a, a), (b, b), (b, 1 - 2 * b), (1 - 2 * b, b)]):
        l1 = 1 - l2 - l3; dl = np.array([[-1, -1], [1, 0], [0, 1]], float)
        Nn = [l1 * (2 * l1 - 1), l2 * (2 * l2 - 1), l3 * (2 * l3 - 1), 4 * l1 * l2, 4 * l2 * l3, 4 * l3 * l1]
        d = [(4 * l1 - 1) * dl[0], (4 * l2 - 1) * dl[1], (4 * l3 - 1) * dl[2], 4 * (l2 * dl[0] + l1 * dl[1]), 4 * (l3 * dl[1] + l2 * dl[2]), 4 * (l1 * dl[2] + l3 * dl[0])]
        xs, xt = sum(P[:, k] * d[k][0] for k in range(6)), sum(P[:, k] * d[k][1] for k in range(6)); x = sum(P[:, k] * Nn[k] for k in range(6)); n_ = np.cross(xs, xt)
        F += w * n_; M += w * np.cross(x, n_)
    return F, M
def rim_turns(dofs, n):  # the rotations of a shell that go with held directions of a cut edge (n: from the skin to the middle surface, per node): all three held = no turn at all. One held direction stops the turn about the line
    d, n = {d for d in dofs if d <= 3}, n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]  # square to it and to the thickness, written only where that is an axis of the model for every node
    if d == {1, 2, 3}: return [4, 5, 6]
    t = [np.abs(np.cross(n, np.eye(3)[k - 1])) for k in d]; return sorted({r + 4 for v in t for r in range(3) if (v[:, r] > 0.999).all()} - set(dofs))
def midsurface(X, R6, d):  # nodes of a shell mesh (R6: rows of its tri6) moved by d along their area-weighted mean normal: the middle surface, where the shell carries its forces
    if not d: return X
    n = np.cross(X[R6[:, 1]] - X[R6[:, 0]], X[R6[:, 2]] - X[R6[:, 0]]); N = np.zeros_like(X)
    for k in range(6): np.add.at(N, R6[:, k], n)
    return X + d * N / np.maximum(np.linalg.norm(N, axis=1), 1e-300)[:, None]
def safe_eval(src, ns):  # a setup "=expr" string is customer input: only numbers, names from ns, + - * / ** %, unary +/- and calls of ns functions on such values (no eval: attribute access, subscripts, lambdas, comprehensions, strings are all refused)
    BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b, ast.Mod: lambda a, b: a % b}
    def ev(n):  # every number is a float, so ** and math.factorial cannot build a huge int that hangs the server
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float): return float(n.value)
        if isinstance(n, ast.Name) and n.id in ns and isinstance(ns[n.id], (int, float)): return float(ns[n.id])
        if isinstance(n, ast.BinOp) and type(n.op) in BIN: return BIN[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)): return +ev(n.operand) if isinstance(n.op, ast.UAdd) else -ev(n.operand)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ns and callable(ns[n.func.id]) and not n.keywords and not any(isinstance(a, ast.Starred) for a in n.args): return float(ns[n.func.id](*[ev(a) for a in n.args]))
        raise ValueError(f"{type(n).__name__} is not allowed (only numbers, names, + - * / ** %, unary +/- and math functions)")
    return ev(ast.parse(src.strip(), mode="eval"))
def exprs(S):  # numbers given as "=expr" (cad/params.json names, math functions) become floats, so regions, loads and bcs follow the parameters that move a feature
    ns = {k: v for k, v in vars(math).items() if not k.startswith("_")}
    for f in ("domain-params.json", "params.json"):  # after recon.py, cad/params.json holds only the recon knobs; the domain's own params moved to domain-params.json
        try: ns.update({k: v for k, v in json.load(open(path("cad", f), encoding="utf-8")).items() if isinstance(v, (int, float))})
        except (OSError, ValueError): pass
    def w(x):
        if isinstance(x, str) and x.startswith("="):
            try: return safe_eval(x[1:], ns)
            except Exception as ex: die(5, "setup", f"The formula {x!r} of the setup cannot be worked out. Use the names of the dimensions.", f"invalid setup.json: cannot evaluate {x!r} ({type(ex).__name__}: {ex}); names come from cad/params.json: {sorted(k for k in ns if k not in vars(math))}")
        return [w(v) for v in x] if isinstance(x, list) else {k: w(v) for k, v in x.items()} if isinstance(x, dict) else x
    for k in ("regions", "loads", "preload", "bcs", "steps", "connections", "topology"):
        if k in S: S[k] = w(S[k])
def ranges(d):
    out = []
    for x in sorted(set(d)):
        if out and x == out[-1][1] + 1: out[-1][1] = x
        else: out.append([x, x])
    return out

def dat_table(tag, head, col): return solvers.dat_table(path("fea", tag, "job.dat"), head, col)

def fieldval(S, U, f, c):
    if f == "U": return np.linalg.norm(U, axis=1) if c == "umag" else U[:, "xyz".index(c[1])]
    if c in COMPS["S"][:6]: return S[:, COMPS["S"].index(c)]
    if c == "mises": return viz.mises(S)
    w = viz.principal_stresses(S)
    return w[:, 2] if c == "s1" else w[:, 0]

def reduce(v, how, name):
    if how == "value":
        if len(v) != 1: die(5, "probe", f"{name} asks for the value at one point, but its place has {len(v)} points. Pick one point, or ask for the largest value.", f"probe {name}: reduce value needs a single-node region, got {len(v)} nodes")
        return float(v[0])
    return float({"mean": np.mean, "max": np.max, "min": np.min, "maxabs": lambda x: np.abs(x).max()}[how](v))

# --- one body: gmsh tet10 mesh -> node ids, xyz, connectivity (gmsh tet10 order), CAD face-id maps
WORK = None  # idle gmsh worker pipes (parent ends); None = mesh in this process under GLOCK
LATER = []  # the call that starts the gmsh workers, kept while an external mesher does the work (late_workers makes it when a body or a shell needs Gmsh)
def mesh_workers(lock, n=2):  # gmsh is not thread-safe, so each level meshes in its own process (started now so the import overlaps CAD; the default 2D/3D algorithms are serial, so the mesh is the same). A worker is this script run as `engine.py <part> gmshworker` (spawn-style: works on Windows, macOS and Linux) and talks over a localhost connection that only this run's key opens
    global WORK
    if CHECK or WARM: return  # the warm update process meshes in itself (gmsh is already loaded there)
    ext = None if LATER else meshers.external()[0]
    if ext:  # its program loads while CAD runs, instead of the gmsh workers
        LATER.append(lambda: mesh_workers(lock, n))
        try: meshers.start(ext)
        except meshers.Failed: pass  # asked again by the first body, which says why
        return
    from multiprocessing.connection import Listener
    key = os.urandom(16); ls = Listener(("127.0.0.1", 0), authkey=key); WORK = queue_mod.Queue()
    env = dict(os.environ, RATCHET_GMSH_PORT=str(ls.address[1]), RATCHET_GMSH_KEY=key.hex())
    me = ["-m", "engine"] if os.path.samefile(os.getcwd(), os.path.dirname(os.path.abspath(__file__))) else [os.path.abspath(__file__)]  # by its name from its own folder: Python keeps the compiled file then
    for _ in range(n): GMSH_PROCS.append(subprocess.Popen([sys.executable, *me, P, "gmshworker"], env=env, stdin=subprocess.DEVNULL, **oskit.new_group()))
    def accept():
        try:
            for _ in range(n): WORK.put(ls.accept())
        except Exception: pass  # a worker that never connects is seen by meshbody (all workers gone)
        finally: ls.close()
    threading.Thread(target=accept, daemon=True).start()
def late_workers():  # the gmsh workers that an external mesher put off, started once
    if LATER:
        with GLOCK:
            if WORK is None: LATER[0]()
MESH_FULL = "The memory of this PC was full while the mesh was built. " + AGAIN
def mesher_died(tag):  # the connection to a gmsh worker broke: the other level failed and stopped it, or it crashed. Its exit code says whether the memory was full
    check_abort(); t_ = time.time() + 5
    while not (rc := [p_.returncode for p_ in GMSH_PROCS if p_.poll() is not None]) and time.time() < t_: time.sleep(0.05)
    check_abort(); rc = rc[-1] if rc else None
    die(2, "mesh", MESH_FULL if rc in (-9, 137, 0xC0000017) else "The mesh step stopped early. Try again, or change the element size by about 10%.", f"[{tag}] the mesher (Gmsh) crashed (exit code {rc})", NoRoom if rc in (-9, 137, 0xC0000017) else SystemExit)
def ask_worker(tag, job):  # one mesh job done by a gmsh worker process: a crash of gmsh ends this level in words, not the run. job: the arguments of meshgmsh, or ("shell", the arguments of shellmesh)
    tk_ = tag.split("/")[0]
    t_ = time.perf_counter()
    while True:  # a worker connects once its imports are done; none left alive means none will
        try: w = WORK.get(timeout=1); break
        except queue_mod.Empty:
            if all(p_.poll() is not None for p_ in GMSH_PROCS): die(2, "mesh", "The mesh step did not start. Try again; if it stays so, restart Ratchet.", f"[{tag}] the gmsh worker processes did not start")
            check_abort()
    tadd(f"{tk_}.mesh_worker_wait", time.perf_counter() - t_); t_ = time.perf_counter()
    try:
        w.send(job)
        while True:  # the worker reports each gmsh dimension as ("prog", dim) before its result
            k, v = w.recv()
            if k == "time": tadd(f"{tk_}.{v[0]}", v[1]); continue
            if k != "prog": break
            mesh_prog(tag, v)
    except (EOFError, OSError): mesher_died(tag)
    WORK.put(w)
    if k == "exit": sys.exit(v)
    if k == "no_mesh": raise NoMesh(v)
    if k == "crossing": raise Crossing(v)
    if k == "failed": die(2, "mesh", *(v if isinstance(v, tuple) else (v,)), end=NoRoom if v == MESH_FULL else SystemExit)
    tadd(f"{tk_}.mesh_worker_call", time.perf_counter() - t_); return v
def gmsh_worker():  # the `gmshworker` mode: serve mesh jobs for the parent run until its connection closes
    from multiprocessing.connection import Client
    try: c = Client(("127.0.0.1", int(os.environ["RATCHET_GMSH_PORT"])), authkey=bytes.fromhex(os.environ["RATCHET_GMSH_KEY"]))
    except (OSError, EOFError): os._exit(1)  # the run ended first; a live run reports it in ask_worker
    import gmsh  # noqa: F401 - pay the import while CAD runs
    try:
        while True:
            try: job = c.recv()
            except (EOFError, OSError): return
            try: r = ("ok", shellmesh(*job[1:]) if job[0] == "shell" else meshgmsh(*job, prog=lambda d: c.send(("prog", d)), tim=lambda n_, s_: c.send(("time", (n_, s_)))))
            except SystemExit as ex: r = ("crossing" if isinstance(ex, Crossing) else "no_mesh" if isinstance(ex, NoMesh) else "exit", ex.code)  # already logged
            except MemoryError: r = ("failed", MESH_FULL)
            except Exception as ex: r = ("failed", (no_mesh(ex), "the mesher failed: " + " | ".join(traceback.format_exc().strip().splitlines()[-3:])))
            c.send(r)
    finally: os._exit(0)
def draw_circles(g, L):  # element edges along each circle (point on the axis, axis, height along it, radius) that lies whole on one flat face: the edge of a bolt head. Without it the nodes under the head end in a ragged ring that covers less than the head, and the stress reads high
    put = []
    for at, a, h, R in L:
        at, a = np.array(at), np.array(a); c = at + (h - at @ a) * a; u = np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))]); u /= np.linalg.norm(u); v = np.cross(a, u)
        ring = [(c + R * (math.cos(x) * u + math.sin(x) * v)).tolist() for x in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        on = [t for _, t in g.model.getEntities(2) if g.model.getType(2, t) == "Plane" and all(g.model.isInside(2, t, p_) and np.linalg.norm(np.subtract(g.model.getClosestPoint(2, t, p_)[0], p_)) < 1e-4 for p_ in ring)]  # isInside alone looks at the point projected onto the face
        if len(on) == 1: put.append((g.model.occ.addCircle(*c, R, zAxis=a.tolist(), xAxis=u.tolist()), on[0]))
    if put: g.model.occ.synchronize()
    for k, t in put: g.model.mesh.embed(1, [k], 2, t)
def meshgmsh(stepf, split, size, curv, tag, local, nthreads=None, algo3d=1, prog=None, tim=None, cap=None, fold=0, alg=None):  # the gmsh session itself; fold: the tries before this one that folded over at a face; alg: gmsh's surface mesher when the usual one led nowhere (1, or 0: the usual one again and its flat tets stay); prog(dim) is called as each gmsh dimension is meshed; tim(name, seconds) as each stage of it ends; cap (a dict) gets the face table of this import ("rows": face_rows) and the id each face answers to ("num"), for the mesh move (meshbody)
    _t = [time.perf_counter()]
    def lap(n_):
        if tim: tim(n_, time.perf_counter() - _t[0])
        _t[0] = time.perf_counter()
    def flat():  # does the linear mesh hold a tet without volume (four corners in one plane)? gmsh leaves one in about one of twelve meshes of a thin plate
        tn, tx, _ = g.model.mesh.getNodes(); en4 = g.model.mesh.getElementsByType(4)[1]
        if not len(en4): return False
        c4 = np.array(en4, dtype=np.int64).reshape(-1, 4); tn = np.array(tn, dtype=np.int64); s4 = np.argsort(tn)
        P4 = np.array(tx).reshape(-1, 3)[s4[np.searchsorted(tn[s4], c4)]]
        v6 = np.einsum("ij,ij->i", np.cross(P4[:, 1] - P4[:, 0], P4[:, 2] - P4[:, 0]), P4[:, 3] - P4[:, 0])
        l2 = np.maximum.reduce([((P4[:, j] - P4[:, i]) ** 2).sum(1) for i in range(4) for j in range(i + 1, 4)])
        return bool((v6 <= 1e-5 * l2 * np.sqrt(l2)).any())
    g = load(split, stepf); local_ = local; lap("gmsh_step_import")
    try:
        if cap is not None: cap["rows"] = face_rows(g); cap["num"] = {t: viz.cad_id(g, t) for _, t in g.model.getEntities(2)}; lap("gmsh_face_rows")
        _nt = max(1, int(nthreads or CPU))
        if curv: g.option.setNumber("Mesh.MeshSizeFromCurvature", int(curv))
        if alg: g.option.setNumber("Mesh.Algorithm", alg)
        g.option.setNumber("Mesh.MeshSizeMin", min([size / 20 if curv else size] + [s for _, s in local])); g.option.setNumber("Mesh.MeshSizeMax", size)  # a min of `size` would clamp away the curvature refinement
        if local:  # mesh.local: element size s on and near the listed faces (Distance + Threshold fields, smallest wins)
            pc_ = {}  # mesh.local faces are inspect_part (CAD) ids; after mesh.split_planes each one is several gmsh pieces (viz.cad_id)
            for _, t in g.model.getEntities(2): pc_.setdefault(viz.cad_id(g, t), []).append(t)
            bad = sorted({f for fs, _ in local if not isinstance(fs, dict) for f in fs} - set(pc_))
            if bad: die(5, "setup", f"A finer mesh is set on {rlabel({'faces': bad})}, which this shape does not have. Pick its faces again.", f"[{tag}] mesh.local: unknown face id(s) {bad}")
            local = [(fs if isinstance(fs, dict) else [t for f in fs for t in pc_[f]], s) for fs, s in local]
            F, th = g.model.mesh.field, []
            draw_circles(g, [fs["circle"] for fs, _ in local if isinstance(fs, dict) and "circle" in fs])
            for fs, s in local:
                if isinstance(fs, dict) and "grid" in fs:  # sizes on a regular grid in model coordinates (hot_field, the refined level of a preview): a view of hexahedra that gmsh interpolates; the grid covers every body, so every point is inside it
                    G_ = np.asarray(fs["v"], dtype=float); I_ = [a_.ravel() for a_ in np.meshgrid(*[np.arange(n_ - 1) for n_ in G_.shape], indexing="ij")]; co_ = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
                    vw = g.view.add("sizes"); g.view.addListData(vw, "SH", len(I_[0]), np.hstack([np.stack([fs["lo"][x_] + fs["d"] * (I_[x_] + c_[x_]) for c_ in co_], 1) for x_ in range(3)] + [np.stack([G_[I_[0] + c_[0], I_[1] + c_[1], I_[2] + c_[2]] for c_ in co_], 1)]).ravel())
                    t = F.add("PostView"); F.setNumber(t, "ViewTag", vw); th.append(t)
                    continue
                if isinstance(fs, dict):  # a box in model coordinates: every body gets it (a contact zone spans the Part and its Mating Parts)
                    t = F.add("Box"); th.append(t)
                    for k, v in [("VIn", s), ("VOut", size), ("Thickness", fs.get("thick", 2 * size))] + [(f"{a.upper()}{m}", fs.get(a, (-1e9, 1e9))[i]) for a in "xyz" for i, m in enumerate(("Min", "Max"))]: F.setNumber(t, k, v)
                    continue
                th.append(on_faces(F, fs, s, size)); d = F.add("Distance"); F.setNumbers(d, "SurfacesList", fs); t = F.add("Threshold"); F.setNumber(t, "InField", d)
                for k, v in (("SizeMin", s), ("SizeMax", size), ("DistMin", 0), ("DistMax", 2 * size)): F.setNumber(t, k, v)
                th.append(t)
            mn = F.add("Min"); F.setNumbers(mn, "FieldsList", th); F.setAsBackgroundMesh(mn)
        try:
            if algo3d == 10:  # opt-in parallel HXT 3D (RATCHET_GMSH_HXT=1); both coarse and fine use the same algorithm per run
                for _k in ("General.NumThreads", "Mesh.MaxNumThreads1D", "Mesh.MaxNumThreads2D", "Mesh.MaxNumThreads3D"): g.option.setNumber(_k, _nt)
                g.option.setNumber("Mesh.Algorithm3D", 10)
                _fallback = False
                try:
                    for dim_ in (1, 2, 3):
                        g.model.mesh.generate(dim_)
                        if prog: prog(dim_)
                    _fallback = flat()
                except Exception:
                    _fallback = True
                if _fallback:
                    g.model.mesh.clear(); g.option.setNumber("Mesh.Algorithm3D", 1); g.model.mesh.generate(3)  # fallback to Delaunay if HXT fails or leaves sliver/inverted tets
            else:  # deterministic serial Delaunay (default: repeatable meshes and symmetric BESO layouts)
                g.option.setNumber("General.NumThreads", 1)
                for _k in ("Mesh.MaxNumThreads1D", "Mesh.MaxNumThreads2D", "Mesh.MaxNumThreads3D"): g.option.setNumber(_k, 1)
                g.option.setNumber("Mesh.Algorithm3D", 1)
                lap("gmsh_fields")
                for dim_ in (1, 2, 3):  # the same mesh as generate(3): gmsh meshes the lower dimensions first; each step is reported
                    g.model.mesh.generate(dim_); lap(f"gmsh_{dim_}d")
                    if prog: prog(dim_)
            if alg is None and flat():  # the other surface mesher places the nodes elsewhere, and the flat tet is gone (Netgen's optimizer, used before, crashes on some of these meshes); a mesh without one stays as it is
                log("mesh", f"[{tag}] an element without volume: meshing again with gmsh's other surface mesher"); g.finalize()
                try: return meshgmsh(stepf, split, size, curv, tag, local_, nthreads, algo3d, prog, tim, cap, fold, 1)
                except NoMesh: return meshgmsh(stepf, split, size, curv, tag, local_, nthreads, algo3d, prog, tim, cap, fold, 0)
            g.model.mesh.setOrder(2); lap("gmsh_order2")
        except Exception as ex:
            near = sorted({viz.cad_id(g, int(t)) for t in re.findall(r"surface (\d+)", str(ex))} - {None}) if "overlapping facets" in str(ex) else []
            if near and fold < 3:  # elements too large for a small round or a narrow gap fold over each other in the surface mesh, and gmsh names the faces: up to three more tries, each with a third of the size at those faces only, so the rest of the mesh stays as asked for
                s = round(size / 3 ** (fold + 1), 4); log("mesh", f"[{tag}] the elements fold over each other at {rlabel({'faces': near})}: trying again with elements of {s:g} mm there"); g.finalize()
                return meshgmsh(stepf, split, size, curv, tag, [*local_, (near, s)], nthreads, algo3d, prog, tim, cap, fold + 1, alg)
            if alg is None and "PLC" in str(ex):  # facets of two faces cross: the other surface mesher often gets through at the same size
                log("mesh", f"[{tag}] facets of the surface mesh cross: meshing again with gmsh's other surface mesher"); g.finalize()
                return meshgmsh(stepf, split, size, curv, tag, local_, nthreads, algo3d, prog, tim, cap, fold, 1)
            die(2, "mesh", no_mesh(ex), f"[{tag}] gmsh could not mesh the model (bodies incl. mating parts): {str(ex).splitlines()[0][:150]}. The element size is probably too coarse for the thin or curved features (or a mating-part mesh_scale is too large): lower mesh.size_mm or mesh_scale and run again", Crossing if "PLC" in str(ex) else NoMesh)
        tags, xyz, _ = g.model.mesh.getNodes()
        et, en = g.model.mesh.getElementsByType(11)
        fid, fn = {}, {}
        for _, t in g.model.getEntities(2):
            c = viz.cad_id(g, t); cid_ = -1 if c is None else c
            tri_e = np.array(g.model.mesh.getElementsByType(9, t)[1], dtype=np.int64).reshape(-1, 6)[:, :3]
            if len(tri_e):
                for r in np.sort(tri_e, axis=1).tolist(): fid[tuple(r)] = cid_  # CAD face ids, so a faces region loads every split piece
            if c is not None: fn.setdefault(c, set()).update(g.model.mesh.getNodes(2, t, True, False)[0].astype(np.int64).tolist())  # inspect_part face ids, split pieces merged
        lap("gmsh_extract")
    finally:
        if g.isInitialized(): g.finalize()
    return tags, xyz, et, en, fid, fn
def mesh_prog(tag, d):  # a gmsh dimension of the level (tag: coarse, fine or a mating part's fine/<name>) is meshed
    key = tag.split("/")[0]
    progress(key, MESH_FRAC[d], f"{key.capitalize()} mesh: building the mesh, step {d} of 3", "mesh")
def part_ids():  # {gmsh face number: carried id} of the Part, None when the numbers are the ids
    try: return viz.face_map(cad_file())
    except viz.FaceMapError as ex: die(5, "faces", str(ex))
def on_faces(F, faces, s, size):  # a size field that is s everywhere on these gmsh faces and their edges. The distance field beside it knows a face only by 20 points along its length: on a rounding of 160 mm the elements between two of them were 1.0 mm where 0.43 was asked
    c = F.add("Constant"); F.setNumbers(c, "SurfacesList", faces); [F.setNumber(c, k, v) for k, v in (("VIn", s), ("VOut", size), ("IncludeBoundary", 1))]; return c
def mesh_key(stepf, split, size, curv, local, algo3d=1, ext=None):  # what the mesh depends on: the STEP file, the split planes, the size, the curvature points, the local sizing, and the program that makes it (ext: the external mesher; Gmsh adds nothing)
    b_ = open(stepf or cad_file(), "rb").read(); h = hashlib.sha1(b_[b_.find(b"DATA;") + 1:])  # the STEP header carries the export time, so only its DATA section counts
    fm_ = part_ids() if stepf is None else viz.face_map(stepf)  # carried face ids are in the cached mesh (fid, fn): another map is another result
    h.update(json.dumps([split, size, curv, list(local), "no flat tets"] + ([algo3d] if algo3d != 1 else []) + ([sorted(fm_.items())] if fm_ else []) + ([{"mesher": [ext.name, ext.version]}] if ext else ["the size all over a face"] if any(not isinstance(q[0], dict) for q in local) else []), sort_keys=True, default=str).encode())
    return h.hexdigest()[:20]
def load_mesh(f):  # the cached mesh (tags, xyz, et, en, fid, fn) or None. Plain arrays in an .npz read without pickle, so a cache file that came with an imported part cannot run code
    try:
        with np.load(f, allow_pickle=False) as z:
            fk, fv, nk, nc, nv = (z[k] for k in ("fid_k", "fid_v", "fn_k", "fn_n", "fn_v"))
            if fk.ndim != 2 or fk.shape[1] != 3 or len(fv) != len(fk) or len(nc) != len(nk) or int(nc.sum()) != len(nv): return None
            fid = dict(zip(map(tuple, fk.tolist()), fv.tolist()))
            ends = np.cumsum(nc).tolist(); vals = nv.tolist()
            fn = {k: set(vals[e - c:e]) for k, c, e in zip(nk.tolist(), nc.tolist(), ends)}
            return z["tags"], z["xyz"], z["et"], z["en"], fid, fn
    except (OSError, EOFError, KeyError, ValueError, TypeError): return None
def save_mesh(f, v):  # the newest meshes of this part stay (24 covers multi-body coarse+fine runs); written to a temp name and renamed, so a stopped run never leaves half a file
    try:
        d = os.path.dirname(f); os.makedirs(d, exist_ok=True)
        existing = []
        for n in os.listdir(d):
            if n.endswith(".tmp"): continue
            p_ = os.path.join(d, n)
            try: existing.append((os.path.getmtime(p_), p_))
            except OSError: pass
        for _, old in sorted(existing)[:-24]:
            try: os.remove(old)
            except OSError: pass
        tmp = f"{f}.{os.getpid()}.{threading.get_ident()}.tmp"
        tags, xyz, et, en, fid, fn = v; fk = list(fid); nk = list(fn)
        arr = {"tags": np.asarray(tags), "xyz": np.asarray(xyz, float), "et": np.asarray(et), "en": np.asarray(en),
               "fid_k": np.asarray(fk, np.int64).reshape(-1, 3), "fid_v": np.asarray([fid[k] for k in fk], np.int64),
               "fn_k": np.asarray(nk, np.int64), "fn_n": np.asarray([len(fn[k]) for k in nk], np.int64),
               "fn_v": np.asarray([x for k in nk for x in sorted(fn[k])], np.int64)}
        with open(tmp, "wb") as fh: np.savez(fh, **arr)
        oskit.patient(os.replace, tmp, f)
    except OSError: pass
MOVE = {"disp": 0.5, "qmin": 0.15, "qrel": 0.6, "resid": 1e-3, "passes": 12}  # the mesh move's limits (move_mesh): largest node displacement in element sizes, lowest corner quality (absolute, and as a share of the anchor's), boundary node distance from its face in element sizes, projection passes tried before the distance counts
def move_parts(anc):  # the parts of move_mesh that depend on the anchor mesh alone (the anchor is never changed): node order, connectivity, the boundary nodes and their face groups by carried face id, the Laplacian of the harmonic extension
    import scipy.sparse as sp
    tags, xyz, et, en, fid, fn = anc["res"]
    tg = np.asarray(tags, np.int64); srt = np.argsort(tg); ix = lambda a: srt[np.searchsorted(tg[srt], np.asarray(a, np.int64))]
    P0 = np.asarray(xyz, float).reshape(-1, 3); n = len(P0); conn = ix(np.asarray(en, np.int64).reshape(-1, 10).ravel()).reshape(-1, 10)
    probe = [(c, ix(np.fromiter(v, np.int64, len(v))[::16])) for c, v in fn.items()]
    nf = {}
    for c, v in fn.items():
        for i in ix(sorted(v)).tolist(): nf.setdefault(i, set()).add(c)
    groups = {}
    for i, cs in nf.items(): groups.setdefault(frozenset(cs), []).append(i)
    groups = [(cs, np.asarray(ix_)) for cs, ix_ in groups.items()]
    bnd = np.zeros(n, bool); bnd[list(nf)] = True
    inuse = np.zeros(n, bool); inuse[conn.ravel()] = True; mid = np.zeros(n, bool)
    for k in MID.values(): mid[conn[:, k]] = True
    ii = np.concatenate([conn[:, i] for i in range(4) for j in range(i + 1, 4)]); jj = np.concatenate([conn[:, j] for i in range(4) for j in range(i + 1, 4)])
    A = sp.coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(n, n)).tocsr(); A = ((A + A.T) > 0).astype(float)
    fr = np.nonzero(inuse & ~bnd & ~mid)[0]; bc = np.nonzero(inuse & bnd & ~mid)[0]
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A; Lf = L[fr]
    mids = []
    for (i, j), k in MID.items():
        mk = conn[:, k]; s_ = ~bnd[mk]; mids.append((mk[s_], conn[s_, i], conn[s_, j]))
    return {"P0": P0, "n": n, "conn": conn, "probe": probe, "nf": nf, "groups": groups, "bnd": bnd, "fr": fr, "bc": bc, "L_ff": Lf[:, fr].tocsc(), "L_fb": Lf[:, bc], "mid": mids}
def move_mesh(anc, size):  # (the anchor's mesh with its nodes moved onto the geometry of cad/part.step, None) or (None, why not). anc: the last gmsh-made preview mesh of this part ("res": meshgmsh's result, "rows"/"num": its face table and ids, "size"). The anchor's faces are matched to the new ones (facematch) and must all be there, with the same ids a new mesh would give; the boundary nodes go to the closest point of their new face (a node on a CAD edge or corner: of the edge or corner its faces share), the inner corner nodes follow by a harmonic extension of that displacement, inner midside nodes sit between their corners. The result is only used when every check of MOVE holds; the anchor is never changed
    import facematch, scipy.sparse.linalg as sl
    tags, xyz, et, en, fid, fn = anc["res"]; g = load([], None)
    try:
        rows = face_rows(g)
        if len(rows) != len(anc["rows"]): return None, f"the face count changed ({len(anc['rows'])} to {len(rows)})"
        m = facematch.match(anc["rows"], rows)
        if m["lost"]: return None, f"{len(m['lost'])} face(s) lost or unmatched ({next(iter(m['lost'].values()))[:110]})"
        kept = m["kept"]
        if len(set(kept.values())) != len(rows) or any(viz.cad_id(g, kept[a]) != c for a, c in anc["num"].items()): return None, "a face is matched to another id than a new mesh would give it"
        face_of = {c: kept[a] for a, c in anc["num"].items()}  # carried id -> gmsh number of the face in the new geometry
        if "mv" not in anc: anc["mv"] = move_parts(anc)  # what depends on the anchor alone, worked out on its first move
        mp = anc["mv"]; P0, n, conn, bnd, nf = mp["P0"], mp["n"], mp["conn"], mp["bnd"], mp["nf"]
        gm = g.model; cap_ = MOVE["disp"] * size
        # a move the displacement cap will refuse is known from a few nodes: every 16th node of each face, its distance to that face in the new geometry (the moved node ends within MOVE["resid"] sizes of the face, so it moves at least that far less the tolerance)
        for c, i_ in mp["probe"]:
            q_, _ = gm.getClosestPoint(2, face_of[c], P0[i_].ravel())
            d_ = float(np.linalg.norm(np.asarray(q_).reshape(-1, 3) - P0[i_], axis=1).max()) if len(i_) else 0.0
            if d_ > cap_ + MOVE["resid"] * size: return None, f"a node moves {d_:.3g} mm, over {MOVE['disp']:g} element sizes ({cap_:.3g} mm)"
        groups = {tuple(sorted(face_of[c] for c in cs)): idx for cs, idx in mp["groups"]}  # face_of is one to one, so these are the groups by new face numbers, in the same order
        P = P0.copy()
        def near(dim, ent, idx): q, _ = gm.getClosestPoint(dim, ent, P[idx].ravel()); return np.asarray(q).reshape(-1, 3)
        curves = lambda f: {abs(t) for _, t in gm.getBoundary([(2, f)], False, False, False)}
        verts = lambda f: {t for _, t in gm.getBoundary([(2, f)], False, False, True)}
        for fs, idx in groups.items():
            if len(fs) == 1: P[idx] = near(2, fs[0], idx); continue
            if len(fs) == 2 and (cs := set.intersection(*[curves(f) for f in fs])):  # on a CAD edge: the closest point of the edge (alternating between two tangent faces, a fillet and its plane, hardly converges)
                best, bd = None, None
                for c_ in cs:
                    q = near(1, c_, idx); d = np.linalg.norm(q - P[idx], axis=1)
                    if best is None: best, bd = q, d
                    else: s_ = d < bd; best[s_], bd[s_] = q[s_], d[s_]
                P[idx] = best
            elif len(fs) > 2 and (vs := set.intersection(*[verts(f) for f in fs])):  # on a CAD corner
                V = np.array([gm.getValue(0, v_, []) for v_ in vs]); P[idx] = V[np.linalg.norm(P[idx][:, None, :] - V[None], axis=2).argmin(1)]
        tol = MOVE["resid"] * size
        def resid(fix):  # the largest distance of a node from one of its faces; fix: put the node on that face on the way
            r = 0.0
            for fs, idx in groups.items():
                for f in fs:
                    q = near(2, f, idx); r = max(r, float(np.linalg.norm(q - P[idx], axis=1).max()))
                    if fix and len(fs) > 1: P[idx] = q
            return r
        for _ in range(MOVE["passes"]):
            if resid(True) <= 0.1 * tol: break
        res = resid(False)
        if not res <= tol: return None, f"a boundary node is {res:.3g} mm from its new face (limit {tol:.3g} mm = {MOVE['resid']:g} element sizes) after {MOVE['passes']} projection passes"
        D = P - P0
        if len(nf):  # the inner nodes move no farther than the boundary nodes (harmonic extension, midsides between their corners): the cap is decided before the solve
            dmax = float(np.linalg.norm(D[bnd], axis=1).max())
            if dmax > cap_: return None, f"a node moves {dmax:.3g} mm, over {MOVE['disp']:g} element sizes ({cap_:.3g} mm)"
        fr, bc = mp["fr"], mp["bc"]
        if len(fr):
            if "lu" not in mp: mp["lu"] = sl.splu(mp["L_ff"])  # the anchor's Laplacian, factored once: every move solves with the same matrix
            D[fr] = mp["lu"].solve(-(mp["L_fb"] @ D[bc]))
        for mk, ci, cj in mp["mid"]: D[mk] = (D[ci] + D[cj]) / 2
        Pn = P0 + D; Pn[bnd] = P[bnd]
        dmax = float(np.linalg.norm(D, axis=1).max())
        if dmax > MOVE["disp"] * size: return None, f"a node moves {dmax:.3g} mm, over {MOVE['disp']:g} element sizes ({MOVE['disp'] * size:.3g} mm)"
        if "inv0" not in anc: anc["inv0"] = inverted(P0[conn])  # curved tets the anchor itself has inverted: meshbody straightens their midsides for a new mesh as well, and does so again here
        inv_ = inverted(Pn[conn]); ninv = int((inv_ & ~anc["inv0"]).sum())
        if ninv: return None, f"{ninv} tet10 inverted (none in the anchor there)"
        if "q0" not in anc: anc["q0"] = float(tet_quality(P0[conn[:, :4]]).min())
        qa_ = tet_quality(Pn[conn[:, :4]]); q = float(qa_.min())
        if q < MOVE["qmin"] or q < MOVE["qrel"] * anc["q0"]: return None, f"lowest quality {q:.3f} (limit {max(MOVE['qmin'], MOVE['qrel'] * anc['q0']):.3f}; the anchor's is {anc['q0']:.3f})"
        return (tags, Pn.ravel(), et, en, fid, fn), {"nodes": n, "quality": q, "quality0": anc["q0"], "dmax": dmax, "resid": res, "inv": inv_, "qual": qa_}
    except Exception as ex: return None, f"error in the move ({type(ex).__name__}: {str(ex)[:120]})"
    finally: g.finalize()
def meshbody(stepf, split, size, curv, tag, local=(), algo3d=1):  # one body -> node ids, xyz, tet10 rows, {surface triangle: CAD face}, {CAD face: nodes}: by the external mesher when one is installed (meshers.py), by Gmsh when there is none or it gives this body up
    ext, why = meshers.external(); tk_, _, nm_ = tag.partition("/"); by = MESHER.setdefault(tk_, {}); nm_ = nm_ or "PART"
    if ext:
        try: r = meshwith(ext, stepf, split, size, curv, tag, local); by[nm_] = (ext, None); return r
        except meshers.Failed as ex: why = str(ex)
    by[nm_] = (None, why)
    if why not in (meshers.NONE, meshers.OFF): log("mesh", f"[{tag}] Gmsh meshes this body: {why}")
    return meshwith(None, stepf, split, size, curv, tag, local, algo3d)
def mesher_info(tag):  # {"mesher": which program meshed this level and why} for its level.json; {} while no external mesher is in use
    by = MESHER.get(tag) or {}
    return {} if all(why in (meshers.NONE, meshers.OFF) for _, why in by.values()) else {"mesher": meshers.info(by)}
def unusable(ext, tag, why, msg="", advice="", end=SystemExit):  # the mesh of a body cannot be used: Gmsh meshes it when the external mesher made it, else the run ends with msg
    if ext: raise meshers.Failed(f"the mesh of {ext.name} is not usable: {why}")
    die(2, "mesh", msg, f"[{tag}] {why}{advice}", end)
FINE_ASKED = threading.Event(); FINE_ASKED.set()  # cleared when both levels are about to ask the one external mesher: the coarse level lets the fine one, on which the run waits, go first
def ask_external(ext, stepf, split, size, curv, tag, local):  # the body from the external mesher -> (the mesh as meshgmsh gives it, was the last one moved onto this geometry)
    own = stepf is None; t_ = time.perf_counter(); tk_ = tag.split("/")[0]; progress(tk_, MESH_FRAC[1], f"{tk_.capitalize()} mesh: building the mesh", "mesh")
    keep = WARM.get("anchor_key") or os.path.dirname(os.path.abspath(path("cad", "part.step"))) if tag == "preview" and own and WARM and os.environ.get("RATCHET_MESH_MOVE") != "0" else None  # an update that changes a dimension moves the mesh of the last one
    ids = part_ids() if own else viz.face_map(stepf)  # a picked solid (assembly.bodies) keeps the ids that its faces have in the STEP
    boxes = {f["id"]: f["bbox"] for f in faces_table() or [] if own or f["id"] in ids.values()} if (own or ids and "/" not in tag) and facemap().get("key") == step_key() else None  # the faces of the Part must lie where its table has them
    if tk_ == "coarse":
        while not (FINE_ASKED.wait(0.01) or MESHED["fine"].is_set() or time.perf_counter() - t_ > 0.3): pass
    ask = lambda f: meshers.mesh(ext, f, size, curv, local, split, ids, keep, boxes, tk_, lambda: check_abort(), FINE_ASKED.set if tk_ == "fine" else lambda: None)
    f_ = stepf or tag == "preview" and WARM.get("drag_cad") or cad_file()  # the release of a drag asks for the mesh of the very file the drag had, so its stresses fit
    try: r, moved = ask(f_)
    except meshers.Unusable:
        if stepf or os.path.basename(f_) != viz.LIVE_BREP: raise
        r, moved = ask(WARM["as_step"]() if WARM.get("cad_file") else cad_file()); WARM["no_brep"].add((ext.name, ext.version))  # a program that reads STEP files only: the next drags bring it one at once
    took = time.perf_counter() - t_; tadd(f"{tk_}.mesh_external", took)
    log("mesh", f"[{tag}] {ext.title} " + ("moved its last mesh onto the new geometry" if moved else "meshed this body") + f" in {took:.3f} s ({len(r[0])} nodes)")
    return r, moved
def cut_rounds(X0, X, rc, fid, row):  # {CAD face: (radius, area)} of the rounds that the straightening cut into: X0 and X are the nodes before and after it, rc the tet10 rows, fid the surface triangles. A straightened edge that spans more than 100 degrees of a round is a chord close to its middle: a shaft of 5 mm lost 40 % of its volume to a few of them, 0.1 % of the part and under 1 % of the elements, and the part moved 54 % too far. It counts when the material is on the inner side of the chord (not a hole) and the cut takes more than a quarter of the thickness there (a shaft, a pin or a tube with fewer than about four elements around it, not a small round on a thick body)
    ij, mid, own = np.vstack([rc[:, [i, j]] for i, j in MID]), np.concatenate([rc[:, k] for k in MID.values()]), np.tile(np.arange(len(rc)), len(MID))
    d, c = X0[mid] - X[mid], np.linalg.norm(X[ij[:, 0]] - X[ij[:, 1]], axis=1); h = np.linalg.norm(d, axis=1)
    m = np.nonzero((h > 0.233 * c) & (np.einsum("ij,ij->i", d, X[mid] - X[rc[own, :4]].mean(1)) > 0))[0]
    if not len(m): return {}
    keys, n = list(fid), len(X); tri = row(np.array(keys, dtype=np.int64)); code = lambda e: e.min(-1) * n + e.max(-1)
    ec, first = np.unique(code(ij), return_index=True); te = code(tri[:, [[0, 1], [1, 2], [0, 2]]]); M = mid[first][np.minimum(np.searchsorted(ec, te), len(ec) - 1)]  # the midside nodes of each surface triangle
    sub = np.stack([tri[:, 0], M[:, 0], M[:, 2], M[:, 0], tri[:, 1], M[:, 1], M[:, 2], M[:, 1], tri[:, 2], M[:, 0], M[:, 1], M[:, 2]], axis=1).reshape(-1, 3)  # four flat triangles for each curved one
    A, U, V = X0[sub[:, 0]], X0[sub[:, 1]] - X0[sub[:, 0]], X0[sub[:, 2]] - X0[sub[:, 0]]; N = np.cross(U, V); rad, cut = {}, set()
    for q in {int(mid[q]): q for q in m.tolist()}.values():
        w = -d[q] / h[q]; P0 = X0[mid[q]]; on = {fid[keys[k]] for k in np.nonzero((M == mid[q]).any(1))[0].tolist()} - {-1}
        for f in on: rad[f] = min(rad.get(f, 1e30), float((c[q] ** 2 / 4 + h[q] ** 2) / (2 * h[q])))  # an edge that runs along the round as well gives a larger radius: the smallest one counts
        with np.errstate(all="ignore"):  # from the top of the round straight through the material: where does it come out (ray against every surface triangle)
            t = np.einsum("ij,ij->i", A - P0, N) / (N @ w); P = P0 + t[:, None] * w - A; nn = np.einsum("ij,ij->i", N, N)
            u, v = np.einsum("ij,ij->i", np.cross(P, V), N) / nn, np.einsum("ij,ij->i", np.cross(U, P), N) / nn; t = t[(sub != mid[q]).all(1) & (t > 1e-3 * h[q]) & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)]
        if len(t) and h[q] > 0.25 * t.min(): cut |= on
    area, on = np.linalg.norm(N, axis=1).reshape(-1, 4).sum(1) / 2, np.array([fid[k] for k in keys]) if cut else None
    return {f: (rad[f], float(area[on == f].sum())) for f in cut}
def meshwith(ext, stepf, split, size, curv, tag, local=(), algo3d=1, cut=0):  # meshbody with one program: ext, the external mesher, or None for Gmsh; cut: the tries before this one that cut into a round
    check_abort(); tk_, t_ = tag.split("/")[0], time.perf_counter()
    if not ext: late_workers()
    nocache = WARM.get("cache") is False  # the caller holds the disk mesh cache off (WARM["cache"]: False): no key is made (a STEP read and a hash), nothing read, nothing written
    ck = None if nocache else path("fea", "meshcache", mesh_key(stepf, split, size, curv, local, algo3d, ext) + ".npz"); hit = None if nocache else load_mesh(ck); tadd(f"{tk_}.mesh_cache_read", time.perf_counter() - t_)  # the one mesh path: a Build mesh run and a later solve of the same shape and mesh setup share the gmsh result
    moved = False; mv = None; post_ref = post_res = None  # post_ref: a kept mesh's dict that also keeps the checks below of post_res, the very mesh it holds
    if hit: tags, xyz, et, en, fid, fn = hit; log("mesh", f"[{tag}] reused the mesh built earlier (same shape and mesh setup)")
    elif ext: (tags, xyz, et, en, fid, fn), moved = ask_external(ext, stepf, split, size, curv, tag, local)
    elif WORK is None:
        anchors = WARM.get("anchors") if tag == "preview" and stepf is None else None  # the warm worker's preview level of the Part: a repeat update moves the last gmsh-made preview mesh (the anchor) instead of meshing again (live.py keeps the anchors; RATCHET_MESH_MOVE=0 turns it off)
        res, cap, same, lk, sk = None, None, False, None, None
        if stepf is not None and (meshes := WARM.get("meshes")) is not None:  # the warm worker: a mating part whose STEP file did not change since its last mesh there takes that mesh again
            try: st_ = os.stat(stepf); sk = (os.path.abspath(stepf), st_.st_mtime_ns, st_.st_size, size, curv, json.dumps(list(local), default=str), algo3d, json.dumps(split, default=str), tag)
            except OSError: sk = None
            if sk is not None and sk in meshes:
                post_ref = meshes[sk] = meshes.pop(sk); res = post_res = post_ref["res"]; tags, xyz, et, en, fid, fn = res
                log("mesh", f"[{tag}] the body did not change since the last update: its mesh is used again")
        if anchors is not None:
            ak, mk = WARM.get("anchor_key") or os.path.dirname(os.path.abspath(path("cad", "part.step"))), json.dumps([size, curv, list(local), algo3d, split], sort_keys=True, default=str); anc = anchors.get(ak)
            if os.environ.get("RATCHET_MESH_MOVE") == "0": why = "the move is off (RATCHET_MESH_MOVE=0)"
            elif split or algo3d != 1: why = "split planes or another 3D algorithm"
            elif anc is None: why = "no anchor yet (the first preview mesh of this part in this worker)"
            elif anc["key"] != mk: why = f"the preview mesh setup changed (size {anc['size']:g} mm, {anc['curv']} curvature points before)"
            elif (lk := (step_key(), facemap().get("map"))) and anc.get("last") and anc["last"][0] in (lk, (WARM.get("drag_key"), lk[1])): res, info = anc["last"][1:]; same = True  # the mesh of this very shape: the release after a drag
            else:
                t_ = time.perf_counter(); res, info = move_mesh(anc, size); tadd(f"{tk_}.mesh_move", time.perf_counter() - t_); why = info
            if res is not None:
                tags, xyz, et, en, fid, fn = res; moved = True; mv = info; post_ref, post_res = anc, res
                if same: log("mesh", f"[{tag}] the shape is the one meshed last: its mesh is used again")
                else: anc["last"] = (lk, res, info); log("mesh", f"[{tag}] moved the anchor mesh onto the new geometry in {time.perf_counter() - t_:.3f} s ({info['nodes']} nodes; lowest quality {info['quality']:.2f} against {info['quality0']:.2f}, largest node move {info['dmax']:.3g} mm, boundary distance {info['resid']:.1e} mm)")
            else:
                log("mesh", f"[{tag}] new mesh: {why}"); anchors.pop(ak, None)
                if not (split or algo3d != 1 or os.environ.get("RATCHET_MESH_MOVE") == "0"): cap = {}
        if res is None:
            with GLOCK: tags, xyz, et, en, fid, fn = meshgmsh(stepf, split, size, curv, tag, local, THREADS, algo3d, prog=lambda d: mesh_prog(tag, d), tim=lambda n_, s_: tadd(f"{tk_}.{n_}", s_), cap=cap)  # one gmsh session at a time (the two levels mesh in turn, then solve together)
            if cap and len(et): anchors[ak] = post_ref = {"key": mk, "size": size, "curv": curv, "res": (tags, xyz, et, en, fid, fn), "rows": cap["rows"], "num": cap["num"], "last": ((step_key(), facemap().get("map")), post_res := (tags, xyz, et, en, fid, fn), None)}
            if sk is not None and len(et):
                meshes[sk] = post_ref = {"res": (post_res := (tags, xyz, et, en, fid, fn))}
                while len(meshes) > 8: meshes.pop(next(iter(meshes)))
    else:
        tags, xyz, et, en, fid, fn = ask_worker(tag, (stepf, split, size, curv, tag, local, THREADS, algo3d))
    t_ = time.perf_counter()
    if not hit and not moved and not nocache and len(et): save_mesh(ck, (tags, xyz, et, en, fid, fn)); tadd(f"{tk_}.mesh_cache_write", time.perf_counter() - t_); t_ = time.perf_counter()
    if not len(et) and stepf is None and not WARM.get("cad_file"):  # the first run of a part: cad/props.json is not there yet
        with open(path("cad", "part.step"), "rb") as f_: bare_ = not re.search(rb"MANIFOLD_SOLID_BREP|BREP_WITH_VOIDS|FACETED_BREP", f_.read())
        if bare_: die(5, "setup", contract.BARE)
    if not len(et): die(2, "mesh", "No solid mesh came out of this shape. Close the gaps between its faces or take out the smallest details, then bring it in again.", f"[{tag}] gmsh produced no tet10 elements", NoMesh)
    if post_ref is not None and (pc := post_ref.get("post")) and pc[0] is post_res and pc[1] == (tag, cut, mv is None):  # this very mesh was checked before: the same answer, log lines and level counts
        used, X, conn, nb_, ne_, rl_, q_, said, BENT[tag] = pc[2]
        for m_ in said: log("mesh", m_)
        INV.setdefault(tk_, [0, 0]); INV[tk_][0] += nb_; INV[tk_][1] += ne_
        if rl_: INV[tk_].append(rl_)
        QUAL.setdefault(tk_, []).append(q_.copy()); tadd(f"{tk_}.mesh_checks", time.perf_counter() - t_)
        return used.copy(), X.copy(), conn.copy(), fid, fn
    said = []
    def say(m_): log("mesh", m_); said.append(m_)
    conn = np.array(en, dtype=np.int64).reshape(-1, 10)
    used = arrays.numbers(conn); tags = np.array(tags, dtype=np.int64); X = np.array(xyz).reshape(-1, 3)
    if not np.array_equal(tags, used): srt = np.argsort(tags); X = X[srt[np.searchsorted(tags[srt], used)]]
    row = arrays.places(used); rc = row(conn)
    nbad, cand, X0 = set(), None, X.copy()
    for _ in range(6):  # midside nodes bent onto small fillets can invert a tet: put them back on the straight edges, and repeat
        if cand is None:
            bad = np.nonzero(np.concatenate([inverted(X[rc[i:i + 32768]]) for i in range(0, len(rc), 32768)]) if mv is None else mv["inv"])[0]  # a moved mesh: move_mesh tested these very elements at these very coordinates
        else:
            bad = cand[np.nonzero(inverted(X[rc[cand]]))[0]] if len(cand) else np.empty(0, np.int64)
        if not len(bad): break
        nbad |= set(bad.tolist())
        ch_n = np.zeros(len(X), bool)
        for (i, j), k in MID.items():
            mk = rc[bad, k]; X[mk] = (X[rc[bad, i]] + X[rc[bad, j]]) / 2; ch_n[mk] = True
        cand = np.nonzero(ch_n[rc[:, 4:]].any(1))[0]  # only tets sharing a straightened midside can tip over
    rounds = cut_rounds(X0, X, rc, fid, row) if nbad and not len(bad) else {}
    s = round(min(r_ for r_, _ in rounds.values()) / 2 ** cut, 4) if rounds else 0; more = 12 * sum(a_ for _, a_ in rounds.values()) / s ** 2 if rounds else 0  # the nodes that the finer elements add: 5 to 22 for each element's area on the test parts
    if rounds and cut < 2 and more > max(20000, len(X) / 2): say(f"[{tag}] the elements are too long for the round at {rlabel({'faces': sorted(rounds)})} and cut into it; elements of {s:g} mm there would add about {more:.0f} nodes, so the mesh stays")
    elif rounds and cut < 2:
        log("mesh", f"[{tag}] the elements are too long for the round at {rlabel({'faces': sorted(rounds)})} and cut into it: meshing again with elements of {s:g} mm there")
        try: return meshwith(ext, stepf, split, size, curv, tag, [*local, (sorted(rounds), s)], algo3d, cut + 1)
        except (NoMesh, meshers.Failed): log("mesh", f"[{tag}] no mesh came out with the finer elements there: the one that cuts into the round stays")
    q_ = np.concatenate([tet_quality(X[rc[i:i + 32768, :4]]) for i in range(0, len(rc), 32768)]) if mv is None or nbad else mv["qual"]  # corner nodes of each tet10 (after the midside straightening)
    if nbad: say(f"[{tag if '/' in tag else tag + '/part'}] {len(nbad)} curved tet10 inverted (mesh too coarse for curved faces or small fillets): their midside nodes set straight; {100 * len(nbad) / len(conn):.2f}% of {len(conn)} elements, " + ("over the 1% at which the report lists a plausibility warning" if len(nbad) > 0.01 * len(conn) else "under the 1% at which the report lists a plausibility warning"))  # every level: the share and the threshold
    if len(bad): unusable(ext, tag, f"{len(bad)} tet10 still inverted after straightening", f"{len(bad)} elements are folded over at a curved or thin place. Set a clearly smaller element size, or take out the smallest details.", ": change mesh.size_mm by about 10 % and run again", NoMesh)
    if ext and len(nbad) > 0.01 * len(conn): unusable(ext, tag, f"{100 * len(nbad) / len(conn):.1f}% of its elements were inverted")
    if ext and q_.min() < 0.005: unusable(ext, tag, f"an element is almost flat (quality {q_.min():.2g})")
    b_ = np.nonzero((X != X0).any(1))[0]; BENT[tag] = used[b_], X0[b_]
    q_seam = np.ascontiguousarray(np.round(X / 1e-6).astype(np.int64))
    nd = 0
    if arrays.repeats(q_seam): _, first, inv = np.unique(q_seam.view(np.dtype((np.void, q_seam.dtype.itemsize * 3))).ravel(), return_index=True, return_inverse=True); nd = len(used) - len(first)
    if nd > max(10, 1e-4 * len(used)):
        apart_ = "" if ext else solids_apart(stepf)
        unusable(ext, tag, f"non-conformal mesh: {nd} distinct node ids share coordinates", "The mesh does not hang together" + (": the shape has several solids and nothing joins them. Pick the one that is the part and join the others to it." if apart_ else ". Change the element size by about 10 % and try again."), apart_)
    if nd:  # a few unsewn CAD seam points: merge them (node merge), keeping the first id at each location
        conn = used[first][inv.ravel()][rc]; old = used; used = np.unique(conn); X = X[np.searchsorted(old, used)]
        say(f"[{tag}] merged {nd} coincident node(s) from an unsewn CAD seam")
    INV.setdefault(tag.split("/")[0], [0, 0]); INV[tag.split("/")[0]][0] += len(nbad); INV[tag.split("/")[0]][1] += len(conn)  # the level's share of inverted curved tets
    if rounds: INV[tag.split("/")[0]].append(rlabel({"faces": sorted(rounds)}))  # a round that is still cut
    QUAL.setdefault(tk_, []).append(q_)
    tadd(f"{tk_}.mesh_checks", time.perf_counter() - t_)
    if post_ref is not None: post_ref["post"] = (post_res, (tag, cut, mv is None), (used.copy(), X.copy(), conn.copy(), len(nbad), len(conn), rlabel({"faces": sorted(rounds)}) if rounds else None, q_.copy(), said, BENT[tag]))
    return used, X, conn, fid, fn

# --- shell: the picked CAD faces (one skin of a constant-thickness sheet, or all faces of a surface body) meshed as tri6 -> S6 elements, wound so the +normal points into the material
def thickness(g, vols, tri, xyz, ix, t):  # how thick the solid is under the skin of a sheet of thickness t, when that is not t (over 5 % off at half the points or more), else None. tri: wound with the normal into the material
    inside = lambda q: any(g.model.isInside(3, v, q.tolist()) for v in vols); off = []; P = tri[np.linspace(0, len(tri) - 1, min(len(tri), 25)).astype(int)]
    for r in P:
        p = xyz[[ix[int(n)] for n in r]]; n = np.cross(p[1] - p[0], p[2] - p[0]); n /= np.linalg.norm(n); q = (4 * p[3:].sum(0) - p[:3].sum(0)) / 9  # the middle of the curved triangle
        if inside(q + 0.95 * t * n) and not inside(q + 1.05 * t * n): continue
        lo = next((k for k in range(1, 201) if not inside(q + 0.05 * k * t * n)), 200) * 0.05 * t; a, b = lo - 0.05 * t, lo
        for _ in range(8): m = (a + b) / 2; a, b = (m, b) if inside(q + m * n) else (a, m)
        off.append(a)
    return float(np.median(off)) if 2 * len(off) >= len(P) else None
def meshshell(stepf, split, size, curv, tag, sh, local=()):  # stepf: the file of the one solid the setup uses, None for all of cad/part.step
    check_abort()
    ext, why = meshers.external(); MESHER.setdefault(tag, {})["PART"] = (None, "the skin of a shell is always meshed by Gmsh" if ext else why); late_workers()
    if WORK is not None: return ask_worker(tag, ("shell", stepf, split, size, curv, tag, sh, local))
    with GLOCK: return shellmesh(stepf, split, size, curv, tag, sh, local)
def shellmesh(stepf, split, size, curv, tag, sh, local):  # the gmsh session itself, on one thread like the solid's
    g = load(split, stepf)
    try:
        ents, vols = [t for _, t in g.model.getEntities(2)], [t for _, t in g.model.getEntities(3)]
        pc_ = {}
        for t in ents: pc_.setdefault(viz.cad_id(g, t), []).append(t)
        fs = sh["faces"]
        if fs == "all":
            if vols: die(5, "setup", "This part is a solid, so not all of its faces can be a thin sheet. Pick the faces of one side.", f'[{tag}] shell faces "all" needs a surface body (this STEP has a solid: pick the faces of one skin)')
            if not ents: die(5, "setup", "The CAD file has no faces. Bring in a file with a solid or a surface.", f"[{tag}] shell: STEP has no faces")
            fs_tags = list(ents)
        else:
            bad = sorted(set(fs) - set(pc_))
            if bad: die(5, "setup", f"The thin sheet is set on {rlabel({'faces': bad})}, which this shape does not have. Pick its faces again.", f"[{tag}] shell: unknown face ids {bad}")
            fs_tags = [t for f in dict.fromkeys(fs) for t in pc_[f]]
        if curv: g.option.setNumber("Mesh.MeshSizeFromCurvature", int(curv))
        for k in ("General.NumThreads", "Mesh.MaxNumThreads1D", "Mesh.MaxNumThreads2D"): g.option.setNumber(k, 1)
        g.option.setNumber("Mesh.MeshSizeMin", min([size / 20 if curv else size] + [s for _, s in local])); g.option.setNumber("Mesh.MeshSizeMax", size)
        if local:  # mesh.local: element size s on and near the listed faces or inside a box (smallest wins)
            bad_l = sorted({f for fl, _ in local if not isinstance(fl, dict) for f in fl} - set(pc_))
            if bad_l: die(5, "setup", f"A finer mesh is set on {rlabel({'faces': bad_l})}, which this shape does not have. Pick its faces again.", f"[{tag}] mesh.local: unknown face id(s) {bad_l}")
            loc_ = [(fl if isinstance(fl, dict) else [t for f in fl for t in pc_[f]], s) for fl, s in local]
            F, th = g.model.mesh.field, []
            for fl, s in loc_:
                if isinstance(fl, dict):
                    t = F.add("Box"); th.append(t)
                    for k, v in [("VIn", s), ("VOut", size), ("Thickness", 2 * size)] + [(f"{a.upper()}{m}", fl.get(a, (-1e9, 1e9))[i]) for a in "xyz" for i, m in enumerate(("Min", "Max"))]: F.setNumber(t, k, v)
                    continue
                th.append(on_faces(F, fl, s, size)); d = F.add("Distance"); F.setNumbers(d, "SurfacesList", fl); t = F.add("Threshold"); F.setNumber(t, "InField", d)
                for k, v in (("SizeMin", s), ("SizeMax", size), ("DistMin", 0), ("DistMax", 2 * size)): F.setNumber(t, k, v)
                th.append(t)
            mn = F.add("Min"); F.setNumbers(mn, "FieldsList", th); F.setAsBackgroundMesh(mn)
        try: g.model.mesh.generate(2); g.model.mesh.setOrder(2)
        except Exception as ex: die(2, "mesh", no_mesh(ex), f"[{tag}] gmsh could not mesh the shell faces: {str(ex).splitlines()[0][:150]}")
        tags, xyz, _ = g.model.mesh.getNodes(); xyz = np.array(xyz).reshape(-1, 3); ix = {int(t): i for i, t in enumerate(tags)}
        E, fid, fn = [], {}, {}
        for t in dict.fromkeys(fs_tags):
            en = np.array(g.model.mesh.getElementsByType(9, t)[1], dtype=np.int64).reshape(-1, 6)
            if not len(en): die(2, "mesh", f"No mesh could be made on face {t}. Set a smaller element size and try again.", f"[{tag}] shell face {t} has no triangles")
            if vols:  # winding from the solid: the +normal must point into the material (isInside of a point t/4 along it), one test per face
                p = xyz[[ix[int(n)] for n in en[0, :3]]]; nv = np.cross(p[1] - p[0], p[2] - p[0]); q = p.mean(0) + nv / np.linalg.norm(nv) * sh["thickness_mm"] / 4
                if not any(g.model.isInside(3, v, list(q)) for v in vols): en = en[:, [0, 2, 1, 5, 4, 3]]
            c = viz.cad_id(g, t); cid_ = t if c is None else c
            for r in en[:, :3]: fid[tuple(sorted(map(int, r)))] = cid_
            fn.setdefault(cid_, set()).update(int(x) for x in en.ravel()); E.append(en)
        thick = thickness(g, vols, np.vstack(E), xyz, ix, sh["thickness_mm"]) if vols else None
        own, rims = {c for t in fs_tags for c in g.model.getAdjacencies(2, t)[1].tolist()}, {}
        for t in set(ents) - set(fs_tags) if vols else ():  # a cut edge of the sheet (the wall of a hole, an end) has no elements: its nodes are those of the curves it shares with the skin. A face much wider than the sheet is thick is no cut edge
            cs = [c for c in g.model.getAdjacencies(2, t)[1].tolist() if c in own]; c_ = viz.cad_id(g, t); cid_ = t if c_ is None else c_
            if not cs or cid_ in fn and cid_ not in rims or g.model.occ.getMass(2, t) > 2 * sh["thickness_mm"] * sum(g.model.occ.getMass(1, c) for c in cs): continue
            en = np.vstack([np.array(g.model.mesh.getElementsByType(8, c)[1], dtype=np.int64).reshape(-1, 3) for c in cs])
            rims[cid_] = np.vstack([rims[cid_], en]) if cid_ in rims else en; fn.setdefault(cid_, set()).update(en.ravel().tolist())
    finally: g.finalize()
    conn = np.vstack(E); used = np.unique(conn); X = xyz[[ix[int(n)] for n in used]]
    return used, X, conn, fid, fn, rims, set(pc_), thick, -0.5 if vols else 0.0  # a surface body is its own mid-surface: orientation is the CAD's (pressure unsupported there, see level_loads)

# --- one mesh level: bodies (Part + Mating Parts), .inp, surface, CalculiX, probes
def lfaces(m, X, R4, BF):  # BF: per face index the elements (rising) with that face on the outer surface, and its corner rows. Outer-surface tet faces with all 3 corner nodes in mask m, per face index: k, (a, b, c), element ids, corners p0 p1 p2, outward area vectors
    for k, (abc, (es, T)) in enumerate(zip(FACES, BF), 1):
        on = np.nonzero(m[T[0]] & m[T[1]] & m[T[2]])[0]; sel = es[on]
        p0, p1, p2 = (X[t[on]] for t in T); v_ = 0.5 * np.cross(p1 - p0, p2 - p0)
        yield k, abc, sel, p0, p1, p2, np.where(((X[R4[sel, OPP[k - 1]]] - p0) * v_).sum(1)[:, None] > 0, -v_, v_)

def level_regions(SU, tag, size, curv, split):  # mesh the part and its Mating Parts, build the region masks and the plain bcs, then the shared state Z
    from types import SimpleNamespace
    loc = [(r.get("box") or r["faces"], r["size_mm"] * size / SU["mesh"]["size_mm"]) for r in SU["mesh"].get("local", [])]  # the fine level scales them like the global size
    if tag in ("preview", "refined"): loc += areas.local(SU, size)  # a live mesh follows a node count: a circle or a box on a face still gets elements that fit into it
    if tag in ("coarse", "fine", "mesh", *EDGE) and SU["mesh"].get("auto_refine", True) is not False: loc += [({**b_, "thick": 0.5 * (size - s_)}, s_) for b_, s_ in ((b_, s_ * size / SU["mesh"]["size_mm"]) for b_, s_ in assembly.bolt_rings(SU, P)) if s_ < size]
    loc += HOT.get(tag, [])
    sh = SU.get("shell"); algo3d = 10 if os.environ.get("RATCHET_GMSH_HXT") == "1" and not SU.get("topology") else 1
    rims = {}  # a shell's cut edges: CAD face id -> its line elements (corner, corner, midside); sheet: all faces of the CAD file
    if sh: used, X, conn, fid, fn, rims, sheet, thick, off = meshshell(assembly.bodies(P, SU)["PART"], split, size, curv, tag, sh, loc)
    else: bodies = assembly.bodies(P, SU); used, X, conn, fid, fn = meshbody(bodies["PART"], split, size, curv, tag, assembly.local_for(loc, bodies["PART"], True), algo3d=algo3d)
    brow, bel, mats = {"PART": (0, len(used))}, {"PART": (0, len(conn))}, [("PART", SU["material"])]
    bent = [] if sh else [BENT[tag]]; mfid, cad = [], {"PART": arrays.Faces.made(fid)}; fnb = {"PART": fn}  # face id -> node ids, per body: a faces region with "body": NAME uses that mating part's own face ids
    for mp in SU.get("mating_parts", []):  # each Mating Part meshed on its own (non-conformal interfaces), node ids stacked above the previous body
        u2, X2, c2, fid2, fn2 = meshbody(bodies[mp["name"]], [], size * mp.get("mesh_scale", 1.0), curv, f"{tag}/{mp['name']}", assembly.local_for(loc, bodies[mp["name"]], False), algo3d=algo3d); off = int(used.max())
        fnb[mp["name"]] = {t: {x + off for x in ns} for t, ns in fn2.items()}  # its inspect_part(body=NAME) face ids (same import, no split), in the stacked node ids
        n_, x_ = BENT[f"{tag}/{mp['name']}"]; bent.append((n_ + off, x_)); brow[mp["name"]] = (len(used), len(used) + len(u2)); bel[mp["name"]] = (len(conn), len(conn) + len(c2)); mats.append((mp["name"], mp["material"]))
        cad[mp["name"]] = arrays.Faces.made(fid2).moved(off)
        if not mp.get("step"): mfid.append(cad[mp["name"]])  # a solid of the part's own STEP: its faces keep their numbers in the pictures
        used, X, conn = np.concatenate([used, u2 + off]), np.vstack([X, X2]), np.vstack([conn, c2 + off])
    cap_check(tag, len(used), SU)  # before any loads, deck or solve: an over-limit level ends the run now
    row = arrays.places(used); XC = X  # XC: the nodes where the CAD has them, for the regions told by a radius
    for n_, x_ in bent:
        if len(n_): q_ = np.isin(n_, used); XC = X.copy() if XC is X else XC; XC[row(n_[q_])] = x_[q_]  # a node merged at a CAD seam is gone
    diag = float(np.linalg.norm(X.max(0) - X.min(0))); tol0 = 1e-6 * diag
    cache = {}
    def bmask(b):  # nodes of body b ("*" = all bodies)
        if b == "*": return np.ones(len(used), bool)
        m = np.zeros(len(used), bool); m[brow[b][0]:brow[b][1]] = True; return m
    bodyof = lambda m_: next(n_ for n_, (r0, r1) in brow.items() if r0 <= int(np.argmax(m_)) < r1)
    def rm(spec, body=None):  # a region means nodes of the Part unless it (or the region that contains it) says "body": name or "*"
        if isinstance(spec, dict): body = spec.get("body", body)
        if len(brow) == 1: return rg(spec, body)
        b = body or "PART"  # a named region brings its own body, else the inherited one
        return rg(spec, b) if isinstance(spec, str) and spec != "ALL" else rg(spec, b) & bmask(b)
    def rg(spec, body):
        if isinstance(spec, str):
            if spec == "ALL": return np.ones(len(used), bool)
            if (spec, body) not in cache: cache[(spec, body)] = rm(SU["regions"][spec], body)
            return cache[(spec, body)]
        if "contact_edge" in spec: return np.zeros(len(used), bool)  # edges.py: a line, on no node of its own
        k = next(k for k in spec if k not in ("tol", "body")); v = spec[k]; t = spec.get("tol"); tl = tol0 if t is None else t
        if k == "seat": return rm(v["on"], body) & (connections.off_axis(X, v["at"], v["dir"]) <= v["radius"] + tl) & ((lambda t: (t >= v["reach"][0] - tl) & (t <= v["reach"][1] + tl))((X - np.array(v["at"])) @ np.array(v["dir"])) if v.get("reach") else True)  # bolt_seats
        if k == "plane": return abs(X[:, AX[v["axis"]]] - v["at"]) <= tl
        if k in ("cylinder", "ellipse"):
            a = AX[v["axis"]]; u, w = [i for i in range(3) if i != a]; c = v["center"]
            cu, cw = (c[u], c[w]) if k == "cylinder" else (c[0], c[1])
            if k == "cylinder" and v.get("inside"): du, dw = X[:, u] - cu, X[:, w] - cw; return np.hypot(du, dw) <= v["radius"] + tl  # solid zone, e.g. a Support Zone around a bolt
            du, dw = XC[:, u] - cu, XC[:, w] - cw
            if k == "cylinder": return abs(np.hypot(du, dw) - v["radius"]) <= (2e-3 * v["radius"] if t is None else t)  # relative tolerance on the curved surface
            return abs((du / v["a"])**2 + (dw / v["b"])**2 - 1) <= (1e-4 if t is None else t)
        if k == "point":
            d = np.linalg.norm(X - np.array(v, float), axis=1)
            if len(brow) > 1: d = np.where(bmask(body or "PART"), d, np.inf)  # nearest node of the body
            i = int(d.argmin())
            if d[i] > 1e-3 * diag: die(5, "setup", f"The point at {', '.join(f'{x:g}' for x in v)} mm lies {d[i]:.3g} mm off the part. Move it onto the part.", f"[{tag}] point {v} is {d[i]:.3g} mm from the nearest node (limit {1e-3*diag:.3g})")
            m = np.zeros(len(used), bool); m[i] = True; return m
        if k == "box":
            m = np.ones(len(used), bool)
            for a, (lo, hi) in v.items(): m &= (X[:, AX[a]] >= lo - tl) & (X[:, AX[a]] <= hi + tl)
            return m
        if k == "faces":
            fb = fnb.get(body or "PART", fn)
            bad = [i for i in v if i not in fb]
            if bad and sh and set(bad) <= sheet: die(5, "setup", f"{rlabel({'faces': bad})} {'is' if len(bad) == 1 else 'are'} not on the checked side of the thin sheet. Use the same place on that side, or switch sides in the thin sheet setting of the mesh.", f"[{tag}] faces region uses face ids {bad}, which are neither on the picked skin of the shell nor a cut edge of it (in the mesh: {sorted(fb)})")
            if bad: die(5, "setup", f"{rlabel({'faces': bad})} of {body if body and body != 'PART' else 'the part'} {'is' if len(bad) == 1 else 'are'} gone, but the setup still uses it. Pick the faces again.", f"faces region uses unknown face ids {bad} on {'body ' + body if body and body != 'PART' else 'the part'} (its ids are 1..{max(fb) if fb else 0}; inspect_part{'(part_id, body=' + repr(body) + ')' if body and body != 'PART' else ''} lists them)")
            return np.isin(used, np.array(sorted(set().union(*(fb[i] for i in v)))))
        ms = [rm(s, body) for s in v]
        return np.logical_and.reduce(ms) if k == "and" else np.logical_or.reduce(ms) if k == "or" else ~np.logical_or.reduce(ms)

    sets, bc, extra, rb, linfo, tr = {}, [], [], [], [], []
    def why_empty(spec, X=X, who="the part's nodes"):  # which condition leaves the region empty, or where the material lies (as the plane pre-check says); X: the nodes of the region's own body
        def off(s):  # mm from each node to a region; None when it has no such distance (not, faces)
            while isinstance(s, str) and s != "ALL": s = SU["regions"][s]
            k = next(k for k in s if k not in ("tol", "body")); v = s[k]
            if k == "plane": return np.abs(X[:, AX[v["axis"]]] - v["at"])
            if k == "box":
                lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
                for a, (v0, v1) in v.items(): lo[AX[a]], hi[AX[a]] = min(v0, v1), max(v0, v1)
                return np.linalg.norm(np.maximum(0, np.maximum(lo - X, X - hi)), axis=1)
            if k == "cylinder":
                a = AX[v["axis"]]; u, w = [i for i in range(3) if i != a]; d = np.hypot(X[:, u] - v["center"][u], X[:, w] - v["center"][w]) - v["radius"]
                return np.maximum(0, d) if v.get("inside") else np.abs(d)
            if k == "ellipse":
                a = AX[v["axis"]]; u, w = [i for i in range(3) if i != a]; du, dw = X[:, u] - v["center"][0], X[:, w] - v["center"][1]
                return np.hypot(du, dw) * np.abs(1 - 1 / np.maximum(np.hypot(du / v["a"], dw / v["b"]), 1e-9))
            ds = [off(c) for c in v] if k in ("and", "or") else [None]
            return None if any(d is None for d in ds) else np.max(ds, axis=0) if k == "and" else np.min(ds, axis=0)
        def nearest(s):
            d = off(s); k = None if d is None else int(d.argmin())
            return "" if k is None else f"the nearest node is {d[k]:.3g} mm away at [{', '.join(f'{c:.4g}' for c in X[k])}]; "
        while isinstance(spec, str) and spec in (SU.get("regions") or {}): spec = SU["regions"][spec]
        span = who + " span " + ", ".join(f"{a} {round(float(X[:, i].min()), 4) + 0:g} to {round(float(X[:, i].max()), 4) + 0:g}" for i, a in enumerate("xyz"))  # CAD round-off (-3.3e-15) reads as 0
        sp_ = spec; bx_ = sp_.get("box") if isinstance(sp_, dict) else None
        if isinstance(bx_, dict) and bx_ and all(a in "xyz" and isinstance(v, list) and len(v) == 2 for a, v in bx_.items()):  # a box inside the bounding box can still miss the material (a notch, a hole)
            dn_ = off(sp_); k_ = int(dn_.argmin())
            inb_ = all(min(v) <= X[:, AX[a]].max() and max(v) >= X[:, AX[a]].min() for a, v in bx_.items())
            return (f"the box {json.dumps(bx_)} {'overlaps the bounding box but touches no material (an empty notch or hole)' if inb_ else 'lies outside the part'}; "
                    f"the nearest node is {dn_[k_]:.3g} mm away at [{', '.join(f'{c:.4g}' for c in X[k_])}]: widen the box to reach it, or use faces from inspect_part; {span}")
        pl_ = sp_.get("plane") if isinstance(sp_, dict) else None
        if isinstance(pl_, dict) and pl_.get("axis") in AX and isinstance(pl_.get("at"), (int, float)) and X[:, AX[pl_["axis"]]].min() <= pl_["at"] <= X[:, AX[pl_["axis"]]].max():  # a plane inside the span that no node lies on: the cause and the fix
            i_ = AX[pl_["axis"]]; d_ = np.abs(X[:, i_] - pl_["at"]); k_ = int(d_.argmin()); tl_ = sp_.get("tol"); tl_ = tol0 if tl_ is None else tl_
            return (f"no mesh node lies on the plane {pl_['axis']}={pl_['at']:g} (within tol {tl_:.3g} mm): a plane region only picks nodes on a flat CAD face or edge at exactly that coordinate, "
                    f"and the nearest node is {d_[k_]:.3g} mm away at {pl_['axis']}={X[k_, i_]:.6g}. Use the face ids from inspect_part, a thin box band around the coordinate, "
                    f"or set the region's \"tol\" (mm) wide enough to reach the nodes you mean; to put mesh nodes exactly on that plane add mesh.split_planes [{{\"axis\": \"{pl_['axis']}\", \"at\": {pl_['at']:g}}}] (face ids from inspect_part keep working with it); {span}")
        if isinstance(spec, dict) and (op := next((k for k in spec if k in ("and", "or")), None)) and isinstance(spec[op], list):
            cnt = [(json.dumps(c, separators=(", ", ": ")), int(rm(c, spec.get("body")).sum())) for c in spec[op]]
            return f"no node meets {'every' if op == 'and' else 'any'} condition ({'; '.join(f'{c} holds {n} nodes' for c, n in cnt)}); {nearest(spec)}{span}"
        return (nearest(spec) if isinstance(spec, dict) else "") + span
    def empty_words(spec):  # why_empty over the nodes of the body the region is on
        s, b = spec, None
        while isinstance(s, str) and s != "ALL": s = SU["regions"][s]
        if isinstance(s, dict): b = s.get("body")
        return why_empty(spec) if len(brow) == 1 else why_empty(spec, X[bmask(b or "PART")], "the nodes of all bodies" if b == "*" else f"the nodes of body {b}" if b and b != "PART" else "the part's nodes")
    def nset(spec, hint):
        m = rm(spec); name = spec if isinstance(spec, str) else hint
        if not m.any(): die(5, "setup", areas.words(a_) if (a_ := areas.read(SU, spec)) else f"{rlabel(spec)} is not on the part, so nothing can act there. Pick its faces again.", f"[{tag}] region {name} has no nodes: {empty_words(spec)}")
        sets[name] = used[m]; return name, m
    for n_, p_ in SU.get("probes", {}).items():  # a probe region with no nodes is exit 5 here, not a numpy error in level_post
        if "region" not in p_ or p_.get("field") in ("F", "BF"): continue
        if not rm(p_["region"]).any(): die(5, "setup", f"The place where {n_} is measured is not on the part. Pick its faces again.", (f"[{tag}] region {p_['region']} has no nodes" if isinstance(p_["region"], str) else f"[{tag}] probe {n_} region has no nodes") + f": {empty_words(p_['region'])}")  # the cause and the fix, as nset gives
    fid = cad["PART"]
    return SimpleNamespace(cad=cad, sh=sh, off=off if sh else 0, thick=thick if sh else None, used=used, X=X, conn=conn, fid=fid, mfid=mfid, fn=fn, fnb=fnb, rims=rims, rim_held=False, brow=brow, bel=bel, mats=mats, row=row, diag=diag, tol0=tol0, bmask=bmask, bodyof=bodyof, rm=rm, sets=sets, bc=bc, extra=extra, rb=rb, linfo=linfo, tr=tr, nset=nset, size=size)


def ring_seats(SU, tag, Z, c, w, H):
    """c, w and H of bolt_seats with an end that was picked as the wall of a plain hole moved to the flat ring where that hole ends (connections.ring_of): the head always, the nut when the bolt says "nut": "ring" (contract.NUT_END). A thread stays on the wall, and stress_at says when the highest stress sits there."""
    w, H = list(w), list(H)
    for j, k in enumerate(("head", "thread")):
        (b, f), (seat, walls) = w[j], H[j]; ids = [i for i, n in Z.fnb[b].items() if i not in f and n]; thr = j == 1 and bool(c.get("threaded")); on_wall = j == 1 and connections.nut_on_wall(c)
        if (q := connections.ring_of(Z.X, seat, walls, np.concatenate(H[1 - j][0]), c["d_mm"], on_wall)) is not None and not q[1]: Z.thin.setdefault(c["name"], []).append(k)
        elif q is not None:
            q = q[0]; w[j] = (b, [*f, ids[q]]); H[j] = ([*seat, walls[q]], [x for i, x in enumerate(walls) if i != q]); c = {**c, k: {"faces": w[j][1], "body": b}}
            if tag == "fine": log("fea", f"[{tag}] bolt {c['name']}: the wall of a plain hole was picked, so the {'head' if j == 0 else 'nut'} sits on the flat ring around it (face {ids[q]}).")
        elif thr and len(on := [i for i, n in zip(f, seat) if connections.flat(Z.X[n]) is None]) and len(on) < len(f): w[j] = (b, on); H[j] = ([n for i, n in zip(f, seat) if i in on], [*walls, *(n for i, n in zip(f, seat) if i not in on)]); c = {**c, k: {"faces": on, "body": b}}  # a thread: the wall that was picked with its flat face
        if not any(connections.flat(Z.X[n]) is not None for n in H[j][0]): Z.grips.append((c["name"], np.unique(np.concatenate(H[j][0])), assembly.head_radius(c["d_mm"], c["d_mm"] / 2) - c["d_mm"] / 2))
    return c, w, H


def cad_faces(SU, Z, spec, body=None):
    """(body, ids) of the CAD faces a region covers in full, whether it names them or is the plane or the wall and the box the page saves for a click on an added part (assembly.clicked), else None."""
    if not (w := assembly.clicked(SU, spec, body)) or w[0] not in Z.fnb or not isinstance(next(iter(w[1]), 0), dict): return w
    top = np.zeros(len(Z.X), bool); top[Z.row(np.unique(Z.conn[:, :3 if Z.sh else 4]))] = True  # the corner nodes: they lie on the CAD, middle nodes may not
    f = assembly.covered(w[1], {i: Z.X[(r := Z.row(np.fromiter(n, int)))[top[r]]] for i, n in Z.fnb[w[0]].items() if n}); return f and (w[0], f)


def filled(Z, spec):
    """(body, ids) of the CAD faces whose mesh points are exactly those of a region, however it is written (a bare plane takes all of a flat face), else None."""
    m = Z.rm(spec)
    for b, fs in Z.fnb.items():
        on = {i: r for i, n in fs.items() if n and m[r := Z.row(np.fromiter(n, int))].all()}
        if on and len(np.unique(np.concatenate(list(on.values())))) == int(m.sum()): return b, list(on)
    return None


def bolt_seats(SU, tag, Z):
    """The connections, with each bolt whose head and nut were picked as whole faces seated around the hole it goes through. The middle of a plate's face
    is not where its hole is: taken there, the bolt stood askew between the plates, pushed them apart sideways, and the contact never settled."""
    out = []; Z.loose = {}; Z.thin = {}; Z.seats = {}; Z.axes = {}; Z.grips = []  # axes: {bolt: (a point on the axis, the axis) of the hole it is seated in}; loose: {bolt: its ends on an area that is no whole face, so not seated around a hole}; thin: {bolt: its ends whose flat ring has too few mesh points}; seats: {bolt: the flat rings its head and its nut press on} for joints._seats; grips: the ends that hold on to the wall of a hole, as a thread does: (bolt, rows of its nodes, how far a head would reach past the hole)
    for c in SU.get("connections") or []:
        w = [cad_faces(SU, Z, c[k]) for k in ("head", "thread")] if c["type"] == "bolt" and not Z.sh else [None]
        if len(w) > 1 and not all(w) and any(connections.flat(Z.X[Z.rm(c[k])]) is not None for k in ("head", "thread")) and all(v := [w_ or filled(Z, c[k]) for w_, k in zip(w, ("head", "thread"))]): w = v  # whole faces written as a plane count like picked ones
        if all(w): c = {**c, **{k: {"faces": f, "body": b} for k, (b, f) in zip(("head", "thread"), w)}}
        elif c["type"] == "bolt" and not Z.sh: Z.loose[c["name"]] = [k for k, w_ in zip(("head", "thread"), w) if not w_ and (assembly.clicked(SU, c[k]) or connections.flat(P_ := Z.X[Z.rm(c[k])]) is not None and np.linalg.norm(P_ - (P_.min(0) + P_.max(0)) / 2, axis=1).max() > 1.5 * assembly.head_radius(c["d_mm"], c["d_mm"] / 2))]  # an area drawn as large as a head is meant so
        if all(w) and all(b in Z.fnb and set(f) <= set(Z.fnb[b]) for b, f in w):
            H = [([Z.row(np.fromiter(Z.fnb[b][i], int)) for i in f], [Z.row(np.fromiter(n, int)) for i, n in Z.fnb[b].items() if i not in f and n]) for b, f in w]; c, w, H = ring_seats(SU, tag, Z, c, w, H); fit = connections.shared_holes(Z.X, *H, c["d_mm"])
            if len(fit) > 1: die(5, "setup", connections.hole_words(c["name"], len(fit)), f"[{tag}] bolt {c['name']}: holes at " + "; ".join(", ".join(f"{x:.4g}" for x in p_) for p_, _, _ in fit) + " mm")
            if fit:
                at, a, r = fit[0]; Z.axes[c["name"]] = at, a; Q = []
                for k, R, (seat_, wall_) in zip(("head_mm", "nut_mm"), assembly.seat_radii(c, r), H):  # a washer counts as far as its flat face goes
                    on_ = [n for n in seat_ if connections.flat(Z.X[n]) is not None]; far = connections.room(Z.X, on_, wall_, at, a, r) if on_ else None; own_ = bool(c.get(k)) and bool(on_)
                    if own_ and R <= 1.02 * r: die(5, "setup", f"bolt {c['name']}: the {'head' if k == 'head_mm' else 'nut'} is {2 * R:.4g} mm across and its hole {2 * r:.4g} mm, so it falls through. Type a larger {k}, that of the washer if there is one")
                    cut = own_ and far is not None and max(far, assembly.head_radius(c["d_mm"], r)) < R * 0.999; Q.append((max(far, assembly.head_radius(c["d_mm"], r)) if cut else R, {**({"r_room_mm": round(far, 6)} if far is not None else {}), **({"asked_mm": c[k]} if cut else {})}))
                Z.seats[c["name"]] = [{"end": e, "body": b, "r_hole_mm": round(r, 6), "r_head_mm": round(R, 6), "at": [round(float(x), 6) for x in at], "axis": [round(float(x), 9) for x in a], **more_} for e, (b, _), h, (R, more_) in zip(("head", "nut"), w, H, Q) if any(connections.flat(Z.X[n]) is not None for n in h[0])]
                i = int(np.argmax(np.abs(a))); near = lambda R: {"cylinder": {"center": [round(x, 6) for x in at], "axis": "xyz"[i], "radius": R, "inside": True}}
                on = {k: {"faces": F} if 0 < len(F := [f for f, n in zip(fs, h[0]) if connections.flat(Z.X[n]) is not None]) < len(fs) else c[k] for k, (_, fs), h in zip(("head", "thread"), w, H)}  # the wall of a hole picked with its flat face only says which hole
                c = {**c, **{k: {**({"and": [on[k], near(R)]} if abs(a[i]) > 1 - 1e-9 else {"seat": {"on": on[k], "at": at, "dir": a, "radius": R}}), "body": b} for k, (b, _), (R, _) in zip(("head", "thread"), w, Q)}}
                for j, k in enumerate(("head", "thread")):  # an end on a round face that is not the wall of the hole: the side of it the bolt meets first
                    q = np.unique(np.concatenate(H[j][0]))
                    if not any(connections.flat(Z.X[n]) is not None for n in H[j][0]) and not connections.wall_radius(Z.X[q], at, a) and (z_ := connections.near_end(Z.X, q, np.unique(np.concatenate(H[1 - j][0])), at, a, Q[j][0])): c[k] = {"seat": {"on": {"faces": w[j][1]}, "at": at, "dir": a, "radius": Q[j][0], "reach": z_}, "body": w[j][0]}
                if tag == "fine": log("fea", f"[{tag}] bolt {c['name']}: seated around its hole, diameter {2 * r:.4g} mm at ({', '.join(f'{x:.4g}' for x in at)}) mm, up to {Q[0][0]:.4g} mm from its axis under the head and {Q[1][0]:.4g} mm at the other end")
        out.append(c)
    return out


def level_loads(SU, tag, Z):
    SU0 = SU
    used, X, conn, row, brow, bel, mats, nset, sets, bc, extra, rb, linfo, tr = Z.used, Z.X, Z.conn, Z.row, Z.brow, Z.bel, Z.mats, Z.nset, Z.sets, Z.bc, Z.extra, Z.rb, Z.linfo, Z.tr
    sh = Z.sh
    if sh:
        R4 = row(conn[:, :3]); BF = None; Z.bf = None
    else:
        R4 = row(conn[:, :4]); n_el = len(conn)
        bf_ix = arrays.singles(arrays.triples(np.concatenate([R4[:, list(f)] for f in FACES]), len(used))); e_, k_ = bf_ix % n_el, bf_ix // n_el
        BF = [(es := np.sort(e_[k_ == k]), [R4[es, a] for a in f]) for k, f in enumerate(FACES)]  # the faces on the outer surface (interior faces, shared by 2 tets, never take loads), as lfaces reads them
        Z.bf = (e_, k_, conn[e_[:, None], np.array(FACES)[k_]], bf_ix)
    try: SU = Z.SU = split_.hold(SU, Z)
    except ValueError as ex_: die(5, "setup", str(ex_))
    AN = SU.get("analysis", "static"); stp = SU.get("steps") or [{"name": "static", "loads": SU.get("loads", [])}]
    if AN in vibration.MODAL: stp = sum(vibration.load_steps(SU), [])
    if AN == "buckle" and SU.get("preload"): stp = prebuckle.steps(SU)
    if AN in thermal.ANALYSES: stp, heat_ = thermal.split(SU)
    if AN == "transient": stp = nonlinear.split(SU)
    cn = bolt_seats(SU, tag, Z); cbc = [(i, b) for i, b in enumerate(SU["bcs"]) if "coupling" in b]
    XM = midsurface(X, row(conn), -Z.off * sh["thickness_mm"]) if sh else X  # where a shell carries its forces: the middle surface, half a thickness inside the picked skin
    Z.XM = XM
    def cadf(spec, body=None):  # (body, its CAD face ids) of a region that is nothing but whole faces, else None
        return (w[0], {int(x) for x in w[1]}) if (w := cad_faces(SU, Z, spec, body)) and w[0] in Z.cad else None
    def rim(spec):  # the line elements of the cut edges of a shell that a faces region names, and whether it names nothing else
        cf = w[1] if Z.rims and (w := cadf(spec)) and w[0] == "PART" else (); r_ = [Z.rims[f] for f in sorted(cf) if f in Z.rims]
        return (row(np.vstack(r_)), len(r_) == len(cf)) if r_ else (None, False)
    def rlen(e): return np.linalg.norm(XM[e[:, 1]] - XM[e[:, 2]], axis=1) + np.linalg.norm(XM[e[:, 0]] - XM[e[:, 2]], axis=1)
    cx = connections.Conn(used, XM, conn, row, bf=Z.bf[:3] if Z.bf is not None else None, t=sh["thickness_mm"] if sh else 0.0) if cn or cbc or any(l["type"] == "remote" for st_ in stp for l in st_["loads"]) else None
    rfm = np.zeros((len(used), 3), bool)  # rfm: dofs held by plain bcs, whose reactions close the equilibrium check (a free dof of a held node carries applied load, not reaction)
    hold_ = [(i, b, *nset(b["region"], f"BC{i}")) for i, b in enumerate(SU["bcs"]) if "coupling" not in b and "dofs" in b and not supports.elastic(b)]; Z.frames = Q_, who_, parts_ = supports.frames([(b, m_) for _, b, _, m_ in hold_], X)
    for j_, (i, b, nm, m_) in enumerate(hold_):
        rfm[np.ix_(m_, [d_ - 1 for d_ in b["dofs"] if d_ <= 3])] = True; turned_, cyl_ = who_ == j_, None  # its nodes with a cylindrical system, and the set that is just those
        for k, (q_, ds_) in enumerate(parts_[j_]):  # its nodes, and in sets of their own those that are held in other directions: on the axis of a cylindrical support, on the rim it shares with another one (supports.frames)
            if not q_.any(): continue
            ns_ = nm if k == 0 and q_.sum() == m_.sum() else f"BC{i}_P{k}"
            if ns_ != nm: sets[ns_] = used[q_]
            bc += [f"{ns_}, {a}, {z}" for a, z in ranges([d_ + 1 for d_ in ds_] + [d_ for d_ in b["dofs"] if d_ > 3])]
            if turned_.any() and (q_ == turned_).all(): cyl_ = ns_
            if cx: cx.blocked |= (h_ := {(int(n_), d_ + 1) for n_ in used[q_] for d_ in ds_} | {(int(n_), d_) for n_ in used[q_] for d_ in b["dofs"] if d_ > 3}); cx.held |= h_
        if "cyl" not in b and (e_ := rim(b["region"])[0]) is not None and (r_ := rim_turns(b["dofs"], (XM - X)[np.unique(e_)])):  # the solid's cut edge has a height, so holding it also stops the sheet from turning about it
            nr_ = f"BC{i}_RIM"; sets[nr_] = used[np.unique(e_)]; bc += [f"{nr_}, {d_}, {d_}" for d_ in r_]; Z.rim_held = True
            if cx: cx.blocked |= {(int(n_), d_) for n_ in sets[nr_] for d_ in r_}; cx.held |= {(int(n_), d_) for n_ in sets[nr_] for d_ in r_}
        if turned_.any():  # cylindrical system on these nodes: dof 1 radial, 2 tangential, 3 axial (a radial-only support = dofs [1])
            if not cyl_: cyl_ = f"BC{i}_CYL"; sets[cyl_] = used[turned_]
            c = np.array(b["cyl"]["center"], float); e_ = np.eye(3)[AX[b["cyl"]["axis"]]]
            tr += [f"*TRANSFORM, NSET={cyl_}, TYPE=C", ", ".join(f"{v:.9g}" for v in [*c, *(c + 100 * e_)])]
    if cx and Q_ is not None: cx.Q = Q_
    for i_, k_ in enumerate((SU.get("topology") or {}).get("keep", [])): nset(k_, f"KEEP{i_}")  # an *NSET per topology keep region, for topo.py
    nid = int(used.max()) + 1; MIDx = {(0, 1): 3, (1, 2): 4, (0, 2): 5} if sh else MID  # tri6 midside columns
    if sh:  # an S6 is its own single load face: P1 acts along its +normal, which meshshell points into the material (inward, the pressure convention); lfaces yields the outward vector
        for t_ in ("pressure", "bearing"):
            if Z.off == 0 and any(l["type"] == t_ for st_ in stp for l in st_["loads"]): die(5, "setup", f"A {t_} load needs a solid part: a bare surface has no inner side. Use a force spread over the face.", f"[{tag}] shell {t_} needs a solid STEP (a surface body has no inward side): use a distributed load")
        def LF(m):
            sel = np.nonzero(m[R4].all(1))[0]; p0, p1, p2 = X[R4[sel, 0]], X[R4[sel, 1]], X[R4[sel, 2]]; yield 1, (0, 1, 2), sel, p0, p1, p2, -0.5 * np.cross(p1 - p0, p2 - p0)
    else:
        LF = lambda m: lfaces(m, X, R4, BF)
    Z.held_loads = []  # what a person must know about loads that a support takes in part (level_post puts them into the result)
    def deep(spec, F, body=None):  # how deep points of the element faces F lie inside a region (areas.cover): a plane, a wall and a face number take whole element faces, a box and a full cylinder have a border
        if isinstance(spec, str) and spec != "ALL": spec = SU["regions"][spec]
        if isinstance(spec, dict): body = spec.get("body", body)
        on = Z.rm("ALL", body)[row(F)].all(1); k = next((k for k in ("and", "or", "not", "box") if k in spec), None) if isinstance(spec, dict) else "ALL"; hard = lambda a: lambda p, i, e: np.where(a[i], np.inf, -np.inf)
        if k == "ALL": return hard(on)
        if k == "box" or k is None and (spec.get("cylinder") or {}).get("inside"): d = areas.depth_in(spec, Z.tol0); g = lambda p, i, e: d(p, e)
        elif k is None: return hard(on & (np.isin(Z.cad.get(body or "PART", Z.fid).of(F), spec["faces"]) if "faces" in spec else Z.rm(spec, body)[row(F)].all(1)))
        else: L = [deep(x, F, body) for x in spec[k]]; g = lambda p, i, e: (lambda q: q.min(0) if k == "and" else q.max(0) if k == "or" else -q.max(0))(np.array([h(p, i, -e if k == "not" else e) for h in L]))
        return lambda p, i, e: np.where(on[i], g(p, i, e), -np.inf)
    from types import SimpleNamespace
    outer, known, cut_ = [], {}, {}
    def surface(spec, points=False):  # (corner nodes, points, area vectors, CAD faces, nodes) of all outer element faces, and the key of the region in `known`: the share of each that lies in it. points: also where on the cut ones (cut_)
        if not outer:
            for f_ in LF(np.ones(len(used), bool)):
                k, abc, sel, *_, v_ = f_
                if len(sel): F = conn[sel][:, list(abc)]; ids = conn[sel][:, [*abc, *(MIDx[tuple(sorted((abc[i], abc[j])))] for i, j in ((0, 1), (1, 2), (0, 2)))]]; outer.append((k, sel, F, X[row(ids)], v_, sum(np.where((c_ := Z.cad[b].of(F)) >= 0, c_ + 1000000 * i, 0) for i, b in enumerate(brow)), ids, f_))
        F, P_, V, C, ids = (np.concatenate([o[i] for o in outer]) for i in (2, 3, 4, 5, 6)); q_ = areas.key(spec)
        if q_ not in (cut_ if points else known): o_ = [] if points else None; known[q_] = areas.cover(P_, deep(spec, F), points=o_); cut_.update({q_: tuple(np.concatenate([x[i] for x in o_]) for i in range(3))} if points else {})
        return F, P_, V, C, ids, q_
    def over(kind, spec, faces):  # (whole element faces, those the border cuts or None) of a region that carries something by area. The elements it takes whole leave a ragged edge: neither the size nor the middle of it is that of the region. kind "force": its total is given, a strip that nothing carries only moves the middle, so that gets a word later
        faces = [f_ for f_ in faces if len(f_[2])]
        if not faces or not areas.cuts(SU.get("regions") or {}, spec): return faces, None
        F, P_, V, C, ids, q_ = surface(spec, True); x = known[q_]; A_ = np.linalg.norm(V, axis=1); by = {f_[0]: f_[2] for f_ in faces}; on = np.concatenate([np.isin(o[1], by.get(o[0], ())) for o in outer]); in_ = np.isin(C, np.unique(C[on]))  # a CAD face without a whole element in the region takes nothing: a thin box around a flat face means that face, not a strip of its neighbours
        off = float((x * A_)[~in_].sum()) / max(float((x * A_).sum()), 1e-300); w_ = in_ & (x >= 1 - 5e-3); c_ = np.nonzero(in_ & (x > 5e-3) & ~w_)[0]; out, r0 = [], 0  # closer than that it is the round-off of a border along the edge of a face
        for o in outer:
            k_ = w_[r0:r0 + len(o[1])]; r0 += len(o[1]); k, abc, *q = o[7]
            if k_.any(): out.append((k, abc, *(a_[k_] for a_ in q)))
        if off > (0.03 if kind == "force" else 0.01): t_ = areas.rough(kind, areas.called(spec, rlabel), float((x * A_)[in_].sum()), off); Z.held_loads += [t_] * (t_ not in Z.held_loads); log("mesh", f"[{tag}] {t_}")
        if not len(c_): return out, None
        at, L_, h_ = cut_[q_]; no = np.full(len(F), -1); no[c_] = np.arange(len(c_)); g_ = no[at] >= 0; el, k_ = (np.concatenate(a_)[c_] for a_ in ([o[1] for o in outer], [np.full(len(o[1]), o[0]) for o in outer]))
        return out, SimpleNamespace(ids=ids[c_], P=P_[c_], v=V[c_], share=x[c_], Q=(no[at[g_]], L_[g_], h_[g_]), el=el, k=k_)
    def by_area(kind, spec, faces):  # [(factor, element faces)] of what goes by area: the elements a region takes whole do not fill it where its border runs through a face, so what they carry is scaled to the area it has on each CAD face (areas.share)
        faces = [f_ for f_ in faces if len(f_[2])]
        if not faces or not areas.cuts(SU.get("regions") or {}, spec): return [(1.0, f_) for f_ in faces]
        F, P_, V, C, _, q_ = surface(spec)
        by = {f_[0]: f_[2] for f_ in faces}; on = np.concatenate([np.isin(o[1], by.get(o[0], ())) for o in outer]); w, off = areas.share(known[q_], V, C, on); w_ = np.zeros(len(F)); w_[on] = w; out, r0 = [], 0; at = {}
        for o in outer: at[o[0]] = (o[1], w_[r0:r0 + len(o[1])]); r0 += len(o[1])
        for k, abc, sel, *q in faces:
            es, x = at[k]; x = x[np.searchsorted(es, sel)]; out += [(float(u), (k, abc, sel[x == u], *(a_[x == u] for a_ in q))) for u in np.unique(x) if u > 0]
        if off > 0.01:
            A_ = float((w * np.linalg.norm(V[on], axis=1)).sum()); t_ = areas.rough(kind, areas.called(spec, rlabel), A_, off); Z.held_loads += [t_] * (t_ not in Z.held_loads); log("mesh", f"[{tag}] {t_}")
        return out
    Z.by_area, Z.over = by_area, over
    def excepts(spec):  # whether a region says "everything except" somewhere
        while isinstance(spec, str) and spec != "ALL": spec = SU["regions"][spec]
        return isinstance(spec, dict) and ("not" in spec or any(excepts(x) for k in ("and", "or") for x in spec.get(k) or []))
    def whole(spec, F, body=None):  # which mesh faces (their 3 corner nodes) lie in a region that says "everything except". Asked of the nodes, the edge of the face left
        if isinstance(spec, str) and spec != "ALL": spec = SU["regions"][spec]   # out would go with it, and with it every mesh face that touches the edge: 7% of the cooled area of a block
        if isinstance(spec, dict): body = spec.get("body", body)
        k = next((k for k in ("and", "or", "not") if isinstance(spec, dict) and k in spec), None)
        if k: L = [whole(x, F, body) for x in spec[k]]; return np.logical_and.reduce(L) if k == "and" else np.logical_or.reduce(L) if k == "or" else Z.rm("ALL", body)[row(F)].all(1) & ~np.logical_or.reduce(L)
        on = Z.rm(spec, body)[row(F)].all(1); cf = cadf(spec, body); return on & np.isin(Z.cad[cf[0]].of(F), list(cf[1])) if cf else on
    def LFc(m, spec, only=None):  # LF, but a faces region loads only the element faces meshed on its CAD faces. A mesh face of a narrow
        if rim(spec)[1]: return
        if excepts(spec):
            for k, abc, sel, *q_ in LF(np.ones(len(used), bool)):
                keep = whole(spec, conn[sel][:, list(abc)]) if len(sel) else np.zeros(0, bool); yield k, abc, sel[keep], *(x[keep] for x in q_)
            return
        w = cadf(spec); one = only or ({ar_[0]} if not w and (ar_ := areas.read(SU, spec)) else None); b_, cf = (areas.body(SU, spec) or "PART", one) if one else w or (None, None)   # neighbour face whose 3 corners all sit on the region's edges is in the node mask too (7% extra area on the jacket)
        L = list(LF(m)); keep = [np.isin(Z.cad[b_].of(conn[f_[2]][:, list(f_[1])]), list(cf)) for f_ in L] if cf else []
        yield from ((k, abc, *(x[o_] for x in q_)) for (k, abc, *q_), o_ in zip(L, keep)) if keep and (not w or any(o_.any() for o_ in keep)) else L
    try: sup = Z.sup = supports.Supports(SU, Z, LFc, rlabel)
    except ValueError as ex_: die(5, "setup", f"[{tag}] {ex_}")
    def area_of(spec):  # a circle or a box on a flat face (areas.py) and the element faces of that whole face, else None
        if (a_ := areas.read(SU, spec)) is None: return None
        s_ = {"faces": [a_[0]], "body": areas.body(SU, spec) or "PART"}; F_ = list(LFc(Z.rm(s_), s_, {a_[0]})); return (a_, F_) if a_[0] in (Z.rims or {}) or areas.fits(a_, F_) else None
    for r_ in areas.rows(SU):  # a circle or a box on a face must hold a whole element face: a few nodes in it would carry the load as points, or hold the part by a line
        if areas.read(SU, r_["region"]) and not any(len(f_[2]) for f_ in LFc(Z.rm(r_["region"]), r_["region"])) and (a_ := area_of(r_["region"])): die(5, "setup", areas.words(a_[0], a_[0][0] in (Z.rims or {})), f"[{tag}] region {r_['region']} has no element faces with all 3 corner nodes inside")
        if (a_ := areas.read(SU, r_["region"])) and a_[5] and not area_of(r_["region"]): die(5, "setup", areas.words(a_, steep=True), f"[{tag}] region {r_['region']}: the face inside the circle turns more than 80 degrees away from the {'xyz'[a_[1]]} axis, or the range holds two layers of it")
    def rcen(m, spec):  # area-weighted centroid of the region's outer faces (the "region centroid" get_workflow names); node mean if it has no whole face
        A_, S_ = 0.0, np.zeros(3)
        if (e_ := rim(spec))[1]: w_ = rlen(e_[0]); return (w_[:, None] * np.einsum("njk,j->nk", XM[e_[0]], [1 / 6, 1 / 6, 4 / 6])).sum(0) / w_.sum()
        fs_, cut = over("force", spec, LFc(m, spec))
        for _k, _abc, _sel, p0, p1, p2, v_ in fs_:
            a_ = np.linalg.norm(v_, axis=1); A_ += float(a_.sum()); S_ += (a_[:, None] * (p0 + p1 + p2) / 3).sum(0)
        if cut: S_ += supports.part_forces(cut.P, cut.Q, lambda x, nA, i: x * supports.size(x, nA))[0].sum((0, 1)); A_ += float(supports.part_forces(cut.P, cut.Q, supports.size)[0].sum())
        return S_ / A_ if A_ > 0 else X[m].mean(0)
    rbc = {}  # the force rigid body's reference point per region
    def newn(c):  # a reference node; with connections the ids come from the one counter in cx
        nonlocal nid
        if cx: return cx.new(c)
        extra.append((nid, c)); nid += 1; return nid - 1
    bolted = AN == "static" and any(c["type"] == "bolt" for c in cn)
    if (AN in ("static", "thermal_stress") or AN in vibration.MODAL and SU.get("preload") is not None) and rfm.any(): sets["EQ_RF"] = used[rfm.any(1)]
    eq, eqg = {}, {}  # step -> [applied force, applied moment about the origin]; step -> gross applied force (sum of |F|), the scale of a self-balanced load
    def ea(st, F, pt, Mo=(0, 0, 0), g=None):  # g: gross force of a load summed before ea (pressure, centrifugal), else |F|
        e_ = eq.setdefault(st["name"], [np.zeros(3), np.zeros(3)]); F = np.asarray(F, float); e_[0] += F; e_[1] += np.cross(pt, F) + np.asarray(Mo, float)
        eqg[st["name"]] = eqg.get(st["name"], 0.0) + (float(np.linalg.norm(F)) if g is None else float(g))
    def eaN(st, acc):  # nodal forces {(node, dof): value}: into the deck (sup.cloads) and the balance
        ids_, ix_ = np.unique([n_ for n_, _ in acc], return_inverse=True); f_ = np.zeros((len(ids_), 3)); f_[ix_, [d_ - 1 for _, d_ in acc]] = list(acc.values())
        sup.add(st, ids_, f_, True); F_, M_, g_ = sup._sum(ids_, f_); ea(st, F_, np.zeros(3), M_, g_)
        if len(brow) > 1 and g_: n_ = np.linalg.norm(f_, axis=1); r_ = row(ids_); Z.share[(si, i)] = {b_: float(n_[(r_ >= r0) & (r_ < r1)].sum()) / float(n_.sum()) for b_, (r0, r1) in brow.items()}
    def rhos(l):  # density per element, 0 outside the load's body
        r_ = np.zeros(len(conn))
        for n_, m_ in mats: r_[bel[n_][0]:bel[n_][1]] = m_.get("density_t_mm3", 0.0) if l.get("body", n_) == n_ else 0.0
        return r_
    if AN != "static": bolted = bool(stp) and stp[0]["name"] == connections.PRE and any(c["type"] == "bolt" for c in cn)
    elif bolted: stp = [{"name": connections.PRE, "loads": []}] + stp  # bolts: the preload step comes first
    Z.share, jt_, jw_ = {}, {}, np.zeros(len(used))  # share: what each body gets of a force on several; jt_: the joint loads as nodal forces; jw_: how much of their faces every node has
    for si, st in enumerate(stp):
        for i, l in enumerate(st["loads"]):
            if l["type"] != "joint": continue
            if sh: die(5, "setup", "A joint load needs a solid part.")
            if not (fs_ := [f_ for f_ in sup.faces(Z.rm(l["region"]), lambda m__: LFc(m__, l["region"])) if len(f_[0])]): die(5, "setup", no_area("force", rlabel(l["region"])))
            jt_[si, i] = ids_, F_ = split_.spread(P, l, fs_); f_ = np.zeros((len(used), 3)); np.add.at(f_, row(ids_).ravel(), F_.reshape(-1, 3)); s_ = np.linalg.norm(f_, axis=1); s_[s_ < 1e-3 * max(s_.max(), 1e-300)] = 0
            jt_[si, i] = np.where(s_[:, None] > 0, f_, 0); jw_ = np.maximum(jw_, s_ / max(s_.max(), 1e-300))
    rbs, sl, remo = {}, [], {}  # remo: applied remote loads per connection name and step  # rigid body per force region; (CLOAD, DLOAD) lines per step
    bodies = Z.bodies = cx.bodies if cx else supports.Bodies(X, used)
    for i, b in cbc:  # a rigid support comes first: a load on its face goes into its body
        if b["coupling"] != "kinematic": continue
        nm, m = nset(b["region"], f"BC{i}")
        try: cx.rest(b.get("name", nm), m, b.get("at"))
        except ValueError as ex_: die(5, "setup", f"[{tag}] {ex_}")
    for si, st in enumerate(stp):
        cl, dl = [], []
        for i, l in enumerate(st["loads"]):
            if sh and l["type"] in ("pressure", "bearing") and rim(l["region"])[0] is not None: die(5, "setup", f"The {l['type']} acts on {rlabel(l['region'])}, a cut edge of the thin sheet, which takes only a force.", f"[{tag}] {l['type']} on a cut edge of a shell ({l['region']}): it has no element faces; use a force or distributed load")
            took = {}  # how the load reaches its nodes, for Supports.taken
            nm, m = nset(l["region"], f"LD{si}_{i}") if l["type"] not in (*supports.NO_REGION, "joint") else (None, None); ex_ = {"step": st["name"]} if SU.get("steps") or SU.get("preload") is not None and st["name"].startswith(connections.PRE) else {}
            if l["type"] == "force" and (m & rfm.any(1)).any() and supports.loose(m, rfm.any(1), X, rim(l["region"])[1]) is m and (rim(l["region"])[1] or any(len(f_[2]) for f_ in LFc(m, l["region"]))):  # the free nodes of the face do not span a plane, and a held node cannot be in a rigid body (an edge has no element faces to spread a force over: it stays as it is)
                l = {**l, "type": "distributed"}; log("mesh", f"[{tag}] force on {nm}: {int((m & rfm.any(1)).sum())} of {int(m.sum())} nodes are held by a support, which leaves too few for the rigid body that carries a force: spread evenly over the face, as a distributed load")
                wd_ = supports.spread_words(l, rlabel); Z.held_loads += [wd_] * (wd_ not in Z.held_loads)
            if l["type"] == "force" and sum(bool(m[r0:r1].any()) for r0, r1 in brow.values()) > 1:  # its faces are on several bodies: one rigid body would tie them together, so each takes its share by area
                l = {**l, "type": "distributed"}; log("mesh", f"[{tag}] force on {nm}: its faces are on several bodies, so it is spread evenly over them and does not join them")
            if l["type"] == "centrifugal":  # body force rho w^2 r_perp: ccx *DLOAD CENTRIF takes w^2 and the axis; the applied force and moment come from a 4-point rule per tet (exact for the quadratic r x f)
                w_ = l["omega_rad_s"] if "omega_rad_s" in l else l["rpm"] * np.pi / 30; ax_ = np.array(l["axis"], float); ax_ /= np.linalg.norm(ax_); c_ = np.array(l.get("center", [0, 0, 0]), float); rho_ = rhos(l)
                dl.append(f"{l['body'] if l.get('body') and len(brow) > 1 else 'EALL'}, CENTRIF, {w_ * w_:.9g}, " + ", ".join(f"{v:.9g}" for v in (*c_, *ax_)))  # the body's elset exists only in a multi-body model
                if sh: Pt = XM[R4]; Vt = np.linalg.norm(np.cross(Pt[:, 1] - Pt[:, 0], Pt[:, 2] - Pt[:, 0]), axis=1) / 2 * sh["thickness_mm"]
                else: Pt = X[row(conn[:, :4])]; Vt = np.abs(np.einsum("ni,ni->n", Pt[:, 1] - Pt[:, 0], np.cross(Pt[:, 2] - Pt[:, 0], Pt[:, 3] - Pt[:, 0]))) / 6
                Fc_, Mc_, g_c = sup.body(st, rho_, lambda x: w_ * w_ * ((x - c_) - ((x - c_) @ ax_)[:, None] * ax_)); ea(st, Fc_, np.zeros(3), Mc_, g_c)
                linfo.append({"type": "centrifugal", "omega_rad_s": float(w_), "axis": [float(v) for v in ax_], "center": [float(v) for v in c_], "body": l.get("body", "*"), "mass_t": float((rho_ * Vt).sum()), **ex_})
            elif l["type"] == "gravity":
                g_ = np.array(l["vector"], float); s_ = float(np.linalg.norm(g_)); dl.append(f"{l['body'] if l.get('body') and len(brow) > 1 else 'EALL'}, GRAV, {s_:.9g}, " + ", ".join(f"{v:.9g}" for v in g_ / s_))
                F_, M_, _ = sup.body(st, rhos(l), lambda x: np.tile(g_, (len(x), 1))); ea(st, F_, np.zeros(3), M_)
                linfo.append({"type": "gravity", "vector": l["vector"], "body": l.get("body", "*"), "mass_t": float(np.linalg.norm(F_)) / s_, "force": [float(f"{v:.6g}") for v in F_], **ex_})
            elif l["type"] == "joint":  # what a joint of the assembly put on this part (split.py), node by node: only the nodes it reaches are in its set, so topology keeps no more than those
                q_ = np.nonzero(jt_[si, i].any(1))[0]; linfo.append({"type": "joint", "region": rlabel(l["region"]), **({"name": l["name"]} if l.get("name") else {}), "force": l["force"], "moment": l["moment"], "at": l["at"], "nodes": len(q_), **ex_})
                if len(q_): sets[f"LD{si}_{i}"] = used[q_]; eaN(st, {(int(used[n_]), d_ + 1): float(jt_[si, i][n_, d_]) for n_ in q_ for d_ in range(3)})
            elif l["type"] == "move": linfo.append({"type": "move", "support": l["support"], "vector": l["vector"], **ex_})  # sup.move_lines writes it
            elif l["type"] == "force":  # rigid body at the region centroid shares the force over the quadratic faces
                if nm not in rbs:
                    c = rcen(m, l["region"]); rbc[nm] = c; fr_ = supports.loose(m, rfm.any(1), X, rim(l["region"])[1]); rbs[nm] = bodies.add(("force", nm), f"LDF_{nm}", m, c, sets, rb, newn, nm, fr_)
                    if fr_ is not m: log("mesh", f"[{tag}] force on {nm}: {int(m.sum() - fr_.sum())} of {int(m.sum())} nodes are held by a support and stay out of the rigid body that carries the force")
                    if cx: cx.block(m)
                cl += [f"{rbs[nm][0]}, {d+1}, {f}" for d, f in enumerate(l["vector"]) if f]
                ea(st, l["vector"], rbc[nm]); sup.led.setdefault(st["name"], []).append({"f": np.array(l["vector"], float), "m": np.zeros(3), "at": np.asarray(rbc[nm], float), "Q": rbs[nm][1], "load": l})
                linfo.append({"type": "force", "region": nm, "nodes": int(m.sum()), "vector": l["vector"], **ex_}); took = dict(body=(supports.loose(m, rfm.any(1), X, rim(l["region"])[1]), rbc[nm]))
            elif l["type"] == "distributed":  # uniform traction, deformable (no rigid body): face share by area, all on the
                fa = []                       # 3 midside nodes (consistent loads of a tri6 under uniform traction: corners 0, midsides 1/3)
                fs_, cut = over("force", l["region"], LFc(m, l["region"]))
                for k, (a, b, c), sel, p0, p1, p2, v_ in fs_:
                    A = np.linalg.norm(v_, axis=1)
                    fa += [(conn[e, MIDx[tuple(sorted(pq))]], ar) for e, ar in zip(sel, A) for pq in ((a, b), (b, c), (a, c))]
                nf_ = len(fa) // 3 + (len(cut.el) if cut else 0)
                if cut: fa += list(zip(cut.ids.ravel(), 3 * supports.part_forces(cut.P, cut.Q, supports.size)[0].ravel()))
                if (e_ := rim(l["region"])[0]) is not None:  # a cut edge takes its share as a load along the line (length x thickness = its area): 1/6 on the ends, 4/6 on the middle node, here as thirds like the faces
                    a_ = rlen(e_)[:, None] * sh["thickness_mm"] * np.array([0.5, 0.5, 2.0]); fa += list(zip(used[e_].ravel(), a_.ravel())); took = dict(line=(e_, a_[..., None] * np.array(l["vector"], float)))
                if not fa: die(5, "setup", no_area("force", nm), f"[{tag}] distributed load region {nm} has no element faces with all 3 corner nodes inside")
                tot, acc = sum(ar for _, ar in fa) / 3, {}
                for n_, ar in fa:
                    for d_, f in enumerate(l["vector"]): acc[(int(n_), d_ + 1)] = acc.get((int(n_), d_ + 1), 0.0) + f * ar / 3 / tot
                eaN(st, acc)
                linfo.append({"type": "distributed", "region": nm, "faces": nf_ or len(fa) // 3, "area_mm2": tot, "vector": l["vector"], **ex_})
            elif l["type"] == "remote" and not any(l.get("force", [0, 0, 0])) and not any(l.get("moment", [0, 0, 0])):  # zero remote load = none (a case where this load is absent)
                linfo.append({"type": "remote", "region": nm, "force": [0, 0, 0], "moment": [0, 0, 0], "at": l.get("at"), "skipped": "zero", **ex_})
            elif l["type"] == "remote":  # force + moment at a reference point, spread over the region (distributing) or through a rigid body (kinematic)
                f_, mo = l.get("force", [0, 0, 0]), l.get("moment", [0, 0, 0])
                try: r_ = cx.remote(l.get("name", nm), m, l.get("at") if l.get("at") or not areas.cuts(SU.get("regions") or {}, l["region"]) else rcen(m, l["region"]), nonlinear.coupling(SU, l), range(1, 7), supports.loose(m, rfm.any(1), X))  # all six dofs coupled so u/rot report every component (a zero force component is still a displacement)
                except ValueError as ex_: die(5, "setup", f"[{tag}] {ex_}")
                cl += cx.spread(r_, f_, mo) if r_["line"] else [f"{r_['R']}, {d+1}, {v:.9g}" for d, v in enumerate(f_) if v] + [f"{r_['Q']}, {d+1}, {v:.9g}" for d, v in enumerate(mo) if v]
                remo.setdefault(l.get("name", nm), {})[st["name"]] = {"force": list(f_), "moment": list(mo), "at": [round(float(x), 6) for x in r_["at"]]}
                if not r_["line"]: sup.led.setdefault(st["name"], []).append({"f": np.array(f_, float), "m": np.array(mo, float), "at": np.asarray(r_["at"], float), "load": l, **({"Q": r_["Q"]} if r_["kind"] == "kinematic" else {"r": r_})})  # one along a straight edge is written as nodal forces (sup.on_nodes)
                ea(st, f_, r_["at"], mo); took = dict(body=(supports.loose(m, rfm.any(1), X), r_["at"])) if r_["kind"] == "kinematic" else dict(spread=(r_["ids"], r_["wt"], r_["at"], r_["line"][0] if r_["line"] else None), edges=cx.edges)
                linfo.append({"type": "remote", "region": nm, "force": f_, "moment": mo, "at": [round(float(x), 6) for x in r_["at"]], "coupling": r_["kind"], **({"why": why_} if (why_ := nonlinear.coupling_why(SU, l)) else {}), **ex_})
                if why_: log("mesh", f"[{tag}] remote load {l.get('name', nm)}: {why_}")
            elif l["type"] == "bearing" and not np.any(l["force"]):  # zero bearing load (e.g. fatigue "rest" step) = no load; no direction to pick faces by
                linfo.append({"type": "bearing", "region": nm, "faces": 0, "force": l["force"], **ex_})
            elif l["type"] == "bearing":  # Ansys Bearing Load: on faces whose outward normal n opposes the force direction d, traction (F / A_proj) |n.d| d per unit area, A_proj = sum A |n.d| (normal p cos^2 + shear p sin cos)
                F_ = np.array(l["force"], float); Fh = F_ / np.linalg.norm(F_); fa = []; fs_, cut = over("force", l["region"], LFc(m, l["region"]))
                for k, (a, b, c), sel, p0, p1, p2, v_ in fs_:  # v_: outward area vector
                    A_ = np.linalg.norm(v_, axis=1); n_ = v_ / A_[:, None]; w_ = np.maximum(0.0, -(n_ @ Fh))  # contact side: outward normal against the force
                    fa += [(conn[e, MIDx[tuple(sorted(pq))]], Fh * w_[i] * A_[i] / 3, w_[i] * A_[i]) for i, e in enumerate(sel) for pq in ((a, b), (b, c), (a, c)) if w_[i] > 0]
                nf_ = len(fa) // 3
                if cut: w_ = np.maximum(0.0, -(cut.v @ Fh) / np.linalg.norm(cut.v, axis=1)); nf_ += int((w_ > 0).sum()); fa += [(n_, Fh * a_, 3 * a_) for n_, a_ in zip(cut.ids.ravel(), (w_[:, None] * supports.part_forces(cut.P, cut.Q, supports.size)[0][:, :, 0]).ravel()) if a_]
                if not fa: die(5, "setup", f"No side of {nm} faces the bearing load. Turn its direction, or pick the whole hole.", f"[{tag}] bearing load region {nm} has no loaded faces")
                sc, acc = np.linalg.norm(F_) / (sum(w2 for _, _, w2 in fa) / 3), {}
                for n_, fv, _ in fa:
                    for d_ in range(3): acc[(int(n_), d_ + 1)] = acc.get((int(n_), d_ + 1), 0.0) + sc * fv[d_]
                eaN(st, acc)
                linfo.append({"type": "bearing", "region": nm, "faces": nf_, "force": l["force"], **ex_})
            elif "depth" in l:  # a pressure that grows with depth: nodal forces
                F_, M_, g_, n, area, lo_, hi_ = sup.depth(st, m, *over("pressure", l["region"], LFc(m, l["region"])), l)
                if not n: die(5, "setup", no_area("pressure", nm), f"[{tag}] pressure region {nm} has no element faces with all 3 corner nodes inside")
                ea(st, F_, np.zeros(3), M_, g_); log("mesh", f"[{tag}] pressure on {nm}" + (f" (step {st['name']})" if SU.get("steps") else "") + f": {n} faces, area {area:.4g} mm2, {lo_:.4g} to {hi_:.4g} MPa with depth")
                linfo.append({"type": "pressure", "region": nm, "faces": n, "area_mm2": area, "p_min_MPa": float(lo_), "p_max_MPa": float(hi_), "force": [float(f"{v:.6g}") for v in F_], **ex_})
            else:
                n, area, p_ = 0, 0.0, l["p_MPa"]; fs_, cut = over("pressure", l["region"], LFc(m, l["region"]))
                for k, (a, b, c), sel, p0, p1, p2, v_ in fs_:
                    sup.pressure(st, m, lambda _: [(k, (a, b, c), sel, p0, p1, p2, v_)], p_)
                    dl += [f"{e+1}, P{k}, {p_}" for e in sel]; n += len(sel)
                    v_ = -v_  # inward area vector
                    if len(sel):
                        md = lambda i_, j_: X[row(conn[sel, MIDx[(min(i_, j_), max(i_, j_))]])]
                        Fc, Mc = tri6(np.stack([p0, p1, p2, md(a, b), md(b, c), md(a, c)], 1)); sg = np.sign((Fc * v_).sum(1))[:, None]  # curved faces: the straight facets of the check would be off by O(h^2)
                        ea(st, p_ * (sg * Fc).sum(0), np.zeros(3), p_ * (sg * Mc).sum(0), abs(p_) * float(np.linalg.norm(Fc, axis=1).sum())); area += float(np.linalg.norm(Fc, axis=1).sum())  # same curved integration as the force, so area x p = |F| on a flat face
                if cut: F_, M_, g_, a_ = sup.pressure_cut(st, cut, p_); dl += [f"{e+1}, P{k}, {p_ * q_:.9g}" for e, k, q_ in zip(cut.el.tolist(), cut.k.tolist(), cut.share.tolist())]; ea(st, F_, np.zeros(3), M_, g_); n += len(cut.el); area += a_
                if not n: die(5, "setup", no_area("pressure", nm), f"[{tag}] pressure region {nm} has no element faces with all 3 corner nodes inside")
                log("mesh", f"[{tag}] pressure on {nm}" + (f" (step {st['name']})" if SU.get("steps") else "") + f": {n} faces, area {area:.4g} mm2")  # one line per step that loads it
                linfo.append({"type": "pressure", "region": nm, "faces": n, "area_mm2": area, **ex_})
            if l["type"] in supports.ON_FACES and not linfo[-1].get("skipped"):  # how much of it a support takes before it reaches the part
                q_, by_ = sup.taken(l, m, lambda m__: LFc(m__, l["region"]), **took)
                if q_ >= supports.PART_HELD: wd_ = supports.held_words(l, rlabel, by_, ex_.get("step", ""), q_); linfo[-1].update(held_pct=round(100 * q_, 1), held_by=by_); Z.held_loads.append(wd_)
                if q_ >= supports.ALL_HELD: die(5, "setup", f"[{tag}] {wd_}")
        if cx: sup.on_nodes(st, cl)
        if Z.drift is not None and Z.drift.shape[1] and st["name"] in eq:  # a part held only by its balance: nothing may be left that moves it
            f_, off_ = split_.even(Z, eq[st["name"]], jw_ if jw_.any() else Z.rm(next(b_["region"] for b_ in SU0["bcs"] if b_.get("balance"))).astype(float)); g_ = eqg[st["name"]]; q_ = np.nonzero(f_.any(1))[0]
            log("mesh", f"[{tag}] balance{' of ' + st['name'] if SU.get('steps') else ''}: {off_:.4g} N of {g_:.4g} N was missing and went onto the joints")
            if off_ > 0.02 * g_ > 0: wd_ = f"The loads{' of ' + st['name'] if SU.get('steps') else ''} do not balance: {off_:.3g} N is left over, so it was spread over the joints. If that is not what you want, give the part a support"; Z.held_loads += [wd_] * (wd_ not in Z.held_loads)
            if len(q_): eaN(st, {(int(used[n_]), d_ + 1): float(f_[n_, d_]) for n_ in q_ for d_ in range(3)})
        sl.append((cl + sup.cloads(st, AN != "harmonic" or st["name"].startswith(connections.PRE)), dl))
    for w_ in bodies.notes: log("mesh", f"[{tag}] {w_}")
    if AN in vibration.MODAL: stp, sl = vibration.split(SU, Z, stp, sl, eq, remo, linfo)  # harmonic loads stay out of the deck
    Z.cn, Z.cbc, Z.cx, Z.rfm, Z.AN, Z.stp, Z.bolted, Z.eq, Z.rbs, Z.sl, Z.remo, Z.eqg = cn, cbc, cx, rfm, AN, stp, bolted, eq, rbs, sl, remo, eqg
    Z.eq_skip = nonlinear.no_balance(SU)  # why the forces of the supports are not compared with the loads, or None
    if AN in thermal.ANALYSES: thermal.loads(sys.modules[__name__], SU, tag, Z, heat_, nset, LFc, MIDx)

def mesh_pieces(Z):  # (the piece every node belongs to, {piece: its name}): a body is one piece, or several that share no node
    lab = arrays.pieces(Z.row(Z.conn), 3 if Z.sh else 4, len(Z.used)); name = {}
    for b_, (r0, r1) in Z.brow.items():
        ks = np.unique(lab[r0:r1]).tolist()
        for k in ks: name[k] = b_ if len(ks) == 1 else f"the separate piece of {'the Part' if b_ == 'PART' else b_} around (" + ", ".join(f"{v:.4g}" for v in (Z.X[lab == k].min(0) + Z.X[lab == k].max(0)) / 2) + ") mm"
    return lab, name

def level_held(SU, tag, Z):  # a body, or a loose piece of one, that no support reaches through any connection: the solver would give its drift as a result
    lab, name = mesh_pieces(Z); at = lambda m: set(np.unique(lab[m]).tolist())
    if len(name) == 1: return
    held = at(np.any([Z.rfm.any(1), *((k > 0).any(1) for k in Z.sup.k.values())], axis=0)); links = [set().union(*(at(Z.rm(c_[k])) for k in ("a", "b", "head", "thread") if k in c_)) for c_ in Z.cn]
    for _, b in Z.cbc: held |= at(Z.rm(b["region"]))
    for l in [*(SU.get("loads") or []), *(l for s_ in SU.get("steps") or [] for l in s_["loads"])]:
        if l["type"] == "remote": links.append(at(Z.rm(l["region"])))  # one rigid or averaging body over all it takes
    if not all(Z.rm(c_[k]).any() for c_ in Z.cn for k in ("a", "b", "head", "thread") if k in c_): return  # an empty region has its own words
    if no_ := assembly.adrift(list(name), links, held or {int(lab[0])}): die(5, "setup", f"[{tag}] " + assembly.drift_words(*(name[k] for k in no_)))

def level_connections(SU, tag, Z):
    used, mats, brow, bmask, bodyof, rm, nset, sets, extra, bc, cn, cbc, cx, rfm, AN, bolted, sl, diag = Z.used, Z.mats, Z.brow, Z.bmask, Z.bodyof, Z.rm, Z.nset, Z.sets, Z.extra, Z.bc, Z.cn, Z.cbc, Z.cx, Z.rfm, Z.AN, Z.bolted, Z.sl, Z.diag
    free, nl = [], False  # nl: contact makes the steps nonlinear
    if AN != "thermal": level_held(SU, tag, Z)
    if cx:
        def creg(c_, k):
            m_ = rm(c_[k])
            if not m_.any(): die(5, "setup", f"One side of the connection {c_['name']} is not on its part. Pick the faces of both sides again.", f"[{tag}] connection {c_['name']}: region {c_[k]!r} has no nodes")
            return m_
        hsz0 = lambda n_: SU["mesh"]["size_mm"] * next((mp.get("mesh_scale", 1.0) for mp in SU.get("mating_parts", []) if mp["name"] == n_), 1.0)  # coarse size on both levels: a 1/h penalty made the fine contact 1.5x stiffer and it diverged where coarse converged
        try:
            for i, b in cbc: nm, m_ = nset(b["region"], f"BC{i}"); cx.support(b.get("name", nm), m_, b["dofs"], b.get("at"), b["coupling"])
            for c_ in cn:
                t_, nm = c_["type"], c_["name"]
                if AN == "thermal" and not thermal.conducts(c_): continue
                if t_ == "bonded": cx.tie(nm, creg(c_, "a"), creg(c_, "b"), c_.get("tol_mm", 0.05), c_["a"], c_["b"], bodyof(creg(c_, "a")), bodyof(creg(c_, "b")))
                elif t_ == "contact":  # penalty slope default 30 E/h (E of the softer body, h the smaller coarse-level mesh size of the two bodies or the thickness of the thinner one under the contact when that is less, the same on both levels): a node spring ~10x the element under it (Abaqus-like); 100 E/h (~30x) threw a 23 kN residual when one node closed and the run diverged; 5 E/h converged but its overclosure p h/(5 E) cost 7% on the 2-element stacked-block benchmark (error ~0.37/c there)
                    ma, mb = creg(c_, "a"), creg(c_, "b"); ba, bb = bodyof(ma), bodyof(mb); Em = lambda n_: dict(mats)[n_].get("E_MPa", 2e5)  # a thermal analysis may have no stiffness: the slope then only keeps the pair in touch
                    K = c_.get("stiffness") or 30 * min(Em(ba), Em(bb)) / min(hsz0(ba), hsz0(bb), connections.thick(cx, ma, brow[ba]), connections.thick(cx, mb, brow[bb])); mu = c_.get("friction", 0.0)
                    cx.contact(nm, ma, mb, K, mu, connections.STICK * K, ba, bb, c_["a"], c_["b"], c_.get("adjust", True), c_.get("conductance_W_m2K"), AN); nl = True
                elif t_ == "bolt": cx.bolt(nm, creg(c_, "head"), creg(c_, "thread"), c_["d_mm"], c_.get("E_MPa", 200000.0), c_["preload_N"], bodyof(creg(c_, "head")), bodyof(creg(c_, "thread")), Z.axes.get(nm))
                elif t_ == "pin": cx.pin(nm, creg(c_, "a"), creg(c_, "b"), c_["dofs"], c_.get("k_N_per_mm"), bodyof(creg(c_, "a")), bodyof(creg(c_, "b")))
            if (AN in ("static", "buckle", "thermal_stress") or AN in vibration.MODAL and Z.stp) and len(brow) > 1:  # (a buckle run solves a free body to garbage factors instead of stopping) a body reached only by contact pairs or pins has a free rigid-body mode until contact closes, and ccx then diverges with no cause named
                anch = {n_ for n_, (r0, r1) in brow.items() if rfm[r0:r1].any() or Z.sup.soft(r0, r1)} | {bodyof(nset(b["region"], f"BC{i}")[1]) for i, b in cbc}; link = lambda c_, k: bodyof(creg(c_, k))
                pinpts = {}  # body pair -> the points where a pin ties all three translations (each pin acts at one point, connections.pin)
                for c_ in cn:
                    if c_["type"] == "pin" and set(c_["dofs"]) == {1, 2, 3}:
                        ma_, mb_ = creg(c_, "a"), creg(c_, "b")
                        pinpts.setdefault((link(c_, "a"), link(c_, "b")), []).append((Z.X[ma_].mean(0) + Z.X[mb_].mean(0)) / 2)
                # three or more such pins at non-collinear points hold all six rigid-body modes, like a bonded tie
                held_pins = {k_ for k_, p_ in pinpts.items() if k_[0] != k_[1] and len(p_) >= 3 and np.linalg.matrix_rank(np.array(p_) - np.mean(p_, 0), tol=1e-3 * diag) >= 2}
                for _ in brow:  # a bonded tie, a bolt, three non-collinear pins or a body-attached remote support passes the anchor on
                    for c_ in cn:
                        pr = (link(c_, "a"), link(c_, "b")) if c_["type"] == "bonded" or (c_["type"] == "pin" and (link(c_, "a"), link(c_, "b")) in held_pins) else (link(c_, "head"), link(c_, "thread")) if c_["type"] == "bolt" else None
                        if pr and (pr[0] in anch) != (pr[1] in anch): anch |= set(pr)
                free = [n_ for n_ in brow if n_ not in anch]
                for fb_ in free:  # a free body whose only links are contact pairs that start apart can never be held: ccx cuts back until it gives up
                    lk_ = [c_ for c_ in cn if c_["type"] in ("contact", "pin") if fb_ in (link(c_, "a"), link(c_, "b"))]  # type first: a bolt has head/thread, not a/b
                    if lk_ and all(c_["type"] == "contact" for c_ in lk_):
                        gp_ = [(c_["name"], arrays.apart(Z.X[creg(c_, "a")], Z.X[creg(c_, "b")])) for c_ in lk_]
                        if min(g_ for _, g_ in gp_) > 0.1:  # node to node says little when the two meshes do not match: faces in touch can have no nodes near each other. Then node to face
                            of_ = {it["name"]: it for it in cx.items if it["type"] == "contact"}; gp_ = [(n_, min(g_, float(cx.cover(np.unique(np.r_[of_[n_]["corners"].ravel(), of_[n_]["mids"].ravel()]), of_[n_]["fm"])[0].min()))) for n_, g_ in gp_]
                        if min(g_ for _, g_ in gp_) > 0.1:
                            die(5, "setup", f"Nothing holds {fb_}: it has no support, and its contact faces start {min(g_ for _, g_ in gp_):.3g} mm apart. Pick faces that touch, add a support, or use a bond, bolt or pin.", f"[{tag}] body {fb_} has no support, bonded tie, bolt or pins to a held body and its contact region(s) start apart: " + ", ".join(f"{n_} a/b {g_:.3g} mm apart" for n_, g_ in gp_)
                                + ". The contact can never close under load, so the solve cannot converge. Pick faces that touch (inspect_part lists each body's faces), add a support, or use a bonded, bolt or pin connection")
                for f_ in plausibility(diag, free=free): log("fea", f"[{tag}] WARNING: {f_['msg']}")  # logged now (before ccx runs); the end-of-level list repeats the flag without logging it again
            for n_ in cx.notes: log("fea", f"[{tag}] {n_}")
            cx.finish()
            if slip.stops(x_ := slip.of_mesh(SU, Z)): die(5, "fea", slip.words(x_, len(SU.get("steps") or []) > 1), f"[{tag}] sliding: load {x_['load']:.5g} N, held {x_['holds']:.5g} N, with nothing lost {x_['most']:.5g} N. No balance to solve for")
            if AN in thermal.ANALYSES: thermal.check_bodies(sys.modules[__name__], SU, tag, Z, creg)
        except ValueError as ex_: die(5, "setup", f"[{tag}] {ex_}")
        cts = [it for it in cx.items if it["type"] == "contact"]  # free body of a contact: the slave body (else the master) if it has no other contact pair. A body on a support with a stiffness is none: the forces of its springs count in what CalculiX prints
        free_ = [b_ for b_ in dict.fromkeys(b2 for it in cts for b2 in (it["sb"], it["mb"])) if not any(k_[bmask(b_)].any() for k_ in Z.sup.k.values())]
        for it in cts:
            for b_ in (it["sb"], it["mb"]):
                if b_ in free_ and sum(b_ in (o["sb"], o["mb"]) for o in cts) == 1: it["fb"] = b_; break
        cx.sums = list(dict.fromkeys([it["fb"] for it in cts if it.get("fb")] + (free_ if any(not it.get("fb") for it in cts) else [])))  # the bodies whose sum of contact forces is printed: all of them when one contact has no free body (connections.shared)
        cx.skin = {b_: bmask(b_) for b_ in dict.fromkeys(it["fb"] for it in cts if it.get("fb"))} if AN != "thermal" and not cx.t else {}  # the outer nodes of these bodies are printed one by one, for the moment of the contact
        for b_, m_ in cx.skin.items(): sets[f"SKIN_{b_}"] = np.intersect1d(used[m_], np.r_[cx.bc3.ravel(), cx.bm3.ravel()])
        # node sets of both bodies of every contact: the slave side (so the free body) follows each level's mesh, and the [mesh] line
        # lists the same BODY_ sets at every level; only the free body's set gets a *NODE PRINT
        for b_ in dict.fromkeys(b2 for it in cts for b2 in (it["sb"], it["mb"])): sets[f"BODY_{b_}"] = used[bmask(b_)]
        Z.sup.print_whole(cx); extra += cx.extra; sets.update(cx.sets); bc += cx.bc
        if bolted: sl[0] = (cx.pre, [])
        log("mesh", f"[{tag}] connections: " + ", ".join([f"{c_['name']} ({c_['type']})" for c_ in cn] + [f"{i_['name']} ({i_['type']})" for i_ in cx.items if i_["type"] in ("remote", "support")]) + f"; {len(cx.lines)} model lines")
        if cx.gnd and "EQ_RF" in sets: log("mesh", f"[{tag}] warning: {len(cx.gnd)} bc-held nodes are also in connection or coupling regions; the force they carry to ground is missing from the reactions, so the equilibrium check shows a residual. Trim those regions off the support")
    elif AN in thermal.ANALYSES: thermal.check_bodies(sys.modules[__name__], SU, tag, Z, None)
    if AN in thermal.ANALYSES: sets[thermal.ALL] = np.concatenate([used, np.array([n_ for n_, _ in extra], used.dtype)])
    Z.nl, Z.free = nl or nonlinear.on(SU), free; Z.still = (Z.nl or AN in ("transient", "thermal_stress")) and not nonlinear.large(SU)  # it iterates with linear strains: nothing in the deck may turn by its true angle
    if cx and Z.still: cx.fixed_axes()
    Z.sup.springs(cx.eid if cx else len(Z.conn))

def level_mesh_files(SU, tag, Z):  # part-<tag>.inp and surface-<tag>.json: all a mesh-only run needs for its drawing (viz.py reads them)
    used, X, conn, row, fid, brow, bel, sets, extra = Z.used, Z.X, Z.conn, Z.row, Z.fid, Z.brow, Z.bel, Z.sets, Z.extra
    cx = getattr(Z, "cx", None)  # no connections before level_connections: a mesh-only run has none
    os.makedirs(path("mesh"), exist_ok=True)
    cc = conn.astype(np.int32)
    if not Z.sh: cc[:, [8, 9]] = cc[:, [9, 8]]  # gmsh tet10 vs C3D10 midside order
    dec = 11 - int(np.floor(np.log10(max(np.abs(X).max(initial=0), 1e-6))))  # twelve digits of the largest coordinate
    def table():  # the nodes and the elements as text, some at a time: together it is several times as large as the mesh itself
        some, most = 1 << 15, np.abs(X).max(initial=0); yield b"*NODE\n"
        for i in range(0, len(X), some): yield np.concatenate([viz.fixed_text(used[i:i + some, None], top=used.max(initial=0)), viz.fixed_text(X[i:i + some], max(dec, 1), {2: b" \n"}, most).reshape(len(X[i:i + some]), 1, -1)], 2).tobytes()
        for n, c in extra: yield f"{n}, {c[0]:.9g}, {c[1]:.9g}, {c[2]:.9g}\n".encode()
        yield f"*ELEMENT, TYPE={'S6' if Z.sh else 'C3D10'}, ELSET=EALL\n".encode(); most = max(len(cc), used.max(initial=0))
        for i in range(0, len(cc), some): yield viz.fixed_text(np.column_stack([np.arange(i + 1, min(i + some, len(cc)) + 1), cc[i:i + some]]), 0, {6: b" \n"} if Z.sh else {8: b",\n", 10: b" \n"}, most).tobytes()  # S6 takes the gmsh tri6 order as is
        yield "".join(t).encode("utf-8")
    t = []
    if len(brow) > 1: t += [f"*ELSET, ELSET={nm}, GENERATE\n{e0+1}, {e1}\n" for nm, (e0, e1) in bel.items()]
    for typ, nm, els in cx.sel if cx else (): t += [f"*ELEMENT, TYPE={typ}, ELSET={nm}\n", *[f"{e}, {a}, {b}\n" for e, a, b in els]]  # spring elements (bolts, bushings) in later *ELEMENT blocks: the first block stays the C3D10 one
    if sup := getattr(Z, "sup", None): t.append(sup.elements())  # supports with a stiffness
    for name, ns in sets.items():
        ns = np.asarray(ns); k = len(ns) // 8 * 8 if len(ns) > 800 else 0; t.append(f"*NSET, NSET={name}\n")
        if k: t.append(viz.fixed_text(ns[:k].reshape(-1, 8), 0, {7: b",\n"}).tobytes().decode("ascii"))
        ns = ns[k:].tolist(); t += [", ".join(map(str, ns[i:i+8])) + ",\n" for i in range(0, len(ns), 8)]
    oskit.write(path("mesh", f"part-{tag}.inp"), table())
    # boundary triangles: tet faces that appear once, outward oriented, with the CAD face they lie on
    if Z.sh: T = conn[:, :3]  # shell: the elements are the surface (winding = the +normal side, into the material)
    else:
        if getattr(Z, "bf", None) is not None:
            bf_el, bf_k, T, _ = Z.bf; T = T.copy()
            Op_ix = conn[bf_el, np.array(OPP)[bf_k]]
        else:
            Fo = np.concatenate([conn[:, list(f)] for f in FACES]); Op = np.concatenate([conn[:, o] for o in OPP])
            ix = arrays.singles(arrays.triples(Fo, int(Fo.max()) + 1)); T = Fo[ix]; Op_ix = Op[ix]
        p0, p1, p2, pd = X[row(T[:, 0])], X[row(T[:, 1])], X[row(T[:, 2])], X[row(Op_ix)]
        fl = (np.cross(p1 - p0, p2 - p0) * (pd - p0)).sum(1) > 0; T[fl, 1], T[fl, 2] = T[fl, 2].copy(), T[fl, 1].copy()
    T = T.astype(np.int64); face = fid.of(T)
    for f_ in Z.mfid: face = np.where((n_ := f_.of(T, -2)) == -2, face, n_)
    Z.cc, Z.surf_tris = cc, np.column_stack([T, face])
    q = viz.fixed_text(Z.surf_tris, 0, {3: b"],"}); q[:, 0, 0] = ord("[")
    oskit.write(path("mesh", f"surface-{tag}.json"), b'{"tris": [' + q.tobytes()[:-1] + b"]}\n")
    log("mesh", f"[{tag}] {len(used)} nodes, {len(conn)} {'S6' if Z.sh else 'C3D10'} elements, {len(T)} boundary triangles, " + " ".join(f"{k}={len(v)}" for k, v in sets.items()))


def level_deck_job(SU, tag, Z):
    if (AN_ := SU.get("analysis")) in thermal.ANALYSES: DOING[0] = "Solving the temperatures" + " and stresses" * (AN_ == "thermal_stress")
    used, X, conn, row, bel, mats, sets, extra, tr, bc, rb, cx, AN, stp, sl, rbs, nl, bolted = Z.used, Z.X, Z.conn, Z.row, Z.bel, Z.mats, Z.sets, Z.extra, Z.tr, Z.bc, Z.rb, Z.cx, Z.AN, Z.stp, Z.sl, Z.rbs, Z.nl, Z.bolted
    d = path("fea", tag); os.makedirs(d, exist_ok=True)
    for stale_ in ("fatigue.json", "fdm.json", vibration.VIEWS):  # node ids of an earlier mesh; viz.py would map them onto this one (fdm.json)
        if os.path.exists(os.path.join(d, stale_)): os.remove(os.path.join(d, stale_))
    Z.modes = SU["modes"] if AN in vibration.MODAL else SU["buckle"] if AN == "buckle" else 0
    Z.su, Z.must, Z.held = SU, nonlinear.must(SU), None
    sup = getattr(Z, "sup", None); aC, aD = any(c for c, _ in sl), any(d_ for _, d_ in sl); new = ", OP=NEW" if len(sl) > 1 else ""
    def loadlines(cl, dl):  # OP=NEW replaces the previous step's loads; a zero load stands in for "none"
        return [*([f"*CLOAD{new}", *(cl or [f"{next(iter(rbs.values()), used[:1])[0]}, 1, 0"])] if aC else []), *([f"*DLOAD{new}", *(dl or ["1, P1, 0"])] if aD else [])]
    before = []
    if AN == "buckle":
        body = prebuckle.job(SU, Z, loadlines)  # the loads go inside the *BUCKLE step
    else:
        pr = [f"*NODE PRINT, NSET={n_}, FREQUENCY=1000\nU" for n_ in cx.print_sets(("remote",))] + [f"*NODE PRINT, NSET={n_}, FREQUENCY=1000{', GLOBAL=YES' if tr else ''}\nRF" for n_ in [*cx.print_sets(), *(f"SKIN_{b_}" for b_ in cx.skin)]] + [f"*SECTION PRINT, SURFACE={it['surf']}, NAME=SP_{it['name']}\nSOF, SOM, SOAREA" for it in cx.items if it["type"] == "contact"] + (["*CONTACT PRINT, FREQUENCY=1000\nCSTR"] if any(it["type"] == "contact" for it in cx.items) else []) +[f"*NODE PRINT, NSET=BODY_{b_}, TOTALS=ONLY, FREQUENCY=1000\nRF" for b_ in cx.sums] if cx and AN != "thermal" else []  # last increment of every step only
        if "EQ_RF" in sets: pr = pr + [f"*NODE PRINT, NSET=EQ_RF, FREQUENCY=1000{', GLOBAL=YES' if tr else ''}\nRF"]  # a cylindrical support prints in its own directions otherwise
        pr = pr + nonlinear.point_prints(SU, Z)
        if AN in thermal.ANALYSES: before, body = thermal.job(sys.modules[__name__], SU, tag, Z, pr)
        if AN == "transient": before, move_ = nonlinear.job(sys.modules[__name__], SU, tag, Z, pr)
        fq = ", FREQUENCY=1000" if cx or nl else ""  # only the last increment of a step goes to the frd (one block per step, as without contact)
        body = [x for k_, (cl, dl) in enumerate(sl[:Z.pre] if AN == "transient" else sl) for x in [(f"*STEP, INC={nonlinear.most(SU)}" if nl else "*STEP") + nonlinear.follow(SU), "*STATIC", *([nonlinear.FIRST_TRY if cx and not nonlinear.on(SU) and any(it["type"] == "contact" for it in cx.items) else nonlinear.STATIC] if nl else []), *(["*BOUNDARY, FIXED", *map("{}, 1, 1".format, cx.fixed)] if bolted and k_ == 1 else []),  # contact in an otherwise linear model gets the whole step at once (nonlinear.FIRST_TRY); other nonlinear steps start at 0.1 of the step and grow to at most 0.5 (min 1e-5)
                                                              *(sup.move_lines(stp[k_]) if sup else []), *loadlines(cl, dl), *pr, "*NODE FILE" + fq, "U", "*EL FILE" + fq, nonlinear.outputs(SU) + ", ENER" * (AN == "transient"), "*END STEP"]] if AN not in thermal.ANALYSES else body
        if AN == "transient": body += move_
        if AN in vibration.MODAL: body += vibration.modes_step(SU, sets, bool(sl))
    mat = lambda n_, m_: thermal.material("MAT" if n_ == "PART" else "MAT_" + n_, m_, SU) if AN in thermal.ANALYSES else ["*MATERIAL, NAME=" + ("MAT" if n_ == "PART" else "MAT_" + n_), *nonlinear.elastic(m_, SU), *(["*DENSITY", f"{m_['density_t_mm3']:.8g}"] if m_.get("density_t_mm3") and (AN in (*vibration.MODAL, "transient") or any(l_["type"] in ("centrifugal", "gravity") for st_ in stp for l_ in st_["loads"])) else []), *nonlinear.damping(SU)]
    turns = lambda ls: ls
    if Z.still: at_ = connections.Places(X, row, extra); turns = lambda ls: connections.small_turns(ls, sets, at_)
    same, lines = own_sets([*before, *body], {"EALL": (1, len(conn)), **{n_: (e0 + 1, e1) for n_, (e0, e1) in bel.items()}})
    deck = "\n".join([f"*INCLUDE, INPUT=../../mesh/part-{tag}.inp", *same, *[x for n_, m_ in mats for x in [*mat(n_, m_), *nonlinear.orientation(n_, m_)[0]]],
        *([f"*SHELL SECTION, ELSET=EALL, MATERIAL=MAT{nonlinear.orientation(*mats[0])[1]}{', OFFSET=' + str(Z.off) if Z.off else ''}\n{Z.sh['thickness_mm']:.9g}"] if Z.sh else ["*SOLID SECTION, ELSET=EALL, MATERIAL=MAT" + nonlinear.orientation(*mats[0])[1]] if len(mats) == 1 else [f"*SOLID SECTION, ELSET={n_}, MATERIAL=" + ("MAT" if n_ == "PART" else "MAT_" + n_) + nonlinear.orientation(n_, m_)[1] for n_, m_ in mats]),
        *(turns(cx.lines) if cx else []), *(sup.lines if sup else []), *tr, *(["*BOUNDARY", *bc] if bc else []), *turns(rb), *lines, ""])
    Z.key = zones.deck_key(deck + WARM.get("kept", ""), path("mesh", f"part-{tag}.inp")) if AN in KEEPS and (FULL[0] or AN == "static" and WARM.get("kept")) else None; Z.kept = zones.kept(d, Z.key, WARM.get("kept"))  # the stresses of this very deck are there (only criteria or combinations changed): they are read again
    Z.both = combine.both_sides(SU) or strength.both_sides(SU)
    if Z.both and Z.kept and Z.kept["solver"]["ran"] == "external" and not solvers.has(d, "stress_sides"): Z.kept = None
    if not Z.kept: zones.forget(d); solvers.clear(d)
    oskit.write(path("fea", tag, "job.inp"), deck)

def own_sets(lines, els):  # els: {element set: (first, last)}. CalculiX 2.20 turns an element about one axis for the whole job: of two rotations on it only the one on the set defined last counts, even when that one is 0 by now. So a rotation about another axis than the last one on those elements gets them under a new name: (*ELSET lines, the lines with those names)
    made, out = [], []
    for x in lines:
        if ", CENTRIF, " in x:
            e, k, w, at = x.split(", ", 3); last = next((m for m in reversed(made) if els[m[0]][0] <= els[e][1] and els[e][0] <= els[m[0]][1]), None)
            if last is None or last[:2] != (e, at): last = (e, at, f"{e}_SPIN{len(made) + 1}" if last else e); made.append(last)
            x = ", ".join((last[2], k, w, at))
        out.append(x)
    return [y for e, _, nm in made if nm != e for y in (f"*ELSET, ELSET={nm}, GENERATE", f"{els[e][0]}, {els[e][1]}")], out

def fit_size(ms, rf, limit, prev=None, margin=1.15):  # mesh.size_mm (rounded UP to 0.1 mm, always above ms) at which the FINE level, the one with the most nodes, holds under `limit` nodes with 15% margin, so one resubmit fits. Node count ~ h^-p: p from the two levels' counts when both are meshed (thin walls make it well under 3), else 2 (errs coarse when scaling down from an over-limit count); an unknown fine count is the coarse count x rf^p, the same p (rf^3 with p 2 doubled the advice).
    # prev = (fine element size, fine nodes) of an earlier finished run of this part: a measured point, so p comes from it and this run's count, and the size scales from the run that fitted (3.7 mm advised where 2.5 mm had run with 48% of the limit)
    nc, nf = NODES.get("coarse"), NODES.get("fine")
    p = min(3.0, max(1.5, math.log(nf / nc) / math.log(rf))) if nc and nf and nf > nc and rf > 1 else 2.0
    h, n = (ms / rf, nf) if nf else (ms, nc)  # this run's measured point: element size, nodes
    if prev and n and prev[0] > 0 and prev[1] > 0 and abs(math.log(prev[0] / h)) > 0.05 and (n > prev[1]) == (h < prev[0]):
        p = min(3.0, max(1.5, math.log(n / prev[1]) / math.log(prev[0] / h)))
        s = rf * prev[0] * (margin * prev[1] / limit) ** (1 / p)
    else:
        if not nf: nf = (nc or limit) * rf ** p
        s = ms * (margin * nf / limit) ** (1 / p)
    if margin <= 1: return s  # the estimated edge itself (cap_edge), unrounded
    return math.ceil(max(s, 1.05 * ms) * 10 - 1e-9) / 10
def prev_fine():  # (fine element size mm, fine nodes, size_mm) of this part's last finished run, set aside by submit_job, or None (results from older versions carry no mesh)
    for f_ in (path(".mcp", "prev", "results.json"), path("results.json")):
        try:
            r_ = json.load(open(f_, encoding="utf-8")); m_ = r_.get("mesh") or {}; n_ = (r_.get("levels") or {}).get("fine", {}).get("nodes")
            if m_.get("size_mm") and n_: return (m_["size_mm"] / (m_.get("refine") or 1.5), int(n_), m_["size_mm"])
        except (OSError, ValueError, AttributeError, TypeError): pass
    return None
def prev_result():  # the last finished run of this part as {h: fine element size mm, nodes, size, stress: verdict stress MPa, umax, setup: hash of its setup apart from mesh}, from .mcp/prev/results.json (set aside at launch) or results.json; None when there is none
    for f_ in (path(".mcp", "prev", "results.json"), path("results.json")):
        try:
            r_ = json.load(open(f_, encoding="utf-8")); m_ = r_.get("mesh") or {}; lf_ = (r_.get("levels") or {}).get("fine") or {}
            if m_.get("size_mm") and lf_.get("stress") is not None:
                return {"h": m_["size_mm"] / (m_.get("refine") or 1.5), "nodes": lf_.get("nodes"), "size": m_["size_mm"], "stress": lf_["stress"], "umax": None if lf_.get("steps") and not lf_.get("load_cases") else (lf_.get("probes") or {}).get("u_max"), "setup": r_.get("setup_hash")}
        except (OSError, ValueError, AttributeError, TypeError): pass
    return None
def geom_sig():  # the shape a run solved, as cad/props.json's volume and bbox (4 significant figures): a rebuilt part (optimize_topology) differs, a re-export of the same STEP does not
    try: pj = dict(json.load(open(path("cad", "props.json"), encoding="utf-8")))
    except (OSError, ValueError, TypeError): return None
    r4 = lambda x: float(f"{x:.4g}") if isinstance(x, (int, float)) else None
    bb = pj.get("bbox") if isinstance(pj.get("bbox"), list) else []
    return [r4(pj.get("volume_mm3")), [r4(c_) for b_ in bb if isinstance(b_, list) for c_ in b_]]
def mesh_sens(h, s, u, prev):  # None, or the reason the run is not converged: the fine element size is within 15% of the previous run's, but its verdict stress or u_max differs by more than 10%, so the mesh is not resolved whatever the coarse-to-fine change says
    if not prev or abs(h / prev["h"] - 1) > 0.15: return None
    a_, b_ = [], []
    if s and prev.get("stress") and abs(s / prev["stress"] - 1) > 0.10: a_.append(f"{prev['stress']:.3g} MPa"); b_.append(f"{s:.3g} MPa")
    if u and prev.get("umax") and abs(u / prev["umax"] - 1) > 0.10: a_.append(f"u_max {prev['umax']:.3g} mm"); b_.append(f"u_max {u:.3g} mm")
    if not a_: return None
    return f"mesh sensitive: fine {prev['h']:.3g} mm gave {', '.join(a_)}, fine {h:.3g} mm gives {', '.join(b_)}"
def next_pass_nodes(co, fi, rf):  # fine-level nodes the next pass would mesh: nodes ~ h^-p with p from this pass's two levels (clamped 1.5..3), +15% margin
    nc, nf = co.get("nodes") or 0, fi.get("nodes") or 0
    p = min(max(math.log(nf / nc) / math.log(rf), 1.5), 3.0) if nc and nf > nc else 2.0
    return int(nf * rf ** p * 1.15)
def grows_at(at):  # why a stress at this place (stress_at of the level) grows without end with a finer mesh, in words; None: nothing there makes it. No place, or a shell (its corners are not looked for): the possible reasons
    if not at or "corner_deg" not in at: return "a sharp corner, a support edge or a bolt head"
    if at.get("thread"): return f"the rim of the hole whose wall holds {at['thread']}"
    if at.get("connection"): return f"the edge of the joint {at['connection']}"
    if at["corner_deg"]: return f"a sharp inside corner of {at['corner_deg']:.0f} degrees at {at.get('corner_xyz') or at['xyz']}"
    s = at.get("suggest") or {}
    if at.get("support") or s.get("kind") in ("held", "joined"): return f"the edge of the {'joined region' if s.get('kind') == 'joined' and not at.get('support') else 'support'} {at.get('support') or s['name']}"
    return None
HELD_P = 0.22  # the stress at a held edge square to the next face grows at least as h^-0.22 with the element size h (nu 0.2 and more; 0.29 at nu 0.3): the root of the clamped-free wedge of 90 degrees (Williams 1952)
def held_edge(SU, at):  # the name of the held region when the highest stress sits on its edge and that edge is surely sharp for the model: all three directions held stiff, and square to the face beside it. Else None
    at = at or {}; m = SU["material"]
    if not at.get("support") or at.get("connection") or at.get("zone_edge") or at.get("corner_deg") or "corner_deg" not in at or SU.get("mating_parts") or SU.get("shell") or CONTACT_T: return None
    if SU.get("analysis", "static") not in ("static", "thermal_stress") or nonlinear.plastic(SU) or nonlinear.rubber(SU) or strength.ruled(m) or (m.get("nu") or 0) < 0.2: return None
    if not any(rlabel(b["region"]) == at["support"] and {1, 2, 3} <= set(b.get("dofs") or []) and "coupling" not in b and "stiffness" not in b for b in SU["bcs"] if b.get("region")): return None
    F_ = [f_ for f_ in faces_now() if f_["id"] in (at.get("faces") or [])]; N_ = [f_["normal"] for f_ in F_ if f_.get("normal")]; along = [f_["axis_dir"] for f_ in F_ if f_.get("axis_dir")]
    dot = lambda a, b: abs(sum(x * y for x, y in zip(a, b)))
    return at["support"] if any(dot(a, b) < 0.17 for i, a in enumerate(N_) for b in N_[:i]) or any(dot(a, b) > 0.985 for a in N_ for b in along) else None
def endless(SU, co, fi, ch, tolc, sk, h, rf):  # (code, words) when this first pass already shows that no finer mesh can settle the check: the highest stress is all that still moves, and it sits on a sharp held edge. None: go on, also when a finer mesh may still tell that the part holds, or is too weak, by a wide margin
    if not ch or not ch.get(sk, 0) > tolc or any(abs(c) >= tolc for k, c in ch.items() if k != sk) or 100 * (rf ** HELD_P - 1) <= tolc or SU.get("fatigue") or SU.get("fdm"): return None
    cr = SU.get("criteria") or {}; edge = held_edge(SU, fi.get("stress_at"))
    if not edge or not cr.get("sf_required") or not fi.get("stress") or margin_.could_tell(fi.get("yield_MPa", strength.of(SU, SU["material"])) / fi["stress"], cr["sf_required"], ch[sk], h, rf): return None
    return "singular", f"the peak stress sits on the edge of the support {edge} and rose {ch[sk]:.1f}% on the finer mesh. A rigid support has no real stress at its edge, so no finer mesh was tried. Round the corner, or leave that zone out (criteria.exclude)"
ROWS = {}  # {step_key: the rows faces_now read from the CAD file}
def faces_now():  # the faces table, also of a part that was never inspected: gmsh's numbers are its ids then
    if (T_ := faces_table()) is not None: return T_
    if (k_ := step_key()) not in ROWS: rows = cad_rows(); ROWS.clear(); ROWS[k_] = rows
    return ROWS[k_]
def round_face(at):  # the row of the face with the smallest radius among those the highest stress sits on, else None
    if not (at or {}).get("faces"): return None
    return min((f_ for f_ in rounded_rows() if f_["id"] in at["faces"] and f_.get("radius") and f_.get("area_mm2")), key=lambda x: x["radius"], default=None)
def round_need(SU, at, scale):  # {face, radius_mm, size_mm} when the stress still rises on a rounded face: the mesh.local size that settles it. scale: this pass's element size over mesh.size_mm
    if grows_at(at) or SU.get("shell") or not (f_ := round_face(at)): return None
    had = min((l_["size_mm"] * scale for l_ in SU["mesh"].get("local") or [] if f_["id"] in (l_.get("faces") or [])), default=None); s = f_["radius"] / 5
    return {"face": f_["id"], "radius_mm": f_["radius"], "size_mm": float(f"{had / 2 if had and had < 1.01 * s else s:.2g}")}
def round_words(n):  # what "Not proven" says then
    return f". The peak stress sits on a rounding or hole of {n['radius_mm']:.3g} mm radius (face {n['face']}) and still rises on finer meshes, so the real stress is probably higher. Give that face elements of {n['size_mm']:g} mm" if n else ""
def peak_face(SU, fi, ms, rf, given, touch=False):  # the mesh.local entry for the next pass when the highest stress is all that has not settled and sits on a rounded face (a hole, a fillet) of the part, with nothing there that makes it grow without end; else None: the whole part gets finer elements. Five elements on one radius in the coarser mesh: a strap with a hole and an angle with a small fillet settled with that, and did not after three passes over the whole part
    at = fi.get("stress_at"); mh = SU["mesh"]
    if grows_at(at) or at.get("zone_edge") or CONTACT_T and not touch or mh.get("auto_refine", True) is False or SU.get("shell"): return None
    if any(l_.get("auto") == "peak" or set(l_.get("faces") or []) & set(at.get("faces") or []) for l_ in mh.get("local") or []): return None  # once, and never over a size the user gave
    f_ = round_face(at)
    if not f_: return None
    s = estimate.finer(f_, ms / rf, rf)[0]  # the whole face, never a piece of it around the highest place: the coarse mesh puts that anywhere along a face stressed about evenly. An angle with a 2 mm rounding of 160 mm read 70.3 MPa with a piece and 75.0 with all of it, and the last change was 0.2 %
    return {"faces": [f_["id"]], "size_mm": round(float(s) * given / ms, 4), "auto": "peak"} if s < 1.01 * ms / rf else None  # given for the mesh size of the setup, as level_regions scales it
PEAK_POINTS = 1e5  # the most points that finer elements on rounded faces may add to a mesh
def peak_cost(e, ms, rf, given): return 18 * next(estimate.finer(f_, ms / rf, rf)[1] for f_ in rounded_rows() if f_["id"] == e["faces"][0]) / (e["size_mm"] * ms / given / rf) ** 2  # the points one entry of peak_face adds to the finer mesh of a pass
def peak_faces(SU, fi, ms, rf, given):  # the entries for the next pass: that of the face with the highest stress, then of the other rounded faces near it that are meshed too coarsely (too_flat), up to four while they fit into the same number of points
    out, left = [], PEAK_POINTS
    for i in dict.fromkeys([None, *(q["face"] for q in fi.get("_flat") or [])]):
        if i is not None and any(i in e["faces"] for e in out): continue
        e = peak_face(SU, fi if i is None else {"stress_at": {"corner_deg": None, "faces": [i], "xyz": next((q.get("at") for q in fi["_flat"] if q["face"] == i), None)}}, ms, rf, given)
        if not e: continue
        n = peak_cost(e, ms, rf, given)
        if not out or n <= left: out.append(e); left -= n
        if len(out) > 3: break
    return out
def peak_wall(SU, fi, ch, sk, tolc, ms, rf, given, first=False):  # first: right after the proof, when the wall of the hole whose rim is that edge is highest where the band ends. beside a proven contact edge: the entry for the next pass when the highest stress is all that has not settled and it sits on a hole or a rounding, most often the hole a bolt pulls on. Only that face gets smaller elements: the lap joint took 598,000 points for the same stress when the whole part did. More than once: each time a step smaller than the last
    at = fi.get("stress_at") or {}
    if at.get("zone_edge") and not first or at.get("corner_deg") or not abs(ch.get(sk) or 0) >= tolc or any(abs(c) >= tolc for k, c in ch.items() if k != sk): return None
    f_ = round_face(at); had = [l_ for l_ in SU["mesh"].get("local") or [] if f_ and f_["id"] in (l_.get("faces") or [])]
    if any(l_.get("auto") != "peak" for l_ in had): return None  # a size the user gave
    if had: return [{**had[-1], "size_mm": round(min(l_["size_mm"] for l_ in had) / rf, 4)}]
    e = f_ and peak_face(SU, {"stress_at": {"corner_deg": None, "faces": [f_["id"]], "xyz": at["xyz"]}}, ms, rf, given, touch=True); return [e] if e else None
def peak_rings(SU, fi, ch, sk, tolc, ms, rf, given):  # (the entries for the next pass, the points of its fine mesh) when the highest stress is all that has not settled and it sits under the head or the nut of a bolt: the plates keep their elements, only the rings under the heads and nuts get smaller ones. All of them: with one alone the highest stress would stay behind at the next. Smaller elements everywhere take many times the points, and a check with contact has no time for them
    if not abs(ch.get(sk) or 0) >= tolc or any(abs(c) >= tolc for k, c in ch.items() if k != sk) or SU["mesh"].get("auto_refine", True) is False or SU.get("shell") or not assembly.bolt_at(SU, P, (fi.get("stress_at") or {}).get("xyz")): return None, 0
    n = 1 + len({l_["size_mm"] for l_ in SU["mesh"].get("local") or [] if l_.get("auto") == "bolt"}); h = ms / rf; out, more = [], 0.0
    for b_, s in assembly.bolt_rings(SU, P, rf ** n):
        s_ = s * h / given  # in the finer mesh of the pass, as level_regions scales it
        if s_ * rf < h: out.append({"faces": [], "size_mm": s, "auto": "bolt", "box": {**{k: v for k, v in b_.items() if k in ("x", "y", "z")}, "thick": 0.5 * (h - s_)}}); more += estimate.INSIDE * b_["mm3"] * (1 - rf ** -3) / s_ ** 3  # in place of the elements rf times larger that were there
    return out or None, int((fi.get("nodes") or 0) + more)
def apart_from_mesh(SU): return hashlib.sha1(json.dumps({**{k: v for k, v in SU.items() if k != "mesh"}, "_geom": geom_sig()}, sort_keys=True, default=str).encode()).hexdigest()[:12]
def too_long(edge, radius): return edge > 1.25 * radius / 5  # elements with edges of this mean length do not see the highest stress on a face of this radius: five on one radius do. Asked of the finished mesh (too_flat) and, before the first one, of the size it is asked for (known_peak)
def known_peak(SU, ms, rf):  # the entries that peak_faces would give after a pass, for the first one: the live view has solved this very setup and seen the highest stress on rounded faces, and the finer mesh of this pass would be too coarse there. A bracket solved two meshes in 60 s that proved nothing before the two that did
    mh = SU["mesh"]
    try: q = oskit.load(path("fea", "refined", "level.json"))["peak_on"]
    except (OSError, ValueError, KeyError): return []
    if q["of"] != apart_from_mesh(SU) or not (mh.get("auto_passes", 2) and mh.get("auto_refine", True) is not False): return []
    R = {f_["id"]: f_ for f_ in rounded_rows()}; at = [i for i in dict.fromkeys(b_["face"] for b_ in q["at"]) if i in R and R[i].get("radius") and too_long(ms / rf, R[i]["radius"])]; mid = {i: [[sum(b_[k]) / 2 for k in "xyz"] for b_ in q["at"] if b_["face"] == i] for i in at}  # not the smaller size that the curvature asks for: it holds around a hole, and along it the edges are as long as anywhere. On a plate they were 0.87 mm around and 2.5 mm along, so the first pass was solved and thrown away
    return peak_faces(SU, {"stress_at": {"corner_deg": None, "faces": at[:1], "xyz": mid[at[0]][0]}, "_flat": [{"face": i, "at": mid[i][0]} for i in at[1:]]}, ms, rf, mh["size_mm"]) if at else []  # the very meshes the thrown-away pass led to. Only around the highest places was 0.15 s less on a plate of 54k points, but moved its highest stress by up to 0.35 %
def pass_files():  # what a pass of the full check writes, per level: the next pass writes the same names
    return [path("fea", t) for t in ("coarse", "fine")] + [f for t in ("coarse", "fine") for f in (*glob.glob(path("mesh", f"*-{t}.*")), *glob.glob(path("viz", f"{t}.*")))]
def drop(f): shutil.rmtree(f, ignore_errors=True) if os.path.isdir(f) else os.path.exists(f) and os.remove(f)
def set_by():  # the files of the finished pass, set by before a finer pass writes its own -> {file: where it is kept}
    kept = {f: path("fea", "last-pass", os.path.relpath(f, P)) for f in pass_files() if os.path.exists(f)}; drop(path("fea", "last-pass"))
    for f, k in kept.items(): os.makedirs(os.path.dirname(k), exist_ok=True); oskit.patient(os.replace, f, k)
    return kept
def put_back(kept):  # a finer pass ended without a result: the finished pass before it is the result again
    for f in pass_files(): drop(f)
    for f, k in kept.items(): oskit.patient(os.replace, k, f)
    drop(path("fea", "last-pass"))
def pass_failed(ex, n, h):  # (code, words) of a run that ends on its last finished pass because the finer one gave no result
    why = ("node_limit", "needs more memory than this computer has free") if isinstance(ex, NoRoom) else ("node_limit", "has more points than the node limit allows") if isinstance(ex, SystemExit) and ex.code == 5 \
        else ("time_limit", f"was not done at the time limit of {RUN_LIMIT_S / 60:g} min") if isinstance(ex, TooLong) else ("no_mesh", "could not be meshed") if isinstance(ex, NoMesh) else ("no_solve", "could not be solved")
    return why[0], f"the next pass (element size {h:.3g} mm) {why[1]}, so the numbers are those of pass {n}" + (". To get the finer one, close other programs and check again" if isinstance(ex, NoRoom) else "")
def solve_memory(used, n):  # bytes a solve of n nodes takes, from what the solves of this run took ({nodes: bytes}); None: nothing measured. The factor of a solid grows faster than its nodes, up to n^(4/3) and a little more, and slower in a thin part: the growth between the smallest and the largest solve says which
    if not used: return None
    a, b = min(used), max(used); g = min(max(math.log(used[b] / used[a]) / math.log(b / a), 1.0), 1.6) if b > 1.5 * a else 4 / 3
    return used[b] * (n / b) ** (g if n > b else 1.0)
def solve_need(n):  # the same for the next mesh of this run: measured, or what the solver says of itself
    sv = not EXT_OFF[0] and solvers.external()[0] or solvers.CalculiX(""); return n and (solve_memory(USED_MEM.get(sv.ran), n) or sv.memory(n))
def contact_time(n, said=False):  # seconds a solve of n nodes with contact takes, from those of this run; None: none yet. Between 20,000 and 55,000 nodes CalculiX's grew with their count to the power 1.8 to 1.95, an external solver's hardly faster than the count
    if not CONTACT_T: return None
    lo, hi, usual = (1.5, 2.2, 1.9) if EXT_OFF[0] or solvers.external()[0] is None else (1.0, 1.6, 1.3)
    if said and usual == 1.9: lo = usual  # the minutes the user reads, with CalculiX: two small first solves give too low a power (1.56), and the finer meshes after them took 1.75 to 2.09. Measured on one assembly of 22 parts only, so the words stay "at least"
    a, b = min(CONTACT_T), max(CONTACT_T); g = min(max(math.log(CONTACT_T[b] / CONTACT_T[a]) / math.log(b / a), lo), hi) if b > 1.5 * a else usual
    return CONTACT_T[b] * (n / b) ** g
def too_late(*n):  # the seconds the next solves, one of each of these node counts, would take when this check would then not be done within WAIT_S, else None (always None without contact)
    t = CONTACT_T and sum(contact_time(k) for k in n); return t if t and SPENT[0] + time.time() - T0[0] + t > WAIT_S else None
def late_said(*n):  # the same decision, with the seconds the user reads
    t = too_late(*n); return t and max(t, sum(contact_time(k, True) or 0 for k in n))
def no_next_pass(npass, npass_max, ms, rf, co, fi, ch, tolc, prev, sk, at=None, late=None, curved=""):  # (code, words) when the run must end unproven after this pass, else None. code: singular, stalled, pass_cap, node_limit, time_limit. late: the seconds of the next pass when they are too many (too_late). curved: round_words
    h = ms / rf; smooth = curved
    if ch:
        wk = max(ch, key=lambda k: abs(ch[k])); mag = abs(ch[wk])
        if prev and prev["worst"] == wk and mag >= 0.8 * prev["mag"]:  # a converging result loses at least a third of its change per refinement (rf 1.5, order 1 or more); one that does not is not an h-convergent value
            if wk == sk and ch[wk] > 0:
                if (at or {}).get("rounded"): return "stalled", f"the peak stress still changed {mag:.1f}% after the last refinement (it changed {prev['mag']:.1f}% before). It sits at {at['xyz']} in the joint {at['connection']}, at a rounded contact: it is a real stress, and the elements there are too large. Give that place smaller elements (a mesh.local box) or spread the load"
                if why := grows_at(at): return "singular", f"the peak stress keeps growing as the mesh is refined ({wk} changed {prev['mag']:.2f}%, then {mag:.1f}%): no finer mesh settles it ({why}). Round the corner, spread the load, or leave that zone out (criteria.exclude)"
                smooth = curved or f". The peak stress sits on a smooth place at {at['xyz']}: it is real and needs a finer mesh there (a mesh.local box)"  # it settles once the elements are small enough: go on
            else: return "stalled", f"{wk} still changed {mag:.2f}% after the last refinement (it changed {prev['mag']:.2f}% before): finer meshes do not settle it"
    if npass >= npass_max: return "pass_cap", f"the result still changed {max((abs(c) for c in ch.values()), default=0):.2f}% (limit {tolc}%) after {npass} passes, the last at element size {h:.3g} mm. Refine by hand (mesh.size_mm or mesh.local), or take the number as an estimate" + smooth
    cap, nxt = int(os.environ.get("MAX_NODES") or 0), next_pass_nodes(co, fi, rf)
    if cap and nxt > cap: return "node_limit", f"the next pass (element size {h / rf:.3g} mm) would need about {nxt:,} nodes, over the node limit of {cap:,}" + smooth
    tot = mem_total(); want = solve_memory(USED_MEM.get((fi.get("solver") or {}).get("ran") or "calculix"), nxt) or solvers.ccx_bytes(nxt)
    if tot and want > 0.9 * tot: return "node_limit", f"the next pass (element size {h / rf:.3g} mm) would need about {nxt:,} nodes, more than this computer's memory holds" + smooth
    if late: return "time_limit", f"the next pass (element size {h / rf:.3g} mm) would take at least {max(late / 60, 1):.0f} min more, over the {WAIT_S / 60:g} min a check with contact may take by itself. To wait for it, set the element size to {h / rf:.3g} mm" + smooth
    return None
def sizes(ms, rf):  # (size for the node cap, size for the machine's RAM): the RAM one never asks for a coarser mesh than a size that already ran on this part (the estimate is above most parts, and that run proved it fits)
    cap, total, pv = int(os.environ.get("MAX_NODES") or 0), mem_total(), prev_fine()
    sc = fit_size(ms, rf, cap, pv and pv[:2]) if cap else None
    sr = fit_size(ms, rf, solvers.ccx_nodes(total), pv and pv[:2]) if total else None
    if sr: sr = math.ceil(sr * 2 - 1e-9) / 2  # the RAM size rounds up to 0.5 mm
    if sr and pv: sr = min(sr, max(pv[2], ms))  # never coarser than a size that already ran on this part, nor than the current one
    return sc, sr
def ram_capped(ms, rf):  # True when the RAM size is only the size that already ran here (the estimate alone wants a coarser mesh), so no message claims it fits the estimate
    total, pv = mem_total(), prev_fine()
    if not (total and pv): return False
    s0 = math.ceil(fit_size(ms, rf, solvers.ccx_nodes(total), pv[:2]) * 2 - 1e-9) / 2
    return s0 > sizes(ms, rf)[1] + 1e-9
def memsafe(ms, rf):  # the one memory-safe mesh.size_mm, shared by the memory warning and the node-limit refusal (it names the RAM size, so both messages of a run say the same number)
    return sizes(ms, rf)[1] or ms
def mem_at_risk(need, total, pv, n):  # the memory warning fires when the estimate exceeds the machine's total RAM, unless a run of at least n fine nodes already finished (pv = prev_fine())
    return bool(total) and need > total and not (bool(pv) and n <= pv[1])
def coarser_advice(sg, ms, pv):  # the memory warning's fix: a bigger mesh.size_mm when the RAM size is coarser than the current one, else the other knobs
    return f"raise mesh.size_mm to {sg:.1f} mm (or lower mesh.curvature_pts)" if sg > ms + 1e-9 else f"coarsen mesh.local sizes or lower mesh.curvature_pts (a coarser mesh.size_mm is not suggested: {pv[2] if pv else ms:g} mm already ran on this part)"
def prev_peak():  # {fine-level nodes: bytes} that ccx really used on this part's last finished run (results.json mesh.ccx_peak_bytes), or None
    for f_ in (path(".mcp", "prev", "results.json"), path("results.json")):
        try:
            r_ = json.load(open(f_, encoding="utf-8")); pk = (r_.get("mesh") or {}).get("ccx_peak_bytes"); n_ = (r_.get("levels") or {}).get("fine", {}).get("nodes")
            if pk and n_: return {n_: pk}
        except (OSError, ValueError, AttributeError, TypeError): pass
    return None
def suggest(ms, rf):  # the one size every message of a run names: enough for the node cap and for the machine's RAM (ccx estimate), whichever needs the coarser mesh
    l_ = [x for x in sizes(ms, rf) if x]
    return max(l_) if l_ else math.ceil(13 * ms) / 10
def cap_edge(ms, rf):  # the size the node-count estimate puts AT the node limit (no margin), so the refusal never calls its margin size "the smallest"
    cap = int(os.environ.get("MAX_NODES") or 0); pv = prev_fine()
    return fit_size(ms, rf, cap, pv and pv[:2], margin=1.0) if cap else None
def capfit(sc, ms, rf):  # the node-limit size explained: it carries a 15% margin over an estimate, so a finer size near the estimated edge may fit too
    e = cap_edge(ms, rf)
    return f"{sc:.1f} mm keeps the fine level, which has the most nodes, under the node limit with a 15% margin" + (f" (node counts are estimated from this run: the limit itself falls near {e:.1f} mm, so a size down to that may fit too)" if e and e < sc - 0.05 else "")
def capwhy(ms, rf):  # why the node-limit refusal names its size: the node limit alone, or this server's memory too
    sc, sr = sizes(ms, rf)[0], memsafe(ms, rf)
    if sc and sr and sr > sc and ram_capped(ms, rf): return f"use {sr:.1f} mm, the size that already ran on this part: {capfit(sc, ms, rf)}; this server's memory estimate is above its RAM even at that size, but that run finished"  # one size to use, the other explained
    if sc and sr and sr > sc: return f"use {sr:.1f} mm: {capfit(sc, ms, rf)}, but only {sr:.1f} mm also keeps it within this server's memory estimate" + (", and that size already ran on this part" if prev_fine() and abs(prev_fine()[2] - sr) < 1e-9 else "" if prev_peak() else f". That estimate is rough (not yet measured on this part, and many parts need less), so {sr:.1f} mm is the safe choice and a size from {sc:.1f} to {sr:.1f} mm may run too")  # one size to use; an unmeasured estimate is called rough, and the finer sizes are not ruled out
    return capfit(sc, ms, rf) if sc else "keeps the fine level, which has the most nodes, under the limit with margin"
def thin_note(ms):  # the node-limit refusal's thin-wall advice made concrete: the thinnest wall the DFM check measured (dfm.json), and whether half of it can fit any node limit
    w = dfm_thinnest()
    if w is None: return ". A wall far thinner than the rest (a sliver) cannot be meshed under this limit at all: thicken or remove it in CAD (the DFM check finds the thinnest wall and where it is)"
    t = w["value"]; pt = (w.get("where") or {}).get("point")
    at = f" at {[round(x, 1) for x in pt]} mm" if pt else ""
    if t / 2 < ms / 10: return f". The DFM check measured a wall of {t:g} mm{at}: half of it ({t / 2:.3g} mm) is under a tenth of mesh.size_mm, so no local size there fits this limit; thicken or remove that sliver in CAD, then solve again"
    return f". The DFM check measured the thinnest wall at {t:g} mm{at}: put mesh.local there (a box around that point) at about {t / 2:.3g} mm"

def cap_check(tag, n, SU):
    NODES[tag] = n
    cap = int(os.environ.get("MAX_NODES") or 0)  # node cap per mesh level (MAX_NODES); unset or 0 = no cap
    rf = SU["mesh"].get("refine", 1.5); ms = PASS[2] * rf if FULL[0] and PASS[2] else SU["mesh"]["size_mm"]  # a later pass of a Full check: its own coarse size
    if cap and n > cap: die(5, "mesh", f"The mesh would have {n:,} points and the limit is {cap:,}, so nothing was solved. Set the element size to {suggest(ms, rf):.1f} mm, and a finer mesh only on thin walls.", f"[{tag}] NODE_LIMIT level={tag} nodes={n} cap={cap} size_mm={suggest(ms, rf):.1f} lo_mm={(sizes(ms, rf)[0] or suggest(ms, rf)):.1f}: the {tag} mesh at mesh.size_mm {ms:g} mm has {n} nodes, over the node limit of {cap} (checked right after meshing, before any solve): raise mesh.size_mm to {suggest(ms, rf):.1f} mm ({capwhy(ms, rf)}), or lower mesh.refine or mesh.curvature_pts. On a thin-walled part a size above the wall thickness leaves under 2 elements across the wall and curved tet10 elements invert: then coarsen the rest but keep mesh.local on the thin-wall faces at about half the wall thickness, if that still fits the limit{thin_note(ms)}")  # no agent tool named (the console Activity log shows this line too); NODE_LIMIT fields: the console reads them (server.py), not the words
    if tag in MESHED: MESHED[tag].set()
def ccx_wait(pr_, tag, out_f, nodes, tick_, sv):
    """Waits for the solver sv. Each second what it printed is read into the progress file (solve_progress); each minute tick_() runs. Past RUN_LIMIT_S
    since T0 it is killed, reaped, and RunLimitHit raised (the rule of contract.wait_limited, which reads pipes this cannot)."""
    last = t_ = time.time(); had = None; gpu_s = sv.limit(nodes, T0[0] + RUN_LIMIT_S - t_) if getattr(sv, "cpu", None) else 0  # a GPU driver can hang: the processor then solves
    while True:
        try: pr_.wait(timeout=1); return
        except subprocess.TimeoutExpired: pass
        if gpu_s and time.time() - t_ >= gpu_s: sv.slow = gpu_s; oskit.kill_tree(pr_.pid); pr_.wait(); return
        if time.time() - T0[0] >= RUN_LIMIT_S: oskit.kill_tree(pr_.pid); pr_.wait(); raise RunLimitHit()
        txt = pr_.so_far() if hasattr(pr_, "said") else None
        if txt != had: oskit.write(out_f, txt); had = txt  # a program that stays alive tells this process, and only a solve this long needs the file: its time is the last sign of life (server.run_facts)
        solve_progress(tag, out_f, nodes, sv, txt)
        if time.time() - last >= 60: last = time.time(); tick_()
def ccx_output(out_f, err_f, said=None):  # the solver's stdout and stderr text; the two files are removed. said: its stdout, when a program that stays alive gave it to this process: its stderr goes to solver.log
    if said is not None:
        if os.path.exists(out_f): os.remove(out_f)
        return said, ""
    texts = []
    for f in (out_f, err_f):
        try: texts.append(open(f, encoding="utf-8", errors="replace").read())
        except OSError: texts.append("")
        try: os.remove(f)
        except OSError: pass
    return texts[0], texts[1]
def run_solver(sv, tag, size, d, n, need, nth, job):  # one solver (solvers.py) on fea/<tag>/job.inp: waits for its RAM, runs it, reports what it does -> CompletedProcess with what it printed, which is in its log file too. A failure of the other level and the run time limit end the run
    check_abort(); free_up(need)
    with MEM:  # a second solve starts only when the budget and the RAM free right now both cover it
        MEM.wait_for(lambda: ABORT.is_set() or not RUN[0] or (BUDGET[0] >= need and (mem_free() or need) >= need))
        BUDGET[0] -= need; RUN[0] += 1
    try:
        check_abort()
        out_f, err_f = (os.path.join(d, f"{sv.log[:-4]}.{s_}.tmp") for s_ in ("stdout", "stderr"))  # files, not pipes: what it prints is read while it runs (ccx_wait)
        cmd = sv.prepare(d, job)
        t_ccx = time.perf_counter(); pr_ = WARM and sv.serve(cmd, d) or None; own_, end_, watch_ = [0], threading.Event(), None
        if not pr_:
            with open(out_f, "w", encoding="utf-8", errors="replace") as fo, open(err_f, "w", encoding="utf-8", errors="replace") as fe:
                pr_ = subprocess.Popen(cmd, cwd=d, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe, env=sv.env(nth), **(oskit.ahead() if WARM else {}))
            watch_ = threading.Thread(target=peak_rss, args=(pr_, own_, end_), daemon=True); watch_.start()  # not for a program that stays alive: it also holds what the solves before this one left
        PROCS.add(pr_)
        log("fea", f"[{tag}] {sv.short} started ({n} nodes)")  # a long solve shows it is alive (job_status, console feed)
        progress(tag, 0.3, f"{DOING[0]} at {n:,} mesh points", "solve")
        try:
            t_, last_ = time.time(), None
            def where_():
                try: return sv.where(d, open(out_f, encoding="utf-8", errors="replace").read() if watch_ else pr_.so_far()), round((time.time() - t_) / 60)
                except OSError: return "", round((time.time() - t_) / 60)
            def tick_():
                nonlocal last_
                pg_, mn_ = where_()
                log("fea", f"[{tag}] {sv.short} solving, {mn_} min so far" + (f": {pg_}" if pg_ and pg_ != last_ else ""))
                last_ = pg_ or last_
            try: ccx_wait(pr_, tag, out_f, n, tick_, sv)  # kills the solver at RUN_LIMIT_S (contract.wait_limited's rule)
            except RunLimitHit:
                pg_, mn_ = where_(); solvers.tidy(d)
                lim_ = f"{RUN_LIMIT_S / 60:g}"
                die(2, "fea", f"The solve was stopped at the time limit of {lim_} min (see Settings). Set a larger element size (now {size:g} mm), or use bonds in place of contacts and bolts.",
                    f"[{tag}] stopped at the {lim_} min run time limit: {sv.short} had solved for {mn_} min" + (f" ({pg_})" if pg_ else "") + f" and had not finished. "
                    f"One run holds the queue at a time, so a run is stopped after {lim_} min. To make it faster: a coarser mesh (raise mesh.size_mm, now {size:g} mm), "
                    "fewer contact or bolt connections (each makes the solve nonlinear, in many increments; bonded solves in one), or friction 0; then submit again", TooLong)
        finally: PROCS.discard(pr_); end_.set(); tadd(f"{tag}.{sv.log[:-4]}", time.perf_counter() - t_ccx)
        r = subprocess.CompletedProcess(pr_.args, pr_.returncode, *ccx_output(out_f, err_f, getattr(pr_, "said", None))); pk_ = XPEAK if sv.ran == "external" else PEAK
        if watch_: watch_.join(1); pk_[0] = max(pk_[0], own_[0])
        if own_[0]: USED_MEM.setdefault(sv.ran, {})[n] = own_[0]
    finally:
        with MEM: BUDGET[0] += need; RUN[0] -= 1; MEM.notify_all()
    open(os.path.join(d, sv.log), "w", encoding="utf-8").write(r.stdout + r.stderr); again_ = sv.done(r.stdout) is False
    check_abort()
    if again_: log("fea", f"[{tag}] {sv.short} solves every load step: the repeated ones could not be filled in"); return run_solver(sv, tag, size, d, n, need, nth, job)
    return r
def external_cores(tag, Z):  # how many processors an external solver gets for this level: all of them, and the coarse level a quarter while the fine one is solved beside it. Measured on 4 processors, 128,000 and 40,000 points with contact, until both are done: 1 each 1.49 s, 2 each 0.90, 1 and 3 0.72, 1 and 4 0.62, 4 each 0.69
    return CPU if tag == "fine" or THREADS == CPU or (Z.AN == "buckle" and FULL[0]) else max(1, CPU // 4)
def pick_solver(tag, size, Z, nth):  # the solver of this level and, when it is the external one, its finished run: (solver, CompletedProcess or None). An external solver that refuses, fails or leaves no usable result is not tried again in this run (EXT_OFF); CalculiX, which the caller runs, says why it is there
    d, n, items = path("fea", tag), len(Z.used), Z.cx.items if Z.cx else []
    must, want = solvers.needs(Z.AN, items, Z.modes and (len(Z.stp) if Z.AN != "buckle" else prebuckle.before(Z))); must = [f_ for f_ in must if f_ != "stress" or "judged_stress" not in Z.must] + Z.must
    if getattr(Z, "both", False): must = ["stress_sides" if f_ == "stress" else f_ for f_ in must]
    no_ = EXT_OFF[0]; sv = solvers.CalculiX(no_) if no_ else solvers.choose(os.path.join(d, "job.inp"), n, must); why = sv.why
    if sv.ran == "external":
        nth = external_cores(tag, Z)
        job = {"deck": "job.inp", "analysis": Z.AN, "nodes": n, "steps": (len(Z.stp) if Z.AN != "buckle" else prebuckle.before(Z)) + 1 if Z.modes else 1 + Z.pre if Z.AN in (*thermal.ANALYSES, "transient") else len(Z.stp), **({"times": Z.nt} if Z.AN in (*thermal.ANALYSES, "transient") and Z.nt else {}), "must": must, "want": want, "threads": nth, "memory_gb": round((mem_free() or 0) / 1e9, 2)}
        for again_ in (True, False):  # twice only when its GPU program gives no result: then its CPU program solves the same deck
            try: r = run_solver(sv, tag, size, d, n, sv.memory(n), nth, job)
            except OSError as ex_: why = f"{sv.name} could not be started: {ex_.strerror or ex_}"
            else: why = sv.problem(r.returncode, r.stdout, d, job, Z.used, [i_ for it in items if it["type"] == "remote" for i_ in Z.sets[it["nset"]]], Z.modes, Z.sets.get(vibration.REF, ()))
            if not (why and again_ and sv.cpu): break
            sv, note_ = sv.fell(why, d); log("fea", f"[{tag}] {sv.short}: {note_}")
        if not why: log("fea", f"[{tag}] {sv.short} done" + (f" on the GPU{f', {sv.device_mb:.0f} MB of its memory' if sv.device_mb else ''}" if sv.backend == "ocl" else "")); return sv, r
        if nonlinear.on(Z.su) and (said := nonlinear.ran_out(Z.su, r.stdout + r.stderr, d, [st["name"] for st in Z.stp], Z)): die(2, "fea", f"[{tag}] {said}")  # CalculiX has the same number of increments and needs many times longer for each
        if said := nonlinear.went_through(Z.su, r.stdout + r.stderr, d, [st["name"] for st in Z.stp], Z): die(2, "fea", f"[{tag}] {said}")  # CalculiX does not look for this: it could give the balance on the far side as the answer
        if nonlinear.LIMIT.search(r.stdout + r.stderr) and (said := nonlinear.stopped(Z.su, r.stdout + r.stderr, d, [st["name"] for st in Z.stp], Z) or nonlinear.contact_stopped(Z.su, r.stdout + r.stderr, d, [st["name"] for st in Z.stp], Z)): die(2, "fea", f"[{tag}] {said}")  # CalculiX tries smaller and smaller increments at the same load, for minutes, and stops there too
        EXT_OFF[0] = why
    if why not in (solvers.NONE, solvers.OFF): log("fea", f"[{tag}] CalculiX solves this level: {why}")
    return solvers.CalculiX(why), None
def level_solve(tag, size, Z, rf=1.5):
    used, cx = Z.used, Z.cx
    d = path("fea", tag)
    if getattr(Z, "kept", None):
        from types import SimpleNamespace
        Z.solver = SimpleNamespace(**Z.kept["solver"]); Z.held = Z.kept.get("held"); log("fea", f"[{tag}] nothing to solve: the model is the one already solved, its results are read again")
        return subprocess.CompletedProcess([], 0, open(os.path.join(d, Z.solver.log), encoding="utf-8", errors="replace").read(), "")
    cap, ms = int(os.environ.get("MAX_NODES") or 0), size * rf if tag == "fine" else size
    if tag == "coarse" and FULL[0] and cap and len(used) * rf ** 3 > 0.8 * cap and not MESHED["fine"].is_set():  # the fine level may be over the cap: wait for its count before spending a coarse solve
        log("mesh", f"[{tag}] waiting for the fine mesh node count before solving (the fine level may be over the limit of {cap} nodes)")
        while not MESHED["fine"].wait(1): check_abort()
    nth = CORES if (Z.AN == "buckle" and FULL[0]) else max(1, THREADS * CORES // CPU)  # every physical core (half per level when coarse & fine solve concurrently; buckle runs coarse-first then fine solo) unless the caller set ccx's variables (solvers.CalculiX.env)
    Z.solver, r = pick_solver(tag, size, Z, nth)
    if r: return r
    thermal.for_calculix(Z.su, os.path.join(d, "job.inp"))
    if cx: connections.for_calculix(os.path.join(d, "job.inp"))
    eqs = len(used) * (8 if Z.sh else 1 if Z.AN == "thermal" else 3); all_ = Z.solver.threads(CORES, eqs); nth = Z.solver.threads(nth, eqs)  # one temperature or three displacements per node; CalculiX makes a shell three nodes thick
    if FULL[0] and Z.AN != "thermal" and cx and any(it["type"] == "contact" for it in cx.items) and all_ > nth:  # contact iterates about a hundred times and is 1.65 times faster with two cores than with one: the coarse level goes first and the fine one after it, each with every core, and the fine one starts with the contact method that worked (PEEL)
        nth = all_
        if tag == "fine" and not COARSE_SOLVED.is_set():
            log("fea", f"[{tag}] waits for the coarse mesh: with contact the two are solved one after the other, each with all the cores")
            progress(tag, 0.3, f"{DOING[0]}: the coarser mesh first", "solve")
            while not COARSE_SOLVED.wait(0.5): check_abort()
            check_abort()
            if PASS[0] == 1 < PASS[1] and not PATIENT[0] and Z.AN == "static" and (late := too_late(len(used))): log("mesh", f"the finer mesh ({len(used):,} points) would take at least {max(late / 60, 1):.0f} min to solve, too long for a check with contact: the mesh just solved becomes the finer of the two, and one coarser is solved beside it"); raise Later(2)
    touch = Z.AN == "static" and cx and any(it["type"] == "contact" for it in cx.items); t0_ = time.time()
    dq = 50 * cx.eqsq if cx else 0  # dense coupling blocks: a 2507-node 6-dof distributing support (2 x 7521-term + 2 x 2507-term equations, eqsq 1.26e8) was OOM-killed at 40k nodes with 7.0 GB free while the per-node part is 1.8 GB, so >= 41 B per eqsq
    own_ = solvers.ccx_bytes(len(used), cx and any(it["type"] == "contact" for it in cx.items), Z.sh)  # of the nodes; dq comes on top
    need = own_ + dq  # wait for RAM if another level's ccx is running, run anyway when nothing else is
    gb = lambda b: f"{b / 1e9:.1f} GB" if b else "unknown"
    avail, total = mem_free(), mem_total()
    # calibrated by what ccx really used on this part's last finished run (x1.5 margin): the formula alone overestimated 10x for the coupler
    bp, est = solve_memory(prev_peak(), len(used)), need
    if ran_ := solve_memory(USED_MEM.get(Z.solver.ran), len(used)): need = 1.2 * ran_  # an earlier pass of this run measured it
    elif bp: need = max(bp, min(need, 1.5 * bp))
    cal = "; 1.5 x what this part's last run used, for this mesh" if bp and not ran_ and need < est else ""
    pv = prev_fine()  # a run this size or smaller already finished on this part, so no warning
    warned = False  # a warned level that finishes says what ccx really used, so the rough estimate is not left standing
    if SOLVED.get(tag, 0) < len(used) and mem_at_risk(need, total, pv, len(used)):  # not again for a level whose ccx just finished at this size; at risk, not refused: the tier node cap (500k, about 36 GB) can exceed a smaller machine, and runs near the estimate have finished. Only against the machine's total: RAM held by the other level is waited for below, so a low "free" figure is no risk of its own
        parts = f"{gb(need)} for {len(used)} nodes" + (f" ({cal[2:]})" if cal else f" = {gb(own_)} for the nodes + {gb(dq)} for distributing couplings (dense equations)" if dq else "")
        sg = memsafe(ms, rf)  # the RAM size only: the node cap's size is not a memory need; the same number the refusal names
        coarser = coarser_advice(sg, ms, pv)
        # the cause comes first, so a cut-off line still names it: a coarser mesh barely shrinks dense coupling equations
        warned = True
        # only the dense-coupling term (a bound from one OOM case, measured far lower on other parts) puts it over: a note, not an out-of-memory warning
        if dq and not cal and own_ <= total: log("fea", f"[{tag}] memory note: distributing couplings add dense equations of uncertain memory cost (at most {gb(dq)} on top of the {gb(own_)} estimated for {len(used)} nodes; the machine has {gb(total)}). Most such runs fit, and the setup needs no change; only if ccx is killed, use \"kinematic\" or a smaller coupling region.")
        else: log("fea", f"[{tag}] WARNING: may run out of memory: " + (f"distributing couplings on large regions may take up to {gb(dq)} (dense equations; a coarser mesh barely cuts this): if ccx is killed, use \"kinematic\" or a smaller region. " if dq > 0.3 * need and not cal else "")
            + f"Estimate for ccx{'' if cal else ' (rough: no run of this part has measured it yet)'} {parts}; the machine has {gb(total)} in total ({gb(avail)} free now)." + ("" if dq > 0.3 * need and not cal else f" If ccx is killed, {coarser}."))
    if PEEL[0]: connections.face_contact(d)
    r = run_solver(Z.solver, tag, size, d, len(used), need, nth, None)
    if r.returncode != 0 and nonlinear.STOPPED.search(r.stdout + r.stderr) and connections.face_contact(d):
        PEEL[0] = True; log("fea", f"[{tag}] solving again with surface-to-surface contact: with node-to-surface contact the solve stopped at " + "{1:.0%} of the load of step {0}".format(*nonlinear.reached(Z.su, d, [st["name"] for st in Z.stp], Z)))
        r = run_solver(Z.solver, tag, size, d, len(used), need, nth, None)
    bad_ = [int(n_) for n_ in re.findall(r"PARDISO error (-?\d+)", r.stdout + r.stderr)]; full_ = -2 in bad_  # the factorization failed, -2: it got no memory (solver/ccx_speed.py, 11). A fast build from 0.1.0 prints it and goes on, so the exit code can be 0
    if full_ or r.returncode in (-9, 137, 3221225495, -1073741801):  # SIGKILL (Linux, macOS) or Windows STATUS_NO_MEMORY
        sg = f"{suggest(ms, rf):.1f} mm"  # the same size the other messages of this run name
        die(2, "fea", f"The memory of this PC ran out during the solve: it needed {f'about {gb(need)} and {gb(avail)} was free' if need > avail else f'more than the {gb(avail)} that was free'}. " + (f"Most of it goes to the faces of a remote load: pick smaller faces, or let them stay rigid." if dq > 0.3 * need else f"Set the element size to {sg}, or close other programs, then try again."), f"[{tag}] out of memory: ccx {'got no memory for its factorization (PARDISO error -2)' if full_ else f'was killed (rc={r.returncode}, SIGKILL)'} at {len(used)} nodes (estimated {gb(need)} for this level vs {gb(avail)} available, {gb(total)} total at start; the other level may have been running too). "
            + (f"Distributing couplings on large regions take {gb(dq)} of that (dense equations, not cut much by a coarser mesh): use \"kinematic\" or a smaller support/remote-load region, then rerun; see fea/{tag}/ccx.log" if dq > 0.3 * need else
            f"Use a coarser mesh: raise mesh.size_mm (try {sg}), lower mesh.curvature_pts or mesh.refine, then rerun; see fea/{tag}/ccx.log"), NoRoom)
    if r.returncode != 0 and (held := nonlinear.hold_plane(sys.modules[__name__], Z.su, tag, Z, d)):
        Z.held = held; log("fea", f"[{tag}] solving again: {held}"); r = run_solver(Z.solver, tag, size, d, len(used), need, nth, None)
    if r.returncode != 0 or bad_ or not os.path.exists(path("fea", tag, "job.frd")):
        if said := nonlinear.ran_out(Z.su, r.stdout + r.stderr, d, [st["name"] for st in Z.stp], Z): die(2, "fea", f"[{tag}] {said}")
        if said := nonlinear.stopped(Z.su, r.stdout + r.stderr, d, [st["name"] for st in Z.stp], Z): die(2, "fea", f"[{tag}] {said}")
        if said := nonlinear.contact_stopped(Z.su, r.stdout + r.stderr, d, [st["name"] for st in Z.stp], Z): die(2, "fea", f"[{tag}] {said}")
        said = ccx_errors(r.stdout + r.stderr); msg = said or (msg_ := contract.crash_words(r.returncode, solvers.ccx_progress(path("fea", tag, "job.sta")), [it["name"] for it in cx.items if it["type"] == "contact"] if cx else []))
        if re.search(r"no convergence|diverge|too many", said):  # loop-15/17/18: the bare divergence lines name no cause
            msg += " | Likely causes: a body that is free to move or spin until a contact closes (held only by contact pairs with an open gap, or by translation-only pins/springs: add a rotation constraint, a zero-gap fit or a weak spring), or frictional contact between coincident surfaces (try friction 0 or a different stiffness)"
        if (nu_ := len(ccx_untied(r.stdout + r.stderr))): msg += f" | {nu_} bonded tie slave node(s) were left untied (tol_mm too small, a master region that does not reach one element past the slave region so its perimeter nodes have no opposite face, or a region box cutting master faces)"
        die(2, "fea", stop_words(said or msg_, [it["name"] for it in cx.items if it["type"] == "contact"] if cx else [], bool(said)), f"ccx FAILED rc={r.returncode}{': ' + msg if msg else ''}; see fea/{tag}/ccx.log")
    SOLVED[tag] = max(SOLVED.get(tag, 0), len(used))
    if touch: CONTACT_T[len(used)] = time.time() - t0_; its_ = nonlinear.read_increments(d, [1.0] * max(len(Z.stp), 1)).values()
    try:
        with stage(f"{tag}.points"): nonlinear.points_read(d, Z.su, Z)
    except (OSError, ValueError) as ex_: die(2, "results", NO_RESULT, f"[{tag}] {ex_}")
    r.short = f"the solve needed about {gb(need)} and {gb(avail)} was free" if avail and need > avail and Z.solver.ran == "calculix" and (contract.old_fast() or not contract.fast_ccx()) else ""  # for level_post, when the numbers are none: a fast CalculiX built since 1.0 stops by itself when its memory is full, every other one can end as if it had worked
    r.note = f"[{tag}] ccx peak {gb(PEAK[0])}, under the {gb(need)} estimate: the memory warning above was an over-estimate, nothing to change" if warned and 0 < PEAK[0] < need else ""  # said once its numbers are read and found good (level_post)
    log("fea", f"[{tag}] ccx done" + (f" (contact: {len(used)} nodes in {CONTACT_T[len(used)]:.0f} s, " + ", ".join(f"{sum(i_[k_] for i_ in its_)} {k_}" for k_ in ("increments", "iterations", "cutbacks")) + ")" if touch and its_ else ""))
    return r

def at_nodes(b, used):  # the displacements of a result block at the nodes `used` (0 where it has none)
    b = np.asarray(b, float); u = np.zeros((len(used), 3)); r = np.minimum(np.searchsorted(used, b[:, 0]), len(used) - 1); k = used[r] == b[:, 0]; u[r[k]] = b[k, 1:4]; return u

def drawn_mesh(SU, Z):
    """The mesh of a level as the drawing takes it (viz.main): the nodes the deck adds for itself come last."""
    ids = np.concatenate([Z.used, np.array([n for n, _ in Z.extra], np.int64)]) if Z.extra else Z.used
    X = np.vstack([Z.X, np.array([c for _, c in Z.extra], float)]) if Z.extra else Z.X
    pre = {"mesh": (ids, X, Z.cc, [(nm, e0 + 1, e1) for nm, (e0, e1) in Z.bel.items()] if len(Z.brow) > 1 else []), "surf": Z.surf_tris, "setup": SU}
    if not Z.sh and getattr(Z, "bf", None) is not None: pre["bf_ix"] = np.array([0, 1, 3, 2], np.int64)[Z.bf[1]] * len(Z.cc) + Z.bf[0]  # map engine FACES order -> viz TET_FACES order
    return pre

def draw_ahead(SU, tag, Z):
    """What the drawing of a level takes from its mesh alone, made in a thread while the solver works: this process only waits then. level_post hands it on when the mesh is still the same."""
    pre, got = drawn_mesh(SU, Z), []
    def go():
        try: made = {}; got.append((viz.shape(P, tag, pre, made), made))
        except Exception: pass  # viz.main makes it itself, and says what is wrong
    th = threading.Thread(target=go, daemon=True); th.start()
    def take(made): th.join(); [made.update(m) for _, m in got]; return got[0][0] if got else None
    Z.ahead = pre["mesh"], take

def level_post(SU, tag, Z, r):
    used, X, conn, row, rm, bmask, sets, cx, AN, stp, linfo, eq, remo, bolted, diag, rfm, free = Z.used, Z.X, Z.conn, Z.row, Z.rm, Z.bmask, Z.sets, Z.cx, Z.AN, Z.stp, Z.linfo, Z.eq, Z.remo, Z.bolted, Z.diag, Z.rfm, Z.free
    cres, um_, dat0, spr_, whr_ = {}, None, None, None, None
    untied, tie_warns, sv = solvers.untied(path("fea", tag), r.stdout + r.stderr), [], Z.solver
    if untied:
        us, open_ = set(untied), []
        if cx:
            us -= cx.rim  # beside the other face, not over it: no gap
            for nm_, sn_, tol_ in cx.ties:
                if n_ := len(us & sn_): open_.append(f"{nm_} ({n_}/{len(sn_)} slave nodes untied, tol_mm={tol_:g})"); tie_warns += open_[-1:] * (n_ > connections.LOOSE * len(sn_))  # a point or two at an edge of a full overlap is no part of the joint left open
        if not cx or not cx.ties: tie_warns = open_ = [f"{len(untied)} slave node(s) untied"]
        if open_: log("fea", f"[{tag}] {'WARNING: ' if tie_warns else ''}{'CalculiX gentiedmpc' if sv.ran == 'calculix' else sv.name} left {len(untied)} bonded tie slave node(s) untied: " + ", ".join(open_) + f". Causes: tol_mm too small on a curved or coarse interface, a master region that does not reach one element past the slave region (perimeter slave nodes have no opposite face), or a region box that cuts away master faces (see fea/{tag}/{sv.log})")
    vpre = drawn_mesh(SU, Z)
    if (was_ := getattr(Z, "ahead", None)) and all(np.array_equal(a_, b_) for a_, b_ in zip(was_[0][:3], vpre["mesh"])): vpre.update(mesh=was_[0], shape=was_[1])
    TA, TM = None, AN == "transient"  # TA, thermal runs: (temperature, heat flux) of the mesh nodes per result time
    prints_ = lambda: (lambda d_: thermal.frame_prints(SU, Z, d_) if TA or TM else d_)(solvers.prints(path("fea", tag), cx.items if cx else [], {n_: sets[n_] for n_ in ("EQ_RF", *([*cx.print_sets(), *cx.print_sets(("remote",)), *(f"SKIN_{b_}" for b_ in getattr(cx, "skin", ()))] if cx else [])) if n_ in sets}))
    def joints():  # bolts, contacts, supports and remote loads of every static step or result time
        nonlocal dat0, cres
        if not cx: return
        dat0 = Z.dat0 = prints_(); ran_ = [st["name"] for st in Z.stp]; cres = connections.collect(cx, dat0, ran_, Z.XM, row, lambda sn_, it_: Z.sup.own_load(cx, sn_, it_), Z.sup.P)  # ran_: the steps the solver ran, no combinations
        pt_ = connections.patches(cx, dat0, ran_)
        if pt_: out["contact_patches"] = pt_
        if any(it["type"] == "contact" for it in cx.items): import views; vpre["contact"] = views.contact_pressure(cx, dat0, [st["name"] for st in stp])
        for k_, v_ in remo.items():  # remote loads: the applied force and moment per step, next to the reference point motion; only the steps that name the load
            if k_ in cres: cres[k_] = {sn_: r_ for sn_, r_ in cres[k_].items() if sn_ in v_}
            for sn_, r_ in v_.items(): cres.setdefault(k_, {}).setdefault(sn_, {}).update(r_)
        if cres: out["connections"] = cres
    def lies_on(k_, body="PART"):  # what the highest stress of a body sits on: the joint and its region, the held region, the CAD faces, and the zone criteria.exclude could leave out there
        # a peak inside a connection or coupling region is likely a singularity (contact edge, bolt seat, support corner)
        sing_, sreg_ = next(((c_["name"], c_[k2]) for c_ in Z.cn for k2 in ("a", "b", "head", "thread") if k2 in c_ and rm(c_[k2])[k_]), None) or next(((b.get("name", f"BC{i}"), b["region"]) for i, b in enumerate(SU["bcs"]) if "coupling" in b and rm(b["region"])[k_]), None) or (None, None)
        if isinstance(sreg_, dict) and "seat" in sreg_: sreg_ = sreg_["seat"]["on"]
        grip_ = next((g_[0] for g_ in getattr(Z, "grips", ()) if k_ in g_[1]), None)  # the pull of a bolt on the wall of its hole, as a thread takes it: at the rim the stress has no end
        return {**({"thread": grip_} if grip_ else {}), "connection": sing_, "connection_region": sreg_,  # the region (name or inline dict) criteria.exclude accepts; the connection name is not a region
                "support": None if sing_ else next((rlabel(b["region"]) for b in SU["bcs"] if "coupling" not in b and b.get("dofs") and b.get("region") and rm(b["region"])[k_]), None),  # a peak on a held face (a plain support region) is often a support singularity: name the region. A temperature alone holds nothing
                "faces": sorted(int(f_) for f_, ns_ in (Z.fnb.get(body) or {}).items() if int(used[k_]) in ns_)}  # the CAD faces of that body the peak node lies on ([] = inside the solid): the console names a face only from this
    def rest(k_, msk_, F_):  # the highest stress of the same body away from every hole whose wall holds a bolt, when k_ lies on such a wall: what is left when only the rim is too weak
        if not any(k_ in g_[1] for g_ in getattr(Z, "grips", ())): return None
        far_ = msk_.copy()
        for _, r_, w_ in Z.grips: q_ = np.flatnonzero(far_ & (np.abs(X - (X[r_].min(0) + X[r_].max(0)) / 2) <= np.ptp(X[r_], axis=0) / 2 + w_).all(1)); far_[q_[np.unique(arrays.Near(X[r_]).within(X[q_], np.full(len(q_), w_))[0])] if len(q_) else q_] = False
        return float(max(f_[far_].max() for f_ in F_)) if far_.any() else None
    def stress_at(k_, step, ze_=None):  # where the governing stress sits: node index k_, in this step; ze_: on the edge of an excluded zone (zones.edge)
        cr_ = SU["criteria"]
        out["stress_at"] = {"node": int(used[k_]), "xyz": [round(float(c_), 3) + 0.0 for c_ in (ze_[1] if ze_ else X[k_])], "step": step, **({"zone_edge": True} if ze_ else {})}
        out["stress_at"].update(w_ := lies_on(k_)); sing_, sreg_ = w_["connection"], w_["connection_region"]
        if not Z.sh and getattr(Z, "bf", None) is not None and not ze_:
            near_ = lambda **k: zones.corner_near(X, row(conn)[:, meshers.CCX_ORDER], Z.bf, Z.fid, k_, **k); a_, c_ = near_()
            if a_: a_, c_ = near_(rounds={f_["id"]: (f_["radius"], np.asarray(f_["axis_dir"], dtype=float)) for f_ in faces_now() if f_.get("radius") and f_.get("axis_dir")})
            out["stress_at"]["corner_deg"] = a_  # a sharp inside corner of the solid at the peak, or one element beside it
            if c_ != k_: out["stress_at"]["corner_xyz"] = [round(float(x_), 3) + 0.0 for x_ in X[c_]]
        # the nearest criteria.exclude region to the verdict point, measured to its nodes (any region kind, faces too), so the
        # console and job_results can say a peak just outside an excluded support or seat is likely its singularity spilling over
        nx_ = [(x_, max(0.0, zones.gap(Z, zones.entry(x_)[0], k_) - zones.entry(x_)[1]) if not ze_ else 0.0) for x_ in cr_.get("exclude", []) for m_ in [zones.mask(Z, x_)] if m_.any()]
        if nx_: x_, d_ = min(nx_, key=lambda t_: t_[1]); out["stress_at"]["near_excluded"] = {"region": zones.entry(x_)[0], "name": rlabel(x_), "gap_mm": round(d_, 3)}
        if "near_excluded" in out["stress_at"]: out["stress_at"]["near_excluded"]["limit_mm"] = round(2 * Z.size, 3)  # item 2: "near" = within two mesh sizes of this level, not a fixed mm (a peak one element off an excluded edge is its singularity's spill-over)
        if sg_ := zones.suggest(Z, SU, k_, zones.default_mm(P, SU), rlabel): out["stress_at"]["suggest"] = sg_  # the entry that would leave this peak's zone out
        if sing_: log("fea", f"[{tag}] WARNING: governing {cr_['stress_probe']} peak at node {int(used[k_])} sits in connection/coupling {sing_} (region {rlabel(sreg_)}): a peak at a joint is often singular; check how it changes with mesh refinement, or add region {sreg_ if isinstance(sreg_, str) else json.dumps(sreg_)} to criteria.exclude")
    ex = np.zeros(len(used), bool)
    for s_ in (SU.get("criteria") or {}).get("exclude", []): ex |= zones.mask(Z, s_)
    ex_mask_all = ex | ~bmask("PART"); vpre["excluded"] = used[ex_mask_all].tolist()
    out_of = {"PART": ex, **{m_["name"]: np.any([np.zeros(len(used), bool), *(zones.mask(Z, r_, m_["name"]) for r_ in (m_.get("criteria") or {}).get("exclude", []))], axis=0) for m_ in SU.get("mating_parts") or []}}  # per body, what its own criteria leave out
    def write_excluded(): oskit.write(path("fea", tag, "excluded.json"), json.dumps(vpre["excluded"]))  # criteria excludes, plus every Mating Part node
    if AN == "thermal":
        try:
            with stage(f"{tag}.read_frd"): vpre["frd"] = B = solvers.result_blocks(path("fea", tag))
        except ValueError as ex_: die(2, "results", NO_RESULT, f"[{tag}] {ex_}")
        TA = thermal.fields(sys.modules[__name__], SU, tag, Z, B); eq = Z.eq
        write_excluded()
        out = {"nodes": len(used), "elements": len(conn), **thermal.results(SU, Z, TA, thermal.probe_values(sys.modules[__name__], SU, rm, None, TA), bmask("PART")), "loads": linfo, "_viz": vpre}; probes = out["probes"]
    elif Z.modes:
        N_, Bf_ = Z.modes, {}
        vals = solvers.eigenvalues(path("fea", tag), AN)
        if len(vals) < N_: die(2, "results", NO_RESULT, f"[{tag}] job.dat has {len(vals)} of {N_} {AN} results; see fea/{tag}/ccx.log")
        nev_, sel_ = len(vals), range(len(vals))[:N_]
        if AN == "buckle": vals = [v * Z.bs for v in vals]; sel_ = solvers.lowest(vals, N_); vals = [vals[i_] for i_ in sel_]  # more were asked for than are shown
        pre = "bf" if AN == "buckle" else "f"; probes = {f"{pre}{k+1}": vals[k] for k in range(N_)}
        probes.update({n: vals[p["mode"] - 1] for n, p in SU.get("probes", {}).items() if p["field"] in ("F", "BF")})
        write_excluded()
        out = {"nodes": len(used), "elements": len(conn), "probes": probes, "loads": linfo}
        if AN == "modal" and not SU["bcs"] and max(abs(v) for v in vals[:6]) < 0.05 * vals[6]: out["rigid_modes"] = [1, 2, 3, 4, 5, 6]  # no support: the six rigid-body modes, near 0 Hz (a seventh near 0 is a loose body and stays flagged)
        try:
            Bf_, fac_ = solvers.result_blocks(path("fea", tag), (used, X) if Z.sh else None, values=True); Db_ = Bf_.get("DISP", [])
            vpre["frd"], vpre["frd_100cl"] = {"DISP": Db_}, fac_
            if AN == "buckle" and prebuckle.before(Z): out["preload"] = prebuckle.post(Bf_, used, bmask("PART"), BUCKLE_OK.get("preload"))
            mb_ = [Db_[-nev_:][i_] for i_ in sel_] if AN == "buckle" else Db_[-N_:]; spr_ = mode_spread(mb_); vpre["shapes"] = mb_  # the last blocks are the modes (a buckle frd starts with its preload block)
            whr_ = mode_wheres(mb_, spr_, X, used, Z.fn, SU)  # locate each local mode (xyz, CAD faces, a mesh.local entry)
            pi_ = [min(int(np.searchsorted(used, pk_)), len(used) - 1) if pk_ is not None else None for _, _, pk_ in spr_]
            pks_ = [[float(c_) for c_ in X[i_]] if i_ is not None and used[i_] == pk_ else None for i_, (_, _, pk_) in zip(pi_, spr_)]  # each mode's peak xyz
        except Exception as ex_: spr_ = whr_ = pks_ = None; log("fea", f"[{tag}] mode shapes not checked for local modes: {ex_}")
        if AN in vibration.MODAL:
            try: vib_ = vibration.post(SU, Z, out, path("fea", tag), vals, Bf_, ex, ex_mask_all, rlabel)
            except ValueError as ex_: die(5, "setup", f"[{tag}] {ex_}")
            except vibration.Grows as ex_: die(2, "results", str(ex_))
            except RuntimeError as ex_: die(2, "results", NO_RESULT, f"[{tag}] {ex_}; see fea/{tag}/{sv.log}")
            um_ = vib_["umax"]
            if vib_["note"]: log("fea", f"[{tag}] {vib_['note']}")
            if stp:  # what every support carries of the preload; the modes come after its steps
                joints(); dat_, re_ = dat0 if dat0 is not None else prints_(), {}; lost_ = "EQ_RF" in sets and ("forces", "EQ_RF") not in dat_
                if lost_: log("fea", f"[{tag}] {sv.name} did not write the support forces of the preload, so they are left out")
                for k_, st in enumerate([] if lost_ else stp, 1):
                    b_ = [d_ for t_, d_ in dat_.get(("forces", "EQ_RF"), []) if k_ - 1 < t_ <= k_ + 1e-9]; b_ = b_[-1] if b_ else {}
                    re_[st["name"]] = Z.sup.reactions(st, cx.bolt_ground(b_, cres, st["name"]) if cx and b_ else b_, vibration.aligned(Bf_["DISP"][k_ - 1], used, 3), cres, cx)
                if any(re_.values()): out["reactions"] = supports.table(re_)
                if Z.sh and (Z.rim_held or any(d_ > 3 for b in SU["bcs"] for d_ in b["dofs"])): out["equilibrium_note"] = SHELL_HELD
            if vib_["at"] and vib_["at"][0] is not None: stress_at(*vib_["at"])
    else:
        try:
            with stage(f"{tag}.read_frd"): B = solvers.result_blocks(path("fea", tag), (used, X, strength.side(SU, X, row(conn))) if Z.sh else None, setup=SU)
        except ValueError as ex_: die(2, "results", NO_RESULT, f"[{tag}] {ex_}")
        if AN == "thermal_stress": TA = thermal.fields(sys.modules[__name__], SU, tag, Z, B); stp, eq, remo = Z.stp, Z.eq, Z.remo
        if TM: acc_ = nonlinear.frames(sys.modules[__name__], SU, tag, Z, B); stp, eq, remo = Z.stp, Z.eq, Z.remo
        Sb, Ub, solved = B.get("STRESS", []), B.get("DISP", []), stp; stp = [*stp, *({"name": c_["name"], "loads": []} for c_ in combine.of(SU))]  # solved: the steps the solver ran; stp: with the combinations of them
        if len(Sb) != len(stp) or len(Ub) != len(stp): die(2, "results", NO_RESULT, f"[{tag}] job.frd has {len(Sb)} STRESS / {len(Ub)} DISP blocks for {len(stp)} step(s)")
        vpre["frd"] = B if TA or TM else {"STRESS": Sb, "DISP": Ub, **({"PE": B["PE"]} if "PE" in B else {})}
        def at(b, k):  # the block's first k values for every node of `used`, in that order
            if len(b) == len(used) and (b[:, 0] == used).all(): v = b[:, 1:1 + k]; v.flags.writeable = False; return v  # a view: the numbers lie in memory once, for the verdict and the drawing
            try: return vibration.aligned(b, used, k)
            except RuntimeError as ex_: die(2, "results", NO_RESULT, f"[{tag}] job.frd: {ex_}")
        SA = [(at(sb, 6), at(ub, 3)) for sb, ub in zip(Sb, Ub)]; xf = nonlinear.extra_fields(sys.modules[__name__], SU, tag, Z, B, at, len(SA))
        if TM: xf.update(acc_)
        um_ = max(float(np.linalg.norm(u_, axis=1).max()) for _, u_ in SA)
        push_ = max(Z.eqg.values(), default=0.0); still_ = um_ <= 1e-9 * push_ / (diag * max(m_.get("E_MPa", 2e5) for _, m_ in Z.mats))  # not exactly 0: a solve that failed can leave round-off. A millionth of what even a thin plate squeezed over its whole face moves
        if not np.isfinite(um_) or still_ and not TA or not all(np.isfinite(s_).all() for s_, _ in SA):  # a solve that failed without an error (rc 0, "Job finished", all-zero or non-finite fields) must never be reported as a result
            if still_ and Z.eqg and cancel(Z.sl, Z.bodies): die(5, "setup", "The loads cancel each other, so there is no stress to show. Change the size or direction of one.", f"[{tag}] the loads add up to nothing at every node of every step; all displacements are zero")
            short_ = getattr(r, "short", ""); USED_MEM.get(sv.ran, {}).pop(len(used), None)  # a factorization that stopped half way does not tell what one of this size takes
            die(2, "results", (f"The part did not move{f' although {push_:.4g} N act on it' if push_ else ''}, so this solve went wrong. " if still_ else "The solve gave numbers that are not finite, so it went wrong. ") + why_nothing(sv, short_), f"[{tag}] {sv.short} returned no usable result: " + ("the displacements are all about zero" if still_ else "the displacements or stresses are not finite") + f" (max displacement {um_:g} mm) although it exited with rc={r.returncode}. The solver most likely failed to factor the system (for example low free memory or a singular model) without reporting it. Free memory or use a coarser mesh (raise mesh.size_mm) and rerun; see fea/{tag}/{sv.log}", NoRoom if short_ else SystemExit)
        if um_ > diag and not TM and not nonlinear.large(SU) and (go_ := assembly.gone(X, Z.brow, [u_ for _, u_ in SA], diag)):  # a stiffness that no spring or bolt of a real part has: what stops the body is the rounding of the solver
            F_ = max([float(np.linalg.norm(a_)) + float(np.linalg.norm(b_)) / diag for a_, b_ in eq.values()] + [c_["preload_N"] for c_ in Z.cn if c_["type"] == "bolt"] + [0.0])
            if F_ / go_[1] < 1e-9 * diag * max(m_.get("E_MPa", 2e5) for _, m_ in Z.mats): die(5, "setup", f"[{tag}] {(w_ := assembly.called(go_[0]))[0].upper() + w_[1:]} is not held: it can still {go_[2]}. Add a support, or a contact, tie or spring that holds it (a bolt holds only along its axis, a pin only in the directions it names)" + ". An edge of a shell that is held only in x, y and z turns like a hinge: hold its rotations too (directions 4, 5 and 6)" * bool(SU.get("shell")))
        write_excluded()
        pv = lambda p, a, msk, n: reduce(fieldval(*a, p["field"], p["comp"])[msk], p["reduce"], n)
        per = thermal.probe_values(sys.modules[__name__], SU, rm, SA, TA, xf) if TA or TM else {st["name"]: {n: reduce(nonlinear.value(xf, p, k_)[rm(p["region"])], p["reduce"], n) if p["field"] in xf else pv(p, a, rm(p["region"]), n) for n, p in SU.get("probes", {}).items()} for k_, (st, a) in enumerate(zip(stp, SA))}
        sep_ = contract.separate_cases(SU)  # load cases of their own: a probe without a step is read in the case that governs it; steps that build on each other: in the last state
        at_ = {n: p.get("step") or (contract.governing({s_: v_[n] for s_, v_ in per.items()}, p["reduce"])[0] if sep_ else stp[-1]["name"]) for n, p in SU.get("probes", {}).items()}
        probes = {n: per[s_][n] for n, s_ in at_.items()}
        out = {"nodes": len(used), "elements": len(conn), "probes": probes, "loads": linfo, "_pre": {"ids": used, "xyz": X, "S": [s_ for s_, _ in SA], "U": [u_ for _, u_ in SA], "excluded": ex_mask_all}, "_viz": vpre}
        if SU.get("mating_parts"):  # the verdict covers the Part only, so a page needs the other bodies' highest stress and the largest move of them all to say what the verdict leaves out
            out["assembly"] = {"move_mm": um_, "parts": {mp["name"]: dict(zip(("stress_MPa", "step"), max((float(viz.mises(a[0][slice(*Z.brow[mp["name"]])]).max()), st["name"]) for st, a in zip(stp, SA)))) for mp in SU["mating_parts"]}}
        if cx and cx.glued and not Z.sh: out["bonds"] = cx.bond_forces([st["name"] for st in stp], [s_ for s_, _ in SA])  # what pulls at the firm pairs (assembly.pulled)
        if TA: out.update(thermal.results(SU, Z, TA, per, bmask("PART"))); probes = out["probes"]
        if TM: out.update(nonlinear.motion_results(SU, per)); probes = out["probes"]
        if SU.get("steps") or bolted and not TM: out.update(steps=per, probe_at=at_, load_cases="separate" if sep_ else "in_order")
        if nonlinear.on(SU): out["nonlinear"] = nonlinear.level_info(sys.modules[__name__], SU, tag, Z, xf, out_of)
        follow_ = []  # with large deflection a pressure stands on the faces where they have moved to
        for k_, st in enumerate(solved if nonlinear.large(SU) else [], 1): dP_ = nonlinear.follow_force(Z, k_ - 1, SA[k_ - 1][1]); Z.sup.P[st["name"]] = Z.sup.P.get(st["name"], 0) + dP_; follow_.append(dP_.sum(0))
        joints()
        if tag in ("coarse", "fine") and len(Z.brow) > 1 and not split_.why_not(SU):  # the forces in the joints, for the parts on their own (split.py)
            with stage(f"{tag}.joints"): split_.save(path("fea", tag, split_.FILE), SU, Z, [u_ for _, u_ in SA], [s_["name"] for s_ in solved], connections.PRE, split_._files(P, SU))
        if Z.eq_skip: out["equilibrium_note"] = Z.eq_skip
        if TM: out["balance"] = contract.balance({}, "the part is in motion, so its inertia carries part of the loads")
        re_ = {}
        if not TM and ("EQ_RF" in sets or Z.sup.k or (cx and any(it["type"] == "support" for it in cx.items))):  # what every support carries, and equilibrium: those forces + applied loads, per step (force, and moment about the origin)
            dat_, eqr, re_, bal_ = dat0 if dat0 is not None else prints_(), {}, {}, {}
            lost_ = "EQ_RF" in sets and ("forces", "EQ_RF") not in dat_
            if lost_: out["equilibrium_note"] = f"{sv.name} did not write the support forces, so the equilibrium check is left out"
            for k_, st in enumerate([] if lost_ else solved, 1):
                b_ = [d_ for t_, d_ in dat_.get(("forces", "EQ_RF"), []) if k_ - 1 < t_ <= k_ + 1e-9]; b_ = b_[-1] if b_ else {}
                if cx and b_: b_ = cx.bolt_ground(b_, cres, st["name"])
                Fa, Ma = eq.get(st["name"], [np.zeros(3), np.zeros(3)])
                if follow_: Fa = Fa + follow_[k_ - 1]
                rows_ = re_[st["name"]] = Z.sup.reactions(st, b_, SA[k_ - 1][1], cres, cx)
                Fr = sum((r_[1] for r_ in rows_), np.zeros(3)); Mr = sum((r_[2] + np.cross(r_[3], r_[1]) for r_ in rows_), np.zeros(3)); gR_ = float(sum(np.linalg.norm(r_[1]) for r_ in rows_))
                hp_ = (list(Z.XM[row(np.array(list(b_)))]) if b_ else []) + [Z.sup.at[i_] for i_ in Z.sup.k] + [np.asarray(it["at"], float) for it in (cx.items if cx else []) if it["type"] == "support"]  # the held points, for the moment about the supports
                if Z.eq_skip: continue
                dF, dM = Fr + Fa, Mr + Ma
                if (f_ := float(np.linalg.norm(Fa))) > 1e-3 * Z.eqg.get(st["name"], 0.0) and not (cx and cx.gnd) and gR_ < 1e-6 * f_:  # the same failure seen at the supports; loads that push against each other need none
                    short_ = getattr(r, "short", ""); USED_MEM.get(sv.ran, {}).pop(len(used), None)
                    die(2, "results", f"The supports carry nothing although {f_:.4g} N act on the part, so this solve went wrong. " + why_nothing(sv, short_), f"[{tag}] {sv.short} returned no usable result: in step {st['name']} the support forces add up to {gR_:.3g} N against {f_:.4g} N of load; see fea/{tag}/{sv.log}", NoRoom if short_ else SystemExit)
                sf_ = np.linalg.norm(Fa); gF_ = Z.eqg.get(st["name"], 0.0)
                fref_ = f"of applied force {sf_:.4g} N"  # no "|" in a markdown table cell
                if sf_ < 1e-3 * gF_: sf_ = gF_; fref_ = f"of the gross load {gF_:.4g} N"  # a self-balanced load (pressure all round a bore) nets ~1e-12 N: judge the residual against the gross load, not round-off
                gB_ = sum(c_["preload_N"] for c_ in Z.cn if c_["type"] == "bolt"); nodal_ = sum(float(np.linalg.norm(v_[:3])) for v_ in b_.values()); alone_ = None
                if quiet_ := not eq.get(st["name"]) or not gF_ and not np.any(Ma):  # nothing pushes: heat or a support that moves, so the support forces are judged against each other. The floor: a part that is free to move or expand leaves only the round-off of its stiffness times its movement, more of it when the solve iterates
                    alone_ = contract.held_alone([float(np.linalg.norm(r_[1])) for r_ in rows_], nodal_, max(1e-4, (1e-5 if cx or nonlinear.on(SU) else 1e-6) * max(m_.get("E_MPa", 2e5) for _, m_ in Z.mats) * diag * float(np.linalg.norm(SA[k_ - 1][1], axis=1).max())))
                    if alone_: sf_, w_ = max(alone_); fref_ = f"of the {sf_:.4g} N {w_}"
                if quiet_ and gB_ > gR_: sf_ = gB_; fref_ = f"of the bolt preload {gB_:.4g} N"  # bolts tightened, nothing else pushes: the supports carry only round-off
                if quiet_ and gB_ <= gR_:
                    if alone_: bal_[st["name"]] = float(np.linalg.norm(dF)), alone_
                elif not quiet_ or gB_:  # contract.balance: a moment alone counts as the force it is over the size of the part, and huge support forces beside a small load (heat, a moved support) print with their own round-off
                    held_ = max(gR_, gF_, nodal_); arm_ = np.mean(hp_, axis=0) if hp_ else np.zeros(3)
                    bal_[st["name"]] = float(np.linalg.norm(dF)), [(float(sf_), "of bolt preload" if quiet_ else "of loads that push against each other" if fref_.startswith("of the gross") else "applied"), (float(np.linalg.norm(Ma - np.cross(arm_, Fa)) / diag), "that the applied moment stands for"), (1e-3 * held_, "that is a thousandth of the forces in the supports")]
                sm_ = max(np.linalg.norm(Ma), sf_ * diag); g_ = lambda v: [float(f"{x:.6g}") for x in v]
                # the reader can recompute the % from the named reference; one definition for every run (the larger of the two), always named whole
                mref_ = f"of {sm_:.4g} N mm, the larger of applied moment {np.linalg.norm(Ma):.4g} N mm and {sf_:.4g} N x model size {diag:.3g} mm"
                c_ = np.mean(hp_, axis=0) if hp_ else None  # the reaction moment about the held nodes' centroid too (M_c = M_o - c x F), the moment the supports carry; reaction_moment stays about the origin
                eqr[st["name"]] = {"applied_force": g_(Fa), "applied_moment": g_(Ma), "reaction_force": g_(Fr), "reaction_moment": g_(Mr), **({"reaction_point": g_(c_), "reaction_moment_at_point": g_(Mr - np.cross(c_, Fr))} if c_ is not None else {}), "force_residual": g_(dF), "moment_residual": g_(dM),
                                   "force_residual_pct": float(100 * np.linalg.norm(dF) / sf_) if sf_ > 0 else None, "moment_residual_pct": float(100 * np.linalg.norm(dM) / sm_) if sm_ > 0 else None, "moment_component_pct": eq_comp_pct(Ma, dM, sm_),
                                   "force_residual_ref": fref_ if sf_ > 0 else None, "moment_residual_ref": mref_ if sm_ > 0 else None, **({"gross_force_N": float(f"{gF_:.6g}")} if gF_ else {})}
            if Z.sh and (Z.rim_held or any(d_ > 3 for b in SU["bcs"] for d_ in b["dofs"])):
                for e_ in eqr.values(): e_.update(moment_residual_pct=None, moment_component_pct=None, moment_residual_ref=None)
                out["equilibrium_note"] = SHELL_HELD + ": reaction_moment holds only the moment of the reaction forces, so only the force balance is checked"
            if eqr and cx and cx.gnd: out["equilibrium_note"] = f"the support force shown leaves out what flows through {len(cx.gnd)} held mesh points that are also part of a joint"
            if nonlinear.large(SU): nonlinear.no_moments(out, eqr)
            if eqr: out["equilibrium"] = eqr
            for sn_, l_, who_, pin_ in Z.sup.partly(cx) if cx else []:  # said where the balance shows such a share, or cannot show it: a pin between two bodies is not in it
                e_ = eqr.get(sn_) or {}; w_ = supports.partly_words(l_, rlabel, who_, pin_)
                if w_ not in Z.held_loads and (pin_ or e_.get("force_residual_pct") is None or max(e_["force_residual_pct"], e_.get("moment_residual_pct") or 0) > 0.1): Z.held_loads.append(w_)
            why_ = Z.eq_skip or (out["equilibrium_note"] if lost_ or eqr and cx and cx.gnd else "nothing pushes on the part and its supports carry next to no force" if eqr else "")
            if q_ := contract.balance({} if Z.eq_skip or lost_ or cx and cx.gnd else bal_, why_): out["balance"] = q_
            combine.forces(SU, re_, cres)
            if re_: out["reactions"] = supports.table(re_)
            if re_ and (SU.get("bolts") or SU.get("welds")): out["support_normals"] = Z.sup.normals()
        if SU.get("mating_parts") and not Z.sh:
            try: out["parts"] = assembly.results(SU, Z, SA, [st["name"] for st in stp], out_of, path("fea", tag, "excluded-parts.json"), "steps" in out, [t_ for t_, _ in TA] if TA else None, rlabel)
            except assembly.AssemblyError as ex_: die(5, "setup", f"[{tag}] {ex_}")
            for n_, q_ in out["parts"].items():  # the page reads the lowest part of the whole assembly there
                if n_ == "PART": continue
                out["assembly"]["parts"][n_] = {"stress_MPa": q_["stress_max_MPa"], "step": q_["at"]["step"], "sf": q_["sf"]}
                q_["at"].update(lies_on(k_ := int(row(q_["at"]["node"])), n_))
                if not TA and not strength.ruled(dict(Z.mats)[n_]) and (v_ := rest(k_, Z.bmask(n_) & ~out_of[n_], (viz.mises(s_) for s_, _ in SA))): q_["at"]["rest_MPa"] = v_
                if sg_ := zones.suggest(Z, SU, k_, zones.body_mm(Z, n_), rlabel, n_): q_["at"]["suggest"] = sg_
        if (cr_ := SU.get("criteria")) and "stress_probe" in cr_:
            p = SU["probes"][cr_["stress_probe"]]; msk = rm(p["region"]) & ~ex; mt_ = SU["material"]; SR = SA; at_ = strength.axes(mt_, X, row(conn) if Z.sh else None); SA = strength.states(SA, mt_, at_)  # SR: the real stresses; SA: what the material's rule judges
            if strength.ruled(mt_): p = {**p, "comp": "mises"}
            if not msk.any(): die(5, "setup", "The whole part is left out, so there is no stress to judge. Leave out less.", f"[{tag}] criteria exclude leaves no nodes for {cr_['stress_probe']}")
            yl_ = thermal.yields(SU, TA) if TA and not strength.yields(SU, mt_) else None; y0_ = mt_.get("yield_MPa"); SC = [(s_ * (y0_ / y_)[:, None], u_) for (s_, u_), y_ in zip(SA, yl_)] if yl_ else SA  # yield by temperature: the worst node is the one nearest to its own yield strength
            sv_ = [pv(p, a, msk, cr_["stress_probe"]) for a in SC]  # per step
            fa_ = [np.abs(f_) if p["reduce"] == "maxabs" else f_ for f_ in (fieldval(*a, p["field"], p["comp"]) for a in SC)]
            zed_ = [zones.edge(Z, cr_["exclude"], rm(p["region"]), f_) for f_ in fa_] if p["reduce"] in ("max", "maxabs") and any(zones.entry(x_)[1] for x_ in cr_.get("exclude") or []) else [None] * len(SA)
            zed_ = [z_ if z_ and z_[0] > s_ else None for z_, s_ in zip(zed_, sv_)]; sv_ = [z_[0] if z_ else s_ for z_, s_ in zip(zed_, sv_)]; roots_ = [None] * len(SA)
            bare_ = []  # held faces that are left out and that Supports.root says nothing about
            if ex.any() and p["field"] == "S" and p["comp"] == "mises" and p["reduce"] == "max" and len(stp) == len(SA):  # a held edge that is left out: the bending its support carries still counts
                for i_, st in enumerate(stp):
                    n_, q_, no_ = Z.sup.root(re_.get(st["name"]) or [], ex, not nonlinear.on(SU)); keep_ = rm(p["region"])[n_]; n_, q_ = n_[keep_], q_[keep_]; bare_ += [x_ for x_ in no_ if x_ not in bare_]
                    if not len(n_): continue
                    S_ = np.zeros((len(used), 6)); S_[n_] = q_
                    g_ = fieldval(*strength.states([(S_, SR[i_][1])], mt_, at_)[0], "S", "mises") * (y0_ / yl_[i_] if yl_ else 1); j_ = int(np.argmax(g_))
                    if g_[j_] > sv_[i_]: sv_[i_] = float(g_[j_]); zed_[i_] = sv_[i_], X[j_], j_; roots_[i_] = S_
            out["stress"] = max(sv_)  # worst step
            if "steps" in out and len(stp) == len(SA): out["stress_steps"] = {st["name"]: v_ for st, v_ in zip(stp, sv_)}
            if cr_.get("exclude"):  # what is left out stays in the result: each zone's size and the worst stress in it, and the verdict stress with nothing left out
                out["stress_all"] = max(pv(p, a, rm(p["region"]), cr_["stress_probe"]) for a in SA)
                out["excluded_zones"] = zones.report(Z, cr_["exclude"], rm(p["region"]), [f_ * y_ / y0_ for f_, y_ in zip(fa_, yl_)] if yl_ else fa_, [st["name"] for st in stp], rlabel)
            if p["reduce"] in ("max", "maxabs"):  # where the governing stress sits (the node of the worst step's extreme)
                w_ = int(np.argmax(sv_)) if TA or TM else contract.first_top(sv_); ze_ = zed_[w_]; k_ = ze_[2] if ze_ else int(np.argmax(np.where(msk, fa_[w_], -np.inf)))
                if yl_: out["yield_MPa"] = float(yl_[w_][k_]); out["stress"] *= out["yield_MPa"] / y0_
                stress_at(k_, stp[w_]["name"] if len(stp) == len(SA) else None, ze_)
                if not ze_ and roots_[w_] is None and (v_ := rest(k_, msk, fa_)): out["stress_at"]["rest_MPa"] = v_ * out["stress"] / sv_[w_]
                if bare_: out["stress_at"]["bare"] = bare_
                if roots_[w_] is not None:
                    out["stress_at"].update(root=True)
                    if q_ := (out.get("parts") or {}).get("PART"): q_.update(stress_max_MPa=out["stress"], sf=(out.get("yield_MPa") or strength.of(SU, mt_)) / out["stress"], at={**q_["at"], "node": int(used[k_]), "xyz": out["stress_at"]["xyz"], "step": q_["at"]["step"] if out["stress_at"]["step"] is None else out["stress_at"]["step"], "root": True})
                    for st, s_, r_ in zip(stp, sv_, roots_):
                        if r_ is not None and (v_ := ((q_ or {}).get("steps") or {}).get(st["name"])): v_.update(stress_max_MPa=s_, sf=strength.of(SU, mt_) / s_)
                if strength.ruled(mt_): out["strength"] = strength.detail(SR if roots_[w_] is None else [(roots_[w_], SR[w_][1])], msk, w_ if roots_[w_] is None else 0, k_, mt_, at_)
    if Z.sh and SU["material"].get("density_t_mm3"): out["mass_kg"] = SU["material"]["density_t_mm3"] * Z.sh["thickness_mm"] * float(np.linalg.norm(tri6(X[row(conn)])[0], axis=1).sum()) * 1000  # shell: area x t x density (the STEP volume is not the shell)
    if SU.get("part_solid"): out["mass_kg"] = SOLIDS.get("mass_kg")  # the Part is one solid of the file: its own mass
    if tie_warns: out["tie_warnings"] = tie_warns
    if turned_ := solvers.friction_path(r.stdout):  # the deck's steps by their names; without load cases there is one, and it has no name to say
        k0_, nm_ = int(getattr(Z, "t0", 0)) + 1, [st["name"] for st in Z.stp]
        out["friction_path"] = [{**x_, "step": nm_[x_["step"] - k0_] if (SU.get("steps") or bolted) and 0 <= x_["step"] - k0_ < len(nm_) else None} for x_ in turned_]
    if not Z.sh and (bh_ := {c_["name"]: connections.held(c_["name"], X[rm(c_["head"])], X[rm(c_["thread"])], c_["d_mm"], bool(c_.get("threaded")), connections.nut_on_wall(c_), Z.loose.get(c_["name"], ()), Z.thin.get(c_["name"], ())) for c_ in Z.cn if c_["type"] == "bolt"}): out["bolts_held"] = bh_; out.update({"bolt_seats": Z.seats} if Z.seats else {})
    if getattr(Z, "clamped", None) is not None: out["clamped"] = Z.clamped  # the joints its bolts press together, for joints._grips
    gaps_ = dict(cx.apart) if cx else {}
    if untied and cx:
        for nm_, sn_, tol_ in cx.ties:
            if (n_ := len(us & sn_)) > connections.LOOSE * len(sn_): gaps_.setdefault(nm_, f"'{nm_}' joins only {100 - 100 * n_ / len(sn_):.0f} % of its two faces: the rest is farther apart than 'Gap closed' (tol_mm) of {tol_:g} mm and is free. Check that the faces lie on each other, or raise it")
    out["solver"] = solvers.info(sv); out.update(mesher_info(tag))
    cn_ = {n_: [r_["normal_N"] for r_ in ss_.values() if "normal_N" in r_] for n_, ss_ in (out.get("connections") or {}).items() if any("normal_N" in r_ for r_ in ss_.values())}
    ld_ = 0.0 if AN == "thermal" else max([float(np.linalg.norm(a_)) + float(np.linalg.norm(b_)) / diag for a_, b_ in eq.values()] or [0.0])
    if AN == "buckle":
        out["buckle"] = lowest_buckle([probes[f"bf{k}"] for k in range(1, N_ + 1)])
        out.update({k_: True for k_ in ("pressure_turns", "pressure_turns_unclear") if solvers.pressure_turns(r.stdout, k_)})
    out["plausibility"] = plausibility(diag, umax=None if nonlinear.large(SU) and um_ < 5 * diag else um_, bfs=[probes[f"bf{k}"] for k in range(1, N_ + 1)] if AN == "buckle" else None, freqs=[None if k in out.get("rigid_modes", []) else probes[f"f{k}"] for k in range(1, N_ + 1)] if AN in vibration.MODAL else None, free=free, contacts=cn_, load=ld_, stress=out.get("stress") if ld_ > 0 or not TA else None, yld=strength.of(SU, SU["material"]), inv=INV.get(tag), an=AN, spread=spr_, where=whr_, peaks=pks_ if Z.modes else None, near=2 * Z.size)
    out["plausibility"] += [{"code": "bond_gap", "msg": m_} for m_ in gaps_.values()]
    if cx and sv.ran == "calculix": out["plausibility"] += [{"code": "friction_soft", "msg": m_} for m_ in connections.creep(cx, dat0 or {}, [st["name"] for st in Z.stp], out.get("connections") or {}, um_, AN)]
    if Z.thick: out["plausibility"].append({"code": "sheet_thickness", "msg": f"The thin sheet is set to {Z.sh['thickness_mm']:.3g} mm, but the part is {Z.thick:.3g} mm thick there. Set the thickness of the part"})
    for f_ in out["plausibility"]:  # which body it is
        if f_["code"] in ("modal_rigid", "buckle_rigid") and len(Z.brow) > 1 and spr_ and (go_ := assembly.gone(X, Z.brow, [at_nodes(mb_[f_["mode"] - 1], used)], 0)): f_["msg"] += f". The body that moves: {go_[0]}"
    out["plausibility"] += [{"code": "load_held", "msg": w_} for w_ in getattr(Z, "held_loads", [])]
    if TA: out["plausibility"] += thermal.warnings(SU, Z, TA)
    if AN == "thermal_stress" and (hot_ := thermal.hot_strength(SU, Z, TA, assembly.called)): out["hot_strength"] = hot_
    if AN == "transient": out["plausibility"] += thermal.fast_tables(SU, Z)
    if hasattr(Z, "between"): out["between"] = Z.between
    if AN in vibration.MODAL: out["plausibility"] += vib_["flags"]
    out["mesh_quality"] = mesh_quality(tag, Z.size)
    for f_ in out["plausibility"]:
        if f_["code"] != "free_body": log("fea", f"[{tag}] WARNING: {f_['msg']}")
    # a multi-step run (steps, bolt preload) names the step each probe is read in (probe_at)
    # a probe without "step" names every step that gives the same value (a fully reversed load: "@pos,neg"), as the report does
    stl_ = lambda k, v: SU["probes"][k]["step"] if "step" in SU["probes"][k] else ",".join(n_ for n_, pp_ in out["steps"].items() if k in pp_ and f"{pp_[k]:.5g}" == f"{v:.5g}") or out["probe_at"][k]
    if "rigid_modes" in out: log("results", f"[{tag}] f1 to f6 are the rigid-body modes of a part with no support, not vibration modes; the first vibration mode is f7 = {vals[6]:.5g} Hz")
    log("results", f"[{tag}] " + " ".join(f"{k}={v:.5g}" + (f"@{stl_(k, v)}" if "steps" in out and k in SU.get("probes", {}) else "") for k, v in probes.items()))
    if getattr(r, "note", "") and np.isfinite([*probes.values()]).all(): log("fea", r.note); r.note = ""  # once: the same solve can be read again
    if WARM.get("on_surface"): WARM["on_surface"](tag, vpre, out.get("_pre"))  # the live surface (live.py, surface.py)
    if WARM.get("viz") is False or tag in EDGE: pass  # an update that asked for numbers only (live.py): no drawing
    elif not (tag == "fine" and (SU.get("fatigue") or SU.get("fdm"))): run_viz(tag, True, vpre)  # a fatigue or fdm run redoes the fine viz once its json exists (main), so this one would be thrown away
    else: _VIZ_PRE[tag] = vpre
    return out

VIZ_THREADS, _VIZ_PRE, VIZ_PICS = [], {}, {}  # VIZ_PICS: tag -> the names of the pictures its drawing will get
def run_viz(tag, bg=False, preloaded=None):  # viz/<tag>.json in-process when preloaded (skips subprocess + re-parsing .inp/.frd), else subprocess; never fatal. bg: in a thread that main joins (join_viz) before it needs the file
    if preloaded is None: preloaded = _VIZ_PRE.pop(tag, None)
    def go():
        if preloaded is not None:
            try:
                with stage(f"{tag}.viz"): VIZ_PICS[tag] = viz.main(P, tag, preloaded=preloaded)
            except Exception as e_: VIZ_PICS.pop(tag, None); log("viz", f"[{tag}] viz.py failed: {e_}")
            return
        vz = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viz.py")
        if os.path.exists(vz):
            try:
                v = subprocess.run([sys.executable, vz, P, tag], capture_output=True, text=True, timeout=300, encoding="utf-8", errors="replace")
                if v.returncode: log("viz", f"[{tag}] viz.py failed rc={v.returncode}: " + " | ".join((v.stderr or v.stdout).strip().splitlines()[-3:]))
            except Exception as e_: log("viz", f"[{tag}] viz.py failed: {e_}")
    if not bg: return go()
    th = threading.Thread(target=go); th.start(); VIZ_THREADS.append(th)

def join_viz():
    while VIZ_THREADS: VIZ_THREADS.pop().join()

def contact_boxes(pt, rf, nmax=5e4):  # mesh.local box entries for the contact patches the fine level leaves under-resolved (ratio < 0.5, connections.patches): 4x finer than the slave faces there, inside the bounds of the nodes in contact padded by one edge (where a patch seen by one or two node rows can really be; half an edge left the knee stop hole half refined, vm_root +5.29% vs +2.16% with the whole hole boxed)
    out = []
    for p in pt:
        if p["ratio"] >= 0.5: continue
        lo, hi = (np.array(v) + s_ * p["h"] for v, s_ in zip(p["box"], (-1, 1)))
        s = max(p["h"] / 4, (12 * float(np.prod(hi - lo)) / nmax) ** (1 / 3))  # ponytail: at most about nmax more fine nodes per box (12 tet10 nodes per h^3, box taken as full of solid); a patch too large for that gets a coarser box, or none, and needs mesh.size_mm instead
        if s < p["h"] / 1.5: out.append({"box": {a: [round(float(l), 3), round(float(u), 3)] for a, l, u in zip("xyz", lo, hi)}, "size_mm": round(s * rf, 3), "auto": p["name"]})
    return out
def box_points(pt, add, co, fi, rf, scale):  # the points of the two meshes with these boxes: those in each box now, times how much closer they get there
    P_ = {p["name"]: p for p in pt}; more = sum(P_[e["auto"]].get("points", 0) * ((P_[e["auto"]]["h"] * scale / e["size_mm"]) ** 3 - 1) for e in add)
    return int(co["nodes"] + more / rf ** 3), int(fi["nodes"] + more)
def touching(pt): return " and ".join(f"'{p['name']}'" for p in pt if p["ratio"] < 0.5)


def twin(a, b):  # b is the file a under a second name, without the seconds and the disk space of a copy
    try: os.link(a, b)
    except OSError: shutil.copyfile(a, b)
def hand_down(fi, kept, src="fine", dst="coarse"):  # a Full check that refines: the finer level of the last pass is the coarser one of the next, mesh, deck and result alike, so it is not solved a second time. kept: where set_by put the last pass, which stays whole for put_back. False: a file is held by another program, that level is solved again. src "coarse", dst "fine": the solved coarser level of a pass becomes its finer one (Later)
    join_viz(); d = path("fea", dst); had = {t: k.get(src) for t, k in (("n", NODES), ("q", QUAL), ("i", INV))}
    try:
        shutil.copytree(kept[path("fea", src)], d, copy_function=twin)
        for a, b in ((f"part-{src}.inp", f"part-{dst}.inp"), (f"surface-{src}.json", f"surface-{dst}.json")): twin(kept[path("mesh", a)], path("mesh", b))
        j = os.path.join(d, "job.inp"); deck = open(j, encoding="utf-8").read().replace(f"/part-{src}.inp", f"/part-{dst}.inp", 1)
        os.remove(j)  # the other name keeps its text
        with open(j, "w", encoding="utf-8") as f: f.write(deck)
        zones.moved(d, zones.deck_key(deck, path("mesh", f"part-{dst}.inp")))
    except (OSError, KeyError) as e: log("mesh", f"the last mesh is solved again: {e}"); [drop(f) for f in pass_files()]; return False
    for k, v in ((NODES, had["n"]), (QUAL, had["q"]), (INV, had["i"])):
        k.pop(src, None); k.pop(dst, None)
        if v is not None: k[dst] = v
    _VIZ_PRE.pop("fine", None); MESHED[dst].set(); BUCKLE_READY.set()
    if fi.get("_viz") is not None: run_viz(dst, True, fi["_viz"])
    if dst == "coarse": log("mesh", f"[coarse] the finer mesh of the last pass ({fi['nodes']} nodes), with its result: nothing to solve")
    return True


def level_build(SU, tag, size, curv, split, write_job=True):  # everything up to the solve: mesh, regions, loads, connections, the deck files (mesh/part-<tag>.inp); a mesh-only run stops after meshing/regions
    with stage(f"{tag}.mesh_and_regions"): Z = level_regions(SU, tag, size, curv, split)
    Z.bs = BUCKLE_OK.get("scale", BS) if SU.get("analysis") == "buckle" else BS
    Z.tried = (Z.bs,)
    if MESH_ONLY[0]: level_mesh_files(SU, tag, Z)
    else:
        with stage(f"{tag}.loads"): level_loads(SU, tag, Z)
        SU = Z.SU
        with stage(f"{tag}.connections"): level_connections(SU, tag, Z)
        with stage(f"{tag}.deck"):
            level_mesh_files(SU, tag, Z)
            if write_job: level_deck_job(SU, tag, Z)
    return Z

def most(c, SU, fi):
    """The row of a check that is a limit ({"probe", "max"}). It holds in every load step and at every moment (a probe with a step or a time of its own is
    read there alone), and the largest move of the whole part counts every body of an assembly: the region ALL is the Part only."""
    n = c["probe"]; p = SU["probes"][n]; v, at = fi["probes"][n], fi.get("probe_at", {}).get(n)
    if "step" not in p and "time" not in p:
        if n in (fi.get("history") or {}).get("probes", {}): v = max(v, *fi["history"]["probes"][n])
        for s, x in (fi.get("steps") or {}).items():
            if x.get(n) is not None and x[n] > v: v, at = x[n], s
        if p["field"] == "U" and p.get("comp", "umag") == "umag" and p.get("region") == "ALL" and p.get("reduce") == "max" and (m := (fi.get("assembly") or {}).get("move_mm")) and m > v * (1 + 1e-9): v, at = m, None
    v = float(v); return {"probe": n, **({"step": at} if at else {}), "field": p["field"], "fea": v, "max": c["max"], "target": c["max"], "err_pct": 100 * (v / c["max"] - 1), "tol_pct": 0, "pass": v <= c["max"], "source": c.get("source", "")}


def one_coarser(SU, ex):  # the finer of the first two meshes takes too long, or more memory than there is: the coarser one is solved to its end, and can be the finer of a pair (main)
    return isinstance(ex, (Later, NoRoom)) and PASS[0] == 1 < PASS[1] and not PATIENT[0] and SU.get("analysis", "static") == "static"
def one_level(*a):  # a level of the full check beside the other one: from its failure on, the other one stops and is silent
    try: return level(*a)
    except BaseException as ex:
        if a[1] != "fine" or not one_coarser(a[0], ex): ABORT.set()
        raise
EDGE = ("edge-a", "edge-b", "edge-c")  # two meshes that differ only at a sharp contact edge (contact_edge), and the third one of a mating part (edge_finer)
def edge_mesh(SU, e, t, s, size, curv, split):  # one of them, solved: (Z, its stresses). s: the elements at the edge, in widths; its pressure is added to e
    su = {**SU, "mesh": {**SU["mesh"], "local": [*(SU["mesh"].get("local") or []), *({**b_, "size_mm": b_["size_mm"] * SU["mesh"]["size_mm"] / size} for b_ in edges.boxes(e, s))]}}
    Z = level_build(su, t, size, curv, split); o = level(su, t, size, curv, split, Z=Z); e.setdefault("press_MPa", []).append(edges.pressure(Z, e, len(Z.stp))[0]); return Z, o["_pre"]["S"]
def edge_done(t):
    for d in (NODES, QUAL, INV, LEVEL_FRAC): d.pop(t, None)
    for f in (path("fea", t), path("mesh", f"part-{t}.inp"), path("mesh", f"surface-{t}.json")): drop(f)
def contact_edge(SU, fi, size, curv, split, looked, of="PART", grew=None):  # grew: gets [the middle, why] when the last look saw a stress that grows and that still counts. of: the body whose highest stress it is. looked: gets the middle of the place when the look gave an answer, whichever. the sharp contact edge the highest stress sits on, when two meshes with smaller elements only there show that it has no finite value (edges.py), else None
    try: e = edges.find(fi["_again"][0], (fi["stress_at"] if of == "PART" else fi["parts"][of]["at"])["xyz"], of)
    except Exception: log("fea", "the search for a sharp contact edge failed: " + traceback.format_exc()[-600:]); return None
    if not e: return None
    if of != "PART": e = edges.again({**e, "curve": f"{e['name']} on {of}"})
    fine_, e["hardest"] = edges.pressure(fi["_again"][0], e, len(fi["_again"][0].stp))
    log("mesh", f"the highest stress{'' if of == 'PART' else ' of ' + of} sits on the sharp contact edge of {e['name']}: two more meshes with elements of {edges.FINE[0] * e['width']:.3g} and {edges.FINE[1] * e['width']:.3g} mm only there show whether it has a finite value"); t0 = time.time(); runs = []
    global THREADS; had, THREADS = THREADS, CPU
    try:
        for t, s in zip(EDGE[:2], edges.FINE): runs.append(edge_mesh(SU, e, t, s, size, curv, split))
        q = edges.compare(e, runs, of); m_ = runs[1][0].rm(SU["probes"][SU["criteria"]["stress_probe"]]["region"]) if of == "PART" else body_left(runs[1][0], SU, of); x_ = SU["criteria"].get("exclude", []) if of == "PART" else []; e["inner_MPa"] = edges.inner(*runs[1], x_, e, m_); e["own"] = [edges.own(*runs[0], e, runs[0][0].rm(SU["probes"][SU["criteria"]["stress_probe"]]["region"]) if of == "PART" else body_left(runs[0][0], SU, of), x_, of), edges.own(*runs[1], e, m_, x_, of)]
        if of != "PART": e["beside_MPa"] = [v_[0] for v_ in edges.beside(*runs[1], e, m_, of)]
    except (Exception, SystemExit) as ex: log("mesh", f"the meshes at the contact edge gave no answer ({type(ex).__name__}: {ex}): nothing is left out there"); return None
    finally:
        THREADS = had; [edge_done(t) for t in EDGE[:2]]
    if not q: log("mesh", "the contact edge has too few places to compare: nothing is left out there"); return None
    looked.append(e["centre"].tolist()); grew = [] if grew is None else grew; grew.clear(); e.update(growth_pct=q[0], band_pct=q[1], edge_MPa=q[2], band_MPa=q[3], nodes=[len(z.used) for z, _ in runs]); ok = edges.proven(q[0], q[1])
    log("mesh", f"the stress at the contact edge of {e['name']}: {q[2][0]:.1f} -> {q[2][1]:.1f} MPa ({q[0]:+.1f} %), beside it {q[3][0]:.1f} -> {q[3][1]:.1f} MPa ({q[1]:+.1f} %), the contact pressure there {fine_:.1f}, then {e['press_MPa'][0]:.1f} -> {e['press_MPa'][1]:.1f} MPa, {e['nodes'][0]:,} and {e['nodes'][1]:,} mesh points, {time.time() - t0:.1f} s: " + (f"it has no finite value, {e['width']:g} mm along the edge are left out" if ok else "that does not show a stress without a finite value, so nothing is left out"))
    if q[0] >= edges.GROWS and not ok: grew[:] = [e["centre"].tolist(), f"the highest stress{'' if of == 'PART' else ' of ' + of} sits on the sharp contact edge of {e['name']}. It grew by {q[0]:.2g} % with elements half as large, and the stress beside it changed by {q[1]:+.2g} %, so the edge could not be left out. Use smaller elements or round that edge"]
    return e if ok else None
def body_exclude(SU, b): return (next(m for m in SU["mating_parts"] if m["name"] == b).get("criteria") or {}).get("exclude") or []
def body_left(Z, SU, b):  # the nodes of a mating part that its own criteria leave in
    m = Z.bmask(b).copy()
    for x in body_exclude(SU, b): m &= ~zones.mask(Z, x, b)
    return m
def body_place(SU, fi, b): return {"body": b, "at": fi["parts"][b]["at"]["xyz"], "exclude": body_exclude(SU, b)}
def edge_finer(SU, e, b, size, curv, split):  # the finer edge mesh once more, with the elements of the finest whole mesh everywhere else: the stress beside the strip per step, [[MPa, place], ...], is kept in e. None when it gave no answer
    global THREADS; had, THREADS = THREADS, CPU; t0 = time.time()
    try: Z, S = edge_mesh(SU, e, EDGE[2], edges.FINE[1], size, curv, split); m = body_left(Z, SU, b); e["finer"] = [[v, [float(c) for c in at]] for v, at, _ in edges.beside(Z, S, e, m, b)]; e["inner_MPa"] = max(e.get("inner_MPa") or 0.0, edges.inner(Z, S, [], e, m) or 0.0)
    except (Exception, SystemExit) as ex: log("mesh", f"the third mesh at the contact edge gave no answer ({type(ex).__name__}: {ex})"); return None
    finally: THREADS = had; edge_done(EDGE[2])
    log("mesh", f"beside the strip along the edge on {b}: {max(e['beside_MPa']):.1f} -> {max(v for v, _ in e['finer']):.1f} MPa with smaller elements everywhere else, {len(Z.used):,} mesh points, {time.time() - t0:.1f} s"); e["nodes"].append(len(Z.used)); return e
def body_edge(SU, fi, b, size, curv, split, tol, was, finer):
    """The look at the sharp contact edge a mating part that passes has its highest stress on, and what decides there: (kept for the next run, the new entries of its row in `parts` or None, None or (code, words) of what stays open).
    was: what the run before kept; it counts for the same place and the same nodes left out. Everything is read as for the Part (edge_res in full), and no finer mesh of the whole model follows: the stress beside the strip is compared between the finer edge mesh and the finest mesh of the whole model.
    When these differ it is mostly because the large elements of the latter carry the stress of the edge itself across the strip, so a third edge mesh is compared instead (edge_finer). finer: (element size, curvature) of that finest mesh."""
    r, looked, grew, o = fi["parts"][b], [], [], body_place(SU, fi, b)
    if was and o.items() <= was.items(): o = was; e = edges.again(was["edge"]) if was.get("edge") else None
    else:
        e = contact_edge(SU, fi, size, curv, split, looked, b, grew)
        if not looked: return None, None, ("failed", None)
        o["edge"] = edges.keep(e) if e else None; o["grew"] = grew[1] if grew else None
    if not e: return o, None, ("beside", o["grew"]) if o.get("grew") else None  # two meshes with small elements there agree: the stress is a real one
    Z, S = fi["_again"][0], fi["_pre"]["S"]; m = body_left(Z, SU, b); v = [edges.beside(Z, S, e, m, b, q) for q in (0.5, 1, 2)]; w = contract.first_top([x[0] for x in v[1]]); top, at, i = v[1][w]; vs = [max(x[0] for x in s) for s in v]
    names = [st["name"] for st in Z.stp]; change = lambda s: contract.case_change(dict(zip(names, e["beside_MPa"])), dict(zip(names, s)))[0]; e["beside_pct"] = change([x[0] for x in v[1]])
    if abs(e["beside_pct"]) >= tol and (e.get("finer") or edge_finer(SU, e, b, *finer, split)): e["beside_pct"] = change([x for x, _ in e["finer"]]); o["edge"] = edges.keep(e)
    if e.get("finer") and max(x for x, _ in e["finer"]) > top: w = contract.first_top([x for x, _ in e["finer"]]); top, at = e["finer"][w]; X = np.where(m[:, None], Z.X, np.inf); i = int(np.argmin(((X - at) ** 2).sum(1)))  # the higher of the two meshes counts
    if (c := edges.counted(e, max(top, vs[1]))): top, at, w = c["MPa"], np.array(c["xyz"]), c["step"]; X = np.where(m[:, None], Z.X, np.inf); i = int(np.argmin(((X - at) ** 2).sum(1))); vs = [max(x, top) for x in vs]
    vs[:2] = max(e.get("inner_MPa") or 0.0, top), max(vs[1], top); y_steps = [max(x[0], *(f[0] for f in e["finer"][k:k + 1])) if e.get("finer") else x[0] for k, x in enumerate(v[1])]
    if c: y_steps[w] = top
    if c and abs(c["change_pct"]) >= tol: return o, None, ("beside", edges.own_words(e, b, c))
    if abs(e["beside_pct"]) >= tol: return o, None, ("beside", edges.unseen_words(e, b, "beside"))
    y = strength.of(SU, dict(Z.mats)[b]); p = [*e["press_MPa"], edges.pressure(Z, e, len(Z.stp))[0]]
    j = edges.judge(e["growth_pct"], e["band_pct"], vs, r["required"], e["press_MPa"][-1], min(strength.of(SU, m_) for n_, m_ in Z.mats if n_ in e["bodies"] and m_.get("yield_MPa")), e["width"], y, p)
    res = {**{k: e[k] for k in ("name", "width", "growth_pct", "band_pct", "edge_MPa", "band_MPa", "nodes", "beside_pct")}, "stress_MPa": vs, **{k: j[k] for k in ("steady", "sf", "by", "why", "sf_stress", "pressure")}, "sentence": f"On {b}: {c['say'](j['sentence']) if c else j['sentence']}", **{k: edges.keep(e)[k] for k in ("press_MPa", "inner_MPa", "hardest", "beside_MPa", "finer") if e.get(k) is not None}}
    new = {"contact_edge": res, "stress_max_MPa": top, "sf": j["sf"], "pass": j["sf"] >= r["required"], "stress_all_MPa": r.get("stress_all_MPa", r["stress_max_MPa"]), "value_all": r.get("value_all", r["sf"]), "at": {"node": int(Z.used[i]), "xyz": [round(float(c), 3) + 0.0 for c in at], "step": names[w]}}
    if r.get("steps"): new["steps"] = {n: {**r["steps"][n], "stress_max_MPa": x, "sf": y / x if x > 0 else None} for n, x in zip(names, y_steps)}
    log("check", res["sentence"]); return o, new, None if j["steady"] else (j["open"], f"on {b}: {j['why']}")
def level(SU, tag, size, curv, split, Z=None):  # Z: the level as level_build left it, when the caller built it already
    defer_job = Z is None and SU.get("analysis") == "buckle" and FULL[0] and tag == "fine"  # mesh fine in parallel with coarse, but seed fine's buckle load scale from coarse so fine solves once instead of rescaling
    try:
        if Z is None: Z = level_build(SU, tag, size, curv, split, write_job=not defer_job)
        SU = getattr(Z, "SU", SU)  # with the points a balanced part hangs on (split.hold)
        if defer_job:
            while not BUCKLE_READY.wait(0.5): check_abort()
            check_abort()
            Z.bs = BUCKLE_OK.get("scale", BS); Z.tried = (Z.bs,)
            level_deck_job(SU, tag, Z)
        if FULL[0] and tag not in EDGE: draw_ahead(SU, tag, Z)
        if (big_ := len(Z.used) > 50000): oskit.trim_memory()  # the solver can use what the meshing took
        with stage(f"{tag}.solve"):
            if Z.AN == "buckle" and len(Z.sl) > 1 and not (FULL[0] and tag == "fine"): BUCKLE_OK["preload"] = prebuckle.first_factor(sys.modules[__name__], SU, tag, size, Z)
            r = level_solve(tag, size, Z, SU["mesh"].get("refine", 1.5))
        if Z.AN == "buckle": r = buckle_rescale(SU, tag, size, Z, r)
    finally:
        if tag == "coarse":
            COARSE_SOLVED.set()
            if SU.get("analysis") == "buckle": BUCKLE_READY.set()
    progress(tag, 0.95, "Reading the results", "results")
    with stage(f"{tag}.post"): out = level_post(SU, tag, Z, r)
    solvers.close(path("fea", tag))
    if FULL[0] and tag == "coarse" and PROG and Z.AN == "static": first_value(out)
    if FULL[0] and tag == "fine" and Z.AN == "static" and not Z.sh and out.get("stress_at") and out.get("_pre"): out["_flat"] = too_flat(Z, out["_pre"])  # also when the highest stress sits on a sharp corner or a support edge: a rounding with nearly as much stress can pass it on a finer mesh
    if big_: oskit.trim_memory()
    if tag == "fine" and FULL[0] and edges.wanted(SU): out["_again"] = Z, r
    elif tag == "fine" and FULL[0] and edges.blind(SU): out["_at"] = Z
    if getattr(Z, "kept", None): out["reused"] = True
    elif getattr(Z, "key", None): zones.keep(path("fea", tag), Z.key, Z.solver, Z.held)
    return out

PREVIEW_NODES = 7000  # the preview level's size: about 20k unknowns
def preview_start(ms, cmax, target, an=None):  # (element size mm, curvature points, what the next mesh needs to know about the ones before) of the preview level's first mesh. A size that was asked for (live.py's size_mm, RATCHET_PREVIEW_MM) is used as it is, with the setup's points. Else the last preview's size and points while its node count stays within 25% of the target, or of the count it was held at (two updates in a row are then compared on the same mesh settings); else one preview_step from there. Without a last preview: a first guess from the volume (a tet10 mesh has about 12 nodes per h^3 of solid) with the setup's points
    ask = WARM.get("size_mm") or os.environ.get("RATCHET_PREVIEW_MM")
    if ask: return float(ask), cmax, {}
    try: pv = preview_sizes().get(an or "static", {}); h0, n0 = float(pv["size_mm"]), int(pv["nodes"]); c0 = min(cmax, int(pv.get("curvature_pts", cmax)))
    except (OSError, ValueError, KeyError, TypeError): pv, h0, n0, c0 = {}, None, None, cmax
    if h0 and n0:
        was, held = pv.get("size_was"), pv.get("size_held"); was = was if isinstance(was, list) and len(was) == 3 else None
        if WARM.get("same") or 0.75 * target <= n0 <= 1.25 * target or (held and 0.75 * held <= n0 <= 1.25 * held): return max(ms, h0), c0, {k: v for k, v in (("size_was", was), ("size_held", held)) if v}
        h, c, hd = preview_step(ms, cmax, target, h0, c0, n0, was)
        return h, c, {"size_was": [h0, c0, n0], **({"size_held": hd} if hd else {})}
    try: vol = float(oskit.load(path("cad", "props.json"))["volume_mm3"])
    except (OSError, ValueError, KeyError, TypeError): return ms, cmax, {}
    return max(ms, round((12 * vol / target) ** (1 / 3), 3)), cmax, {}
def preview_build(SU, tag, h, cpv, split, fixed):  # (the level as built, its element size): large elements can fold over each other on a thin or curved face, and then gmsh gives no mesh at all; the full check gets through because its elements are smaller, so a live level takes the same way: up to four more tries, each a quarter smaller (fixed: the size was asked for, no other is tried)
    for k_ in range(5):
        try: return level_build(SU, tag, h, cpv, split), h
        except NoMesh as ex:
            if fixed or k_ == (2 if isinstance(ex, Crossing) else 4): raise
            h = round(0.75 * h, 3); QUAL.pop(tag, None); INV.pop(tag, None); log("mesh", f"[{tag}] trying again with elements of {h:g} mm")
def preview_sizes():  # {analysis: size_mm, nodes, curvature_pts, size_was, size_held of its last preview}: each analysis goes on from its own mesh, so a look at the frequencies does not change what the static run gives next
    try: pv = oskit.load(path("fea", "preview", "level.json")); old = pv.get("sizes")
    except (OSError, ValueError, AttributeError): return {}
    return {**(old if isinstance(old, dict) else {}), pv.get("analysis") or "static": {k: pv[k] for k in ("size_mm", "nodes", "curvature_pts", "size_was", "size_held") if k in pv}}
def preview_step(ms, cmax, target, h0, c0, n0, was):  # (size, curvature points, node count to hold at or None) of the next preview mesh, after one of n0 nodes at (h0, c0) that missed `target`; was: [size, points, nodes] of the mesh before it, or None. The stress peaks sit at holes and fillets, so the size goes first and the curvature points (mesh.curvature_pts at most, 6 a circle at least: a tet10 edge then spans 60 degrees) only when the size cannot do it. Too many nodes: a larger size by the node ratio, with the exponent the last two sizes showed at the same points (nodes ~ size^-p, p = 3 for a solid block, 2 for a plate; kept inside 1.5..3, and one step changes the size by at most a factor 2). Where the count does not follow the size (p < 0.5 with both counts over the target: holes, fillets or thin walls set it, so a larger size only costs accuracy) the size with fewer nodes stays and the points go down (nodes ~ points^1.5, at most halved a step); with the points at their floor that size is held. Too few nodes: the points go back up first, then the size goes down, never under mesh.size_mm (the preview is at most the coarse level)
    cmin = min(cmax, 6); p = None
    if was and was[1] == c0 and was[2] > 0 and abs(math.log(h0 / was[0])) > 0.02: p = math.log(was[2] / n0) / math.log(h0 / was[0])
    q = 3.0 if p is None else min(max(p, 1.5), 3.0)
    if n0 > target:
        if p is not None and p < 0.5 and min(n0, was[2]) > 1.25 * target:
            hk, nk = (h0, n0) if n0 <= was[2] else (was[0], was[2])
            return (hk, max(cmin, min(c0 - 1, int(round(c0 * max(0.5, (target / nk) ** (1 / 1.5)))))), None) if c0 > cmin else (hk, c0, nk)
        return round(h0 * min((n0 / target) ** (1 / q), 2.0), 3), c0, None
    if c0 < cmax: return h0, min(cmax, max(c0 + 1, int(round(c0 * min(2.0, (target / n0) ** (1 / 1.5)))))), None
    return max(ms, round(h0 * max((n0 / target) ** (1 / q), 0.5), 3)), c0, None
HOT = {}  # {level tag: more local sizing entries of that level's meshes} (level_regions; the refined level of a preview)
def near_peak(Z, pre):  # the rounded faces where the stress comes within a fifth of its peak: [(stress, row of the faces table, its highest place)], the highest first
    vm = von_mises(pre); vm = np.where(np.asarray(pre["excluded"], dtype=bool), 0.0, vm); out = []
    for f_ in rounded_rows():
        k = Z.row(np.fromiter(Z.fnb["PART"].get(f_["id"]) or (), int)) if f_.get("radius") else ()
        if len(k) and vm[k].max() >= 0.8 * vm.max(): out.append((float(vm[k].max()), f_, Z.X[k[np.argmax(vm[k])]]))
    return sorted(out, key=lambda x: -x[0])
def too_flat(Z, pre):  # those of them whose elements are too large to see their peak, for the full check: [{face, radius_mm, size_mm: the mean edge of the elements around the highest place}]. Two meshes that are both too coarse there can agree: a bracket changed by 3 % from one to the other and was 6 % low
    out, T = [], Z.bf[2]; ids = np.array([Z.fid.get(tuple(sorted(int(x) for x in t)), -1) for t in T]); P_ = Z.X[Z.row(T.ravel())].reshape(-1, 3, 3)
    for _, f_, a in near_peak(Z, pre):
        E = P_[ids == f_["id"]]; d = np.linalg.norm(E - a, axis=2).min(1) if len(E) else (); E = E[d <= max(f_["radius"] / 2, d.min())] if len(E) else E
        if len(E) and too_long(s := float(np.linalg.norm(E - np.roll(E, 1, axis=1), axis=2).mean()), f_["radius"]): out.append({"face": f_["id"], "radius_mm": f_["radius"], "size_mm": s, "at": [float(x) for x in a]})
    return out
def hot_peak(SU, Z, pv, ms, rf):  # boxes for the refined level on each rounded face where the preview's stress comes within a fifth of its peak, with the size the coarser mesh of the full check gets there (peak_face): [] when it gets none. Without them the refined level stayed 9 % under the check's stress at the hole of a strap and 17 % at a small fillet. A box of half a radius each way costs about the same number of nodes for any radius; the second one sits half way along the face, where a wide part is stressed most while the coarse preview puts the peak anywhere along it. Not the highest one alone: a bracket has almost the same stress at its hole and at its rounded inner edge, the coarse preview put the peak on the hole, and the value stayed 6 % low because the edge got no finer elements
    if grows_at(pv.get("stress_at")): return []
    out = []
    for _, f_, a in near_peak(Z, pv["_pre"]):
        if not peak_face(SU, {"stress_at": {"corner_deg": None, "faces": [f_["id"]], "xyz": a.tolist()}}, ms, rf, ms): continue
        r = f_["radius"]; at = [a]
        if f_.get("axis_dir"): d = np.asarray(f_["axis_dir"], dtype=float); s = float((np.asarray(f_["centroid"]) - a) @ d) * d / float(d @ d); at += [a + s] if np.linalg.norm(s) > r / 2 else []
        out += [({**{k: [float(x - r / 2), float(x + r / 2)] for k, x in zip("xyz", p)}, "thick": r, "face": f_["id"]}, min(r / 5, ms / rf)) for p in at if not any(q.get("thick") == r and all(abs(sum(q[k]) / 2 - x) < r / 4 for k, x in zip("xyz", p)) for q, _ in out)]
        if len(out) > 7: break  # four places are enough: many equal holes are stressed alike
    return out
def von_mises(pre): return np.max([viz.mises(s_) for s_ in (np.nan_to_num(np.asarray(x_, dtype=float)) for x_ in pre["S"])], axis=0)  # per node, of its worst step
def hot_field(Z, pre, hp, hmin, kc, budget, tau=0.1, ncell=60000, stiff=None):  # the local sizing of the refined level from the preview's stress, or None when no element asks for a smaller size. An element across which the von Mises stress (worst step; nodes inside criteria.exclude and the Mating Parts do not count) changes by more than `tau` of the peak gets the size that brings the change down to tau (the change across an element goes with its size), never under what the fine level would have there (hmin = its size; on a curved face the preview's element times kc, the preview's curvature points over the fine level's); stiff: the size each element needs for the movement (trust.finer), as a share of its own, never under a quarter, which holds on a thin wall that the fine level's size does not see; elements that ask for less than 20% smaller stay. tau rises in steps of 25% until the mesh asked for is at most `budget` nodes. The sizes go on a regular grid over the model (cell = the smallest size asked for, or larger so that about ncell cells cover the bounding box): a hot node sets the 8 corners of its cell, and from there the size grows by half the distance, so the mesh grades into the preview size
    c = Z.row(Z.conn.ravel()).reshape(Z.conn.shape); vm = von_mises(pre)
    ex = np.asarray(pre["excluded"], dtype=bool); peak = float(vm[~ex].max()) if (~ex).any() else 0.0
    if not peak > 0: return None
    e = np.maximum((np.where(ex, -np.inf, vm)[c].max(1) - np.where(ex, np.inf, vm)[c].min(1)) / peak, 1e-9)  # the floor: an element with no node that counts
    Pc = Z.X[c[:, :4]]; he = np.mean([np.linalg.norm(Pc[:, i] - Pc[:, j], axis=1) for i in range(4) for j in range(i + 1, 4)], axis=0); cen = Pc.mean(1); lo0, hi0 = Z.X.min(0), Z.X.max(0)
    def field(t):
        hw = np.minimum(he, np.maximum(np.minimum(hmin, he * kc) if kc else hmin, he * t / e))
        if stiff is not None: hw = np.minimum(hw, he * np.maximum(stiff, 0.25) * max(1, t / tau) ** 0.5)
        hot = hw < 0.8 * he
        if not hot.any(): return None
        d = d0 = float(hw[hot].min())
        for _ in range(3): d = max(d0, float(np.prod(hi0 - lo0 + 2 * d) / ncell) ** (1 / 3))
        lo = lo0 - d; n = np.ceil((hi0 + d - lo) / d).astype(int) + 1; G = np.full(n, float(hp)); hn = np.full(len(Z.used), np.inf); np.minimum.at(hn, c[hot].ravel(), np.repeat(hw[hot], c.shape[1]))
        k = np.flatnonzero(hn < hp); ijk = np.clip(np.floor((Z.X[k] - lo) / d).astype(int), 0, n - 2)
        for a in range(8): np.minimum.at(G, tuple((ijk + [(a >> b_) & 1 for b_ in range(3)]).T), hn[k])
        while True:
            G0 = G.copy()
            for ax in range(3):
                up, dn = [tuple(slice(*(s_ if i == ax else (None,))) for i in range(3)) for s_ in ((1, None), (None, -1))]
                G[up] = np.minimum(G[up], G[dn] + 0.5 * d); G[dn] = np.minimum(G[dn], G[up] + 0.5 * d)
            if np.array_equal(G, G0): break
        hc = G[tuple(np.clip(np.rint((cen - lo) / d).astype(int), 0, n - 1).T)]
        return G, lo, d, float(len(Z.used) / len(c) * (np.maximum(1.0, he / hc) ** 3).sum()), int(hot.sum())
    t = tau; f = field(t)
    for _ in range(12):
        if f is None or f[3] <= budget: break
        t *= 1.25; f = field(t)
    if f is None: return None
    G, lo, d, npred, nhot = f
    return {"entry": ({"grid": hashlib.sha1(G.tobytes()).hexdigest()[:16], "lo": [float(x_) for x_ in lo], "d": float(d), "v": G}, float(G.min())), "tau": t, "predicted_nodes": int(npred), "hot_elements": nhot, "size_min_mm": float(G.min())}


STIFF_TOL = 0.01  # the share of the energy the refined level may hold wrongly: its movement is then about 1% too small
BUCKLE_OK = {}  # the load scale a buckle level found in ccx's accurate range (buckle_rescale)
COARSE_SOLVED = threading.Event(); COARSE_SOLVED.set()  # cleared while a Full check solves both levels; set when the coarse one is solved or has failed: the fine one of a setup with contact waits for it (level_solve)
BUCKLE_READY = threading.Event()  # set by coarse once BUCKLE_OK is ready (or coarse ends), unblocking fine's job deck and solve


def buckle_rescale(SU, tag, size, Z, r):  # ccx 2.20 shifts its buckling eigensolver at 1, and factors far from 1 come back wrong. On
    # the jacket, the step load x 1e-3 gave ccx factors near 3.5e5, four identical mode shapes and bf 350, where the true lowest is 143 (load
    # scaled so ccx's factor was 1.4 or 5.0: both 142.8 with distinct shapes; at 15 already 2% off). So while the lowest positive factor ccx
    # printed is outside 1..8, the step load is rescaled to put it near 3 and ccx runs again (at most 4 times). viz.py reads the scale from
    # fea/<tag>/buckle_scale.json.
    # when every true factor at the scaled load is below 1, ccx drops them and returns factors stuck at its shift (0.996, 0.9997,
    # 1.001 on the jacket at x 264.6, where the true lowest was 0.51): that is an overshoot too, so the load drops 10x instead of 3x, and the
    # loop does not end on a factor parked at the shift
    # the levels run side by side; the first to land in range shares its load scale (BUCKLE_OK), and the other level's next
    # solve uses it: the two meshes' factors differ by a few %, so it lands in range too, where the 10x steps after an overshoot
    # (x4132, x413, x41) cost the fine level 3 extra full solves
    N_ = SU["buckle"]
    if getattr(Z, "solver", None) and Z.solver.ran == "external": jwrite(path("fea", tag, "buckle_scale.json"), {"scale": Z.bs}); return r  # it gives the lowest factors at any load scale
    for _ in range(4):
        raw = dat_table(tag, "B U C K L I N G", 1); pos = [v for v in raw if v > 0]
        shift = bool(pos) and Z.bs != BS and abs(min(pos) - 1.0) <= 0.02
        if (len(raw) < N_ or shift) and Z.bs != BS: nb = Z.bs / 10.0  # a rescale overshot: ccx drops factors below 1
        elif not pos or 1.0 <= min(pos) <= 8.0:
            if pos: BUCKLE_OK["scale"] = Z.bs
            break
        else: nb = min(pos) * Z.bs / 3.0
        ok_, tried_ = BUCKLE_OK.get("scale"), getattr(Z, "tried", (BS,))
        Z.bs = ok_ if ok_ and ok_ not in tried_ else nb; Z.tried = (*tried_, Z.bs)
        log("fea", f"[{tag}] buckling factors came back outside the eigensolver's accurate range; solving again with the step load x {Z.bs:.4g} (factors are scaled back to the real load)")
        level_deck_job(SU, tag, Z); r = level_solve(tag, size, Z, SU["mesh"].get("refine", 1.5))
    else:
        raw = dat_table(tag, "B U C K L I N G", 1); pos = [v for v in raw if v > 0]
        if pos and not (1.0 <= min(pos) <= 8.0 and abs(min(pos) - 1.0) > 0.02): log("fea", f"[{tag}] WARNING: after 4 rescales ccx's lowest factor is still {min(pos):.4g} at the load x {Z.bs:.4g}, outside its accurate range: treat this level's buckling factors as unreliable")
    jwrite(path("fea", tag, "buckle_scale.json"), {"scale": Z.bs})
    return r

def level_numbers(SU, r, y, extra):  # what level.json of a preview or a coarse run keeps of a level's numbers; extra: the key that only this run writes; y: the yield stress
    st = r.get("stress")
    return {**{k: r[k] for k in ("solver", "mesher", "nodes", "elements", "loads", "probes", "probe_at", "load_cases", "steps", "stress", "strength", "parts", "temperature", "history", "nonlinear", "stress_steps", "stress_all", "excluded_zones", "connections", "bolts_held", "bolt_seats", "clamped", "reactions", "equilibrium", "equilibrium_note", "tie_warnings", "plausibility", "rigid_modes", "assembly", *vibration.RESULTS, extra) if k in r}, **nonlinear.level_result(SU, r),
            "sf": r.get("yield_MPa", y) / st if y and st else None, "mass_kg": r.get("mass_kg", oskit.load(path("cad", "props.json")).get("mass_kg"))}

def judge(kind, tag, SU, size, pre, raw=None):  # the fatigue or the fdm check of a solved level
    mod = __import__(kind)
    try: return mod.run(P, tag, SU, size, preloaded=pre, raw_out=raw)
    except Exception as ex_: die(2, kind, no_check("printed layers" if kind == "fdm" else kind, ex_), f"{kind} failed: {ex_}")

def main():
    mode = sys.argv[2] if len(sys.argv) > 2 else "full"
    if mode == "gmshworker": return gmsh_worker()  # a mesh worker of another engine run (mesh_workers)
    if mode == "shape":  # one STEP file of the part folder (a mating part) drawn alone: shape <step> <output .json>, both inside the folder; no setup, queue or solve
        save_drawing(path(sys.argv[4]), *draw_cad(path(sys.argv[3]))); g = load([], step=path(sys.argv[3]), ids=False); b = g.model.getBoundingBox(-1, -1); v = sum(g.model.occ.getMass(*t) for t in g.model.getEntities(3)); g.finalize()
        jwrite(path(os.path.splitext(sys.argv[4])[0] + ".size"), {"volume_mm3": v, "bbox": [b[:3], b[3:]]}); return  # for the element size and the estimate
    if mode == "check":  # setup JSON on stdin -> OK (exit 0) or ERROR: lines (exit 5); no CAD, mesh, queue or log.jsonl
        try: SU = json.load(sys.stdin)
        except ValueError as ex: die(5, "setup", f"not valid JSON ({ex})")
        if not isinstance(SU, dict): die(5, "setup", "setup must be a JSON object")
        exprs(SU); validate(SU); print("OK"); return
    if mode not in ("full", "faces", "coarse", "mesh", "preview"): die(5, "setup", f"unknown mode {mode!r}: use faces, coarse, mesh, preview, check or nothing")
    if not WARM: import atexit; atexit.register(write_times, mode)  # live.py calls write_times itself: its process does not end with the run
    faces = mode == "faces"
    sp = path("setup.json")
    if faces:  # setup is optional here (CAD Review runs before Setup); only the density matters
        try: S0 = json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else {}; split = S0.get("mesh", {}).get("split_planes", []); rho = S0.get("material", {}).get("density_t_mm3") or brief_rho(P)
        except (ValueError, AttributeError): die(5, "setup", "The setup of this part is damaged. Go back one step in the history, or ask your AI to write it again.", "setup.json is not valid JSON")
        cad(rho)()
        with stage("faces_json"): faces_json([])
        return solids_said(S0, survey=True)  # the CAD faces as inspect_part numbers them; a split only changes the mesh (pieces map back, viz.cad_ids)
    try: ran_ = open(sp, "rb").read(); SU = json.loads(ran_.decode("utf-8"))
    except FileNotFoundError: die(5, "setup", "The part has no setup yet. Add a load and a support.", "setup.json missing")
    except ValueError as ex: die(5, "setup", "The setup of this part is damaged. Go back one step in the history, or ask your AI to write it again.", f"invalid setup.json: not valid JSON ({ex})")
    if mode == "mesh": MESH_ONLY[0] = True; SU = {k: v for k, v in SU.items() if k in ("material", "mesh", "mating_parts", "part_solid", "shell", "regions")}; SU["analysis"] = "static"; SU.setdefault("bcs", []); SU.setdefault("loads", [])  # the mesh depends on the model, mesh settings, mating parts and a shell: nothing else (modal/buckle keys are not needed to mesh)
    exprs(SU); split_.RAN = json.loads(ran_.decode("utf-8")), json.loads(json.dumps(SU)); validate(SU)
    if not any(os.path.exists(path("cad", n)) for n in ("part.py", "part.step")): die(5, "cad", "The part has no shape yet. Bring in a CAD file, or build one.", "cad/part.py missing")
    mh = SU["mesh"]; ms, rf, cp = mh["size_mm"], mh.get("refine", 1.5), mh.get("curvature_pts", 0); split = mh.get("split_planes", [])
    log("setup", f"read {os.path.basename(os.path.abspath(P))}")
    if 0 < cp < 16: log("setup", f"WARNING: mesh.curvature_pts {cp}: Gmsh puts at least 16 segments on every circle for curvature_pts 1..16, so circles in bodies small enough to be governed by that get the same mesh on coarse and fine (no convergence check there); use 0 (size_mm and mesh.local govern) or >= 16")
    with stage("queue"): lock = queue()  # noqa: F841 - held for the rest of the run
    if mode == "full":  # pictures of an earlier run must not come back with this one (the report lists what pics.py writes now); cleared only once the queue is ours, so a job cancelled while queued leaves the last result whole
        shutil.rmtree(path("pics"), ignore_errors=True)  # jobs.set_aside() holds the last finished result with its pictures and puts it back when this run gives none
    if mode != "mesh" and (SU.get("shell") or any(zones.entry(x)[1] for c_ in (SU, *(SU.get("mating_parts") or [])) for x in (c_.get("criteria") or {}).get("exclude") or [])):
        threading.Thread(target=lambda: importlib.import_module("scipy.spatial"), daemon=True).start()  # distances over a whole body (zones.dist) and the nodes of a skin (viz.shell_blocks): loaded while the mesher works. Nothing else in a check needs scipy, whose import takes longer than the mesh
    with stage("mesh_workers_spawn"): mesh_workers(lock, 2 if mode == "full" else 1)  # a full check meshes its two levels at once; the other modes build one mesh at a time
    fin = cad(SU["material"].get("density_t_mm3") or brief_rho(P))
    sync_faces(SU); SU = follow(SU)
    if mode == "full": assembly.beside(P, SU)
    fin = solids_ready(SU, fin, mode)
    if mode not in ("mesh", "preview"): bonds_ready(SU)
    if mode != "mesh" and (no_ := zones.resolve(P, SU)): die(5, "setup", no_)  # "auto" distances in mm
    if mode == "mesh":  # Build mesh: the coarse-size mesh of the model, drawn (viz/mesh.json, its own view: it never replaces the Quick look drawing) and counted (fea/mesh/mesh.json), nothing solved; a later solve reuses it (meshbody)
        Z = level_build(SU, "mesh", ms, curv_pts(cp), split)
        cc_ = Z.conn.copy()
        if not Z.sh: cc_[:, [8, 9]] = cc_[:, [9, 8]]
        br_ = [(nm, e0 + 1, e1) for nm, (e0, e1) in Z.bel.items()] if len(Z.brow) > 1 else []
        run_viz("mesh", preloaded={"mesh": (Z.used, Z.X, cc_, br_), "setup": SU}); fin(); mq = mesh_quality("mesh", ms); inv_ = INV.get("mesh") or [0, 0]
        jwrite(path("fea", "mesh", "mesh.json"), {"elements": int(len(Z.conn)), "nodes": int(len(Z.used)), "size_mm": ms, "mesh_quality": mq, "inverted": int(inv_[0]), **mesher_info("mesh"), "mesh": json.loads(json.dumps(mh, default=str))})
        log("mesh", f"built: {len(Z.conn)} elements, {len(Z.used)} nodes (nothing solved)"); return
    if mode == "preview":  # the live update's first answer: one level of about PREVIEW_NODES nodes under its own tag (fea/preview, viz/preview.json), so the files of the last full run stay; no convergence, results.json or report
        fin(); tgt = int(WARM.get("nodes") or os.environ.get("RATCHET_PREVIEW_NODES") or PREVIEW_NODES); cmax = curv_pts(cp); an_ = SU.get("analysis", "static"); hp, cpv, hist = preview_start(ms, cmax, tgt, an_); sizes = {k: v for k, v in preview_sizes().items() if k != an_}
        try: os.remove(path("fea", "refined", "level.json"))  # the refined level of an earlier update is not this geometry's
        except OSError: pass
        fixed = bool(WARM.get("same") or WARM.get("size_mm") or os.environ.get("RATCHET_PREVIEW_MM"))
        for k_ in range(3):  # a mesh that misses the target by more than a factor 2 (a first guess, a large geometry change) is not solved: up to two more meshes at the settings its node count asks for
            Z, h_ = preview_build(SU, "preview", hp, cpv, split, fixed); n_, held = len(Z.used), hist.get("size_held")
            if h_ != hp:  # larger elements do not mesh, so the count this size gives is the one to hold
                hp = h_
                if n_ >= 0.5 * tgt: hist["size_held"] = n_; break
            if k_ == 2 or fixed or 0.5 * tgt <= n_ <= 2 * tgt or (held and 0.75 * held <= n_ <= 1.25 * held): break
            h2, c2, hd = preview_step(ms, cmax, tgt, hp, cpv, n_, hist.get("size_was"))
            if (h2, c2) == (hp, cpv):
                if hd: hist["size_held"] = hd
                break
            hist = {"size_was": [hp, cpv, n_], **({"size_held": hd} if hd else {})}; hp, cpv = h2, c2; QUAL.pop("preview", None); INV.pop("preview", None)
        pv = level(SU, "preview", hp, cpv, split, Z); y = strength.of(SU, SU["material"])
        eng_ = [None]
        def numbers(r_, Z_=None, **more):
            lv_ = level_numbers(SU, r_, y, "buckle"); lv_.update(size_mm=hp, curvature_pts=cpv, **more)
            if r_.get("bonds") and (pl_ := assembly.pulled(r_["bonds"], SU, lambda: assembly.shown(P, SU))): lv_["pulled"] = pl_  # from the stresses at hand, as in the check
            if an_ == "static" and r_.get("_pre") and not Z.sh and not nonlinear.large(SU):
                Zt = Z_ or Z; c_, bs_ = Zt.row(Zt.conn.ravel()).reshape(Zt.conn.shape)[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]], list(Zt.bel.values()) if len(Zt.brow) > 1 else None
                if not any(strength.fibre(m_) for _, m_ in Z.mats): lv_["spread_pct"] = trust.spread(r_["_pre"]["xyz"], c_, r_["_pre"]["S"], r_["_pre"]["U"], np.asarray(r_["_pre"]["excluded"], bool), bs_); lv_["too_coarse"] = (lv_["spread_pct"] or 0) > trust.TOO_COARSE  # it reads the stress from the strain of an isotropic part
                eng_[0] = trust.energy_error(r_["_pre"]["xyz"], c_, r_["_pre"]["U"], float(SU["material"].get("nu", 0.3)), bs_); lv_["stiff_pct"] = None if eng_[0] is None else round(float(100 * eng_[0].sum()), 2); lv_["too_stiff"] = (lv_["stiff_pct"] or 0) > trust.TOO_STIFF["refined" if more.get("refined") else "live"]
            if SU.get("fatigue") and r_.get("_pre"): lv_["fatigue"] = judge("fatigue", "refined" if more.get("refined") else "preview", SU, hp, r_["_pre"], r_["_pre"])  # the live surface takes the values per node from there
            return lv_
        lv = numbers(pv, analysis=an_, sizes=sizes, **hist)
        jwrite(path("fea", "preview", "level.json"), lv)
        if WARM.get("on_level"): WARM["on_level"](lv)  # the numbers are out before the drawing (viz/preview.json) is written
        said = f"preview at {hp:g} mm, {lv['nodes']} nodes: " + " ".join(f"{k}={v:.5g}" for k, v in pv["probes"].items()) + (f" SF {lv['sf']:.3f}" if lv["sf"] else "")
        rq = WARM.get("refine")
        if callable(rq): rq = rq()  # asked now, after the first numbers: live.py drops the refinement when a newer value already waits
        rq = rq or os.environ.get("RATCHET_PREVIEW_REFINE")
        if rq and not Z.sh and pv.get("_pre"):  # asked for: the same model once more with smaller elements where the preview's stress changes fast (hot_field), under its own tag (fea/refined, viz/refined.json); its numbers leave as a second answer. rq: the node budget (1 or true = 3 times the preview's target), at least 1.5 times the preview's own count
            hk = hot_peak(SU, Z, pv, ms, rf)  # the rounding that holds the peak gets its size from hk, so the rest of the field needs fewer nodes: 14,200 became 8,600 on an angle and 3.8 s became 2.4, with the same stress there
            with stage("refined.field"): hf = hot_field(Z, pv["_pre"], hp, ms / rf, cpv / curv_pts(cp, rf) if cpv else 0, stiff=trust.finer(eng_[0], STIFF_TOL), budget=int(2.2 * len(Z.used)) if hk else max(int(float(rq)) if float(rq) > 1 else 3 * tgt, int(1.5 * len(Z.used))))
            if hf is None and not hk: log("check", "refined: no element of the preview asks for a smaller size, so the preview stands")
            else:
                join_viz(); HOT["refined"] = ([hf["entry"]] if hf else []) + hk; Zr, hr = preview_build(SU, "refined", hp, cpv, split, False); rv = level(SU, "refined", hr, cpv, split, Zr)
                lr = numbers(rv, Zr, refined=True, size_min_mm=round(min(([hf["size_min_mm"]] if hf else []) + [x[1] for x in hk]), 3), **({"tau": round(hf["tau"], 4), "predicted_nodes": hf["predicted_nodes"], "hot_elements": hf["hot_elements"]} if hf else {}))
                if an_ == "static" and rv.get("_pre") and not grows_at(rv.get("stress_at")): lr["peak_on"] = {"of": apart_from_mesh(SU), "at": [b_ for b_, _ in hot_peak(SU, Zr, rv, ms, rf)]}  # for the full check of the same setup (known_peak)
                jwrite(path("fea", "refined", "level.json"), lr)
                if WARM.get("on_level"): WARM["on_level"](lr)
                said += f"; refined down to {lr['size_min_mm']:g} mm, {lr['nodes']} nodes: " + " ".join(f"{k}={v:.5g}" for k, v in rv["probes"].items()) + (f" SF {lr['sf']:.3f}" if lr["sf"] else "")
        join_viz()
        if WARM.get("beside"): assembly.beside(P, SU)  # the answer is out: what a check of this geometry asks about its solids is measured now
        log("check", said); return
    if mode == "coarse":  # screening run for optimizers: coarse level only, no convergence, no results.json or report
        co = level(SU, "coarse", ms, curv_pts(cp), split); join_viz(); fin(); y = strength.of(SU, SU["material"])
        lv = level_numbers(SU, co, y, "stress_at")
        for k_ in ("fatigue", "fdm"):
            if SU.get(k_): lv[k_] = judge(k_, "coarse", SU, ms, co.get("_pre"))
        jwrite(path("fea", "coarse", "level.json"), lv)
        log("check", "coarse only: " + " ".join(f"{k}={v:.5g}" for k, v in co["probes"].items()) + (f" SF {lv['sf']:.3f}" if lv["sf"] else ""))
        if sys.argv[3:4] and sys.argv[3].startswith("start="):  # topo.py's coarse start: the same model with elements this many times larger, not solved here (mesh/part-start.inp, fea/start/job.inp)
            k_ = float(sys.argv[3][6:]); TRYING[0] = True
            try: level_build(SU, "start", k_ * ms, curv_pts(cp, 1 / k_), split)
            except (SystemExit, Exception) as ex_: drop(path("fea", "start")); log("mesh", f"no mesh with elements {k_:g} times larger" + ("" if isinstance(ex_, SystemExit) else f": {ex_}"))
        return
    global THREADS; THREADS = max(1, CPU // 2); FULL[0] = True  # both levels at once when RAM allows (a 1/4-3/4 split was no faster per fine iteration)
    owe = os.environ.get("RATCHET_PICS") == "later"; pp = None  # a check from the page or over MCP (jobs.py): its pictures are drawn when somebody asks for one (picwait.py). Else pics.py starts now and waits for a word on its stdin (it needs viz/fine.json), so its start costs the run nothing; it ends by itself when this process does
    try: pp = None if owe else subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pics.py"), P, "fine", "--wait"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    except OSError as e_: log("pics", f"pics.py failed to start: {e_}")
    looked_, grew_, unseen_ = [], [], None  # where the check has looked closer at a sharp contact edge, and why it could not in the last pass (edges.UNSEEN)
    auto, passes, stop, prev_p, first, ms0, peak_, need_, late_, edge_, wall_, both_ = [], [], None, None, True, ms, None, None, None, None, None, None  # peak_: the size of its own the peak's face got for this pass (peak_face)
    npass_max = 1 + mh.get("auto_passes", 2)  # Full check: while the result is not converged the engine refines the whole mesh by itself (size_mm / refine each pass), up to auto_passes more passes, until the node limit, or until it sees that refining cannot prove the value
    sh_ = apart_from_mesh(SU)  # the setup apart from the mesh, and the geometry: a previous run with another setup, or of another shape (the part rebuilt by optimize_topology), is no mesh check
    pr_ = prev_result()  # only a run of the same setup apart from mesh counts as a mesh check (a load or material change moves the stress on its own)
    crx0_ = SU.get("criteria") or {}
    sk_ = "verdict" if crx0_.get("exclude") or crx0_.get("stress_probe") and strength.ruled(SU["material"]) else crx0_.get("stress_probe")  # the key of the stress probe in the change table
    hs_, was_ = zones.start(P, SU, step_key(), FINER or REREAD) if SU.get("analysis", "static") in KEEPS else (None, None); p0_, up, full = 1, 0, None  # up: 1 when the first pass went one mesh coarser than the setup asks for (Later); full: the end of its finer mesh, when that did not fit into the memory
    if was_ and was_.get("up") and npass_max == 1: was_ = zones.REUSE[0] = None  # auto_passes is 0 now: the two meshes the setup names, not those of that run
    if was_:  # only the judging part of the setup changed: begin at the mesh the last run ended on, whose stresses are there; it refines on from it when the new verdict is not converged
        p0_, ms, auto, passes = was_["n"], was_["size_mm"], was_["auto"], was_["passes"][:-1]; mh["size_mm"] = was_.get("given_mm") or was_["passes"][0]["coarse_mm"]; up = was_.get("up", 0); npass_max = max(npass_max, p0_); CONTACT_T.update({int(n_): s_ for n_, s_ in was_.get("contact_s", {}).items()}); SPENT[0] = was_.get("spent", 0.0); looked_ += was_.get("looked") or []
        if auto: mh.setdefault("local", []).extend(auto)
        log("mesh", "one finer mesh was asked for: the check goes on from the meshes of the last run" if FINER else "nothing that the solver works with changed since the last run: the check goes on from its meshes")
    elif seen_ := known_peak(SU, ms, rf):
        mh.setdefault("local", []).extend(seen_); auto.extend(seen_); log("mesh", f"the live view saw the highest stress on face {', '.join(str(i) for i in dict.fromkeys(i for e_ in seen_ for i in e_['faces']))}: finer elements there from the first mesh on")
    def fresh():  # both levels start again from nothing
        LEVEL_FRAC.clear(); QUAL.clear(); INV.clear(); NODES.clear()
        for e_ in MESHED.values(): e_.clear()
    def leave_out(e):  # the band along a proven contact edge is left out from here on, as an entry of criteria.exclude in memory
        nonlocal edge_, sk_
        edge_, sk_ = edges.again(edges.keep(e)), "verdict"; SU["criteria"] = {**SU["criteria"], "exclude": [*(SU["criteria"].get("exclude") or []), edges.region(e)]}
    if was_ and was_.get("edge") and edges.wanted(SU): leave_out(was_["edge"])
    free_up(solve_need((prev_fine() or (0, 0))[1]))  # the last finished check says how large the first mesh is about
    btw_ = []  # what the coarse mesh of the first pass saw between the result times (nonlinear.between): a later pass takes its coarser level from the pass before
    for npass in range(p0_, npass_max + 1):
        PASS[:] = [npass, npass_max, ms / rf, [i for e_ in peak_ for i in e_["faces"]] if npass > p0_ and peak_ else []]
        log("mesh", f"pass {npass} of {npass_max} starts at element size {ms / rf:.3g} mm", ev="pass-start", n=npass, of=npass_max, mesh_mm=ms / rf, faces=PASS[3], at=time.time())  # the console reads these two events: which pass is running, how long each finished pass took
        kept_, down, have = None, False, {}  # have: the levels of this pass that are solved already
        if npass > p0_:  # a finer pass: its coarser level is the finer one of the last pass
            LEVEL_FRAC.clear(); kept_ = set_by(); down = (not peak_ or peak_ is wall_ and npass != both_ or peak_[0]["auto"] == "bolt") and hand_down(fi, kept_); [e_.clear() for t_, e_ in MESHED.items() if t_ == "fine" or not down]
            if not down: fresh()
            else: have = {"coarse": fi}
        THREADS = CPU if down else max(1, CPU // 2)  # one level alone has every core
        nrnd, boxed = 2 if npass == 1 and not was_ or FINER and npass == p0_ else 1, False  # the contact box round (above) only in the first pass, or when the user asks for the mesh that pass left out
        for rnd in range(nrnd):  # round 2 runs only when the probes did not converge and a contact patch is under-resolved: the engine adds a mesh.local box there itself (contact_boxes) and solves both levels again. One round only: on the knee a third round (a second, finer box) cost 2x and moved no probe, and the patch ratio of a line contact stays under 0.5 on every mesh, so it cannot say when to stop
            if SU.get("analysis") == "buckle" and not down: BUCKLE_READY.clear()
            with stage("levels_wall"), ThreadPoolExecutor(2) as ex_:
                for k_ in range(7):  # up to four more tries when gmsh gives up on the shape (NoMesh), each a quarter smaller on both levels
                    if rnd and not k_: have = {}
                    if not have: COARSE_SOLVED.clear()
                    if have or SU.get("analysis") == "buckle": FINE_ASKED.set()  # one level only, or the fine one waits for the result of the coarse one
                    else: FINE_ASKED.clear()
                    fu = {t: ex_.submit(one_level, SU, t, s, c, split) for t, s, c in (("coarse", ms, curv_pts(cp, rf ** (npass - 1 - up))), ("fine", ms / rf, curv_pts(cp, rf ** (npass - up)))) if t not in have}  # every size follows the pass: the elements, those of mesh.local (level_regions) and those of a curve
                    if first and not (rnd or k_):  # once a run: the shape's own files are cleared away by it
                        try: fin()
                        except BaseException as ex: stop_now(ex)
                    bad = next((f.exception() for f in as_completed(fu.values()) if f.exception() is not None), None)
                    if one_coarser(SU, bad):
                        wait(fu.values()); lost = fu["coarse"].exception()
                        if isinstance(bad, NoRoom) and not lost: full = bad; log("mesh", "the finer mesh does not fit into the memory: the coarser one becomes the finer of the two, and one coarser still is solved beside it")
                        bad = lost or Later(2)
                    if bad is None: break
                    if kept_ is not None: break  # the finished pass before it stands
                    if isinstance(bad, Later):  # one mesh coarser: only that one is left to solve
                        co, up, ms, PATIENT[0] = fu["coarse"].result(), 1, ms * rf, True; LEVEL_FRAC.clear(); k2_ = set_by(); have = {"fine": co} if hand_down(co, k2_, "coarse", "fine") else {}; drop(path("fea", "last-pass"))
                        if not have: fresh()
                        MESHED["coarse"].clear(); THREADS = CPU if have else THREADS; PASS[2] = ms / rf; log("mesh", f"pass {npass} of {npass_max} goes on with elements of {ms:.3g} and {ms / rf:.3g} mm"); continue
                    if have and (isinstance(bad, NoMesh) or getattr(bad, "code", None) == 5):  # no coarser mesh of this shape, or its elements are too large for a circle or box the given mesh took (areas.words): the two meshes the setup asks for, however long they take
                        have, up, ms = {}, 0, ms / rf; ABORT.clear(); fresh(); THREADS = max(1, CPU // 2); PASS[2] = ms / rf; log("mesh", "no coarser mesh could be made, so the finer one is solved after all"); continue
                    if not isinstance(bad, NoMesh) or k_ >= (2 if isinstance(bad, Crossing) else 4): stop_now(bad)  # the first level to fail (node cap, OOM, ccx error, bad setup) ends the whole run at once: no next level, queue freed
                    abort(); wait(fu.values()); ABORT.clear(); fresh(); BUCKLE_READY.clear()
                    ms = mh["size_mm"] = round(0.75 * ms, 3); PASS[2] = ms / rf; log("mesh", f"trying again with elements of {ms:g} and {ms / rf:.3g} mm")
                if bad is not None: abort(); end_mesh(); wait(fu.values()); ABORT.clear(); break
                L = {t: have.get(t) or fu[t].result() for t in ("coarse", "fine")}
            co, fi = L["coarse"], L["fine"]; btw_ = btw_ or co.get("between") or fi.get("between")
            sep = fi.get("load_cases") == "separate"
            if sep: co["probe_at"] = fi["probe_at"]; co["probes"] = {n: co["steps"][s_][n] for n, s_ in fi["probe_at"].items()}  # both levels show the same case
            cv = SU.get("convergence", {}); tolc = cv.get("tol_pct", 2)
            # with criteria.exclude the criteria stress probe is judged by the verdict stress (levels.<tag>.stress, excluded regions left out), key "verdict":
            # its raw peak includes the excluded singularity, which never converges and is not what the SF uses
            rgm_ = fi.get("rigid_modes") or []; mode_ = lambda n: (SU.get("probes") or {}).get(n, {}).get("mode") or (int(n[1:]) if re.fullmatch(r"f\d+", n) else 0)  # a rigid-body mode has no frequency to converge: the first vibration mode is judged in its place
            crx_ = SU.get("criteria") or {}; jk_ = lambda n: f"f{rgm_[-1] + 1}" if rgm_ and mode_(n) in rgm_ else "verdict" if (crx_.get("exclude") or strength.ruled(SU["material"])) and n == crx_.get("stress_probe") and "stress" in fi and "stress" in co else n
            any_ = lambda n: sep and (n == "verdict" or "step" not in SU["probes"][n])  # compared in every load case
            by_ = lambda lv, n: lv["stress_steps"] if n == "verdict" else {s_: v_[n] for s_, v_ in lv["steps"].items()}
            judged_pe = lambda n: n == "plastic_strain" and "plastic_strain_limit" in (fi.get("nonlinear") or {})  # the change that nonlinear.change adds for the plastic strain that is judged
            pv_ = lambda lv, n: by_(lv, n)[at[n]] if n in at else lv["stress"] if n == "verdict" else ((lv.get("buckle") or {}).get("factor") or 0.0) if n == "lowest_bf" else lv["nonlinear"]["plastic_strain_max"] if judged_pe(n) else lv["probes"][n]  # lowest_bf: a buckle run's lowest positive factor, not a probe
            at = {}  # the load case each change was found in
            near_ = [f"f{r_['mode']}" for r_ in contract.keep_away(crx_["keep_away"], {int(k[1:]): v for k, v in fi["probes"].items() if re.fullmatch(r"f\d+", k) and k in co["probes"]}, rgm_)["rows"] if r_["mode"]] if SU.get("analysis") == "modal" and crx_.get("keep_away") else []  # the frequency a yes or no rests on is checked on both meshes, not only the lowest one
            if SU.get("analysis") == "buckle":  # judged on the lowest positive factor of each level (the mode the part buckles in); index-matched bf probes compare different modes (coarse bf3 with fine bf2)
                lf_, lc_ = fi.get("buckle"), co.get("buckle"); ch = {"lowest_bf": 100 * (lf_["factor"] / lc_["factor"] - 1) if lf_ and lc_ else 0.0 if not lf_ and not lc_ else float("inf")}
            else: ch = {k: (100 * (pv_(fi, k) / pv_(co, k) - 1) if pv_(co, k) else 0.0 if not pv_(fi, k) else float("inf")) for k in dict.fromkeys(jk_(n) for n in [*cv.get("probes", []), *near_, *([] if fi.get("history") else [c_["probe"] for c_ in SU.get("checks", []) if "max" in c_])])}  # what a limit is held against is compared as well; in a timed run the last moment may pass through zero, so there step_warning looks at the whole course
            for k in list(ch):
                if any_(k): ch[k], at[k] = contract.case_change(by_(co, k), by_(fi, k))
            if SU.get("analysis") in thermal.ANALYSES: ch.update(thermal.change(SU, co, fi, ch)); fi["plausibility"] += [f_ for f_ in thermal.step_warning(SU, co, fi) if f_["code"] not in [x_["code"] for x_ in fi["plausibility"]]]
            ch.update(nonlinear.change(SU, co, fi, ch))
            if SU.get("analysis") == "transient": fi["plausibility"] += [f_ for f_ in nonlinear.step_warning(SU, co, fi) if f_["code"] not in [x_["code"] for x_ in fi["plausibility"]]]
            conv = all(abs(c) < tolc for c in ch.values())
            pt_, scale_ = fi.get("contact_patches", []), rf * mh["size_mm"] / ms  # level_regions scales a size of mesh.local by the size of its mesh
            open_ = [] if conv or mh.get("auto_refine", True) is False else contact_boxes([p for p in pt_ if not any(l_.get("auto") == p["name"] for l_ in mh.get("local") or [])], scale_)  # not seen well enough, and not made finer yet
            two_ = box_points(pt_, open_, co, fi, rf, scale_); open_late, cap_ = too_late(*two_) if open_ else None, int(os.environ.get("MAX_NODES") or 0)
            open_big = bool(open_) and (bool(cap_) and two_[1] > cap_ or bool(mem_total()) and (solve_memory(USED_MEM.get((fi.get("solver") or {}).get("ran") or "calculix"), two_[1]) or solvers.ccx_bytes(two_[1])) > 0.9 * mem_total())
            add = [] if rnd == nrnd - 1 or open_big or open_late and not FINER else open_
            if not add: break
            boxed = PATIENT[0] = True
            join_viz()  # round 2 writes the same viz files
            mh.setdefault("local", []).extend(add); auto += add
            log("mesh", "coarse->fine " + " ".join(f"{n} {c:+.2f}%" for n, c in ch.items()) + " Unconverged, and the mesh does not resolve the contact patch of " + ", ".join(f"{p['name']} (ratio {p['ratio']:.2f}, step {p['step']})" for p in fi["contact_patches"] if p["ratio"] < 0.5) + f": solving again with the mesh refined there. To skip this first pass next time, add to mesh.local: {json.dumps(add)}")
        if bad is not None:  # a finer pass is a check of the result before it: without it that result stands, not proven
            if not isinstance(bad, SystemExit): log("mesh", "".join(traceback.format_exception(type(bad), bad, bad.__traceback__)).strip())
            join_viz(); put_back(kept_); npass -= 1
            for e_ in peak_ or []: auto.remove(e_); mh["local"].remove(e_)
            stop = pass_failed(bad, npass, ms / rf); ms = passes[-1]["fine_mm"] * rf; NODES.update(coarse=co["nodes"], fine=fi["nodes"])
            log("mesh", f"pass {npass} of {npass_max} is the result: {stop[1]}", ev="pass", n=npass, of=npass_max, fine_mm=ms / rf, converged=False, stop=stop[0]); break
        if kept_: drop(path("fea", "last-pass"))
        ms_ = mesh_sens(ms / rf, fi.get("stress"), (fi.get("probes") or {}).get("u_max"), pr_ if pr_ and pr_.get("setup") == sh_ else None)  # no stress (modal, buckle, no criteria): nothing to compare
        if ms_: conv = False; log("mesh", ms_)  # not converged: the coarse-to-fine change can agree while two runs of the same fine size disagree
        first = False
        flat_ = [q for q in fi.get("_flat") or [] if not any(q["face"] in (l_.get("faces") or []) for l_ in mh.get("local") or [] if l_.get("auto") != "peak")] if conv and npass_max > 1 and mh.get("auto_refine", True) is not False and not CONTACT_T else []  # two meshes agree, but neither can see the peak on these rounded faces: not settled yet
        if flat_: conv = False
        wk_ = max(ch, key=lambda k: abs(ch[k])) if ch else None
        this_ = {"pass": npass, "coarse_mm": ms / rf if down and peak_ else ms, "fine_mm": ms / rf, "coarse_nodes": co["nodes"], "fine_nodes": fi["nodes"], "change_pct": ch, **({"change_at": at} if at else {}), **({"stress_MPa": [co.get("stress"), fi["stress"]]} if fi.get("stress") else {}), "converged": conv, **({"local_mm": min(e_["size_mm"] for e_ in peak_) * ms / mh["size_mm"] / rf, "local_faces": list(dict.fromkeys(i for e_ in peak_ for i in e_["faces"])), **({"local_points": more_} if peak_[0]["auto"] == "bolt" else {})} if peak_ else {})}
        passes.append(this_)
        log("mesh", f"pass {npass} of {npass_max} done: {co['nodes']:,} and {fi['nodes']:,} mesh points", ev="pass-done", n=npass, of=npass_max, mesh_mm=ms / rf, nodes=fi["nodes"], at=time.time())
        unseen_ = edges.unseen(mh, npass, npass_max, full, sk_ in ch, lambda: no_next_pass(npass, npass_max, ms, rf, co, fi, {}, tolc, None, sk_, None, too_late(next_pass_nodes(co, fi, rf) / 1.15))) if fi.get("_again") and not edge_ else None
        if not edge_ and fi.get("_again") and not unseen_ and (e_ := contact_edge(SU, fi, ms, curv_pts(cp, rf ** (npass - 1 - up)), split, looked_, grew=grew_)):
            rest_ = {k: c for k, c in ch.items() if k != sk_}; this_["converged"] = False; leave_out(e_); join_viz(); fi = level_post(SU, "fine", *fi["_again"]) | {"_again": fi["_again"]}; prev_p = peak_ = None; LAPS.append((dict(TIMES), dict(NODES)))  # also when two meshes agreed: a stress without a finite value can stand still by chance. The finer mesh judged again without the band. One finer mesh always follows: two that agree beside the edge have not both been seen yet, and at the wall of a hole two that are both too coarse can agree (127.8 and 129.0 MPa, 143 with enough elements)
            if wall_ := peak_wall(SU, fi, {**rest_, sk_: math.inf}, sk_, tolc, ms, rf, mh["size_mm"], first=True): peak_ = wall_; mh.setdefault("local", []).extend(peak_); auto.extend(peak_); up += 1; log("mesh", f"next pass with elements of {peak_[0]['size_mm'] * ms / mh['size_mm'] / rf:.3g} mm on the hole or rounding of face {peak_[0]['faces'][0]}, where the stress beside the edge is highest"); both_ = npass + 1; continue  # both meshes of that pass get the finer wall: with the last mesh as the coarser one a third pass always followed
            free_up(solve_need(next_pass_nodes(co, fi, rf))); ms /= rf; continue
        if conv or npass_max == 1: break
        need_ = round_need(SU, fi.get("stress_at"), ms / rf / mh["size_mm"]) if wk_ and wk_ == sk_ and ch[wk_] > 0 else None; curved = round_words(need_)
        asked_ = FINER and npass == p0_ and not boxed; late_ = None if asked_ else late_said(next_pass_nodes(co, fi, rf) / 1.15); rings_, n_ = peak_rings(SU, fi, ch, sk_, tolc, ms, rf, mh["size_mm"]) if npass < npass_max and not full else (None, 0); ring_late = late_said(n_) if rings_ and not asked_ else None; rings_ = None if ring_late else rings_; more_ = n_ - (fi["nodes"] or 0)
        wall_ = peak_wall(SU, fi, ch, sk_, tolc, ms, rf, mh["size_mm"]) if edge_ and npass < npass_max and not full else None
        try: _ = fi.get("_again") and (fi.get("stress_at") or {}).get("connection") and edges.rounded(fi["_again"][0], fi["stress_at"]) and fi["stress_at"].update(rounded=True)
        except Exception: log("fea", "the look at the shape of the contact edge failed: " + traceback.format_exc()[-600:])
        stop = (None if npass > 1 or full or up or FINER else endless(SU, co, fi, ch, tolc, sk_, ms / rf, rf)) or no_next_pass(npass, npass_max, ms, rf, co, fi, ch, tolc, prev_p, sk_, fi.get("stress_at"), None if rings_ or wall_ else late_, curved)  # without the margin that count has for the memory
        peak_ = peak_faces(SU, fi, ms, rf, mh["size_mm"]) if (flat_ or wk_ and wk_ == sk_) and npass < npass_max and not full else None; peak_ = peak_ or rings_ or wall_
        if flat_: q_ = flat_[0]; few_ = f"the two meshes agree, but the elements on the rounding or hole of {q_['radius_mm']:.3g} mm radius (face {q_['face']}), are too large at {q_['size_mm']:.2g} mm, so the real peak stress is probably higher. Give that face elements of {q_['radius_mm'] / 5:.2g} mm"; stop = None if peak_ else ("pass_cap", few_)
        if peak_ and stop and stop[0] == "node_limit" and fi["nodes"] + 5e4 < (int(os.environ.get("MAX_NODES") or 0) or float("inf")): stop = None  # that one is far smaller than a finer mesh of the whole part
        if stop: peak_ = None
        if full: stop = pass_failed(full, npass, ms / rf ** 2); stop = (stop[0], stop[1] + curved)  # that mesh was tried already
        if stop and wk_ and wk_ == sk_ and (b_ := assembly.bolt_at(SU, P, (fi.get("stress_at") or {}).get("xyz"))): stop = (stop[0], f"the highest stress sits at the edge of the hole under {b_} and still changed by {abs(ch[wk_]):.2g} % there; " + stop[1])
        elif stop and stop[0] != "singular" and wk_ and wk_ == sk_ and (b_ := (fi.get("stress_at") or {}).get("thread")): stop = (stop[0], f"the highest stress sits at the rim of the hole whose wall holds {b_} and still changed by {abs(ch[wk_]):.2g} % there. The model has no thread or nut there, so that stress is not real: leave the zone out and judge the thread or nut seat by hand; " + stop[1])
        if stop and (at_ := touching(pt_)):  # what the verdict waits for (margin.judge), whatever else still moves
            few_ = f"the elements are {'' if open_ else 'still '}too large where {at_} touch{'es' if at_.count(chr(39)) == 2 else ''}, so the pressure there is not known well enough"
            open_s = max(open_late or 0, sum(contact_time(k, True) or 0 for k in two_))
            if open_: stop = ("node_limit", f"{few_}. Smaller elements only there need about {two_[1]:,} nodes, more than this computer's memory or the node limit allows") if open_big else ("time_limit", f"{few_}. Smaller elements only there take at least {max(open_s / 60, 1):.0f} min more on this computer" + (f", and a check with contact goes finer by itself only while it can end within {WAIT_S / 60:g} min" if open_late else "")); late_, ring_late = open_s, None
            else: stop = (stop[0], f"{few_}; {stop[1]}")
        log("mesh", f"pass {npass} of {npass_max} (element size {ms / rf:.3g} mm, coarse {ms:.3g} mm): " + (f"the two meshes agree, but the elements on the rounding of face {flat_[0]['face']} are too large to see its highest stress" if flat_ else "not converged" + (f", worst change {wk_} {ch[wk_]:+.2f}% (limit {tolc}%)" if wk_ else "")) + (f". Stopping: {stop[1]}" if stop else f". Refining: next pass with elements of {min(e_['size_mm'] for e_ in peak_) * ms / mh['size_mm'] / rf:.3g} mm {'under the bolt heads and nuts' if peak_ is rings_ else 'on face ' + ', '.join(str(i) for e_ in peak_ for i in e_['faces'])}, where the stress is highest" if peak_ else f". Refining: next pass at element size {ms / rf ** 2:.3g} mm"), ev="pass", n=npass, of=npass_max, fine_mm=ms / rf, converged=False, **({"stop": stop[0]} if stop else {}))
        if stop: break
        prev_p = {"worst": wk_, "mag": abs(ch[wk_]) if ch else 0.0}
        join_viz(); LAPS.append((dict(TIMES), dict(NODES)))
        if peak_: mh.setdefault("local", []).extend(peak_); auto.extend(peak_); up += 1; prev_p = prev_p if peak_ is rings_ else None; continue  # the rest of the part keeps its elements (up: those of a curve too)
        free_up(solve_need(next_pass_nodes(co, fi, rf)))
        ms /= rf  # mh["size_mm"] stays the size of the first pass: the local sizes, the time step (thermal.dt) and the stiffness of a contact are given for it
    given_mm = mh["size_mm"]
    if mh["size_mm"] != ms:
        if SU.get("time"): SU["time"]["dt_s"] *= ms / mh["size_mm"]
        mh["size_mm"] = ms  # what the result names: the coarser mesh of the last pass
    checks = []
    for c in SU.get("checks", []):
        if "max" in c: checks.append(most(c, SU, fi)); continue
        v = fi["probes"][c["probe"]]; tgt, st = contract.judge_check(c, SU)  # a target computed for other loads is recomputed or not compared, never a Fail
        if st == "not_comparable": checks.append({"probe": c["probe"], "fea": v, "target": c["target"], "err_pct": None, "tol_pct": c["tol_pct"], "pass": None, "source": c.get("source", ""), "note": "not comparable: the setup changed since the hand calculation"}); continue
        if rgm_ and mode_(c["probe"]) in rgm_: checks.append({"probe": c["probe"], "fea": v, "target": c["target"], "err_pct": None, "tol_pct": c["tol_pct"], "pass": None, "source": c.get("source", ""), "note": f"not comparable: a rigid-body mode of a part with no support; the first vibration mode is f{rgm_[-1] + 1}"}); continue
        err = 100 * (v / tgt - 1); ok_ = abs(err) <= c["tol_pct"]; note_ = ["target recomputed for the changed load"] if st == "recomputed" else []
        if not ok_ and any_(c["probe"]) and (cs_ := [s_ for s_, x_ in by_(fi, c["probe"]).items() if abs(100 * (x_ / tgt - 1)) <= c["tol_pct"]]):
            note_.append(f"case {', '.join(cs_)} meets this target: give the probe that step when the target is for that case")
        checks.append({"probe": c["probe"], **({"step": fi["probe_at"][c["probe"]]} if c["probe"] in fi.get("probe_at", {}) else {}), "fea": v, "target": tgt, "err_pct": err, "tol_pct": c["tol_pct"], "pass": ok_, "source": c.get("source", ""), **({"note": "; ".join(note_)} if note_ else {})})
    cr, sf, bkr = SU.get("criteria"), None, None
    away = contract.keep_away(cr["keep_away"], {int(k[1:]): v for k, v in fi["probes"].items() if re.fullmatch(r"f\d+", k)}, fi.get("rigid_modes") or ()) if SU.get("analysis") == "modal" and (cr or {}).get("keep_away") else None
    if cr and SU.get("analysis") == "buckle":  # the governing (lowest positive) factor of the fine level against the agreed factor
        lb_ = fi.get("buckle") or {}; v_ = lb_.get("factor")
        bkr = contract.pressure_open(SU, {"value": v_, "mode": lb_.get("mode"), "required": cr["buckle_required"], "pass": v_ is not None and v_ >= cr["buckle_required"]}, fi)
    elif cr and "stress_probe" in cr and not strength.yields(SU, SU["material"]):  # a part that may yield is judged by its plastic strain (nonlinear.level_result)
        v = fi["stress"]; y = fi.get("yield_MPa", strength.of(SU, SU["material"])); s = y / v if v > 0 else None
        conv_p = cr["stress_probe"] in cv.get("probes", [])  # the stress probe is also checked for mesh convergence; if not, the SF is not mesh-verified
        if not conv_p: log("check", f"WARNING: criteria stress_probe {cr['stress_probe']} is not in convergence.probes, so the safety factor is not checked for mesh convergence (add it to convergence.probes)")
        sf = {"value": s, "required": cr["sf_required"], "pass": v >= 0 and (s is None or s >= cr["sf_required"]), "probe": cr["stress_probe"], "stress_MPa": v, "yield_MPa": y, "strength_MPa": y, **strength.verdict(SU["material"], fi.get("strength")), "exclude": cr.get("exclude", []), "exclude_names": [rlabel(x) for x in cr.get("exclude", [])], **({"zones": fi["excluded_zones"], "stress_all_MPa": fi["stress_all"], "value_all": y / fi["stress_all"] if fi["stress_all"] > 0 else None} if fi.get("excluded_zones") else {}), "at": fi.get("stress_at"), **({"step": (fi.get("stress_at") or {}).get("step") or max(fi["stress_steps"], key=fi["stress_steps"].get)} if "stress_steps" in fi else {}), "convergence_probe": conv_p}
    edge_res = None
    if edge_ and sf:  # outside the band, and the mean pressure in it: the lower of the two decides, at half, one and two times its width alike
        Z_ = fi["_again"][0]; y_ = [strength.of(SU, m_) for n_, m_ in Z_.mats if n_ in edge_["bodies"] and m_.get("yield_MPa")]; vs_ = edges.outside(Z_, fi["_pre"]["S"], cr["exclude"], edge_, Z_.rm(SU["probes"][cr["stress_probe"]]["region"]))
        if edge_.get("inner_MPa"): vs_[0] = max(edge_["inner_MPa"], sf["stress_MPa"])  # half a width is read from the finer edge mesh: its elements are a quarter of the width
        if (c_ := edges.counted(edge_, sf["stress_MPa"])): v = c_["MPa"]; sf.update(value=sf["yield_MPa"] / v, stress_MPa=v, at={"node": int(Z_.used[int(np.argmin(((Z_.X - c_["xyz"]) ** 2).sum(1)))]), "xyz": [round(x_, 3) + 0.0 for x_ in c_["xyz"]], "step": Z_.stp[c_["step"]]["name"]}, **{"pass": sf["yield_MPa"] / v >= sf["required"]}); vs_ = [max(v_, v) for v_ in vs_]  # a real stress inside the strip
        if (sf.get("at") or {}).get("root"): vs_ = [max(v_, sf["stress_MPa"]) for v_ in vs_]  # the bending a held edge carries counts at every width
        j_ = edges.judge(edge_["growth_pct"], edge_["band_pct"], [vs_[0], sf["stress_MPa"], vs_[2]], sf["required"], (p_ := edge_.get("press_MPa") or [edges.pressure(Z_, edge_, len(Z_.stp))[0]])[-1], min(y_), edge_["width"], sf["yield_MPa"], [*p_, edges.pressure(Z_, edge_, len(Z_.stp))[0]])  # the finer edge mesh has the best pressure, the last mesh of the whole part is a third witness
        if c_ and j_["sentence"]: j_["sentence"] = c_["say"](j_["sentence"])
        elif j_["sentence"] and j_["by"] == "stress" and sf["pass"] is False and (sf.get("at") or {}).get("xyz"):  # it stays a Fail, but the reader learns that it comes from an edge nobody looked at
            try: j_["sentence"] += edges.second_words(e_) if (e_ := edges.find(Z_, sf["at"]["xyz"])) and not edges.seen(e_, [*looked_, *edge_["points"]]) else ""
            except Exception: log("fea", "the look for a second sharp contact edge failed: " + traceback.format_exc()[-600:])
        edge_res = {**{k: edge_[k] for k in ("name", "width", "growth_pct", "band_pct", "edge_MPa", "band_MPa", "nodes")}, "stress_MPa": [vs_[0], sf["stress_MPa"], vs_[2]], **{k: j_[k] for k in ("steady", "sf", "by", "sentence", "why", "sf_stress", "pressure")}, **{k: edges.keep(edge_)[k] for k in ("press_MPa", "inner_MPa", "hardest") if edge_.get(k) is not None}}
        if j_["by"] == "pressure": sf.update(value=j_["sf"], by="pressure", **{"pass": j_["sf"] >= sf["required"]})
        sf["exclude"] = [x for x in sf["exclude"] if x != edges.region(edge_)]; sf["exclude_names"] = [rlabel(x) for x in sf["exclude"]]  # the setup named only these
        if not j_["steady"]: conv, stop = False, (j_["open"], j_["why"])
        elif c_ and conv and abs(c_["change_pct"]) >= tolc: conv, stop = False, ("pass_cap", edges.own_words(edge_, "PART", c_))
        log("check", j_["sentence"])
    if owe and os.environ.get("RATCHET_LOOK") and oskit.roomy(): import picwait; picwait.soon(P)  # somebody at the page or an AI waits for this check: nothing is solved from here on, so the drawing process loads now
    fat, fdl, raw_viz = None, None, {}
    if SU.get("fatigue"):
        with stage("fatigue"): fat = judge("fatigue", "fine", SU, ms / rf, fi.get("_pre"), raw_viz)
    if SU.get("fdm"): fdl = judge("fdm", "fine", SU, ms / rf, fi.get("_pre"), raw_viz)
    if SU.get("fatigue") or SU.get("fdm"):
        if "fine" in _VIZ_PRE: _VIZ_PRE["fine"].update(raw_viz)
        run_viz("fine")  # after both writers, so the fine viz gets fatigue_n and fdm_n (level_post skips it)
    parts = fi.get("parts") or {}
    if "PART" in parts and sf: parts["PART"]["pass"] = sf["pass"]
    left_ = lambda v_, s_, a_: v_ * s_ / a_["rest_MPa"] if v_ and s_ and (a_ or {}).get("rest_MPa") else None
    rim = connections.rim_words([*([(None, sf["value"], sf["required"], None if sf.get("by") == "pressure" else left_(sf["value"], sf["stress_MPa"], sf["at"]))] if sf else []), *((b_, r_["sf"], r_["required"], left_(r_["sf"], r_["stress_max_MPa"], r_.get("at"))) for b_, r_ in parts.items() if b_ != "PART" and r_.get("pass") is not None and r_.get("sf") is not None)])
    lr_ = nonlinear.level_result(SU, fi); pla = lr_.get("plastic"); tmp = lr_.get("temperature")  # the hottest node of the Part against criteria.T_max_C
    jnt = joints_.run(SU, fi)  # bolts and welds, from the support and bolt forces of the fine level
    kept_look, done_ = (was_ or {}).get("body_look"), None  # the look at the edge of another body, for the next run, and that body when it was judged beside its edge
    sharp_ = []  # (body, edge, why): it would pass, but on a sharp contact edge the stress may have no finite value: that two meshes agree there proves nothing, only the look at the edge does (contact_edge)
    Z_ = fi["_again"][0] if fi.get("_again") else fi.get("_at")
    if conv and Z_ and all(x_ is None or x_["pass"] is not False for x_ in (sf, fat, fdl, pla, tmp, jnt, *checks, *parts.values())):
        try:
            for b_, p_ in dict.fromkeys((x_.get("body", "PART"), tuple(x_["xyz"])) for x_ in (sf and sf.get("at"), fat, fdl, pla and pla.get("at"), *({**r_["at"], "body": n_} for n_, r_ in parts.items() if n_ != "PART" and r_.get("pass"))) if x_ and x_.get("xyz")):
                if not (e_ := edges.find(Z_, p_, b_)): continue
                if b_ != "PART": sharp_.append((b_, e_, "body"))
                elif not fi.get("_again"): sharp_.append((b_, e_, None))
                elif not edges.seen(e_, [*looked_, *(edge_["points"] if edge_ else [])]): sharp_.append((b_, e_, "second" if edge_ else unseen_ or "failed"))
                elif not edge_ and grew_ and edges.seen(e_, grew_[:1]): sharp_.append((b_, {**e_, "words": grew_[1]}, "beside"))
        except Exception: log("fea", "the look for a sharp contact edge failed: " + traceback.format_exc()[-600:])
        if fi.get("_again") and sharp_ and all(x_[0] != "PART" for x_ in sharp_):  # the main part is done: the other body that is closest to its required value gets the same look
            i_ = min(range(len(sharp_)), key=lambda k_: parts[sharp_[k_][0]]["sf"] / parts[sharp_[k_][0]]["required"]); b_, e_, _ = sharp_[i_]
            was_look = kept_look or {}; y_ = "kind" if strength.ruled(dict(Z_.mats)[b_]) else None if body_place(SU, fi, b_).items() <= was_look.items() else edges.unseen(mh, 0, npass_max, full, True, lambda: no_next_pass(0, npass_max, ms, rf, co, fi, {}, tolc, None, sk_, None, too_late(next_pass_nodes(co, fi, rf) / 1.15)))  # no finer mesh of the whole model follows, but there must be room for one: the last pass is no reason
            if y_: sharp_[i_] = b_, e_, y_
            else:
                try: look_, new_, y_ = body_edge({**SU, "mesh": {**mh, "size_mm": given_mm}}, fi, b_, ms, curv_pts(cp, rf ** (npass - 1 - up)), split, tolc, was_look, (ms / rf, curv_pts(cp, rf ** (npass - up)))); kept_look = look_ or kept_look  # given_mm: the local sizes are given for it
                except Exception: log("fea", "the look at the sharp contact edge of another body failed: " + traceback.format_exc()[-600:]); new_, y_ = None, ("failed", None)
                if new_: parts[b_].update(new_); fi["assembly"]["parts"][b_].update(stress_MPa=new_["stress_max_MPa"], step=new_["at"]["step"], sf=new_["sf"]); done_ = b_
                if y_ and new_: conv, stop, sharp_ = False, y_, []  # the width or the pressure decides between Pass and Fail
                elif y_: sharp_[i_] = b_, {**e_, "words": y_[1]}, y_[0]
                else: sharp_.pop(i_)
        if sharp_: b_, e_, y_ = sharp_[0]; conv, stop = False, ("edge_open", e_.get("words") or edges.unseen_words(e_, b_, y_) if y_ else f"the highest stress sits on the sharp contact edge of {e_['name']}. It has no finite value there, so two meshes that agree prove nothing, and the edge cannot be left out {edges.blind(SU)}")
    open_ = None  # it fails already, and the highest stress of the main part, or of another body that fails, sits on a sharp contact edge that nobody refined: the Fail stays, but that number is not settled
    if conv and not sharp_ and Z_ and any(x_ is not None and x_["pass"] is False for x_ in (sf, fat, fdl, pla, tmp, jnt, *checks, *parts.values())):
        try:
            for b_, p_ in ((b_, a_["xyz"]) for b_, a_, r_ in ((((sf or {}).get("at") or {}).get("body", "PART"), (sf or {}).get("at"), sf), *((n_, r_.get("at"), r_) for n_, r_ in parts.items() if n_ != "PART" and r_["pass"] is False)) if a_ and a_.get("xyz") and not (edge_res if b_ == "PART" else r_.get("contact_edge"))):
                if (e_ := edges.find(Z_, p_, b_)) and (b_ != "PART" or not edges.seen(e_, looked_) or grew_ and edges.seen(e_, grew_[:1])): open_ = {"pass": True, "body": b_, "name": e_["name"], **({"why": unseen_} if unseen_ and b_ == "PART" else {}), "words": edges.open_words(e_, b_)}; break
        except Exception: log("fea", "the look for a sharp contact edge failed: " + traceback.format_exc()[-600:])
    wide = None if conv or edge_res and not edge_res["steady"] or done_ and not parts[done_]["contact_edge"]["steady"] or flags.void(fi) or (ms_ and mesh_sens(ms / rf, None, (fi.get("probes") or {}).get("u_max"), pr_)) else margin_.judge(SU, co, fi, passes, ms / rf, rf, tolc, sf, {n_: r_ for n_, r_ in parts.items() if n_ != done_}, fat, fdl, checks, (pr_["stress"] / fi["stress"]) if ms_ and fi.get("stress") and pr_.get("stress") else 1.0, bkr, endless={x_[0] for x_ in sharp_})  # not settled, but the part is safe, or too weak, whatever a finer mesh would show
    fric = contract.friction_path(fi.get("friction_path"), sf, parts, checks, joints_.by_friction(SU, jnt))  # said with every verdict; it takes only a narrow pass away
    hot = fi.get("hot_strength")  # the same: a pass by a strength that nobody knows at that temperature is none
    late = contract.between_times(btw_, SU, sf, parts, checks, tmp)  # the same: a pass of the result times alone is none when the part was over the limit between two of them
    if t_ := SOLIDS.pop("later", None): t_.join()
    if parts and SU.get("part_solid") and assembly.load(P):  # what the CAD calls them, for the page and the report
        for b_, t_ in assembly.shown(P, SU).items():
            if b_ in parts and not (b_ == "PART" and re.fullmatch(r"Solid \d+", t_)): parts[b_]["title"] = t_  # the main part without a name of its own is called as the page is
    bare_ = contract.no_strength(SU, sf, parts)  # nor on a body that nothing judges
    loose_ = contract.unseated(fi.get("bolts_held"), (sf, fat, fdl, pla, tmp, jnt, bkr, away, *checks, *parts.values()), parts)  # no pass rests on a bolt that is not seated around its hole
    ok = bare_ is None and loose_ is None and (fric is None or fric["pass"] is True) and (hot is None or hot["pass"] is True) and (late is None or late["pass"] is True) and (jnt is None or jnt["pass"] is not False) and (tmp is None or tmp["pass"]) and bool(pla is None or pla["pass"]) and bool(conv or wide and wide["pass"]) and all(c["pass"] is not False for c in checks) and all(r_["pass"] is not False for r_ in parts.values()) and (sf is None or sf["pass"]) and bool(bkr is None or bkr["pass"]) and (away is None or away["pass"] is True) and (fat is None or fat["pass"]) and (fdl is None or fdl["pass"]) and not contract.unbalanced(fi) and not [f_ for f_ in fi.get("plausibility", []) if f_["code"] not in WARN_ONLY]  # a flagged fine level is never a PASS; free_body, contact_open and buckle_reversed only name a risk (a zero-gap keyed shaft converges fine, a stop pair may never close), and a load that really misses the part shows as displacement, no_load_path or bf1
    res = {"analysis": SU.get("analysis", "static"), "ratchet": contract.version(), "pass": ok, "converged": conv, "mesh_checked": bool(ch), "mesh_note": None if ch else "mesh not checked (no convergence probes)", "solver": {**fi["solver"], **({"mixed": True} if co["solver"]["ran"] != fi["solver"]["ran"] else {})}, **({"mesher": fi["mesher"]} if "mesher" in fi else {}), **({"made_by": by_} if (by_ := solvers.made_by(fi)) else {}), "levels": {t: {k: v[k] for k in ("solver", "mesher", "nodes", "elements", "probes", "probe_at", "load_cases", "stress", "parts", "stress_steps", "stress_all", "excluded_zones", "reused", "steps", "temperature", "history", "nonlinear", "connections", "bolts_held", "bolt_seats", "clamped", "contact_patches", "bonds", "reactions", "equilibrium", "equilibrium_note", "tie_warnings", "plausibility", "buckle", "pressure_turns", "pressure_turns_unclear", "friction_path", "rigid_modes", "assembly", "mesh_quality", "mass_kg", *vibration.RESULTS) if k in v} for t, v in L.items()},
           "change_pct": ch, **({"change_at": at} if at else {}), "checks": checks, "sf": sf, "loads": fi["loads"],
           "mesh": {"size_mm": SU["mesh"]["size_mm"], "refine": SU["mesh"].get("refine", 1.5), **({"ccx_peak_bytes": pk_} if (pk_ := PEAK[0] or (was_ or {}).get("peak")) and fi["solver"]["ran"] == "calculix" else {}), **({"max_nodes": int(os.environ["MAX_NODES"])} if (os.environ.get("MAX_NODES") or "0").isdigit() and int(os.environ.get("MAX_NODES") or 0) > 0 else {})}}  # the sizes the levels used: the node-limit advice of a later run scales from this run
    if co.get("reused") and fi.get("reused"): res["reused"] = True  # judged from the stresses of the run before; nothing was solved
    if tmp: res["temperature"] = tmp
    if pla: res["plastic"] = pla
    if parts: res["parts"] = parts
    if SOLIDS.get("note"): res["solids"] = SOLIDS["note"]
    if fi.get("bonds") and (pl_ := assembly.pulled(fi["bonds"], SU, lambda: assembly.shown(P, SU))): so_ = dict(res.get("solids") or {}); fm_ = so_.pop("firm", "").rstrip("."); res["solids"] = {**so_, "pulled": pl_, "note": ". ".join(x_ for x_ in [*(so_.get("note") or "").replace(fm_, "").split(". "), pl_.rstrip(".")] if x_)}  # pulled says what firm says
    if bkr: res["buckling"] = bkr
    if away: res["keep_away"] = away
    if fric: res["friction"] = fric
    if hot: res["hot_strength"] = hot
    if late: res["between"] = late
    if loose_: res["unseated"] = loose_
    if bare_: res["no_strength"] = bare_
    if edge_res: res["contact_edge"] = edge_res
    if open_: res["edge_open"] = open_
    if fat: res["fatigue"] = fat
    if fdl: res["fdm"] = fdl
    if jnt: res["joints"] = jnt; [log("check", joints_.head(x_, k_)) for k_ in joints_.KINDS for x_ in jnt.get(k_) or []]
    if auto: res["auto_refine"] = auto
    res["mesh_passes"] = {"auto": npass_max > 1, "max": npass_max, "run": len(passes), "meshes": len(passes) + 1 + sum("local_mm" in q_ and q_["coarse_mm"] > 1.01 * q_["fine_mm"] for q_ in passes), "start_size_mm": ms0, "final_fine_mm": ms / rf, "proven": conv, "stop": stop[0] if stop else None, "stop_reason": stop[1] if stop else None, **({"unseen": sharp_[0][2]} if sharp_ and sharp_[0][2] else {}), **({"open_contacts": w_} if not conv and (w_ := [p["name"] for p in fi.get("contact_patches") or [] if p["ratio"] < 0.5]) else {}), **({"next_s": round(ring_late or late_)} if stop and stop[0] == "time_limit" and late_ else {}), **({"rounding": need_} if stop and need_ else {}), "passes": passes}  # Full check refinement: one row per pass; stop is set only when the run ends unproven after refining (pass_cap, node_limit, singular, stalled)
    res["setup_hash"] = sh_
    if (n_ := os.environ.get("RATCHET_STEP", "")).isdigit(): res["for_step"] = int(n_)  # the change the part stood at when this solve started (jobs.main)
    try: res["volume_mm3"] = float(oskit.load(path("cad", "props.json"))["volume_mm3"])  # the volume of the geometry this result solved: a kept result's mass never takes a rebuilt part's volume
    except (OSError, ValueError, KeyError, TypeError): pass
    if SU.get("part_solid"): res["volume_mm3"] = SOLIDS.get("volume_mm3")
    if ms_: res["mesh_sensitive"] = ms_
    if wide: res["wide_margin"] = wide
    if rim and (jnt or {}).get("pass") is not False: res["rim_only"] = rim  # it fails, and only there
    if fi.get("balance"): res["balance"] = fi["balance"]
    nosf = ok and (SU.get("analysis", "static") in ("static", "transient", *vibration.KINDS) or SU["analysis"] == "thermal_stress" and not tmp) and not pla and not sf and not fat and not fdl and (jnt or {}).get("pass") is None and not [c for c in checks if c["pass"] is not None]  # a static run with no SF, fatigue, layer or analytical check judged nothing: never a bare PASS (the console's sfMissing rule)
    if any(r_["pass"] for r_ in parts.values()): nosf = False  # a mating part was judged on its own yield
    res["sf_missing"] = bool(nosf)  # always written: the console and the chat read it and do not judge again
    pf = lambda x: "PASS" if x else "FAIL"
    with stage("viz_join"): join_viz()
    try:  # report pictures from viz/fine.json (pics.py); never fatal, like viz
        with stage("pics_wait"):
            if owe:
                import picwait
                pics = VIZ_PICS.get("fine") or []
                if pics: picwait.owe(P, pics)
            else: so_, se_ = pp.communicate("go\n", timeout=600); pics = so_.split() if not pp.returncode else []
        if pp and pp.returncode: log("pics", "pics.py failed: " + " | ".join((se_ or so_).strip().splitlines()[-3:]))
    except Exception as e_:
        pics = []; log("pics", f"pics.py failed: {e_}")
        if pp: pp.kill()
    if combine.of(SU): res["combinations"] = SU["combinations"]
    t = record.lines(SU, res, pics)  # every word and number of the written record
    contract.keep_ran(P, ran_)  # what was solved: setup.json can be another one by now (jobs.solved_setup)
    jwrite(path("results.json"), res)  # written only once the report is built: a crash in the report step leaves no result of a failed run
    rawout.forget(P)  # export/raw/ describes the result this one replaces
    if hs_: zones.finish(P, hs_, n=npass, up=up, given_mm=given_mm, contact_s=CONTACT_T, spent=SPENT[0] + time.time() - T0[0], size_mm=ms, auto=auto, passes=passes, peak=PEAK[0] or (was_ or {}).get("peak"), edge=edges.keep(edge_) if edge_ else None, looked=looked_, body_look=kept_look)
    splice_report(path("report.md"), "engine", "\n".join(t))
    log("check", "coarse->fine " + (" ".join(f"{n}{'@' + at[n] if n in at else ''} {c:+.2f}%" for n, c in ch.items()) + f" {edges.OPEN if open_ else 'Converged' if conv else 'Unconverged'}" if ch else "no convergence probes: not checked" + ("" if conv else " (Unconverged: " + (ms_ or "see the mesh lines") + ")")))  # no probes is "not checked", never "Converged"
    if stop: log("check", f"{'Not settled' if wide else 'Not proven yet'}: refining stopped after {len(passes)} pass{'es' if len(passes) != 1 else ''} ({stop[0]}): {stop[1]}", ev="refine-stop", stop=stop[0], passes=len(passes))
    if wide: log("check", f"{margin_.HEAD[wide['pass']]} {wide['words']}", ev="wide-margin", ok=wide["pass"])
    if w_ := contract.unbalanced(res): log("check", "Not proven yet: the forces do not balance. " + w_)
    if w_ := contract.near_limit(res): log("check", f"Not proven yet: {contract.OPEN_WHY[contract.near_stop(res)][1]}. {w_}")
    for w_ in contract.too_near(res): log("check", f"{w_[:1].upper()}{w_[1:]} FAIL")
    for c in checks: log("check", f"{c['probe']}{'@' + c['step'] if c.get('step') else ''} {c['fea']:.5g} {'at most' if 'max' in c else 'vs'} {c['target']}: " + (pf(c["pass"]) if "max" in c else "not comparable, the setup changed since the hand calculation" if c["pass"] is None else f"{c['err_pct']:+.2f}% {pf(c['pass'])}"))
    if pla: log("check", f"plastic strain {pla['value']:.4g} (limit {pla['limit']:g}) {pf(pla['pass']) if pla['pass'] is not None else 'NOT PROVEN'}")
    if tmp: log("check", f"hottest {tmp['value']:.4g} C (limit {tmp['limit']:g} C) {pf(tmp['pass'])}")
    if fat: log("check", f"fatigue n_min {fat['n_min']:.3f} at node {fat['node']} (required {fat['required']}) {pf(fat['pass'])}")
    if fdl: log("check", f"fdm layer n_min {fdl['n_min']:.3f} at node {fdl['node']} (required {fdl['required']}) {pf(fdl['pass'])}")
    for n_, r_ in parts.items():
        if n_ != "PART" and r_["pass"] is not None: log("check", f"{n_}: SF {r_['sf'] and round(r_['sf'], 2)} (required {r_['required']}, largest {strength.rule_words(r_)} {r_['stress_max_MPa']:.1f} MPa{' @ step ' + r_['at']['step'] if 'steps' in r_ else ' @ ' + r_['at']['step'] if r_['at']['step'].startswith('t=') else ''}) {pf(r_['pass'])}")
    if sf: log("check", f"SF {sf['value'] and round(sf['value'], 2)} (required {sf['required']}, criteria stress {sf['probe']}{(' outside ' + ', '.join(map(rlabel, sf['exclude']))) if sf.get('exclude') else ''} {sf['stress_MPa']:.1f} MPa{(' @ step %s' % (sf.get('step') or sf['at']['step'])) if sf.get('step') or (sf.get('at') and sf['at'].get('step')) else ''}) {pf(sf['pass'])}")
    sys.exit(0 if ok else 1)

if not WARM.get("lib"):  # live.py loads this file into its warm process and calls main() itself
    try: main()
    except SystemExit: raise
    except BaseException: die(2, "engine", FAULT, "unexpected failure: " + " | ".join(traceback.format_exc().strip().splitlines()[-4:]))
