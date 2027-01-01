"""The strings and limits that more than one program must agree on: the queue markers that job_status and the console read from
solve.out, the wording of a refusal before any solve (exit 5), and the wall-clock run limit with its kill path (exit 2).
engine.py, topo.py, jobs.py, mcp_server.py and console/server.py all import this one module, so none keeps its own copy."""
import datetime, decimal, functools, json, math, os, re, shutil, subprocess, threading, time
from pathlib import Path

ENV_KEYS = ("PORT", "MCP_PORT", "RATCHET_HOME", "RATCHET_CCX", "RATCHET_EXTERNAL_SOLVER", "RATCHET_GPU", "RATCHET_GPU_MIN_DOF", "RATCHET_EXTERNAL_MESHER", "RUN_TIME_LIMIT_MIN", "RATCHET_CORES", "RATCHET_MEMORY_GB", "RATCHET_NOTIFY")  # the only settings a .env file may set; other keys (PARTS_DIR, HOST, ...) never leak in


def load_env_file(path):
    """Sets the ENV_KEYS a .env file at path names, unless the environment already sets them (the environment wins)."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip("\"'")
        if value and key.strip() in ENV_KEYS:
            os.environ.setdefault(key.strip(), value)


# Every program imports this module before it reads a setting, so `pixi run start`, the stdio MCP server (python mcp_server.py --stdio,
# started by the AI client), the console, jobs and the engine all see the same .env: one parts folder, one ccx, one run limit.
load_env_file(Path(__file__).resolve().parent / ".env")


def port_free(port, timeout_s=0.2):
    """Whether nothing listens on this port of 127.0.0.1. Windows answers a connection to a closed port only after the timeout, so there the port is
    taken for a moment instead: "" with SO_EXCLUSIVEADDRUSE is refused beside every IPv4 listener. Refused for another reason, the connection decides."""
    import socket
    if os.name == "nt":
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try: s.bind(("", port)); return True
            except OSError: pass
    return not port_answers(port, timeout_s)


def port_answers(port, timeout_s=0.2):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout_s)  # Windows tries a closed port for 2 s; an open one on this PC answers at once
        return s.connect_ex(("127.0.0.1", port)) == 0


def data_home():
    """The local app's data folder: RATCHET_HOME, else ~/RatchetDesign."""
    return Path(os.environ.get("RATCHET_HOME") or Path.home() / "RatchetDesign")


def parts_dir():
    """Where parts live: PARTS_DIR (tests and custom setups), else <data home>/parts."""
    return Path(os.environ.get("PARTS_DIR") or data_home() / "parts")


def _mkl_ccx(): return Path(os.environ.get("RATCHET_SOLVER_DIR") or data_home() / "solver") / "ccx-mkl" / ("ccx.exe" if os.name == "nt" else "ccx")


def fast_ccx(exe=None):  # whether CalculiX here is a build with MKL (PARDISO): the user's own, or one that RATCHET_CCX or the PATH names
    exe = str(exe or ccx_exe()); return "mkl" in exe.lower() or _has_mkl(exe)


@functools.lru_cache(maxsize=4)
def _has_mkl(exe):  # by the libraries the program itself names: its path says nothing in a container
    try: b = Path(exe).read_bytes()
    except OSError: return False
    return b"mkl_" in b or b"MKL_" in b


OLD_FAST = "Your fast CalculiX is from an older version. Build it again: pixi run fast-solver"


def old_fast(exe=None):
    """Whether the fast CalculiX here was built before its factorization reported a lack of memory (solver/ccx_speed.py, 11): the text of that report is missing in the program."""
    exe = Path(shutil.which(str(exe or ccx_exe())) or str(exe or ccx_exe())); real = exe.with_name("ccx.bin")  # on Linux `ccx` is a start script for ccx.bin beside it
    try: f = real if real.is_file() else exe; return fast_ccx(exe) and not _says_memory(str(f), f.stat().st_mtime_ns)
    except OSError: return False


@functools.lru_cache(maxsize=4)
def _says_memory(f, changed): return b"(not enough memory)" in Path(f).read_bytes()  # changed: a new build is read again


def quota():
    """How many cores a Linux container may use (cgroup v2 or v1), where the system still names all of the machine's; else None."""
    f = Path("/sys/fs/cgroup")
    for read in (lambda: (f / "cpu.max").read_text(encoding="utf-8").split(), lambda: [(f / "cpu" / n).read_text(encoding="utf-8") for n in ("cpu.cfs_quota_us", "cpu.cfs_period_us")]):
        try: most, per = map(int, read()); return max(1, math.ceil(most / per)) if most > 0 else None
        except (OSError, ValueError, ZeroDivisionError): pass  # no container, or "max": no limit
    return None


def cores():
    """How many processors a run may use: the machine's, less where a container or the system gives this program fewer or the user set a limit (RATCHET_CORES)."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(n, os.cpu_count() or 1, quota() or n, int(float(os.environ.get("RATCHET_CORES") or 0)) or n))


def ccx_exe():
    """The CalculiX program engine.py and topo.py run: RATCHET_CCX, else the user's own MKL build (solver/mkl/build.py
    puts it in <RATCHET_SOLVER_DIR or data home/solver>/ccx-mkl) if it exists, else ccx on PATH (the conda-forge build under pixi)."""
    if os.environ.get("RATCHET_CCX"):
        return os.environ["RATCHET_CCX"]
    mkl = _mkl_ccx()
    # ccx on PATH as a full path: gmsh.initialize() (run in-process for shell meshes) truncates the process's real PATH on
    # Windows while os.environ keeps it, so CreateProcess could no longer find a bare "ccx" under a long PATH
    return str(mkl) if mkl.is_file() else (shutil.which("ccx") or "ccx")


@functools.cache  # reading it takes 40 ms the first time
def version():
    """The app version, read from pixi.toml ([workspace] version) so there is one place to bump it."""
    import tomllib
    try:
        return tomllib.loads((Path(__file__).resolve().parent / "pixi.toml").read_text(encoding="utf-8"))["workspace"]["version"]
    except (OSError, KeyError, ValueError):
        return "0.0.0"


def other_version(R):
    """The quiet line of a result that another version of Ratchet made (results.json `ratchet`), '' for one of this version. It never changes the verdict."""
    v = R.get("ratchet") if R and isinstance(R, dict) else version()
    return "" if v == version() else f"Checked with {f'Ratchet {v}' if v else 'an older version of Ratchet'}. Check again to use this version."


STEP_STUB = 'from build123d import import_step\npart = import_step("../inputs/part.step")\n'  # cad/part.py of an uploaded part: it only reads the uploaded STEP (the console writes it, engine.cad_source knows it)
# cad/part.py of a part that recon.py rebuilt from a topology layout: recon.py fills it in, cadreads.recon_reads knows it
PART_PY = '''# cad/part.py written by recon.py {date}: the topology layout of fea/topo/density.json rebuilt as a {mode} Part with the
# DFM limits of process "{process}" built into the geometry. The design domain script moved to cad/domain.py (cad/domain.step).
# Geometry data lives in cad/recon.npz. Knobs (cad/params.json, size.py can drive them):
{knobs}
# Each run also writes cad/features.json (the Feature IR of exactly this geometry) and updates ../recon.json.
import json, os, sys
P = {params}  # defaults = the current design
if os.path.exists("params.json"): P.update(json.load(open("params.json")))
sys.path.insert(0, os.environ.get("DESIGNLOOP_APP", {app!r}))
from recon import build
part = build(P)
'''
KNOBS = {"profile_2d": "#   iso          density level of the cut contour (lower keeps more material)\n"
                       "#   web_mm       minimum web between cutouts and to keep/bc/load regions and the edge (never below the DFM min_web_mm)\n"
                       "#   corner_r_mm  radius of every cutout corner, i.e. every concave material corner (never below the DFM inside_corner_r_mm)",
         "mesh_3d": "#   smooth       Taubin smoothing iterations of the facet surface"}
QUEUE_MARK = "[queue]"  # the stdout prefix of a queue line that a run prints (engine.py log, topo.py, jobs.py) and job_status reads
QUEUE_WAIT_MSG = "waiting for another part's run to finish"  # the message of the queue line a run writes while it waits (log.jsonl and stdout)
QUEUE_TURN_MSG = "our turn, starting"  # the message once a run holds the queue
QUEUE_WAIT = f"{QUEUE_MARK} waiting"  # the start of that stdout line, which job_status and the console read
QUEUE_TURN = f"{QUEUE_MARK} our turn"
REFUSED = "Run refused before any solve"  # the lead of a refusal (exit 5) before anything solved; the cause is appended after it
REFUSED_LATE = "Run refused"  # the lead of an exit 5 from a later script of a chained job: an earlier script solved, so it does not say "before any solve"
CHAINS = {"topology": ("topo", "recon", "engine", "dfm", "export"), "frame": ("frame",), "size": ("size",)}  # the only multi-script runs: a whitelist of script names (<name>.py), never taken from a caller; jobs.py runs them in order
EXTRA_ANALYSES = {"modal": ("modes", 6), "buckle": ("buckle", 3)}  # the brief's Analyses checkboxes a full solve also runs, each with its setup key and mode count (jobs.extra_analyses)
EXTRA_MARK = ".from-brief"  # marker file in analyses/<name>/ jobs.py writes when it runs the analysis because brief.analyses ticks it: only a marked folder is hidden or removed when its checkbox is unticked
PROGRESS_PHASES = ("mesh", "solve", "results", "extra", "dfm", "export", "optimize", "done", "failed")  # the phase names of .mcp/progress.json
_PROGRESS_LOCK = threading.Lock()


def ran_setup(pd): return Path(pd) / ".mcp" / "ran-setup.json"  # the setup.json the run read, byte for byte: the one on disk can be changed while it runs


def keep_ran(pd, raw):
    """The engine and frame.py, before they write results.json. A staged copy of a part (no .mcp) keeps none."""
    import oskit
    if (f := ran_setup(pd)).parent.is_dir(): oskit.save(f, raw)


def rj(p):  # the JSON in a file, None when it cannot be read
    try: return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError): return None


def log_line(f, step, msg):
    """Adds one line to a part's log.jsonl f."""
    with open(f, "a", encoding="utf-8") as h: h.write(json.dumps({"t": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "step": step, "msg": msg}) + "\n")


def write_progress(pd, pct, label, phase, step=0, steps=0, reset=False):
    """Writes <pd>/.mcp/progress.json atomically (tmp file + os.replace). pct is an int 0-100 and never drops within one job: a
    non-final write keeps the larger of the file's pct and pct, capped at 99 (100 is the 'done' write). pct None keeps the file's pct
    (a 'failed' write). started is kept from the file, so reset=True (jobs.py, at job start) starts a new job at pct 0."""
    assert phase in PROGRESS_PHASES, phase
    f = Path(pd) / ".mcp" / "progress.json"
    with _PROGRESS_LOCK:
        try: old = {} if reset else json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError): old = {}
        now = time.time(); prev = int(old.get("pct") or 0)
        pct = prev if pct is None else int(round(pct))
        if phase not in ("done", "failed"): pct = min(max(pct, prev), 99)
        d = {"pct": max(0, min(pct, 100)), "label": label, "phase": phase, "step": int(step), "steps": int(steps),
             "started": old.get("started", now), "updated": now}
        f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_name("progress.tmp")
        tmp.write_text(json.dumps(d), encoding="utf-8")
        for _ in range(10):  # a reader (the console) may hold the file for a moment on Windows
            try: os.replace(tmp, f); break
            except PermissionError: time.sleep(0.05)

NUT_END = "ring"  # what holds the nut end of a bolt when only the wall of its hole was picked and the bolt itself (its "nut") says nothing: "wall", or "ring", the flat ring under the nut. Engine and page read it here
# the wall-clock limit of one run once it holds the queue (settings.py reads the same env): one slow
# solve (a contact/bolt model in hundreds of increments) cannot hold the one-run queue, and every other user's run, for hours
RUN_LIMIT_S = 60 * float(os.environ.get("RUN_TIME_LIMIT_MIN") or 60)
WAIT_S = 300  # a full check with contact goes to a finer mesh by itself only while it can be done in this time: each contact step solves the model about ten times


def refusal(pd):
    """The lead of an exit 5 of the job on part folder pd. jobs.py marks the script a chained job is in (.mcp/stage; cleared at each
    submit, and a single engine run writes none): past the chain's first script, something solved before the refusal."""
    try: stage = (pd / ".mcp" / "stage").read_text(encoding="utf-8").strip()
    except OSError: stage = ""
    return REFUSED_LATE if stage and all(stage != c[0] for c in CHAINS.values()) else REFUSED


class RunLimitHit(Exception):
    """The process was killed at the run time limit. The caller says so with exit 2."""


NO_MATERIAL = "no material chosen: give \"material\" a library name such as \"6061-T6\", or its numbers"  # nobody but the user, or the brief by a name the library knows, picks one
def no_material(S):  # [(body, holder, message)] of every body that says nothing about what it is made of
    said = lambda m: bool(m) and not (isinstance(m, dict) and all(v in (None, "") for v in m.values()))
    return [(n, x, NO_MATERIAL if x is S else f"mating part {n}: {NO_MATERIAL}") for n, x in [("PART", S), *((p.get("name"), p) for p in S.get("mating_parts") or [] if isinstance(p, dict))] if not said(x.get("material"))]
FREE_MODES = "a modal run with no support needs modes >= 7: the first six modes of a free part are rigid-body motion at 0 Hz (or add a support)"


def crash_words(rc, where="", contacts=()):
    """One sentence for a solver that stopped without an error line of its own: what happened (where = the last progress row in words)
    and what to change. contacts: the names of the setup's contact connections, the usual cause when there are any."""
    what = "the solver crashed without an error message" if rc else "the solver ended without writing a result"
    at = f" after {where}" if where else ""
    if contacts:
        return (f"{what}{at}, most likely because contact {', '.join(contacts)} diverged: let the parts touch at the start, hold each one so it cannot move or spin before the contact closes, "
                "or lower the contact stiffness or the load")
    return f"{what}{at}: check again. If it stops again, change the element size by about 20% and check that every part is held"


def wait_limited(proc, t0, on_tick=None):
    """Waits for a Popen child that holds the queue since t0 (time.time()). Every poll (at most 60 s) on_tick() runs; past RUN_LIMIT_S
    since t0 the child is killed, reaped, and RunLimitHit is raised. Returns (stdout, stderr) when the child exits first."""
    while True:
        try: return proc.communicate(timeout=max(1, min(60, t0 + RUN_LIMIT_S - time.time())))
        except subprocess.TimeoutExpired:
            if time.time() - t0 >= RUN_LIMIT_S:
                proc.kill(); proc.communicate()
                raise RunLimitHit()
            if on_tick: on_tick()


TOPO_LAYOUT_LINE = "Topology gives a layout, not a Part: re-model cad/part.py from cad/topo.stl, then run the full engine (and size.py) on it."  # topo.py writes it in report.md, recon.py replaces it once the Part is built


def splice_report(p, tag, txt, fix=None):
    """Puts txt in the <!-- tag:begin --> ... <!-- tag:end --> block of the report file p (UTF-8): replaces the block when both markers are
    there (the end marker after the begin marker), else appends it after a blank line. fix(old) may edit the rest of the report first.
    The file is replaced in one step (temp file + os.replace), so a reader never sees half a report. Every script's report block goes through here."""
    import tempfile
    b, e = f"<!-- {tag}:begin -->", f"<!-- {tag}:end -->"
    try: old = Path(p).read_text(encoding="utf-8")
    except FileNotFoundError: old = ""
    if fix: old = fix(old)
    blk = f"{b}\n{txt}\n{e}\n"
    bi = old.find(b); ei = old.find(e, bi + len(b)) if bi >= 0 else -1
    new = old[:bi] + blk + old[ei + len(e):].lstrip("\n") if bi >= 0 and ei >= 0 else (old.rstrip() + "\n\n" if old.strip() else "") + blk
    fd, tmp = tempfile.mkstemp(prefix=".report-", dir=os.path.dirname(os.path.abspath(p)) or ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f: f.write(new)
        os.replace(tmp, p)
    except BaseException:
        try: os.unlink(tmp)
        except OSError: pass
        raise


def formula_string(x):
    """The first string in a setup (any depth) that starts with '=', else None. The engine evaluates '=expr' strings, so a setup that
    comes from outside (console save_setup, MCP submit_job) must not carry one; both call this before the engine's own check runs."""
    if isinstance(x, str): return x if x.startswith("=") else None
    for v in (x.values() if isinstance(x, dict) else x if isinstance(x, list) else ()):
        if (bad := formula_string(v)) is not None: return bad
    return None


def check_basis(setup):
    """The setup values a hand-calc check target depends on: loads, load steps, supports, regions and the stiffness of the material.
    A check carries the basis its target was computed for; when the setup's basis differs, the target is out of date (judge_check)."""
    m = (setup or {}).get("material") or {}
    return {
        "loads": (setup or {}).get("loads") or [],
        "steps": (setup or {}).get("steps") or [],
        **({"combinations": setup["combinations"]} if (setup or {}).get("combinations") else {}),
        "bcs": (setup or {}).get("bcs") or [],
        "regions": (setup or {}).get("regions") or {},
        "material": {k: m.get(k) for k in ("E_MPa", "nu")},
    }


def _load_factor(old, new):
    """k > 0 when every load of `new` is the load of `old` with its vector multiplied by the same positive k (nothing else changed), else None.
    Reversed loads (k < 0) are not scaled: unsigned probes (vm_max, umag) cannot scale by a negative factor and asymmetric contacts/bearing change."""
    if not (isinstance(old, list) and isinstance(new, list) and len(old) == len(new) and old): return None
    k = None
    for a, b in zip(old, new):
        if not (isinstance(a, dict) and isinstance(b, dict)) or {x: y for x, y in a.items() if x != "vector"} != {x: y for x, y in b.items() if x != "vector"}: return None
        va, vb = a.get("vector"), b.get("vector")
        if not (isinstance(va, list) and isinstance(vb, list) and len(va) == len(vb)): return None
        for x, y in zip(va, vb):
            if not (isinstance(x, (int, float)) and isinstance(y, (int, float))): return None
            if x == 0 or y == 0:
                if x != y: return None
                continue
            if k is None: k = y / x
            elif abs(y / x - k) > 1e-9 * max(1.0, abs(k)): return None
    return k if k and k > 0 else None


def judge_check(check, setup):
    """(target, state) for one hand-calc check against the setup now. state: 'current' (no basis, or the basis still holds), 'recomputed'
    (the target follows the load: the check says it scales with it, check["scales"] == "load", and the loads changed by one positive factor) or
    'not_comparable' (the setup changed since the hand calculation and the app does not know the formula: never a Fail)."""
    b, now = check.get("basis"), check_basis(setup)
    if not isinstance(b, dict) or b == now: return check["target"], "current"
    if check.get("scales") == "load" and b.get("bcs") == now["bcs"] and b.get("material") == now["material"] and (b.get("regions") or {}) == now["regions"] and (b.get("steps") or []) == now["steps"]:
        k = _load_factor(b.get("loads"), now["loads"])
        if k: return check["target"] * k, "recomputed"
    return check["target"], "not_comparable"


# --- load steps (CONTRACT.md "Load cases and steps"): the one rule every surface follows
def separate_cases(setup):
    """True when the load steps of a setup are load cases of their own (each is the part under that step's loads alone), False when a step
    starts from the state the step before it left: plasticity, large deflection (rubber always has it), contact (friction, gaps) or a bolt preload."""
    nl = setup.get("nonlinear") or {}
    return (bool(setup.get("steps")) and setup.get("analysis", "static") in ("static", "thermal_stress") and not (nl.get("plasticity") or nl.get("large_deflection"))
            and not any(isinstance(m, dict) and "hyperelastic" in m for m in [setup.get("material"), *(p.get("material") for p in setup.get("mating_parts") or [] if isinstance(p, dict))])
            and not any(isinstance(c, dict) and c.get("type") in ("contact", "bolt") for c in setup.get("connections") or []))


TIE = 1e-3  # load cases whose values differ by less than this share are equal: the first one is named, whichever solver ran


def first_top(values):
    """The place of the first of these values that is as large as the largest (within TIE)."""
    v = list(values); top = max(v)
    return next((i for i, x in enumerate(v) if x >= top or x >= top - TIE * abs(top)), 0)


def governing(by_case, how):
    """(case, value) of a probe that names no step, over {case: value}: the lowest for reduce "min", the highest for "max" and "maxabs", else the
    largest size with its sign. Of equal cases (a fully reversed load) the first one is named."""
    key = {"min": lambda v: -v, "max": lambda v: v, "maxabs": lambda v: v}.get(how, abs)
    return list(by_case.items())[first_top(map(key, by_case.values()))]


ANALYSIS_NAMES = {"static": "Static stress", "modal": "Natural frequencies", "buckle": "Buckling", "thermal": "Temperature", "thermal_stress": "Thermal stress", "harmonic": "Steady shaking", "random": "Random shaking",
                  "shock": "Shock", "transient": "Load over time", "frame": "Frame of bars"}  # the names of console/static/studio/analyses.js
TIGHT = "Bolts tightened"  # how a reader is told the step "preload"
def step_name(n): return {"static": "Load case 1", "preload": TIGHT, None: "Load case 1"}.get(n, n)
def case_name(n, su):  # the same in this setup: before natural frequencies the static step holds the preload, and only a bolt adds one of its own before it
    if su.get("analysis") not in ("modal", "harmonic", "random", "shock") or n not in ("preload", "preload loads"): return step_name(n)
    return step_name(n) if n == "preload" and any(c.get("type") == "bolt" for c in su.get("connections") or []) else "Preload"


def pressure_note(su, R=None):
    """What a buckling factor leaves out when a pressure acts: a solver that does not turn the pressure with the wall gives too much (a ring under outside pressure folds at 3 EI/R^3, not at 4). "" without one.
    With levels.fine.pressure_turns the solver did turn it: then the sentence says why the factor differs from CalculiX, and nothing is taken off. With pressure_turns_unclear it could not, and the sentence says why.
    A factor that has less than that to spare is no pass: pressure_open. The one text of the report, the page (console/static/fea-model.js pressureNote) and the MCP answers."""
    su = su or {}; loads = [*(su.get("loads") or []), *((su.get("preload") or {}).get("loads") or [])]
    if su.get("analysis") != "buckle" or not any(l.get("type") == "pressure" and not l.get("suppressed") for l in loads): return ""
    fi = ((R or {}).get("levels") or {}).get("fine") or {}
    if fi.get("pressure_turns"): return "This factor counts that the pressure turns with the wall as it bows out. CalculiX leaves that out: up to a third higher."
    return f"This factor leaves out that the pressure turns with the wall{', because the edge of the pressed faces has no clear direction' if fi.get('pressure_turns_unclear') else ''}: a long tube under outside pressure can buckle at up to 25 % less load."


def pressure_open(su, b, level):
    """results.json `buckling` b with its verdict taken back when only the kept direction of a pressure makes it pass: the right factor can be a quarter lower (pressure_note), and then it is under the one needed.
    What the solver says decides (level: levels.fine, pressure_turns), never the kind of element. CalculiX never turns a pressure."""
    v, need = b.get("value"), b.get("required")
    if not b.get("pass") or level.get("pressure_turns") or not 0.75 * v < need or not pressure_note(su, {"levels": {"fine": level}}): return b
    return {**b, "pass": None, "words": f"Buckling factor {float(f'{v:.3g}'):g}, but pressure that turns with the wall can lower it by a quarter, below the {need:g} needed. Stiffen the wall until it is at least {math.ceil(round(400 * need / 3, 6)) / 100:g}."}


def not_required(parts):
    """The reason in the table of the bodies when a body has a safety factor and nothing asks for one, "" otherwise."""
    n = [k for k, p in (parts or {}).items() if isinstance(p, dict) and p.get("sf") is not None and p.get("required") is None]
    return "" if not n else f"The setup asks for no safety factor{'' if len(n) == len(parts) else ' of ' + ', '.join(n)}: the number shows how strong {'the body is' if len(n) == 1 else 'each body is'}, but nothing passes or fails by it."


def limited(R):
    """Whether anything in a result can pass or fail. console/static/fea-model.js limited(r) is the same rule."""
    d = lambda k: R[k] if isinstance(R.get(k), dict) else {}; said = lambda x: isinstance(x, dict) and x.get("pass") is not None
    return bool(d("sf").get("required") is not None and _num(d("sf").get("value")) or d("temperature").get("limit") is not None or said(d("temperature")) or d("buckling").get("required") is not None or any(R.get(k) for k in ("plastic", "fatigue", "fdm", "keep_away"))
                or any(map(said, [*(R.get("checks") or []), *(x for k in ("bolts", "welds", "seats", "grips") for x in (R.get("joints") or {}).get(k) or []), *(R.get("parts") or {}).values()])))


def unlimited(R):
    """A finished run with nothing to pass or fail by: every surface says "Checked" (unjudged) and none says Pass."""
    return isinstance(R, dict) and R.get("pass") is True and (R.get("sf_missing") is True or not limited(R))


def shown(v, need=None):
    """A factor as every surface prints it: 2 decimals, and more where a factor below the needed one would read as the needed one (1.4996 of 1.5). console/static/numfmt.js digits(v, need) is the same rule."""
    t = lambda d: f"{decimal.Decimal(float(v)).quantize(decimal.Decimal(1).scaleb(-d), decimal.ROUND_HALF_UP):,}"
    return next((t(d) for d in range(2, 7) if not (_num(need) and v < need <= float(t(d).replace(",", "")))), repr(v))


def unjudged(R):
    """(headline, why without brackets) of a finished run that nothing judges (unlimited). The word is the one of the page, Checked.
    The one text of the report, the page (console/static/fea-model.js unjudged) and the MCP answers."""
    if b := [(p["sf"], body_title(k, p), (p.get("at") or {}).get("step")) for k, p in ((R or {}).get("parts") or {}).items() if isinstance(p, dict) and p.get("sf") is not None] or [(j["sf"], "", None) for j in [(((R or {}).get("levels") or {}).get("fine") or {}).get("judged") or {}] if j.get("sf") is not None]:
        v, k, step = min(b, key=lambda x: x[0]); return "CHECKED", f"the lowest safety factor is {float(f'{v:.3g}'):g}{', ' + k if k else ''}{' in ' + step_name(step) if step else ''}, but no limit is set"
    return "CHECKED", "the run finished, but nothing checks the result against a limit: no safety factor, fatigue or checks"


def unproven(R):
    """No verdict: the mesh has not converged, unless the engine found the part safe, or too weak, by a wide margin (margin.py), or the forces do not balance. The same rule as console/static/status.js unproven(r)."""
    return open_why(R) not in ("", *(w for w, _ in OPEN_WHY.values()))


OPEN_WHY = {"strain": ("plastic strain too close to its limit", "the plastic strain is too close to its limit"), "modes": ("more frequencies are needed", "more frequencies are needed"),
            "friction": ("friction close to its limit", "the friction is close to its limit"), "pressure": ("the pressure may lower the factor", "the pressure may lower the factor by up to a quarter"),
            "heat": ("strength in the heat not known", "the strength in the heat is not known"), "times": ("the peak lies between two result times", "the peak lies between two result times"),
            "seat": ("a bolt is not seated", "a bolt is not seated"), "bare": ("a body is not judged", "a body is not judged")}  # {what near_stop says: (short, in a sentence)}
OPEN_IN = {"strain": "plastic", "modes": "keep_away", "friction": "friction", "pressure": "buckling", "heat": "hot_strength", "times": "between", "seat": "unseated", "bare": "no_strength"}  # {what near_stop says: the key of results.json that holds it}


def near_stop(R):
    """What leaves one judged number open while the others keep their verdict: "strain", "modes", "friction", "pressure", "heat", "times", "seat", "bare", '' when nothing does."""
    R = R if isinstance(R, dict) else {}
    return next((k for k, b in ((k, R.get(b)) for k, b in OPEN_IN.items()) if isinstance(b, dict) and b.get("pass") is None and b.get("words")), "")


def left_open(R, what):
    """True when `what` ("sf", "temperature", the name of a probe, or "body " and its name) passes by itself but is one of the numbers that make the result Not proven (`of` of friction, hot_strength, between, unseated): its own row must not say Pass."""
    return any(isinstance(b := (R or {}).get(k), dict) and b.get("pass") is None and what in (b.get("of") or ()) for k in ("friction", "hot_strength", "between", "unseated"))


def near_limit(R):
    """The sentence of a number that is neither pass nor fail: a plastic strain so close under its limit (nonlinear.level_result), frequencies to stay away from above the highest one found (keep_away), friction whose path was not followed closely enough (friction_path), a buckling factor that a turning pressure could take below its limit (pressure_open), a strength that is not known at the temperature of the part (thermal.hot_strength), a peak between two result times (between_times), or a bolt that is not seated (unseated). '' otherwise. The other numbers of such a result keep their verdict."""
    k = near_stop(R); return str(R[OPEN_IN[k]]["words"]) if k else ""


def friction_path(rows, sf=None, parts=None, checks=(), bolts=()):
    """results.json `friction`, None when the solver said nothing. rows: levels.fine.friction_path, the load cases in which the solver found the friction close to what it can hold while its direction turned:
    the result then depends on the way the load got there, and the solver's steps along that way were too long to prove it. The solver decides when to say it.
    sf, parts, checks: those of the result, bolts: the bolted joints whose forces friction can move (joints.by_friction). `pass` is None, so the result is no verdict (near_limit), only when something passes with less than 20 % to spare:
    the factor of the body nearest to its limit or of a bolted joint is 1 to 1.2 times the needed one, or a limit on a displacement is 1 to 1.2 times the displacement. A small error could turn that pass.
    Otherwise it is True: the verdict stays, a fail too, and the words are shown beside it."""
    if not rows: return None
    names = [step_name(x["step"]).removeprefix("Load case ") for x in rows if x.get("step")]; held = max((x["held"] for x in rows if _num(x.get("held"))), default=None)
    where = "" if not names else "While the bolts are tightened, " if names == [TIGHT] else f"In load case {names[0]}, " if len(names) == 1 else f"In the load cases {', '.join(names[:-1])} and {names[-1]}, "
    head = f"{where}friction is close to its limit" + (f" ({100 * min(held, 1):.0f} % of what it can hold)" if held is not None else "") + " and its direction turned"
    low = lowest(parts, (sf or {}).get("value"), (sf or {}).get("required")); need = low.get("need") or (sf or {}).get("required")
    close = lambda v, n: bool(_num(v) and _num(n) and n > 0 and 1 <= v / n <= 1.2 + 1e-9)
    near = [*(["the safety factor"] if close(low["sf"], need) else []), *(["the displacement"] if any(c.get("field") == "U" and "max" in c and close(c["max"], c.get("fea")) for c in checks or []) else []),
            *(f"the bolted joint {b['name']}" for b in bolts or [] if b.get("pass") and close(b.get("sf"), b.get("required")))]
    spare = f"{', '.join(near[:-1])}{' and ' if near[1:] else ''}{near[-1]} {'have' if near[1:] else 'has'} less than 20 % to spare, so the verdict could change. " if near else ""
    of = [*(["sf", f"body {low.get('of') or 'PART'}"] if close(low["sf"], need) else []), *(c.get("probe") for c in checks or [] if c.get("field") == "U" and "max" in c and close(c["max"], c.get("fea")))]
    return {"pass": None if near else True, "of": of, "steps": rows, "words": f"{head[0].upper()}{head[1:]}, so the order of loading matters. " + spare[:1].upper() + spare[1:] + "Put this load on in more steps."}


def between_times(rows, setup, sf=None, parts=None, checks=(), hottest=None):
    """results.json `between` of a run over time, None when the result times show every peak. rows: nonlinear.between, the highest stress, displacement and temperature at any time on the coarse mesh against
    those at the result times, which alone are judged and drawn. `pass` is None, so the result is no verdict (near_limit), only when something passes that the peak would take over its limit: the safety factor,
    the hottest point, or a limit on a displacement or a stress whose probe looks at every moment. Otherwise it is True: the verdict stays and the words are shown beside it."""
    if not rows: return None
    by = {r["what"]: r for r in rows}; up = lambda r: r["peak"] / max(r["shown"], 1e-12); low = lowest(parts, (sf or {}).get("value"), (sf or {}).get("required")); need = low.get("need") or (sf or {}).get("required"); over, of, hit = [], [], set()
    if (b := (by.get("stress") or {}).get("body")) and b != "PART" and _num(((parts or {}).get(b) or {}).get("sf")): low = {"sf": parts[b]["sf"], "of": b}; need = parts[b].get("required") or (sf or {}).get("required")  # the row is of this body
    elif b == "PART" and sf and _num(sf.get("value")): low, need = {"sf": sf["value"]}, sf.get("required")
    say = {"stress": lambda r: f"the stress reaches {r['peak']:.3g} MPa at {r['time_s']:.3g} s ({r['shown']:.3g} MPa at the result times)", "displacement": lambda r: f"the part moves up to {r['peak']:.3g} mm at {r['time_s']:.3g} s ({r['shown']:.3g} mm at the result times)",
           "temperature": lambda r: f"the part reaches {r['peak']:.1f} °C at {r['time_s']:.3g} s ({r['shown']:.1f} °C at the result times)"}
    if (r := by.get("stress")) and _num(low["sf"]) and _num(need) and low["sf"] >= need > low["sf"] / up(r): hit.add("stress"); of += ["sf", f"body {low.get('of') or 'PART'}"]; over.append(f"the safety factor would be about {low['sf'] / up(r):.2f}, needs {need:g}")
    if (r := by.get("temperature")) and hottest and hottest["pass"] and hottest.get("value", r["shown"]) + r["peak"] - r["shown"] > hottest["limit"]: hit.add("temperature"); of.append("temperature"); over.append(f"it is over the limit of {hottest['limit']:g} °C")
    whole = lambda p: p.get("time") == "max" or not {"step", "time"} & set(p)  # read at every moment (engine.most): the page's own limit, "May move, at most", has neither key
    for f, what, unit in (("U", "displacement", "mm"), ("S", "stress", "MPa")):
        if r := by.get(what):
            C = [c for c in checks or [] if c.get("field") == f and "max" in c and c.get("pass") and whole((setup.get("probes") or {}).get(c["probe"]) or {}) and c["fea"] * up(r) > c["max"]]
            hit |= {what} if C else set(); of += [c.get("probe") for c in C]; over += [f"{c['probe']} would be about {c['fea'] * up(r):.3g} {unit}, over its limit of {c['max']:g} {unit}" for c in C]
    rows = [r for r in rows if not r.get("small") or r["what"] in hit]; by = {k: r for k, r in by.items() if r in rows}  # a peak of a few percent counts only where it decides
    if not rows: return None
    w = "Between the result times " + "; ".join(say[k](by[k]) for k in say if k in by) + ". The verdict and pictures only use the result times. " + (f"With the peak {', and '.join(over)}. " if over else "") + "Add the time of the peak to the result times."
    return {"pass": None if over else True, "of": of, "rows": rows, "words": w}


def unseated(held, judged, parts=None):
    """results.json `unseated`, None when every bolt is seated or nothing is judged. held: levels.fine.bolts_held (connections.held). A bolt without a whole face under its head or nut spreads its force over the picked area:
    the stress there can be far too low, and the face under the head is not checked. No Pass can rest on that, so `pass` is None (near_limit); a Fail stays a Fail. judged: every number with a `pass` of its own."""
    L = {n: m[1] for n, t in (held or {}).items() if (m := re.search(r"is not seated: no whole face is picked for its (.+?)\. ", str(t)))}
    if not L or not any(isinstance(x, dict) and x.get("pass") is not None for x in judged): return None
    n = [k.replace("_", " ") for k in L]; n = n if len(n) < 5 else [*n[:3], f"{len(n) - 3} more"]; ends = next(iter(L.values())) if len(set(L.values())) == 1 else "head and nut end"
    who = f"Bolt {n[0]} is" if not n[1:] else f"Bolts {', '.join(n[:-1])} and {n[-1]} are"
    return {"pass": None, "bolts": list(L), "of": ["sf", *(f"body {b}" for b in parts or {})], "words": f"{who} not seated, so the stress there can be wrong. Pick the whole face around the hole for {'its' if not n[1:] else 'each'} {ends}."}


def no_strength(SU, sf, parts):
    """results.json `no_strength`, None when every body can be judged or no safety factor is asked for. A mating part whose material has no strength gets no safety factor, nor does a fibre material whose directions turn (strength.of), so nothing judges it: a Pass would cover it all the same.
    `pass` is None (near_limit); a Fail stays a Fail. A body that may yield is judged by its plastic strain, and a rubber has no yield strength at all: both stay out."""
    if not (sf or {}).get("required"): return None
    import strength
    L = [m["name"] for m in SU.get("mating_parts") or [] if m["name"] in parts and parts[m["name"]].get("sf") is None and "hyperelastic" not in m["material"] and not strength.yields(SU, m["material"]) and not strength.of(SU, m["material"])]
    if not L: return None
    bare = [m["name"] for m in SU["mating_parts"] if m["name"] in L and not strength.limit(m["material"], bool(SU.get("shell")))]; turn = not bare; L = bare or L
    n = [body_title(b, parts[b]) for b in L]; n = n if len(n) < 5 else [*n[:3], f"{len(n) - 3} more"]; who = f"{n[0]} has" if not n[1:] else f"{', '.join(n[:-1])} and {n[-1]} have"
    return {"pass": None, "bodies": L, "of": [], "words": f"{who} no strength, so nothing judges {'it' if not n[1:] else 'them'}. Enter the strength of {'its' if not n[1:] else 'each'} material." if not turn else
            f"{who} no safety factor, because the directions of a fibre material turn with the part. Switch large deflection off, or give {'it' if not n[1:] else 'them'} another material."}


def older(R, SU):
    """R, a stored results.json, with what a check of this version would leave open: an older version (`ratchet` is another one) gave a mating part no factor and did not say so, and its Pass covered that body. Every reader of a stored result takes it through here; the file stays as it is."""
    if not isinstance(R, dict) or R.get("no_strength") or "ratchet" in R and R["ratchet"] == version() or not isinstance(SU, dict) or not isinstance(R.get("sf"), dict) or not isinstance(SU.get("mating_parts"), list): return R
    import strength
    P = R.get("parts") or {}; M = [m for m in SU["mating_parts"] if isinstance(m, dict) and m.get("name") and isinstance(m.get("material"), dict)]; free = lambda m: "hyperelastic" in m["material"] or strength.yields(SU, m["material"])
    L = [m["name"] for m in M if not free(m) and (P.get(m["name"]) or {}).get("sf") is None]
    if not L or not R["sf"].get("required"): return R
    n = [body_title(b, P.get(b)) for b in L]; n = n if len(n) < 5 else [*n[:3], f"{len(n) - 3} more"]; who = n[0] if not n[1:] else f"{', '.join(n[:-1])} and {n[-1]}"
    R["no_strength"] = no_strength({**SU, "mating_parts": M}, R["sf"], {b: P.get(b) or {} for b in L}) or {"pass": None, "bodies": L, "old": True, "of": [], "words": f"An older version of Ratchet made this result and did not judge {who}. Check again."}
    return R


def side_notes(R):
    """The words of `friction`, `hot_strength`, `between` and `edge_open`, [] without. Shown with every verdict; near_limit says them too when they are the reason of "not proven". status.js sideNote is the same."""
    return [str(b["words"]) for k in ("friction", "hot_strength", "between", "edge_open") if isinstance(b := (R or {}).get(k), dict) and b.get("words")]


def keep_away(want, found, rigid=()):
    """results.json `keep_away`: how far the natural frequencies are from the ones to stay away from. want: criteria.keep_away, found: {mode: Hz}, rigid: the modes that are the whole part moving.
    A row fails when any mode is nearer than `pct` % of `hz`. It stays open when nothing is too near but the highest mode found does not reach past that band: a mode still to be found could sit in it."""
    M = sorted((f, k) for k, f in found.items() if k not in rigid and _num(f)); top = M[-1][0] if M else None; rows = []; say = lambda v: f"{float(f'{v:.4g}'):,.10g}"
    for w in want:
        hz, pct = w["hz"], w["pct"]; f, k = min(M, key=lambda x: abs(x[0] - hz), default=(None, None)); off = None if f is None else 100 * abs(f - hz) / hz
        rows.append({"hz": hz, "pct": pct, "nearest_Hz": f, "mode": k, "off_pct": off, "pass": False if off is not None and off < pct else None if top is None or top < hz * (1 + pct / 100) else True})
    ok = False if any(r["pass"] is False for r in rows) else None if any(r["pass"] is None for r in rows) else True; out = {"pass": ok, "rows": rows}
    if ok is None:
        r = max((r for r in rows if r["pass"] is None), key=lambda r: r["hz"] * (1 + r["pct"] / 100))
        out.update(needs_modes=True, words=f"{f'The highest frequency found is {say(top)} Hz' if top is not None else 'No frequency was found'}, and {say(r['hz'])} Hz has to be clear up to {say(r['hz'] * (1 + r['pct'] / 100))} Hz. Ask for more frequencies, then check again.")
    return out


def too_near(R):
    """One short line for every frequency that is too near to one to stay away from. console/static/status.js tooNear(r) is the same."""
    say = lambda v: f"{float(f'{v:.3g}'):g}"
    return [f"natural frequency {say(r['nearest_Hz'])} Hz is {say(r['off_pct'])} % from {say(r['hz'])} Hz, {say(r['pct'])} % needed" for r in ((R or {}).get("keep_away") or {}).get("rows") or [] if r.get("pass") is False]


def open_words(R):
    """The sentence that says why a result is no verdict when it is not the mesh: the forces, else what near_limit says."""
    return unbalanced(R) or near_limit(R)


def open_why(R):
    """Why a result is no verdict, in short words, '' when it is one: 'mesh not converged', 'forces do not balance', or both, else the short words of OPEN_WHY."""
    R = R if isinstance(R, dict) else {}
    return ", ".join(w for w, x in (("mesh not converged", R.get("converged") is False and (R.get("wide_margin") or {}).get("pass") is None), ("forces do not balance", unbalanced(R))) if x) or OPEN_WHY.get(near_stop(R), ("",))[0]


def unbalanced(R):
    """The sentence of results.json `balance` when the forces do not balance, '' otherwise: an older result without that record keeps its verdict and says nothing."""
    b = R.get("balance") if isinstance(R, dict) else None
    return str(b.get("words") or "Loads and support forces do not balance.") if isinstance(b, dict) and b.get("pass") is False else ""


BALANCE_PCT = 2  # how far loads and support forces may be apart; healthy cases stay under 0.7 %


ALONE = ("of the largest support force", "that is a thousandth of the forces at the held points")


def held_alone(supports, points, floor):
    """The forces a difference is measured against when nothing pushes on the part (heat, a support that moves), None when its supports carry next to nothing. supports: the size of the
    force of each one, N; points: the sum of the sizes at the held points, N: one clamped face that is heated pushes against itself, so its own force is about zero.
    floor: N, below it the forces are the round-off of the solve (a part that is free to expand)."""
    held = max(sum(supports), points)
    return [(max(supports, default=0.0), ALONE[0]), (1e-3 * held, ALONE[1])] if held > floor else None


def balance(rows, why=""):
    """results.json `balance`, None when there is nothing to say. rows: {load case: (N that loads and supports are apart, [(N, what it is), ...])}; the largest of those forces is what the
    difference is measured against, so nothing is divided by nearly nothing. why: what is said when no load case can be judged."""
    J = [(100 * d / b[0], d, s, b) for s, (d, refs) in rows.items() if (b := max(refs, key=lambda x: x[0], default=(0, "")))[0] > 0]
    if not J: return {"pass": None, "why": why} if why else None
    pct, d, s, (n, what) = max(J, key=lambda x: x[0]); say = lambda v: f"{float(f'{v:.3g}'):,.10g}"
    out = {"pass": bool(pct <= BALANCE_PCT), "step": s, "missing_N": float(f"{d:.6g}"), "pct": float(f"{pct:.4g}"), "of_N": float(f"{n:.6g}"), "of": what, "limit_pct": BALANCE_PCT}
    if not out["pass"] and what in ALONE: out["words"] = f"The support forces are {say(d)} N apart, {say(pct)} % of the {say(n)} N {what}{f' in {s}' if len(rows) > 1 else ''}, though nothing else pushes on the part. Check that every part is held."
    elif not out["pass"]: out["words"] = f"Loads and support forces are {say(d)} N apart, {say(pct)} % of the {say(n)} N {what}{f' in {s}' if len(rows) > 1 else ''}. Check that every load sits on a part and every part is held."
    return out


WARN_ONLY = ("temperature_range", "time_step", "mode_local", "free_body", "contact_open", "buckle_reversed", "mesh_inverted", "few_modes", "load_held", "bond_gap", "friction_soft")  # plausibility codes that never fail a result




SHAKEN = ("harmonic", "random", "shock")  # their pictures and probes hold the swing alone (random: 1 x RMS), never the stress a safety factor stands on


def judged_stress(R):
    """The stress of the finest mesh a safety factor must stand on, None when the record does not hold it. A shaken part: what vibration.post wrote as `judged`, the steady part of a preload included;
    a result from before that has only the probes, which are enough without a preload. Else the von Mises peak. console/static/report-text.js judgedStress(r) is the same."""
    lv, sf = (R.get("levels") or {}).get("fine") or {}, R.get("sf") or {}
    if R.get("analysis") in SHAKEN:
        if lv.get("judged"): return lv["judged"].get("stress_MPa")
        if lv.get("preload") or R.get("preload") or sf.get("exclude"): return None
        if R["analysis"] == "random": return (((lv.get("random") or {}).get("probes") or {}).get(sf.get("probe") or "vm_max") or {}).get("sigma")
    return (lv.get("probes") or {}).get("vm_max")


def edge_words(R):  # what decides at the sharp contact edges that were left out: the sentence of the main part first, then that of another body (edges.judge)
    return [x["contact_edge"]["sentence"] for x in (R, *(R.get("parts") or {}).values()) if x.get("contact_edge")]

def body_title(n, p=None):
    """A body as the page and the report name it: as the CAD calls it (`title` in its result), else its name in the setup as words. names.js bodyTitle(n, p) is the same."""
    t = " ".join(str(n or "").replace("_", " ").split()); t = t.lower() if t == t.upper() else t
    return (p or {}).get("title") or t[:1].upper() + t[1:]


def slide_unsaid(x, name=lambda b: "the main part" if b == "PART" else body_title(b)):
    """The sentence about an entry of joints.unchecked. name: what the reader calls a body. The page has the same one (studio/ui/joints.js unchecked)."""
    return f"Not checked: whether {' and '.join(map(name, x['between']))} slide or come apart. It is unclear which bolt presses them; add a bolt check with their contact."


def low_bodies(R):
    """{name: (safety factor, needed)} of every body besides the main part that is under the factor it needs. A body with `criteria` of its own is judged by the engine; one
    without is held against the needed factor of the setup, because an assembly is as strong as its weakest body. status.js lowBodies(r) is the same."""
    R = R if isinstance(R, dict) else {}; need = (R.get("sf") or {}).get("required"); out = {}
    for n, p in (R.get("parts") or {}).items():
        if not isinstance(p, dict) or n == "PART" and R.get("sf") or p.get("plastic"): continue  # a body that may yield is judged by its plastic strain: `plastic`
        if p.get("pass") is False or p.get("required") is None and _num(p.get("sf")) and _num(need) and p["sf"] < need: out[n] = (p.get("sf"), need if p.get("required") is None else p["required"])
    return out


def lowest(parts, sf, need):
    """The safety factor that counts for a whole assembly: that of the body nearest to the factor it needs. {"sf"}, with "of" and "need" when it is not the main part's.
    parts: `parts` of a level or a result, sf: the main part's, need: the needed factor of the setup."""
    if sf is None and isinstance((parts or {}).get("PART"), dict): sf = parts["PART"].get("sf")  # no rated probe: its own factor still counts beside the others
    out = {"sf": sf}; rate = lambda v, r: v / (r or need or 1)
    for n, p in (parts or {}).items():
        if n != "PART" and isinstance(p, dict) and _num(p.get("sf")) and (out["sf"] is None or rate(p["sf"], p.get("required")) < rate(out["sf"], out.get("need"))): out = {"sf": p["sf"], "of": n, "need": p.get("required") or need}
    return out


def limits_of(R):
    """Every factor a result is judged by, the one closest to what it needs first: [{"kind", "name", "sf", "need"}]. kind: part (with "of" when it is another body's, `lowest`), bolts, welds,
    seats and grips (of these two only the lowest), fatigue, fdm (print layers), buckling. One without a needed factor comes last, one that is not judged is left out. The start page, the chip,
    the report and the AI answers name the first one; status.js limitsOf(r) is the same."""
    R = R if isinstance(R, dict) else {}; sf, J, out = R.get("sf") or {}, R.get("joints") or {}, []; d = lambda k: R[k] if isinstance(R.get(k), dict) else {}
    def add(kind, name, v, need, **k):
        if _num(v): out.append({"kind": kind, "name": name, "sf": v, "need": need if _pos(need) else None, **k})
    low = lowest(R.get("parts"), sf.get("value"), sf.get("required")); of = low.get("of")
    add("part", "Safety factor" + (f" in {body_title(of, R['parts'][of])}" if of else ""), low["sf"], low.get("need", sf.get("required")), **({"of": of} if of else {}))
    if not out: add("part", "Safety factor", ((((R.get("levels") or {}).get("fine") or {}).get("judged")) or {}).get("sf"), sf.get("required"))   # a shaken part without a needed factor
    rate = lambda x: x["sf"] / x["need"] if x["need"] else float("inf")
    for kind in ("bolts", "welds", "seats", "grips"):
        L = [{**x, "need": x.get("required") if _pos(x.get("required")) else None} for x in J.get(kind) or [] if _num(x.get("sf")) and x.get("pass", True) is not None]
        for x in sorted(L, key=rate)[:1] if kind in ("seats", "grips") else L:
            n = str(x.get("name") or ""); add(kind, f"{str(x.get('end') or '').capitalize()} of {body_title(x.get('bolt'))}" if kind == "seats" else " and ".join(map(body_title, x.get("contacts") or [n])) if kind == "grips" else n[:1].upper() + n[1:], x["sf"], x["need"])
    add("fatigue", "Fatigue", d("fatigue").get("n_min"), d("fatigue").get("required")); add("fdm", "Print layers", d("fdm").get("n_min"), d("fdm").get("required"))
    b = d("buckling"); f = [x["value"] for x in (b.get("global"), b.get("member")) if isinstance(x, dict) and _num(x.get("value"))] or [((((R.get("levels") or {}).get("fine") or {}).get("buckle")) or {}).get("factor")]
    if R.get("analysis") in ("frame", "buckle"): add("buckling", "Buckling", min(f) if _num(f[0]) else None, b.get("required"))
    return sorted(out, key=rate)


def closest(R):
    """The first of limits_of when it is not the main part's own safety factor, in words: "Foot bolts 2.85 of 1.5". "" otherwise."""
    x = next(iter(limits_of(R)), None)
    return f"{x['name']} {shown(x['sf'], x['need'])}" + (f" of {x['need']:g}" if x["need"] else "") if x and (x["kind"] != "part" or x.get("of")) else ""


def fails(R, dfm=None, every=False):
    """What fails in a result and in the manufacturing check (dfm.json), as ids: sf, fdm (print layers), fatigue, joints (bolts, welds, the seats of bolt heads and nuts, parts that slide or come apart between their bolts), bodies, buckling, away (a frequency to stay away from), temperature,
    plastic, checks, flags (plausibility), make (a rule of how it is made), other (the engine failed it and names nothing). [] when nothing fails.
    A fail stays a fail whatever the mesh, but on a mesh that has not settled (unproven) a number read from the stress is no fail yet: only what does not rest on it counts there, and a safety factor below 1, of the part or of another body.
    every: those numbers count too. The one rule of the chip, the headline, the list of parts, the report and the MCP answers; console/static/status.js fails(r, dfm) is the same."""
    R, open_ = R if isinstance(R, dict) else {}, unproven(R)
    no = lambda x: isinstance(x, dict) and x.get("pass") is False
    fa, fine = R.get("fatigue") or {}, (R.get("levels") or {}).get("fine") or {}
    low = all(isinstance(fa.get(k), (int, float)) for k in ("n_min", "required")) and fa["n_min"] < fa["required"]
    flags = [f.get("code") for f in fine.get("plausibility") or [] if f.get("code") not in WARN_ONLY and (every or not open_ or f.get("code") != "buckle")]  # "buckle" is a number too: the load factor is under 1
    bodies, weak = low_bodies(R), lambda v: _num(v) and v < 1
    hit = {"sf": no(R.get("sf")), "fdm": no(R.get("fdm")), "fatigue": no(fa) or low, "joints": any(no(j) for k in ("bolts", "welds", "seats", "grips") for j in (R.get("joints") or {}).get(k) or []),
           "bodies": bool(bodies), "buckling": no(R.get("buckling")), "away": no(R.get("keep_away")), "temperature": no(R.get("temperature")),
           "plastic": no(R.get("plastic")), "checks": any(no(c) for c in R.get("checks") or []), "flags": bool(flags), "make": no(dfm)}
    sure = {"joints", "flags", "make", *(["sf"] if weak((R.get("sf") or {}).get("value")) else []), *(["bodies"] if any(weak(sf) for sf, _ in bodies.values()) else [])}
    ids = [k for k, v in hit.items() if v and (every or not open_ or k in sure)]
    return ids or (["other"] if R.get("pass") is False and not open_ and not near_limit(R) else [])


def not_proven(R, dfm=None):
    """No verdict (unproven: the mesh has not settled or the forces do not balance; near_limit: one number that is neither) and nothing fails: neither Pass nor Fail."""
    return bool(open_why(R)) and not fails(R, dfm)


def verdict(ok, R, sf=None):
    """The word for one judged number of a result, "pass", "fail" or "not proven", None when nothing judges it (ok None). A number read from a mesh that has not settled is
    neither, except a safety factor `sf` below 1 (fails). The one rule of the report, the record and the MCP answers; report-text.js verdictOn is the same."""
    return None if ok is None else "fail" if not ok and _num(sf) and sf < 1 else "not proven" if unproven(R) else "pass" if ok else "fail"


def held(R, ps=None):
    """{body: (factor it needs or None, whether it meets it or None)}: a body without a needed factor of its own is held to what the setup needs (low_bodies)."""
    ps = (R.get("parts") or {}) if ps is None else ps; need, low = (R.get("sf") or {}).get("required"), low_bodies({**R, "parts": ps}); out = {}
    for n, p in ps.items():
        q = p["required"] if p.get("required") is not None else need if p.get("sf") is not None else None
        out[n] = q, p["pass"] if p.get("pass") is not None else n not in low if q is not None else None
    return out


def make_rules(dfm):
    """The broken rules of a manufacturing check in plain words: "2 make rules for turning" (status.js makeRules)."""
    import dfm as rules  # here: it reads this file too
    n, p = len(dfm.get("violations") or []), dfm.get("process")
    return f"{n or 'a'} make {'rules' if n > 1 else 'rule'}" + (" for " + re.sub(r"^[A-Z](?=[a-z])", lambda m: m[0].lower(), rules.NAMES.get(p) or str(p).replace("_", " ")) if p else "")


def dfm_why(dfm):
    """What a failed manufacturing check (dfm.json) says: "breaks 2 make rules for turning", '' when it did not fail (status.js dfmWhy)."""
    return f"breaks {make_rules(dfm)}" if isinstance(dfm, dict) and dfm.get("pass") is False else ""


def case_change(coarse, fine):
    """(change in %, case) coarse to fine, the worst over {case: value} of both levels; of equal cases the first one is
    named: a change is a share itself, so two that are less than TIE of the value apart are equal. A case is measured against its own coarse value, but never against less than a tenth of the largest one: the round-off of a case that hardly loads the probe is no mesh error."""
    floor = 0.1 * max(abs(v) for v in coarse.values())
    def pct(c):
        d = max(abs(coarse[c]), floor)
        return 100 * (fine[c] - coarse[c]) / d * (-1 if coarse[c] < 0 else 1) if d else 0.0 if not fine[c] else float("inf")
    ch = {c: pct(c) for c in fine}
    top = max(ch.values(), key=abs)
    return top, next(c for c, v in ch.items() if abs(v) >= abs(top) - 100 * TIE or abs(v) == abs(top))


def limit_value(level, probe, kind):
    """The value of a probe without a step that a limit ("min" or "max") is judged on: every one of separate load cases has to keep the limit."""
    vals = [v[probe] for v in (level.get("steps") or {}).values() if probe in v] if level.get("load_cases") == "separate" else []
    return (min if kind == "min" else max)(vals) if vals else (level.get("probes") or {}).get(probe)


def stamp_check_basis(new, prev):
    """Give each check of the setup `new` that has no basis the basis of the setup it was saved over (`prev`), so a later change of
    the loads is seen. A first save has no earlier setup and stamps nothing."""
    if isinstance(new, dict) and isinstance(prev, dict):
        for c in new.get("checks") or []:
            if isinstance(c, dict) and "basis" not in c and "max" not in c and any(c.get("probe") == p.get("probe") and c.get("target") == p.get("target") for p in prev.get("checks") or [] if isinstance(p, dict)):
                c["basis"] = check_basis(prev)
    return new


# --- setup keys (CONTRACT.md "Setup" and "More analyses"): the one table of the keys each load and bc type reads. engine.validate and
# check_setup refuse any other key (naming these), record.model_lines says only these.
LOAD_KEYS = {"force": {"vector"}, "distributed": {"vector"}, "pressure": {"p_MPa", "depth"}, "bearing": {"force"},
             "remote": {"force", "moment", "at", "coupling"}, "centrifugal": {"omega_rad_s", "rpm", "axis", "center", "body"}, "gravity": {"vector", "body"}, "move": {"support", "vector"}, "joint": {"force", "moment", "at", "field"},
             "film": {"h_W_m2K", "sink_C"}, "heat_flux": {"q_W_m2"}, "heat_power": {"power_W", "body"}, "base_accel": {"accel_g", "direction"}}  # the keys each load type reads, next to LOAD_COMMON
LOAD_COMMON = {"type", "region", "name"}
STIFFNESS = ("stiffness_N_per_mm", "stiffness_N_per_mm3")  # of a support that gives way: of the whole face, or per mm2 of it
BC_KEYS = {"region", "dofs", "coupling", "at", "cyl", "name", "balance", *STIFFNESS}  # balance: split.py
MECH_LOADS = ("force", "distributed", "pressure", "bearing", "remote", "centrifugal", "gravity", "move", "joint")
HEAT_LOADS = ("film", "heat_flux", "heat_power")
ANALYSES = ("static", "modal", "buckle", "thermal", "thermal_stress", "harmonic", "random", "shock", "transient")
_BLOCKS = {  # block: (its keys, the analyses that read it)
    "thermal": ({"initial_C", "reference_C"}, ("thermal", "thermal_stress")),
    "time": ({"end_s", "dt_s", "outputs"}, ("thermal", "thermal_stress", "transient")),
    "preload": ({"loads"}, ("modal", "buckle", "harmonic", "random", "shock", "transient")),
    "nonlinear": ({"plasticity", "large_deflection", "max_increments"}, ("static", "thermal_stress", "transient", "modal", "harmonic", "random", "shock")),
    "harmonic": ({"f_min_Hz", "f_max_Hz", "points"}, ("harmonic",)),
    "random": ({"direction", "psd_g2_Hz"}, ("random",)),
    "shock": ({"direction", "spectrum_g", "combine"}, ("shock",)),
    "damping": ({"ratio", "alpha_per_s", "beta_s", "f1_Hz", "f2_Hz"}, ("harmonic", "random", "shock", "transient"))}
_LOADS_OF = {"thermal": HEAT_LOADS, "thermal_stress": MECH_LOADS + HEAT_LOADS, "harmonic": ("force", "distributed", "pressure", "bearing", "remote", "base_accel"),
             "random": (), "shock": (), "transient": MECH_LOADS + ("base_accel",)}
_TEMP_KEYS = ("E_MPa", "nu", "yield_MPa", "expansion_per_K", "conductivity_W_mK", "specific_heat_J_kgK", "plastic_curve")  # what a by_temperature row may give
_ORTHO = {"E_MPa": 3, "nu": 3, "G_MPa": 3, "expansion_per_K": 3, "conductivity_W_mK": 3}
HYPERELASTIC = {"neo_hookean": (("C10_MPa",), ("D1_per_MPa",)), "mooney_rivlin": (("C10_MPa", "C01_MPa"), ("D1_per_MPa",)),
                "yeoh": (("C10_MPa", "C20_MPa", "C30_MPa"), ("D1_per_MPa", "D2_per_MPa", "D3_per_MPa")), "ogden": (("mu_MPa", "alpha"), ("D_per_MPa",))}  # model: (needed constants, optional ones)


_SOLID = ("static", "thermal_stress", "transient") + SHAKEN
FIELDS = {"U": (("ux", "uy", "uz", "umag"), _SOLID), "S": (("sxx", "syy", "szz", "sxy", "syz", "szx", "mises", "s1", "s3"), _SOLID),
          "T": (("T",), ("thermal", "thermal_stress")), "HFL": (("qx", "qy", "qz", "qmag"), ("thermal", "thermal_stress")), "A": (("ax", "ay", "az", "amag"), ("transient",) + SHAKEN),
          "E": (("exx", "eyy", "ezz", "exy", "eyz", "ezx", "e1", "e3"), ("static", "thermal_stress", "transient")), "PE": (("peeq",), ("static", "thermal_stress", "transient"))}  # probe field: (its components, the analyses that have it); F and BF are the modal and buckling numbers
_CRITERIA = {"modal": {"keep_away"}, "thermal": {"T_max_C"}, "thermal_stress": {"stress_probe", "sf_required", "exclude", "T_max_C", "plastic_strain_max"}, "transient": {"stress_probe", "sf_required", "exclude", "plastic_strain_max"},
             "harmonic": {"stress_probe", "sf_required", "exclude"}, "shock": {"stress_probe", "sf_required", "exclude"}, "random": {"stress_probe", "sf_required", "exclude", "sigma"}}
_TOP = {"analysis", "material", "mesh", "regions", "bcs", "loads", "steps", "combinations", "probes", "convergence", "checks", "criteria", "modes", "buckle", "shell", "mating_parts", "connections",
        "fatigue", "fdm", "optimize", "topology", "frame", "part_solid", "bolts", "welds", *_BLOCKS}
_CONVERGENCE, _STEP, _PROBE = {"probes", "tol_pct"}, {"name", "loads"}, {"region", "field", "comp", "reduce", "step", "time"}
_MESH = {"size_mm", "refine", "curvature_pts", "split_planes", "local", "auto_refine", "auto_passes"}
_MAT = ("brittle", "Suc_MPa", "strength_MPa", "conductivity_W_mK", "expansion_per_K", "specific_heat_J_kgK", "damping_ratio", "plastic_curve", "hardening", "hyperelastic", "orthotropic", "direction", "by_temperature")
_MAT_BASE = ("name", "E_MPa", "nu", "yield_MPa", "Sut_MPa", "density_t_mm3", "z_strength_MPa", "source", "source_date", "saved_by", "own")  # source: a note on where the numbers come from; the last three come with one of the user's own materials (mymaterials.py)


def _num(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")
def _pos(v): return _num(v) and v > 0
def _vec(v, n=3): return isinstance(v, list) and len(v) == n and all(map(_num, v))
def _dir(v): return _vec(v) and any(v)
def _table(v, x_ok=_num, y_ok=_num, n=1):
    """[[x, y], ...] with n rows or more, x strictly rising."""
    return isinstance(v, list) and len(v) >= n and all(isinstance(r, list) and len(r) == 2 and x_ok(r[0]) and y_ok(r[1]) for r in v) and all(a[0] < b[0] for a, b in zip(v, v[1:]))
def _nonneg(v): return _num(v) and v >= 0
def _keys(e, d, known, wh, takes=None):
    """One message for the keys of d that are not known; False when d is no object."""
    if not isinstance(d, dict): e.append(f"{wh} must be an object, got {json.dumps(d)}"); return False
    if bad := [k for k in d if k not in known]: e.append(f"{wh}: unknown key {', '.join(map(json.dumps, bad))}; {takes or 'it takes'} {', '.join(sorted(known))}" + "".join(f" (did you mean {json.dumps(w)}?)" for k in bad if (w := _typo(k, known))))
    return True


def upper_all(S):
    """The built-in region ALL is meant in any case ("all", "All"), unless the setup defines a region of that name: writes it as ALL in S, in place."""
    R = S.get("regions") if isinstance(S.get("regions"), dict) else {}
    ref = lambda v: "ALL" if isinstance(v, str) and v.upper() == "ALL" and v not in R else v
    def walk(o, names=False):
        for k, v in o.items() if isinstance(o, dict) else enumerate(o) if isinstance(o, list) else ():
            if names or k in ("region", "a", "b", "head", "thread"): o[k] = ref(v)
            walk(v, k in ("and", "or", "not", "exclude", "keep") or o is S and k == "regions")
    walk(S)


def _typo(k, words):
    """The word k is a misspelling of (case, underscores, a wrong or missing letter), else None."""
    import difflib
    f = lambda x: x.lower().replace("_", "").replace("-", "")
    hit = difflib.get_close_matches(f(k), [f(w) for w in words], 1, 0.85)
    return next(w for w in words if f(w) == hit[0]) if hit else None


def _check_curve(e, c, wh):
    """A plastic curve [[true stress MPa, plastic strain], ...]: starts at plastic strain 0, the strain rises, the stress never falls."""
    if not (isinstance(c, list) and c and all(_vec(r, 2) and r[0] > 0 for r in c)): return e.append(f"{wh} must be a list of [true stress in MPa, plastic strain] pairs")
    if c[0][1] != 0: e.append(f"{wh} must start at plastic strain 0 (its first stress is the yield stress), got {c[0][1]:g}")
    if any(b[1] <= a[1] for a, b in zip(c, c[1:])): e.append(f"{wh}: the plastic strain must rise from row to row")
    if any(b[0] < a[0] for a, b in zip(c, c[1:])): e.append(f"{wh}: the stress must not fall from row to row")


def _numbers(e, d, keys, wh):  # a number typed as text ("250") is named here; the size of a number is checked where it is used
    if isinstance(d, dict): e += [f"{wh}.{k} must be a number, got {json.dumps(d[k])}" for k in keys if d.get(k) is not None and not _num(d[k])]


def material_keys(e, m, wh="material"):
    """Unknown keys of a material are refused, never skipped: "yield": 100 next to a library name would be judged with the library's yield."""
    _keys(e, m, {*_MAT_BASE, *_MAT}, wh, "a material takes")


def _check_material(e, m, wh, an):
    """The numbers of one material and the fields that "More analyses" adds."""
    _numbers(e, m, ("yield_MPa", "Sut_MPa", "Suc_MPa", "density_t_mm3", "z_strength_MPa"), wh)
    e += [f"{wh}.{k} must be > 0, got {m[k]:g}" for k in ("Sut_MPa", "Suc_MPa") if _num(m.get(k)) and not m[k] > 0]
    material_keys(e, m, wh)
    if "hardening" in m and m["hardening"] not in ("isotropic", "kinematic"): e.append(f"{wh}.hardening must be isotropic or kinematic, got {m['hardening']!r}")
    for k in ("conductivity_W_mK", "specific_heat_J_kgK"):
        if k in m and not _pos(m[k]): e.append(f"{wh}.{k} must be a number > 0")
    if "expansion_per_K" in m and not _num(m["expansion_per_K"]): e.append(f"{wh}.expansion_per_K must be a number (steel 1.2e-5)")
    if "damping_ratio" in m and not (_num(m["damping_ratio"]) and 0 <= m["damping_ratio"] < 1): e.append(f"{wh}.damping_ratio must be a number from 0 to below 1 (0.02 = 2 percent of critical)")
    if "plastic_curve" in m: _check_curve(e, m["plastic_curve"], f"{wh}.plastic_curve")
    if (h := m.get("hyperelastic")) is not None and _keys(e, h, {"model", "constants"}, f"{wh}.hyperelastic"):
        mo, c = h.get("model"), h.get("constants")
        if mo not in HYPERELASTIC: e.append(f"{wh}.hyperelastic.model must be one of {', '.join(HYPERELASTIC)}, got {mo!r}")
        else:
            need, opt = HYPERELASTIC[mo]
            if _keys(e, c, set(need + opt), f"{wh}.hyperelastic.constants", f"{mo} takes"):
                if miss := [k for k in need if k not in c]: e.append(f"{wh}.hyperelastic.constants: {mo} needs {', '.join(miss)}")
                elif mo == "ogden":
                    n = len(c["mu_MPa"]) if isinstance(c["mu_MPa"], list) else 0
                    if not (1 <= n <= 3 and all(k not in c or _vec(c[k], n) for k in need + opt)): e.append(f"{wh}.hyperelastic.constants: ogden needs mu_MPa and alpha (and D_per_MPa when given) as lists of the same 1 to 3 numbers")
                    elif not sum(c["mu_MPa"]) > 0: e.append(f"{wh}.hyperelastic.constants: the ogden mu_MPa must add up to a stiffness > 0")
                elif not all(_num(v) for v in c.values()): e.append(f"{wh}.hyperelastic.constants must be numbers")
                elif not c["C10_MPa"] + c.get("C01_MPa", 0) > 0: e.append(f"{wh}.hyperelastic.constants: {' + '.join(k for k in ('C10_MPa', 'C01_MPa') if k in need)} must be > 0")
    if (o := m.get("orthotropic")) is not None and _keys(e, o, set(_ORTHO), f"{wh}.orthotropic"):
        if bad := [k for k in _ORTHO if (k in o or k in ("E_MPa", "nu", "G_MPa")) and not _vec(o.get(k), 3)]: e.append(f"{wh}.orthotropic: {', '.join(bad)} must be lists of 3 numbers (E and expansion, conductivity in directions 1, 2, 3; nu and G for 12, 13, 23)")
        elif not all(v > 0 for k in ("E_MPa", "G_MPa") for v in o[k]): e.append(f"{wh}.orthotropic: E_MPa and G_MPa must be > 0")
        else:
            (E1, E2, E3), (n12, n13, n23) = o["E_MPa"], o["nu"]; n21, n31, n32 = n12 * E2 / E1, n13 * E3 / E1, n23 * E3 / E2
            if not (n12 * n21 < 1 and n13 * n31 < 1 and n23 * n32 < 1 and 1 - n12 * n21 - n23 * n32 - n13 * n31 - 2 * n21 * n32 * n13 > 0): e.append(f"{wh}.orthotropic: these E_MPa and nu cannot belong to a real material (nu is nu12, nu13, nu23 with nu12 / E1 = nu21 / E2)")
    if (d := m.get("direction")) is not None and _keys(e, d, {"x", "y", "axis", "center"}, f"{wh}.direction"):
        if not (set(d) == {"x", "y"} and _dir(d["x"]) and _dir(d["y"]) or set(d) == {"axis", "center"} and _dir(d["axis"]) and _vec(d["center"])): e.append(f'{wh}.direction needs {{"x": [3 numbers], "y": [3 numbers]}} (straight directions 1 and 2), or {{"axis": [3 numbers], "center": [3 numbers]}} (1 radial, 2 around, 3 along the axis)')
        elif "x" in d and sum(c * c for c in (d["x"][i - 2] * d["y"][i - 1] - d["x"][i - 1] * d["y"][i - 2] for i in range(3))) <= 1e-12 * sum(c * c for c in d["x"]) * sum(c * c for c in d["y"]): e.append(f"{wh}.direction: x and y point the same way")
        if "orthotropic" not in m: e.append(f"{wh}.direction is only read with {wh}.orthotropic")
    if (t := m.get("by_temperature")) is not None:
        if not (isinstance(t, list) and len(t) >= 2 and all(isinstance(r, dict) and _num(r.get("T_C")) for r in t)): e.append(f"{wh}.by_temperature must be a list of 2 rows or more, each with T_C (degrees C) and the values at that temperature")
        else:
            if bad := sorted({k for r in t for k in r} - {"T_C", *_TEMP_KEYS}): e.append(f"{wh}.by_temperature: unknown key {', '.join(map(json.dumps, bad))}; a row takes T_C, {', '.join(_TEMP_KEYS)}")
            if any(b["T_C"] <= a["T_C"] for a, b in zip(t, t[1:])): e.append(f"{wh}.by_temperature: T_C must rise from row to row")
            if len({frozenset(r) for r in t}) > 1: e.append(f"{wh}.by_temperature: every row needs the same keys")
            for i, r in enumerate(t):
                if "plastic_curve" in r: _check_curve(e, r["plastic_curve"], f"{wh}.by_temperature[{i}].plastic_curve")
                if bad := [k for k in r if k in _TEMP_KEYS and k != "plastic_curve" and not (_num(r[k]) if k == "expansion_per_K" else _num(r[k]) and 0 <= r[k] < 0.5 if k == "nu" else _pos(r[k]))]: e.append(f"{wh}.by_temperature[{i}]: {', '.join(bad)} must be a number in its valid range")
    if "hyperelastic" in m and ("orthotropic" in m or "by_temperature" in m): e.append(f"{wh}: hyperelastic cannot be combined with orthotropic or by_temperature")


def _check_exclude(e, v, wh):  # criteria.exclude: a list of regions, or {"region", "distance_mm"} = the region and that many mm around it (zones.py)
    if not isinstance(v, list): return e.append(f"{wh} must be a list of regions")
    for x in v:
        if not (isinstance(x, dict) and ("distance_mm" in x or "region" in x)): continue
        if bad := [k for k in x if k not in ("region", "distance_mm")]: e.append(f"{wh}: unknown key {', '.join(map(json.dumps, bad))}; an entry is a region, or {{\"region\": ..., \"distance_mm\": ...}}")
        if "region" not in x: e.append(f"{wh}: distance_mm needs \"region\", the region it is measured from")
        if not (x.get("distance_mm") == "auto" or _pos(x.get("distance_mm"))): e.append(f"{wh}: distance_mm must be a number > 0 (mm around the region) or \"auto\" (0.4 x the mean wall thickness)")


def _check_supports(e, S, an, lds):  # gravity, a pressure that grows with depth, supports with a stiffness and supports that move (supports.py)
    mats = {"PART": S.get("material"), **{p.get("name"): p.get("material") for p in S.get("mating_parts") or [] if isinstance(p, dict)}}; bcs = [b for b in S.get("bcs") or [] if isinstance(b, dict)]; moves = {}
    for b in bcs:
        if not (ks := [k for k in STIFFNESS if k in b]): continue
        nm = f"bc {b.get('name') or json.dumps(b.get('region'))}"
        if len(ks) > 1 or not _pos(b[ks[0]]): e.append(f"{nm}: a support with a stiffness takes one of stiffness_N_per_mm (of the whole face) or stiffness_N_per_mm3 (per mm2 of the face), a number > 0, for every direction in dofs")
        if not isinstance(b.get("dofs"), list) or not set(map(str, b["dofs"])) <= {"1", "2", "3"}: e.append(f"{nm}: a support with a stiffness takes dofs 1 to 3")
        if bad := [k for k in ("coupling", "cyl") if k in b]: e.append(f"{nm}: a support with a stiffness cannot use {' or '.join(bad)}")
        if S.get("shell"): e.append(f"{nm}: a shell does not support a support with a stiffness")
        if an not in ("static", "modal", "buckle", "thermal_stress", *SHAKEN): e.append(f"{nm}: a support with a stiffness does not work in a {an} analysis")
        if S.get("topology"): e.append(f"{nm}: topology does not support a support with a stiffness")
    for wh, l in lds:
        ty = l.get("type") if isinstance(l, dict) else None
        if ty in ("gravity", "centrifugal", "move") and S.get("topology"): e.append(f"{wh}: topology does not support {ty} loads: " + ("a weaker part pushes back less against a support that moves, so the weakest layout would look like the best" if ty == "move" else "the load of the material that is removed would stay in the calculation, so the layout would be wrong"))
        if ty == "gravity":
            if not _dir(l.get("vector")): e.append(f'{wh}: {_SIZE["gravity"][1]}')
            elif sum(v * v for v in l["vector"]) < 100 ** 2: e.append(f"{wh}: gravity vector {l['vector']} is about {sum(v * v for v in l['vector']) ** .5 / 9810:.2g} g: it is in mm/s2, and 1 g is 9810")
            if "body" in l and l["body"] not in mats: e.append(f"{wh}: gravity body {l['body']!r} is not PART or a mating part")
            elif bad := [n for n, m in mats.items() if l.get("body", n) == n and not (isinstance(m, dict) and _pos(m.get("density_t_mm3")))]: e.append(f"{wh}: gravity needs density_t_mm3 > 0 on the material of {', '.join(map(str, bad))}")
        elif ty == "pressure" and "depth" in l:
            d = l["depth"]
            if not _keys(e, d, {"from", "down", "MPa_per_mm"}, f"{wh}: depth"): continue
            if not _vec(d.get("from")): e.append(f'{wh}: depth needs "from": a point [x, y, z] on the free surface, where the depth is 0')
            if "down" in d and not _dir(d["down"]): e.append(f"{wh}: depth.down must be 3 numbers, not all 0 (the direction the depth grows in; default [0, 0, -1])")
            if not _pos(d.get("MPa_per_mm")): e.append(f"{wh}: {_NO_DEPTH}")
            if "p_MPa" in l and not _num(l["p_MPa"]): e.append(f"{wh}: p_MPa, the pressure on the free surface, must be a number (default 0)")
        elif ty == "move":
            if an == "transient" or an not in ("static", "thermal_stress") and not wh.startswith("preload"): e.append(f"{wh}: a support that moves needs a static analysis, not {an}" + (' (or put it in "preload")' if an in ("modal", *SHAKEN) else "")); continue
            hit = [b for b in bcs if b.get("name") and b["name"] == l.get("support")]; v = l.get("vector")
            if len(hit) != 1: e.append(f"{wh}: move needs \"support\": the name of one bc" + (f" ({len(hit)} bcs are named {l.get('support')!r})" if hit else f"; no bc is named {l.get('support')!r}")); continue
            if not _dir(v): e.append(f'{wh}: move needs "vector": the distance [x, y, z] in mm the support moves, not all 0'); continue
            if bad := [k for k in ("coupling", "cyl", *STIFFNESS) if k in hit[0]]: e.append(f"{wh}: a support that moves cannot use {' or '.join(bad)}")
            if bad := ["xyz"[i] for i in range(3) if v[i] and i + 1 not in (hit[0].get("dofs") or [])]: e.append(f"{wh}: the support {l['support']} is not held in {', '.join(bad)}, so it cannot move there: add that direction to its dofs or set it to 0")
            k = (wh.split(" ")[0] if wh.startswith("steps") else "", l["support"])
            if k in moves: e.append(f"{wh}: {moves[k]} already moves the support {l['support']}; give one vector")
            moves[k] = wh


UNFINISHED = "not finished: "  # the start of the message for a load or a support nobody has given a size yet: the setup is a draft, not wrong. It is kept as it is (console/server.py save_setup), and only a solve refuses it
NO_LEVEL = "a steady thermal analysis needs a bc with temperature_C or a film load, or the temperature has no fixed level"
BUCKLE_PRE = 'buckle needs loads: the ones its factor multiplies ("preload" stays constant)'
BARE = "This file has only surfaces. Give it a thickness as a thin sheet, or join them into one solid in CAD."  # a STEP without a solid and no "shell" in the setup
NOT_YET = {BARE, "no bcs (rigid body motion)", "buckle needs loads", BUCKLE_PRE, "harmonic needs loads", "transient needs loads", NO_LEVEL, FREE_MODES}  # what else a draft may still lack
_XYZ = "[Fx, Fy, Fz] in N, not all 0"
_SIZE = {"force": (("vector",), f'needs "vector": {_XYZ}'), "distributed": (("vector",), f'needs "vector": {_XYZ}'), "bearing": (("force",), f'needs "force": {_XYZ}'), "remote": (("force", "moment"), 'needs "force" (N) or "moment" (N mm): 3 numbers, not all 0'),
         "pressure": (("p_MPa",), 'needs "p_MPa": a pressure in MPa, not 0 (positive pushes into the surface)'), "centrifugal": (("omega_rad_s", "rpm"), "needs omega_rad_s or rpm, not 0"), "base_accel": (("accel_g",), "needs accel_g (a number, in g), not 0"),
         "gravity": (("vector",), 'gravity needs "vector": the acceleration [x, y, z] in mm/s2, e.g. [0, 0, -9810] = 1 g downwards along z'), "move": (("vector",), 'move needs "vector": the distance [x, y, z] in mm the support moves, not all 0'),
         "film": (("h_W_m2K",), "film needs h_W_m2K > 0, the film coefficient in W/(m2 K) (still air 5 to 10, water 500 to 10000)"), "heat_flux": (("q_W_m2",), "heat_flux needs q_W_m2, a number in W/m2, not 0 (positive heats the part)"), "heat_power": (("power_W",), "heat_power needs power_W, a number in W, not 0 (positive heats the part)")}
_NO_DEPTH = "depth needs MPa_per_mm > 0, the pressure per mm of depth = density x g (fresh water 9.81e-6)"
def _blank(v): return v is None or isinstance(v, (int, float)) and v == 0 or isinstance(v, list) and all(isinstance(x, (int, float)) and x == 0 for x in v)
def _no_size(l):  # the keys of a load's size when none of them says more than 0; () for any other load
    if l.get("type") == "pressure" and "depth" in l: return ("MPa_per_mm",) if isinstance(l["depth"], dict) and _blank(l["depth"].get("MPa_per_mm")) else ()
    ks = _SIZE.get(l.get("type"), ((),))[0]; return ks if all(_blank(l.get(k)) for k in ks) else ()


def unfinished(S):
    """The loads and springs of a setup that have no size yet: [(message, dict that lacks it, key, a stand-in with which the rest can still be checked)].
    In "steps" a zero is a real answer when the same load has a size in another case: it is not there in this one. The same load has the
    same name, or, for a zero without a name, the same place: a rest case may write a bearing load as a force of 0."""
    an, D = S.get("analysis", "static"), lambda x: [d for d in x if isinstance(d, dict)] if isinstance(x, list) else []; out = []; steps = D(S.get("steps"))
    place = lambda l: json.dumps([l.get("region"), l.get("support")] if l.get("region") or l.get("support") else [l.get("type")], sort_keys=True); same = lambda l: json.dumps(l["name"]) if l.get("name") else place(l)
    sized = {k for s in steps for l in D(s.get("loads")) if not _no_size(l) for k in (same(l), place(l))}
    rows = [(f"loads[{i}]", l) for i, l in enumerate(D(S.get("loads"))) if an not in ("modal", "random", "shock")] + [(f"steps[{j}] loads[{i}]", l) for j, s in enumerate(steps) for i, l in enumerate(D(s.get("loads"))) if same(l) not in sized] \
        + [(f"preload.loads[{i}]", l) for i, l in enumerate(D(S["preload"].get("loads")) if isinstance(S.get("preload"), dict) else [])]
    for wh, l in rows:
        if not (ks := _no_size(l)): continue
        ty = l["type"]; k = next((k for k in ks if k in l), ks[-1]); say = f"{UNFINISHED}{wh} ({ty}{' on ' + json.dumps(l['region']) if 'region' in l else ''}): "
        if ks == ("MPa_per_mm",): out.append((say + _NO_DEPTH, l["depth"], ks[0], 1e-5)); continue
        held = next((b.get("dofs") for b in D(S.get("bcs")) if b.get("name") and b["name"] == l.get("support")), None) or [3]
        out.append((say + _SIZE[ty][1], l, k, [0, 0, -9810.0] if ty == "gravity" else [1e-3 * (i in map(str, held)) for i in "123"] if ty == "move" else [0, 0, 1.0] if k in ("vector", "force", "moment") else 1.0))
    for b in D(S.get("bcs")):
        for k in STIFFNESS:
            if k in b and _blank(b[k]): out.append((f"{UNFINISHED}bc {b.get('name') or json.dumps(b.get('region'))}: needs {k} > 0, how much force it takes to move it 1 mm", b, k, 1.0))
    return out


ADRIFT = ": it has no support and no joint to a held part. Add a support, or join it to the part it sits on."  # the end of assembly.drift_words: a body nobody has joined yet
ADRIFT_MORE = ": they have no support and no joint to a held part. Add a support to each, or join it to the part it sits on."  # the same for several


def material_gaps(S):
    """What the chosen analysis asks of the materials and they do not say, one message for each material. A body without any material is not named: no_material does that."""
    an, timed = S.get("analysis", "static"), "time" in S or S.get("analysis") == "transient"; heat = an in ("thermal", "thermal_stress"); out = []
    need = (["conductivity_W_mK"] if heat else []) + (["expansion_per_K"] if an == "thermal_stress" else []) + (["specific_heat_J_kgK"] if heat and timed else []) + (["density_t_mm3"] if (timed if heat else an not in ("static", "buckle", "frame")) else [])
    for wh, x in [("material", S.get("material")), *((f"mating part {m.get('name')}: material", m.get("material")) for m in S.get("mating_parts") or [] if isinstance(m, dict))]:
        if need and x and (wh == "material" or isinstance(x, str) or "E_MPa" not in x):  # the numbers of the list, as a run takes them
            import materials
            try: x = materials.fill(x)
            except ValueError: continue  # an unknown name: the engine says so
        if not isinstance(x, dict) or not x: continue
        have = set(x) if an == "modal" else set(x) | {k for r in x.get("by_temperature") or [] if isinstance(r, dict) for k in r} | set(x.get("orthotropic") or {})
        if miss := [k for k in need if k not in have or k == "density_t_mm3" and k in x and not _pos(x[k])]: out.append(f"{an}{' over time' if timed else ''} needs {', '.join(f'{wh}.{k}' for k in miss)}")
    return out


# a number the chosen analysis or a load asks of a material, and a joint that needs a load before it is closed: the person chooses the analysis and the joint first and gives the rest after
STILL_TO_GIVE = re.compile(r'^[a-z_]+(?: over time)? needs (?:mating part .*?: )?material\.[a-z]|needs density_t_mm3 > 0 on the material of |^contact, bolt and pin connections need .* or a "preload" block|^a bolt in a transient analysis is tightened before')


def draft(errors):
    """True when a setup is only not finished: it can be kept as it is, and nothing in it is wrong."""
    return not mistakes(errors)


def mistakes(errors):
    """Those of the messages that name something wrong, and not only something still to do."""
    return [e for e in errors if not (e in NOT_YET or e.startswith(UNFINISHED) or e.endswith((NO_MATERIAL, ADRIFT, ADRIFT_MORE)) or STILL_TO_GIVE.search(e))]


def no_level(S):
    """A steady heat setup in which nothing sets a temperature yet: the server waits for it, a solve refuses it."""
    return S.get("analysis") in ("thermal", "thermal_stress") and "time" not in S and not any("temperature_C" in b for b in S.get("bcs") or [] if isinstance(b, dict)) and not any(isinstance(l, dict) and l.get("type") == "film" for t in (S, *(S.get("steps") or [])) if isinstance(t, dict) for l in t.get("loads") or [])


def _check_combinations(e, S):  # load cases added up with factors (combine.py)
    C, sn = S["combinations"], [s.get("name") for s in S.get("steps") or [] if isinstance(s, dict)]
    if not isinstance(C, list) or not C or not all(isinstance(c, dict) for c in C): e.append('combinations must be a list of {"name": "ULS", "factors": {"<step>": 1.35, ...}}'); return
    if not sn: e.append('combinations add up load cases: name each case in "steps"'); return
    if not separate_cases(S):
        cn = [f"the {c['type']} {c.get('name') or ''}".strip() for c in S.get("connections") or [] if isinstance(c, dict) and c.get("type") in ("contact", "bolt")]
        e.append("combinations need a linear part, where stresses add up, and " + (f"{cn[0]} makes" if cn else "plasticity, large deflection or rubber make") + " it nonlinear: give each combination a step of its own with all its loads"); return
    seen = set(sn)
    for i, c in enumerate(C):
        wh = f"combination {c.get('name') or i + 1}"
        if not _keys(e, c, {"name", "factors"}, wh): continue
        if not isinstance(c.get("name"), str) or not c["name"]: e.append(f"{wh}: it needs a name")
        elif c["name"] in seen: e.append(f"{wh}: the name is taken by another step or combination")
        seen.add(c.get("name") if isinstance(c.get("name"), str) else None); f = c.get("factors")
        if not isinstance(f, dict) or not f or not all(map(_num, f.values())) or not any(f.values()): e.append(f'{wh}: factors must be {{"<step>": number, ...}} with one that is not 0')
        elif bad := [k for k in f if k not in sn]: e.append(f"{wh}: no step is named {', '.join(map(repr, bad))}; the steps are {', '.join(map(str, sn))}")


def _missing(m): import strength; return strength.missing(m)  # imported here: strength needs viz


def _has_yield(m, an):  # a yield strength, as one value or, where the rows are read, by temperature (the rows themselves are checked with the material)
    if m.get("brittle") is True or "orthotropic" in m: return True  # judged by strengths of its own: strength.problems asks for them
    if "hyperelastic" in m: return False  # strength.limit
    rows = m.get("by_temperature") if an in ("thermal", "thermal_stress") else None
    return _pos(m.get("yield_MPa")) or "yield_MPa" not in m and isinstance(rows, list) and any(isinstance(r, dict) and ("yield_MPa" in r or "plastic_curve" in r) for r in rows)


def linear_only(S):
    """The sentence that refuses a topology optimization of a setup its linear solve cannot stand for, else None."""
    m = S.get("material") if isinstance(S.get("material"), dict) else {}; nl = S.get("nonlinear") if isinstance(S.get("nonlinear"), dict) else {}
    why = [k for k in ("hyperelastic", "orthotropic") if k in m] + [f"nonlinear.{k}" for k, v in nl.items() if v is True]
    return f"topology optimization solves a linear, isotropic part and cannot use {' or '.join(why)}: remove it for the optimization" if why else None


def check_setup(S):
    """The problems of the keys of CONTRACT.md "More analyses", one message per wrong key or value, read before the engine's own setup checks. A
    setup that uses none of these keys gives []."""
    e, an = [], S.get("analysis", "static")
    if an not in ANALYSES: return []  # engine.validate names the known ones
    new = an in _LOADS_OF; timed = "time" in S
    for k in S:
        if k not in _TOP: e.append(f"unknown key {json.dumps(k)}" + (f"; did you mean {json.dumps(w)}?" if (w := _typo(k, _TOP)) else f"; a setup takes {', '.join(sorted(_TOP))}"))
    for k, (known, where) in _BLOCKS.items():
        if k not in S: continue
        if an not in where: e.append(f'"{k}" is only read by the analyses {", ".join(where)}, not by {an}'); continue
        _keys(e, S[k], known, f'"{k}"')
    d_ = lambda k: S[k].items() if isinstance(S.get(k), dict) else ()
    for wh, x, known in [("mesh", S.get("mesh"), _MESH), ("convergence", S.get("convergence"), _CONVERGENCE), ("criteria", S.get("criteria"), set().union(*_CRITERIA.values(), {"buckle_required"})),
                         *((f"probe {k}", p, _PROBE) for k, p in d_("probes")), *((f"step {s.get('name') or i + 1}", s, _STEP) for i, s in enumerate(S.get("steps") or []) if isinstance(s, dict))]:
        if isinstance(x, dict): _keys(e, x, known, wh)
    B = {k: S[k] if isinstance(S.get(k), dict) else {} for k in _BLOCKS}
    if e: return e
    if new:  # the older analyses keep their own checks in engine.validate
        if S.get("steps"): e.append(f'"steps" needs a static analysis, not {an}')
        for k in ("shell", "fatigue", "fdm", "topology", "optimize"):
            if S.get(k): e.append(f'"{k}" is not available with the analysis {an}')
    # materials
    m = S.get("material") if isinstance(S.get("material"), dict) else {}
    mps = [p for p in S.get("mating_parts") or [] if isinstance(p, dict)]
    mats = [("material", m)] + [(f"mating part {p.get('name')}: material", p["material"]) for p in mps if isinstance(p.get("material"), dict)]
    cr = S.get("criteria") if isinstance(S.get("criteria"), dict) else {}; pb = (S.get("probes") or {}).get(cr.get("stress_probe")) if isinstance(S.get("probes"), dict) and isinstance(cr.get("stress_probe"), str) else None
    for i, (wh, x) in enumerate(mats):
        _check_material(e, x, wh, an)
        if {"brittle", "orthotropic", "strength_MPa"} & set(x): import strength; e += strength.problems(S, x, wh, an, "sf_required" in (cr if i == 0 else next((p["criteria"] for p in mps if p.get("material") is x and isinstance(p.get("criteria"), dict)), {})), pb if i == 0 and isinstance(pb, dict) else None)
    for k, ks in (("fatigue", ("Sf_MPa", "Sut_MPa", "sf_required")), ("criteria", ("sf_required",)), ("mesh", ("size_mm", "refine", "curvature_pts"))): _numbers(e, S.get(k), ks, k)
    if "bolts" in S or "welds" in S: import joints; e += joints.problems(S, an, _typo)
    # nonlinear
    nl = B["nonlinear"]; hot = lambda x: any("plastic_curve" in r for r in x.get("by_temperature") or [] if isinstance(r, dict))
    for k, v in nl.items():
        if k == "max_increments":
            if isinstance(v, bool) or not isinstance(v, int) or not 10 <= v <= 1000: e.append("nonlinear.max_increments must be a whole number from 10 to 1000")
        elif not isinstance(v, bool): e.append(f"nonlinear.{k} must be true or false")
    if nl.get("plasticity") is True:
        if an not in ("static", "thermal_stress", "transient"): e.append(f"nonlinear.plasticity needs a static, thermal_stress or transient analysis, not {an}")
        elif not any("plastic_curve" in x or an == "thermal_stress" and hot(x) for _, x in mats): e.append("nonlinear.plasticity needs a plastic_curve on at least one material: [[true stress in MPa, plastic strain], ...]" + (f". The curves in by_temperature are read by a thermal_stress analysis only, not by {an}" if any(hot(x) for _, x in mats) else ""))
    if nl.get("large_deflection") is True and an in ("modal", "harmonic", "random", "shock") and "preload" not in S: e.append(f'nonlinear.large_deflection with a {an} analysis acts on its preload step: add "preload"')
    for wh, x in mats:
        k = next((k for k in ("hyperelastic", "orthotropic") if k in x), None)
        if k == "hyperelastic" and S.get("shell"): e.append("shell does not support a hyperelastic material")
        if S.get("shell") and isinstance(d := x.get("direction"), dict) and "axis" in d: e.append(f'{wh}.direction: a shell takes {{"x", "y"}}: x is laid into the sheet and follows its bends (for a tube x is its axis)')
        if k and nl.get("plasticity") is True and ("plastic_curve" in x or hot(x)): e.append(f"{wh}: {'a' if k == 'hyperelastic' else 'an'} {k} material cannot yield, so remove its plastic_curve (or remove {k})")
        if k and wh == "material" and S.get("fatigue"): e.append(f"fatigue holds the stress against one fatigue strength, and {'a rubber' if k == 'hyperelastic' else 'a material that differs from direction to direction'} has none: leave fatigue out")
    if nl.get("plasticity") is True and S.get("fatigue"): e.append("fatigue is judged on elastic stress and cannot be combined with nonlinear.plasticity: run the two as separate parts")
    if S.get("topology") and (x := linear_only(S)): e.append(x)
    # what every thermal, vibration and transient run needs of the materials
    e += material_gaps(S) if new else []
    # time, thermal
    t = B["time"]
    if timed:
        if not _pos(t.get("end_s")): e.append("time.end_s must be a number > 0 (seconds)")
        if not (_pos(t.get("dt_s")) and t["dt_s"] <= t.get("end_s", 0)): e.append("time.dt_s must be a number > 0 and at most time.end_s: the longest time step the solver may take, in seconds")
        o = t.get("outputs", 20)
        if not (isinstance(o, int) and not isinstance(o, bool) and 1 <= o <= 1000 or isinstance(o, list) and o and all(map(_pos, o)) and all(a < b for a, b in zip(o, o[1:])) and _num(t.get("end_s")) and o[-1] <= t["end_s"]): e.append("time.outputs must be a number of evenly spaced result times (1 to 1000), or a rising list of times in seconds up to time.end_s")
    elif an == "transient": e.append('transient needs "time": {"end_s", "dt_s"}')
    for k, v in B["thermal"].items():
        if not _num(v): e.append(f"thermal.{k} must be a temperature in degrees C")
    # supports and loads
    bcs = [b for b in S.get("bcs") or [] if isinstance(b, dict)]
    for b in bcs:
        nm = b.get("name") or json.dumps(b.get("region"))
        if "temperature_C" in b:
            if an not in ("thermal", "thermal_stress"): e.append(f"bc {nm}: temperature_C needs a thermal or thermal_stress analysis, not {an}")
            elif not (_num(b["temperature_C"]) or timed and _table(b["temperature_C"], _nonneg)): e.append(f"bc {nm}: temperature_C must be a number in degrees C" + (", or a table [[seconds, degrees C], ...]" if timed else " (a table over time needs \"time\")"))
        if an == "thermal" and (bad := [k for k in b if k not in ("region", "name", "temperature_C")]): e.append(f"bc {nm}: a bc of a thermal analysis takes region, temperature_C and name, not {', '.join(bad)}")
        elif new and (bad := [k for k in b if k not in BC_KEYS | {"temperature_C"}]): e.append(f"bc {nm}: unknown key {', '.join(map(json.dumps, bad))}; a bc takes {', '.join(sorted(BC_KEYS))}" + (", temperature_C" if an == "thermal_stress" else ""))
        elif new and not any(k in b for k in ("dofs", "temperature_C")): e.append(f"bc {nm}: needs dofs" + (" or temperature_C" if an == "thermal_stress" else ""))
    pre = B["preload"].get("loads", [])
    if "preload" in S:
        if "loads" not in B["preload"] or not isinstance(pre, list): e.append('preload needs "loads": [...] (an empty list when only bolts load the part)'); pre = []
        elif not pre and not any(isinstance(c, dict) and c.get("type") == "bolt" for c in S.get("connections") or []): e.append("preload has no loads and the setup has no bolt: nothing is preloaded")
    pre_ok = MECH_LOADS if an != "buckle" else tuple(x for x in MECH_LOADS if x != "remote")  # a remote load needs a coupling, which a buckling run does not take
    lds = [(f"loads[{i}]", l, _LOADS_OF.get(an, MECH_LOADS)) for i, l in enumerate(S.get("loads") or [])] + [(f"preload.loads[{i}]", l, pre_ok) for i, l in enumerate(pre)]
    lds += [(f"steps[{j}] loads[{i}]", l, MECH_LOADS) for j, s in enumerate(S.get("steps") or []) if isinstance(s, dict) for i, l in enumerate(s.get("loads") or [])]
    _check_supports(e, S, an, [(wh, l) for wh, l, _ in lds])
    if "combinations" in S: _check_combinations(e, S)
    for wh, l, ok in lds:
        if not isinstance(l, dict) or l.get("type") not in LOAD_KEYS:  # an unknown type under today's analyses is engine.validate's message
            if new or wh.startswith("preload"): e.append(f"{wh}: type must be one of {', '.join(ok)}" if ok else f"{wh}: a {an} analysis takes no loads (its input is the \"{an}\" block)")
            continue
        ty = l["type"]
        if ty not in ok: e.append(f"{wh}: a {an} analysis takes no loads (its input is the \"{an}\" block)" if not ok else f"{wh}: a {ty} load does not go into {'a preload step' if wh.startswith('preload') else f'a {an} analysis'}; use one of {', '.join(ok)}"); continue
        phase_ok = an == "harmonic" and wh.startswith("loads")
        if "curve" in l:
            if not timed: e.append(f'{wh}: "curve" (a factor over time) needs "time"')
            elif not _table(l["curve"], _nonneg): e.append(f"{wh}: curve must be a table [[seconds, factor], ...] with rising times")
        if "phase_deg" in l and not (phase_ok and _num(l["phase_deg"])): e.append(f"{wh}: phase_deg must be a number of degrees" if phase_ok else f"{wh}: phase_deg needs a harmonic analysis")
        if ty in HEAT_LOADS + ("base_accel",) or new or wh.startswith("preload"):
            known = LOAD_KEYS[ty] | LOAD_COMMON | {"curve", "phase_deg"}
            if bad := [k for k in l if k not in known]: e.append(f"{wh}: unknown key {', '.join(map(json.dumps, bad))}; a {ty} load takes {', '.join(sorted(LOAD_KEYS[ty] | LOAD_COMMON))}")
        if ty not in ("centrifugal", "gravity", "move", "base_accel", "heat_power") and "region" not in l: e.append(f'{wh}: a {ty} load needs "region"')
        if ty == "film":
            if not _pos(l.get("h_W_m2K")): e.append(f'{wh}: {_SIZE["film"][1]}')
            if not (_num(l.get("sink_C")) or timed and _table(l.get("sink_C"), _nonneg)): e.append(f"{wh}: film needs sink_C, the temperature of the fluid in degrees C" + (" or a table [[seconds, degrees C], ...]" if timed else ""))
        elif ty == "heat_flux" and not _num(l.get("q_W_m2")): e.append(f"{wh}: heat_flux needs q_W_m2, a number in W/m2 (positive heats the part)")
        elif ty == "heat_power":
            if not _num(l.get("power_W")): e.append(f"{wh}: heat_power needs power_W, a number in W (positive heats the part)")
            if ("region" in l) == ("body" in l): e.append(f'{wh}: heat_power needs exactly one of "region" (spread over a face) or "body" (spread through a body: PART or a mating part name)')
        elif ty == "base_accel" and not (_num(l.get("accel_g")) and _dir(l.get("direction"))): e.append(f"{wh}: base_accel needs accel_g (a number, in g) and direction (3 numbers, not all 0)")
    if no_level(S): e.append(NO_LEVEL)
    if an in ("harmonic", "transient") and not S.get("loads") and not (an == "transient" and "preload" in S): e.append(f"{an} needs loads")
    # vibration blocks
    if an in SHAKEN:
        if not (isinstance(S.get("modes"), int) and not isinstance(S["modes"], bool) and S["modes"] >= 1): e.append(f"{an} needs modes >= 1 (the number of natural frequencies it is built from)")
        b = B[an]
        if an not in S: e.append(f'{an} needs the block "{an}": {{{", ".join(sorted(_BLOCKS[an][0]))}}}')
        elif an == "harmonic":
            if not (_nonneg(b.get("f_min_Hz")) and _num(b.get("f_max_Hz")) and b["f_min_Hz"] < b["f_max_Hz"]): e.append("harmonic needs f_min_Hz >= 0 and f_max_Hz above it")
            if not (isinstance(b.get("points", 20), int) and 2 <= b.get("points", 20) <= 500): e.append("harmonic.points must be a whole number from 2 to 500 (frequencies between two natural frequencies)")
        else:
            if not _dir(b.get("direction")): e.append(f"{an}.direction must be 3 numbers, not all 0 (the direction the supports shake in)")
            tk = "psd_g2_Hz" if an == "random" else "spectrum_g"
            if not _table(b.get(tk), _pos, _pos, 2): e.append(f"{an}.{tk} must be a table [[Hz, {'g2/Hz' if an == 'random' else 'g'}], ...] of 2 rows or more, rising in Hz, values > 0")
            if b.get("combine", "srss") not in ("srss", "cqc", "abs", "nrl"): e.append(f"shock.combine must be srss, cqc, abs or nrl, got {b['combine']!r}")
    if an in ("harmonic", "random", "shock", "transient"):
        d = B["damping"]; ray = {"alpha_per_s", "beta_s"} & set(d); two = {"f1_Hz", "f2_Hz"} & set(d)
        if bad := [k for k, v in d.items() if not _nonneg(v)]: e.append(f"damping.{', damping.'.join(bad)} must be a number >= 0")
        elif d.get("ratio", 0) >= 1: e.append("damping.ratio must be below 1 (0.02 = 2 percent of critical)")
        elif an != "transient" and (ray or two): e.append(f"{an} takes damping.ratio only")
        elif an == "transient" and (ray and (two or "ratio" in d) or two and not (len(two) == 2 and "ratio" in d and 0 < d["f1_Hz"] < d["f2_Hz"]) or "ratio" in d and not two): e.append("transient damping takes alpha_per_s and beta_s, or ratio with f1_Hz and f2_Hz (the ratio holds at those two frequencies)")
        elif an != "transient" and "ratio" not in d and "damping_ratio" not in m: e.append(f"{an} needs damping.ratio (or material.damping_ratio); 0.02 is common for bolted metal parts")
    # several bodies in one STEP, results per part
    if "part_solid" in S and not (isinstance(S["part_solid"], int) and S["part_solid"] >= 1): e.append("part_solid must be the number of a solid in the STEP file, from 1")
    for p in mps:
        if "solid" in p:
            if not (isinstance(p["solid"], int) and p["solid"] >= 1): e.append(f"mating part {p.get('name')}: solid must be the number of a solid in the STEP file, from 1")
        if "criteria" in p:
            if _keys(e, p["criteria"], {"sf_required", "exclude"}, f"mating part {p.get('name')}: criteria"):
                if "sf_required" in p["criteria"] or not p["criteria"].get("exclude"):  # a list of places alone needs no factor of its own
                    if not _pos(p["criteria"].get("sf_required")): e.append(f"mating part {p.get('name')}: criteria.sf_required must be > 0")
                    if not _has_yield(p.get("material") or {}, an): e.append(f"mating part {p.get('name')}: {_missing(p.get('material'))}")
                _check_exclude(e, p["criteria"].get("exclude") or [], f"mating part {p.get('name')}: criteria.exclude")
    for c in S.get("connections") or []:
        if isinstance(c, dict) and "conductance_W_m2K" in c and not (c.get("type") == "contact" and an in ("thermal", "thermal_stress") and _pos(c["conductance_W_m2K"])): e.append(f"connection {c.get('name')}: conductance_W_m2K must be a number > 0 on a contact of a thermal or thermal_stress analysis")
    # probes and criteria: today's fields and criteria of the older analyses stay with engine.validate
    for n, p in (S.get("probes") or {}).items():
        if not isinstance(p, dict) or not (new or p.get("field") in ("T", "HFL", "A", "E", "PE") or "time" in p): continue
        f = p.get("field")
        if f == "F" and an in SHAKEN:
            if not (isinstance(p.get("mode"), int) and isinstance(S.get("modes"), int) and 1 <= p["mode"] <= S["modes"]): e.append(f"probe {n}: mode must be a number from 1 to modes")
            continue
        if f not in FIELDS or an not in FIELDS[f][1]: e.append(f"probe {n}: a {an} analysis has no field {f!r}; use one of {', '.join(k for k, v in FIELDS.items() if an in v[1])}"); continue
        if p.get("comp") not in FIELDS[f][0]: e.append(f"probe {n}: field {f} has the components {', '.join(FIELDS[f][0])}, not {p.get('comp')!r}")
        if an in ("random", "shock") and p.get("comp") in ("s1", "s3"): e.append(f"probe {n}: a principal stress has no {'RMS value' if an == 'random' else 'combined peak'} (its direction differs from mode to mode); use mises or a stress component")
        if f == "PE" and nl.get("plasticity") is not True: e.append(f'probe {n}: plastic strain needs "nonlinear": {{"plasticity": true}}')
        if "region" not in p or p.get("reduce") not in ("mean", "max", "min", "maxabs", "value"): e.append(f"probe {n}: needs region and reduce (mean, max, min, maxabs or value)")
        if "time" in p and not (timed and (p["time"] in ("max", "min") or _nonneg(p["time"]) and p["time"] <= t.get("end_s", 0))): e.append(f'probe {n}: time must be a time in seconds up to time.end_s, "max" or "min", in an analysis over time')
    cr = S.get("criteria")
    if isinstance(cr, dict): _check_exclude(e, cr.get("exclude") or [], "criteria.exclude")
    if isinstance(pb, dict) and an not in ("modal", "buckle", "thermal"):  # those three judge no stress
        import strength
        if msg := strength.probe_problem(m, cr["stress_probe"], pb): e.append(msg)
    if isinstance(cr, dict) and cr and (new or {"T_max_C", "plastic_strain_max", "sigma", "keep_away"} & set(cr)):
        known = _CRITERIA.get(an) or {"stress_probe", "sf_required", "exclude", "plastic_strain_max"} if an != "buckle" else {"buckle_required"}
        _keys(e, cr, known, "criteria", f"a {an} analysis takes")
        for k in ("T_max_C", "plastic_strain_max", "sigma"):
            if k in cr and k in known and not (_num(cr[k]) if k == "T_max_C" else _pos(cr[k])): e.append(f"criteria.{k} must be a number" + ("" if k == "T_max_C" else " > 0"))
        if "keep_away" in cr and an == "modal":
            L = cr["keep_away"]
            if not isinstance(L, list) or not L or not all(isinstance(x, dict) and set(x) == {"hz", "pct"} and _pos(x["hz"]) and _pos(x["pct"]) and x["pct"] < 100 for x in L): e.append('criteria.keep_away must be a list of {"hz": a frequency > 0, "pct": how far to stay away from it, above 0 and under 100}')
        if "plastic_strain_max" in cr and nl.get("plasticity") is not True: e.append('criteria.plastic_strain_max needs "nonlinear": {"plasticity": true}')
        if new and ({"stress_probe", "sf_required"} & set(cr) or not {"T_max_C", "plastic_strain_max"} & set(cr)) and "sf_required" in known:
            if cr.get("stress_probe") not in (S.get("probes") or {}): e.append(f"criteria.stress_probe {cr.get('stress_probe')!r} is not in probes")
            if not _pos(cr.get("sf_required")): e.append("criteria.sf_required must be > 0" + (" (leave out stress_probe to judge only by plastic_strain_max or T_max_C)" if {"T_max_C", "plastic_strain_max"} & set(cr) else ""))
            if not _has_yield(m, an): e.append(_missing(m))
    return e
