"""Local MCP server for the FEA engine (mcp 2.x MCPServer). Run from the repository folder: python mcp_server.py (streamable HTTP on 127.0.0.1:8081/mcp) or python mcp_server.py --stdio
Tools: get_workflow, status, get_setup, create_upload, import_step, add_mating_part, split_assembly, inspect_part, get_dfm_rules, hand_calc, submit_job, get_dimensions, update_part, edit_step, create_part, rebuild_part, optimize_size, optimize_topology, check_dfm, export_part, manufacturing_options,
job_status, job_results, list_parts, cancel_job, list_materials, save_material, delete_material, solve_frame, export_results, and the Questions flow (ask_question, record_answer, get_answers, get_notes, reply_to_note, set_status), mark_face, show_concepts (concept sketches).
Prompts: design_part, analyse_part, dfm_audit, assembly_check, topology_optimization, multiphysics_check, design_iteration. Resources: ratchet://guide/{chapter}, ratchet://dfm/index, ratchet://dfm/{process}, ratchet://workflow/design-loop, ratchet://examples/index, ratchet://examples/{name}. Upload routes: GET/PUT/POST /u/<ticket> (the CAD bridge PUTs to them).
There is no AI on this server: the user's own AI client drives these tools. The user answers Questions with a click on the part's page, or in the AI chat while that page is closed (record_answer stores the answer).
One user, one PC: there are no accounts and no sign-in. The HTTP server binds loopback only and refuses a foreign Host or Origin header (DNS-rebinding protection).
Parts are the console's (console/server.py), so the web viewer shows the same parts. Env: MCP_PORT (8081), PARTS_DIR, CONSOLE_PORT (8080, viewer links)."""
import asyncio, atexit, contextlib, functools, hashlib, html, io, json, math, os, re, secrets, shutil, subprocess, sys, tempfile, threading, time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import xml.etree.ElementTree as ET

import PIL.Image, pydantic

try:
    import resvg_py
except ImportError:
    resvg_py = None

HERE =Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "console"))
import cadreads, check, contract, setuppic, connections, flags, cadscript, combine, dfm, dims, estimate, events, filetypes, handcalc, harness, jobs, joints, lighten, live, materials, mymaterials, oskit, partfmt, partzip, rawout, referrals, space, split, stepedit, strength, studio, supports, zones
from lighten import num
import server as console  # part_dirs, PARTS, MAX_UPLOAD, wj/rj (has a __main__ guard)
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response

HOST = "127.0.0.1"  # loopback only: the server has no sign-in, so nothing else may reach it
PORT = int(os.environ.get("MCP_PORT", "8081"))
BASE = f"http://{HOST}:{PORT}"
CONSOLE_URL = (os.environ.get("CONSOLE_URL") or f"http://{HOST}:{os.environ.get('CONSOLE_PORT') or os.environ.get('PORT') or '8080'}").rstrip("/")  # ratchet.py passes CONSOLE_URL; the stdio server takes the console's PORT (.env, via contract)
PART_RE, MAX_UPLOAD = console.PART_RE, console.MAX_UPLOAD
TICKET_TTL = 3600
ALLOWED_HOSTS = [f"127.0.0.1:{PORT}", f"localhost:{PORT}", f"[::1]:{PORT}"]
ALLOWED_ORIGINS = [f"http://{h}" for h in ALLOWED_HOSTS]
MATE_RE, MAX_MATING = re.compile(r"^[A-Z][A-Z0-9_]{0,23}$"), 5  # a Mating Part's name is also its file name inputs/<NAME>.step
EXPORT_TARGETS = ("neutral", "fusion", "onshape", "solidworks", "freecad")  # keep equal to export.TARGETS (test_mcp checks; export.py reads sys.argv at import, so no import)
OPT_KEYS = {"params", "objective", "runs", "confirm", "limits", "round"}
STAGE_RC1 = {"topo": "topology stopped at max_iter without converging (the layout is not settled; nothing was rebuilt)", "engine": "the confirming solve failed a check, the safety factor or convergence of the rebuilt part; DFM and export still ran on the rebuilt part (see the dfm lines and export_part)",
             "dfm": "the rebuilt part violates a DFM Hard Rule (dfm.json lists them), or the DFM tool failed (run check_dfm again); the confirming solve ran and its results are kept",
             "export": "an exported file does not match the analysed volume (a warning: the files are written and export/check.json names the file), or the export tool failed (run export_part again); the optimised part and its results are kept",
             "size": "size optimisation found no confirmed feasible design (no feasible coarse run, no sensitivity to cad/params.json, or fine confirm failed; see optimize/size.json via job_results)"}
RC_MEANING = {0: "finished", 1: "finished, but a check, the safety factor or convergence failed (results exist)", 2: "tool failure (CAD script, gmsh, ccx or parsing)",
              5: "invalid setup.json or missing cad/part.py (fix the setup and submit again)"}
COARSE = "This mesh is too coarse at the stress peak to judge it: the real peak can be much higher and the safety factor much lower. Do not decide on this number; run the full check."  # level.json too_coarse (trust.py)
STIFF = "This mesh is too coarse to bend like the real part: it probably moves more than the displacement above says. Do not decide on that displacement; run the full check."  # level.json too_stiff (trust.py)
DISCLAIMER = "Not a certified analysis. Check convergence and singularities (stress at point loads and sharp supports grows with mesh refinement) before relying on it."
DISCLAIMERS = {"modal": "Not a certified analysis. Check that the frequencies converged between mesh levels and that the supports are as stiff as the real mounting (a softer mount lowers every frequency) before relying on it.",
               "buckle": "Not a certified analysis. Check that the buckling factors converged between mesh levels; a linear buckling factor ignores imperfections and plasticity, so the real collapse load is lower.",
               "thermal": "Not a certified analysis. The temperatures are only as good as the film coefficients and heat loads that were given; radiation is not modelled. Check that the temperatures converged between mesh levels before relying on them.",
               "transient": "Not a certified analysis. The motion depends on the time step, the damping and the load curves that were given. Check that the history no longer changes between mesh levels (they also differ in time step) and that stress converged before relying on it.",
               **dict.fromkeys(("harmonic", "random", "shock"), "Not a certified analysis. The response is built from the natural frequencies and the damping ratio of the setup: at a resonance it grows as 1 / damping, so use a measured or agreed ratio. Check that enough modes were used and that stress converged (a peak at a sharp support grows with mesh refinement) before relying on it.")}  # a run with no stress output gets no stress-singularity caveat

GUIDE = HERE / "guide"  # what get_workflow hands out: core.md first, then one chapter per kind of analysis (CONTRACT.md stays the developer's reference)
CHAPTERS = {"loads": "static steps combinations supports bcs", "mesh": "convergence exclude", "modal": "frequencies frequency", "buckle": "buckling", "vibration": "harmonic random shock damping preload",
            "nonlinear": "plasticity plastic plastic_curve large_deflection rubber hyperelastic orthotropic", "transient": "motion", "heat": "thermal thermal_stress temperature", "assembly": "mating_parts part_solid solids connections contact bonded bolt pin", "joints": "bolts welds weld fasteners", "sheet-metal": "shell shells sheet_metal", "frame": "frames truss solve_frame",
            "fatigue": "", "print": "fdm am_fdm", "design": "concepts dfm cad update_part", "optimize": "optimise topology size optimize_size optimize_topology"}  # chapter: the other words it answers to
WORKFLOW = (GUIDE / "core.md").read_text(encoding="utf-8")
INSTRUCTIONS = ("Ratchet: finite-element analysis (FEA) of mechanical parts on the user's own PC. Units mm, N, MPa, tonne/mm3. Call get_workflow first: it gives the order of steps and the setup format, "
                "and names the chapter to read for each kind of analysis. In short: import_step (after an upload: inspect_part), then ask_question for every load, support or material the user has not given (never invent one), "
                "submit_job, job_results. Results are estimates, not a certified analysis.")

jread = console.rj


def sha(tok): return hashlib.sha256(tok.encode()).hexdigest()  # upload tickets are stored hashed


_TB_HEADER = re.compile(r"^\s*(Traceback \(most recent call last\):|During handling of the above exception,|The above exception was the direct cause of)")
_TB_FILE = re.compile(r'^\s*File ".*", line \d+')
_TB_CARET = re.compile(r"^\s*[~^]+\s*$")


def _clean_err(text, tail_n=8, hint=""):
    """Strip Python traceback frames/noise from subprocess or log error text, keep the last tail_n meaningful lines, and append an optional recovery hint."""
    kept, in_frame = [], False
    for raw in str(text or "").splitlines():
        line = _COLOUR.sub("", raw).rstrip()
        if not line.strip():
            in_frame = False
            continue
        if _TB_HEADER.match(line):
            in_frame = True
            continue
        if _TB_FILE.match(line):
            in_frame = True
            continue
        if in_frame:
            if line[0].isspace() or _TB_CARET.match(line):
                continue
            in_frame = False
        kept.append(line)
    out = "\n".join(kept[-tail_n:]) if kept else "no output"
    return f"{out}\nHint: {hint}" if hint else out


async def _run_script(script, *args, timeout, ok_rcs=(0,), label="the command", tail=8, hint=""):
    p = await asyncio.create_subprocess_exec(sys.executable, str(HERE / script), *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, **oskit.new_group())
    try: out = (await asyncio.wait_for(p.communicate(), timeout))[0].decode("utf-8", "replace")
    except asyncio.TimeoutError:
        await asyncio.to_thread(oskit.kill_tree, p.pid)  # the script's own mesher or solver children too, not only the script
        raise ToolError(f"{label} timed out after {timeout} s" + (f". {hint}" if hint else ""))
    if p.returncode not in ok_rcs: raise ToolError(f"{label} failed:\n" + _clean_err(out, tail_n=tail, hint=hint))
    return p.returncode, out


def bad_args(name, ex):
    """One plain sentence per argument of tool name that is missing or has the wrong form, from the validation error ex."""
    by = {}
    for q in ex.errors(include_url=False): by.setdefault(str(q["loc"][0]) if q["loc"] else name, []).append(q)
    return " ".join(f"{name} needs {k}." if qs[0]["type"] == "missing" else
                    f"{k} is {json.dumps(qs[0]['input'], default=str)[:80]}: " + " or ".join(dict.fromkeys(q["msg"][:1].lower() + q["msg"][1:] for q in qs)).replace("input should", "it should") + "." for k, qs in by.items())


class Server(MCPServer):
    async def call_tool(self, name, arguments, context=None):
        try: return await super().call_tool(name, arguments, context)
        except ToolError as ex:
            if isinstance(v := ex.__cause__, pydantic.ValidationError) and v.title == f"{name}Arguments": raise ToolError(bad_args(name, v)) from None
            raise


mcp = Server("ratchet", instructions=INSTRUCTIONS)

_seen_at = 0.0
TOOL_MSG = {"get_workflow": "Reading the workflow", "get_dfm_rules": "Reading upfront DFM rules", "hand_calc": "Running a classical hand calculation", "inspect_part": "Reading the part geometry",
            "submit_job": "Reading the setup and starting the check", "update_part": "Updating the geometry and the stress preview", "get_dimensions": "Reading the dimensions", "edit_step": "Editing the part", "job_status": "Checking the run", "job_results": "Reading the results",
            "ask_question": "Writing a question for you", "record_answer": "Recording your answer", "get_answers": "Reading your answers",
            "get_notes": "Reading your notes", "reply_to_note": "Answering a note", "show_concepts": "Drawing the concept sketches", "mark_face": "Pointing at a face",
            "optimize_size": "Starting the parametric size optimisation", "optimize_topology": "Starting the topology optimisation",
            "check_dfm": "Checking manufacturability", "export_part": "Exporting the CAD files", "export_results": "Writing the raw result files", "manufacturing_options": "Looking up where it can be made", "cancel_job": "Cancelling the run"}


def end_agent(pd, tool, ok):
    """The call has ended: the page takes its line down soon after, and says so when it did not work. A face it points at stays."""
    a = jread(pd / ".mcp" / "agent.json") or {}
    if a.get("tool") != tool: return  # another call has begun meanwhile
    try: console.wj(pd / ".mcp" / "agent.json", {**a, "at": time.time(), "done": True, **({} if ok else {"msg": f"Did not work: {TOOL_MSG.get(tool) or tool.replace('_', ' ')}"})})
    except OSError: pass


def write_agent(pd, tool, msg, face=0):
    """What the AI is doing on this part now (the console shows it as the agent line; it reads as stale after 90 s)."""
    try:
        (pd / ".mcp").mkdir(exist_ok=True)
        console.wj(pd / ".mcp" / "agent.json", {"tool": tool, "msg": str(msg)[:300], "at": time.time(), **({"face": face} if face else {})})
    except OSError: pass  # a status hint only: never fail a tool call over it


def a_face(pd, face):
    """A face id the user's model can light up (0: none)."""
    if face and face not in {f.get("id") for f in jread(pd / "cad" / "faces.json", []) or []}: raise ToolError(f"face {face} is not a face of this part; inspect_part lists them")
    return face


async def note_seen(ctx, call_next):
    """Every MCP request writes {"last_request": iso time} to mcp_seen.json (the parts folder's parent), which the console's /api/ai shows. At most once a second.
    A tools/call that names a part (part_id) also writes that part's agent.json (write_agent), and its reply ends with what the user changed on the part since the last one."""
    global _seen_at; pd = None
    if ctx.request_id is not None and time.time() - _seen_at >= 1:
        _seen_at = time.time()
        try: console.wj(console.SEEN, {"last_request": datetime.now().astimezone().isoformat(timespec="seconds")})
        except OSError: pass  # a status hint only: never fail a request over it
    if ctx.method == "tools/call" and isinstance(ctx.params, dict):
        name, args = str(ctx.params.get("name") or ""), ctx.params.get("arguments")
        pid = args.get("part_id") if isinstance(args, dict) else None
        if isinstance(pid, str) and PART_RE.match(pid) and (console.PARTS / pid).is_dir():
            pd = console.PARTS / pid; write_agent(pd, name, TOOL_MSG.get(name) or name.replace("_", " ").capitalize())
    try: res = await call_next(ctx)
    except Exception:
        if pd: end_agent(pd, name, False)
        raise
    if pd: end_agent(pd, name, not (isinstance(res, dict) and res.get("isError")))
    if pd and isinstance(res, dict) and isinstance(res.get("content"), list):
        for f in (lambda pd: events.news(pd, {"get_notes": ("notes",), "get_answers": ("answers",)}.get(name, ())), damage):
            if n := await asyncio.to_thread(f, pd): res["content"].append({"type": "text", "text": n})
    return res


_TOLD = {}  # {part dir: the lost history entries this server has named}


def damage(pd):
    """What the reply of a tool says about files of the part that cannot be read: the setup and the dimensions until they are whole again, lost history once."""
    out = []
    for d in events.damaged(pd):
        if d["file"] == events.LOG:
            if _TOLD.get(str(pd)) == d["missing"]: continue
            _TOLD[str(pd)] = d["missing"]; out.append(d["text"])
        elif d["good"] is None: out.append(d["text"])
        elif d["file"] == "setup.json": out.append(f"{d['text']} Tell the user. get_setup(\"{pd.name}\") returns it, and submit_job with it saves it again.")
        else: out.append(f"{d['text']} Tell the user. They were {json.dumps(d['good'])}; update_part with these params saves them again.")
    return "\n".join(out)


def whole(pd, *sent):
    """Refuses a run on a damaged setup or on damaged dimensions. sent: the files this call writes itself."""
    if d := next((d for d in events.damaged(pd) if "good" in d and d["file"] not in sent), None): raise ToolError(f"{d['text']} Nothing was started.")


mcp.middleware.append(note_seen)

PAGE = """<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>{t}</title>
<style>body{{font:18px/1.5 system-ui,sans-serif;max-width:34rem;margin:2rem auto;padding:0 1rem;color:#222}}input,button{{font:inherit;padding:.6rem;width:100%;box-sizing:border-box;margin:.4rem 0}}
#drop{{border:3px dashed #888;border-radius:12px;padding:2.5rem 1rem;text-align:center}}#drop.over{{background:#eef}}#msg{{margin-top:1rem;font-weight:600}}.err{{color:#b00}}</style></head><body>{b}</body></html>"""


@mcp.custom_route("/favicon.ico", methods=["GET"])  # the upload page asks for it
async def favicon(request: Request):
    return Response(console.FAVICON, media_type="image/svg+xml")


# ---------------------------------------------------------------- parts
def mine(part_id):
    """Part dir if it exists."""
    pd = console.PARTS / str(part_id)
    if not PART_RE.match(str(part_id)) or not pd.is_dir(): raise ToolError(f"no part {part_id!r} (list_parts shows them)")
    if said := partfmt.opened(pd): raise ToolError(said)
    return pd


def own_cad(pd):
    """True when the part's geometry comes from its own cad/part.py, not from an uploaded STEP file."""
    return read_text(pd / "cad" / "part.py").strip() not in ("", STUB.strip())


@contextmanager
def plain():
    """A change that was refused (events.py, dims.py) is a tool error with that sentence."""
    try: yield
    except (events.Refused, dims.DimsError) as ex: raise ToolError(str(ex))


_SUBMITTING, _SUBMIT_LOCK = set(), threading.Lock()


def one_submit_per_part(fn):
    """A part's state turns queued only at launch, after seconds of checks (and an await in solve_frame): two calls for one part in that window
    would both pass the busy check, start two jobs on one folder. Refuse the second while the first is still submitting."""
    def enter(kw):
        pid = kw.get("part_id")
        if not pid: return None
        with _SUBMIT_LOCK:
            if pid in _SUBMITTING: raise ToolError("another submit for this part is still being checked (one at a time); wait a moment, then poll job_status")
            _SUBMITTING.add(pid)
        return pid
    def leave(pid):
        with _SUBMIT_LOCK: _SUBMITTING.discard(pid)
    if asyncio.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def wrapped(*a, **kw):
            pid = enter(kw)
            try: return await fn(*a, **kw)
            finally: leave(pid)
    else:
        @functools.wraps(fn)
        def wrapped(*a, **kw):
            pid = enter(kw)
            try: return fn(*a, **kw)
            finally: leave(pid)
    return wrapped


_COLOUR = re.compile(r"\x1b\[[0-9;]*m|\[[0-9;]+m")  # SGR colour codes, with or without the ESC byte; a bare one needs a digit, so "[mesh]" stays


_CCXLOG = re.compile(r"see (fea/[A-Za-z0-9_-]+/ccx\.log)")  # the engine names the ccx log by its path in the part folder


def tail(p, n=15):
    try: ls = [console.NODE_LIMIT_RE.sub("", _COLOUR.sub("", l)) for l in Path(p).read_text(encoding="utf-8", errors="replace").splitlines()[-n:]]  # whole lines: a refusal line cut mid-word misleads
    except OSError: return []
    pid = Path(p).parent.parent.name  # every output file sits in <part>/.mcp or <part>/.console
    # a bare path is no use to the user or the agent; the console serves the log
    return [_CCXLOG.sub(lambda m: f"ccx log: {CONSOLE_URL}/parts/{pid}/files/{m.group(1)}", l) for l in ls]


STUB = console.STEP_STUB  # cad/part.py of an uploaded part
JOBS = {}  # part -> Popen, only to reap finished children


def stage_note(pd, job, rc=None):
    """For a topology or size job: which stage it is in or stopped at, and what exit 1 meant there."""
    mode = (job or {}).get("mode")
    if mode not in ("topology", "size"): return ""
    try: stg = (pd / ".mcp" / "stage").read_text(encoding="utf-8").strip()
    except OSError: stg = mode if mode == "size" else ""
    if not stg: return ""
    return f"; {mode} job, stage {stg}" + (f": {STAGE_RC1.get(stg, '')}" if rc == 1 and stg in STAGE_RC1 else "")


def mating(pd):
    """Names of the Mating Parts uploaded for this part (inputs/<NAME>.step)."""
    return sorted(f.stem for f in (pd / "inputs").glob("*.step") if MATE_RE.match(f.stem)) if (pd / "inputs").is_dir() else []


def iso_ts(v):
    try: return datetime.fromisoformat(str(v)).timestamp()
    except (TypeError, ValueError): return None


def node_limit_meaning(pd):
    """The meaning of an exit 5 at the node limit; a chained job past its first script had solved before it (contract.refusal)."""
    lead = contract.refusal(pd)
    return (f"{lead}: the mesh is over the node limit (the setup is valid{'; nothing was solved' if lead == contract.REFUSED else ''}"
            "; use a coarser mesh.size_mm and submit again)")


def read_text(p):
    try: return Path(p).read_text(encoding="utf-8", errors="replace")
    except OSError: return ""


def rc_meaning(pd, rc):
    """The exit code's meaning. Exit 0 and 1 only say that the run finished, so the verdict is read from the result it stored: passed, failed (which checks; a frame
    failing on buckling is not 'convergence'), not proven (mesh not converged and nothing fails: contract.fails), or no safety factor and why."""
    R = contract.older(jread(pd / "results.json"), jread(pd / "setup.json")) if rc == 1 or rc == 0 and not (pd / ".mcp" / "kept-prev").exists() else None  # kept-prev: this run wrote no result of its own
    d = console.dfm_of(pd)
    if rc in (0, 1) and (why := console.check_fail_msg(R, console.solve_tol(pd), d)):
        return f"finished, {'not proven' if contract.not_proven(R, d) else 'failed'} (results exist): " + re.split("Solved, (?:but a check failed|not proven): ", why)[-1]
    if rc == 0 and isinstance(R, dict) and R.get("pass") is True and contract.fails(R, d): return f"finished, failed (results exist): the part {console.dfm_why(d)}; the FEA itself passed"
    if rc == 0 and isinstance(R, dict) and R.get("pass") is True:
        if contract.unlimited(R):
            return f"finished, no safety factor: the criteria stress {R['sf'].get('probe')} gives none" if R.get("sf") else "finished, checked: the setup sets no limit, so nothing passes or fails"
        return f"finished, not proven (results exist): {contract.open_why(R)}" if contract.not_proven(R, d) else "passed"
    return RC_MEANING.get(rc, "unexpected exit code")


def console_run(pd):
    """The user's newest solve from the console (.console/solve.json) when it started after the last MCP job: (state, detail, started, ended, output file), else None.
    The agent and the console work on one part, so job_status, job_results and list_parts report a console solve too."""
    r = console.settle(pd); live_ = bool(r) and r[0] == "page"
    s = r[2] if live_ else jread(pd / ".console" / "solve.json")
    if not isinstance(s, dict) or s.get("state") not in ("running", "done", "failed", "stopped") or (t0 := iso_ts(s.get("at"))) is None: return None
    job = jread(pd / ".mcp" / "job.json")
    js = (job or {}).get("started") if isinstance(job, dict) else None
    if not live_ and (iso_ts(js) if isinstance(js, str) else js or 0) >= t0: return None
    st, rc, how = s["state"], s.get("rc"), "solved by the user on the Ratchet page" + (" (coarse mesh only)" if s.get("mode") == "coarse" else "")
    det = {"running": "the user started a solve on the Ratchet page; it is running", "stopped": f"{'you' if s.get('stopped_by') == 'mcp' else 'the user'} stopped the solve from the Ratchet page before it finished"}.get(st)
    out_ = "\n".join(tail(pd / ".console" / "solve.out", 200))
    if st == "running" and not console.worker_answered(pd, pd / ".console" / "solve.out"):  # pressed, the worker has not answered: Starting (console.run_phase's rule)
        st, det = "starting", "the user started a solve on the Ratchet page; the engine has not answered yet"
    elif st == "running" and out_.rfind(contract.QUEUE_WAIT) > out_.rfind(contract.QUEUE_TURN):  # waiting for the engine lock: queued, as state() reads an MCP run
        st, det = "queued", "the user started a solve on the Ratchet page; it is queued behind another part's run to finish"
    if not det: det = (f"exit {rc}: {rc_meaning(pd, rc)}; " if isinstance(rc, int) else "") + how + (f": {str(s['msg'])[:300]}" if st == "failed" and s.get("msg") else "")
    return st, det, t0, iso_ts(s.get("end")), pd / ".console" / "solve.out"


LOST = "the job process vanished (the app or the PC restarted?); submit again"


BUSY = ("starting", "queued", "running")  # a job in flight: Starting (the worker has not answered), Queued, Running


def state(pd, detail=True):
    """(state, detail); detail=False skips the queued run's wait estimate (list_parts shows only the state word): awaiting upload | own CAD script, not solved yet | uploaded | inspected | queued | running | done | failed | stopped. A console solve newer than the last MCP job is reported (console_run)."""
    if cr := console_run(pd): return cr[0], cr[1]
    m, job = pd / ".mcp", jread(pd / ".mcp" / "job.json")
    if not job:  # console_run() settled the part's state (console.settle), so job.json says what is true
        if console.is_frame(pd): return "frame, not solved yet", ""  # a frame takes no STEP file
        if not (pd / "inputs" / "part.step").exists(): return ("own CAD script, not solved yet" if own_cad(pd) else "awaiting upload"), ""
        return ("inspected", "") if (m / "inspected").exists() else ("uploaded", "")
    if job.get("stopped"): return "stopped", ("stopped on the Ratchet page (Stop job)" if job.get("stopped_by") == "console" else "cancelled by you (cancel_job)")
    if job.get("lost"): return "failed", LOST
    p = JOBS.get(pd.name)
    if p: p.poll()
    try: rc = int((m / "rc").read_text(encoding="utf-8").strip())
    except (OSError, ValueError): rc = None
    if rc is not None:
        meaning = rc_meaning(pd, rc)
        if rc == 5 and (pd / "inputs" / "part.step").exists(): meaning = "invalid setup (fix the setup and submit again)"  # a STEP part has no cad/part.py to be missing
        if rc == 5 and console.node_limit(read_text(m / "engine.out")): meaning = node_limit_meaning(pd)  # a refusal, not an invalid setup
        return ("done" if rc in (0, 1) else "failed"), f"exit {rc}: {meaning}" + stage_note(pd, job, rc)
    if not console.live_run(pd): return state(pd, detail) if re.fullmatch(r"\s*-?\d+\s*", read_text(m / "rc")) else ("failed", LOST)  # the exit code landed between the two reads
    out = "\n".join(tail(m / "engine.out", 200))
    if out.rfind(contract.QUEUE_WAIT) > out.rfind(contract.QUEUE_TURN): return "queued", (queue_note(pd) if detail else "")
    if not console.worker_answered(pd, m / "engine.out"): return "starting", "the job was sent; the engine has not answered yet"  # the same proof as console.run_phase
    return "running", stage_note(pd, job).lstrip("; ")


def not_busy(pd):
    """Refuses a tool that changes the part's files while its job is queued or running, naming which (a queued job read "running")."""
    st = state(pd)[0]
    if st in BUSY: raise ToolError(f"a job is {st} for this part; wait for it to finish (job_status), or cancel_job")
    if live.serving() == os.path.abspath(pd): raise ToolError("an update_part preview is running for this part; wait for it to answer (seconds), or cancel_job")


def queue_note(pd):
    """How many MCP runs (any part) were submitted before this one and have not ended: the one running plus
    those waiting ahead. The engine lock is not strictly first-come, so it is an estimate."""
    try: t0 = (pd / ".mcp" / "job.json").stat().st_mtime
    except OSError: return "waiting for another run to finish; " + console.queue_words(console.queue_info())
    n = 0
    for q in console.PARTS.iterdir():
        m = q / ".mcp"
        if q == pd or not (m / "job.json").is_file() or (m / "job.json").stat().st_mtime > t0: continue
        if (r := console.live_run(q)) and r[0] == "mcp": n += 1
    # the wait from the run actually holding the queue (how long it has run) and the run time limit, not "a few minutes" each
    w = console.queue_words(console.queue_info(), max(n, 1))
    return (f"waiting for {n} run{'s' if n != 1 else ''} submitted before it to finish (the order is not strict); " if n else "waiting for another run to finish; ") + w


def fmt(v): return f"{v:.5g}" if isinstance(v, (int, float)) else str(v)
def fac(v, need=None): return contract.shown(v, need) if isinstance(v, (int, float)) and math.isfinite(v) else str(v)  # a safety factor, as the page writes it


def chapter_of(word):
    w = word.strip().lower().replace(" ", "_")
    return next((c for c, also in CHAPTERS.items() if w in (c, c.replace("-", "_"), *also.split())), None)


def chapters_for(S):
    """The chapters a setup's keys belong to, for the reply to a setup that was refused."""
    if not isinstance(S, dict): return []
    has, an = lambda *k: any(S.get(x) for x in k), str(S.get("analysis") or "static")
    ld = [l for x in [S, *(S.get("steps") or [])] if isinstance(x, dict) for l in (x.get("loads") or []) if isinstance(l, dict)] if all(isinstance(S.get(k) or [], list) for k in ("steps", "loads")) else []
    out = [chapter_of(an) if an != "static" else None, "vibration" if has("preload") and an not in ("transient", "buckle") else None, "nonlinear" if has("nonlinear") or isinstance(S.get("material"), dict) and any(k in S["material"] for k in ("plastic_curve", "hyperelastic", "orthotropic")) else None, "assembly" if has("mating_parts", "connections") else None, "joints" if has("bolts", "welds") else None, *(chapter_of(k) for k in ("shell", "fatigue", "fdm") if has(k)),
           "loads" if has("steps", "combinations") or any(l.get("type") not in ("force", "distributed", "pressure", *contract.HEAT_LOADS, "base_accel") or "depth" in l for l in ld) else None]
    return list(dict.fromkeys(c for c in out if c))


@mcp.tool(structured_output=False)
def get_workflow(chapter: str = "") -> str:
    """Call this first. The order of steps, the units (mm, N, MPa) and the setup format of a static analysis. `chapter` gives the format of one kind of analysis or topic: read it before you write that setup. Chapters: loads (all loads, supports, load cases), mesh, modal, buckle, vibration (harmonic, random, shock, preload), nonlinear (yielding, large deflection, rubber), transient (motion over time), heat, assembly (mating parts, contact, modelled bolts), joints (bolts and welds by formula), sheet-metal, frame, fatigue, print (3D printing), design, optimize. Several at once: "vibration, assembly"."""
    if not chapter.strip(): return WORKFLOW
    want = {w: chapter_of(w) for w in re.split(r"[,;]", chapter) if w.strip()}
    if bad := [w.strip() for w, c in want.items() if not c]: raise ToolError(f"no chapter {', '.join(map(repr, bad))}; the chapters are {', '.join(CHAPTERS)}")
    return "\n\n".join((GUIDE / f"{c}.md").read_text(encoding="utf-8").strip() for c in dict.fromkeys(want.values()))


def upload_ticket(pd):
    """A one-time ticket for the part's main STEP file, and the lines that hand it to the user."""
    (pd / ".mcp").mkdir(exist_ok=True)
    ticket = f"{pd.name}.{secrets.token_urlsafe(16)}"
    console.wj(pd / ".mcp" / "upload.json", {"sha256": sha(ticket), "expires": time.time() + TICKET_TTL, "used": False})
    return (f"upload_page: {BASE}/u/{ticket}\nput_url: {BASE}/u/{ticket}\n"
            "Give the user the upload_page link: they open it and drop the STEP file (.step or .stp, up to 50 MB). With a shell: curl -T part.step <put_url>. "
            f"Links work once and expire in 1 hour. When the user says done, call inspect_part(\"{pd.name}\").")


def open_part(pd):
    """A part that already exists (usually made in the console): what the user wrote, then the upload links if it still needs its STEP file."""
    brief = jread(pd / "brief.json", {}) or {}
    out = f"part_id: {pd.name}\nbrief, as the user wrote it:\n{json.dumps(brief, indent=1)}\n"
    bm = brief.get("material"); bm = bm.get("name") if isinstance(bm, dict) else bm; lk = materials.resolve(bm)
    if lk:  # the console material chips store a library key or alias: give its numbers, so the agent uses what the user picked
        v = materials.get(lk); is_ = ": another stiffness and strength in each direction" if strength.fibre(v) else ": a rubber, no safety factor" if "hyperelastic" in v else f": E {v.get('E_MPa')} MPa, nu {v.get('nu')}, {strength.limit_name(v)} {strength.limit(v)} MPa{', brittle' if strength.brittle(v) else ''}"
        out += f"brief material {bm!r} is {'your own material' if v.get('own') else 'library entry'} {lk}{is_}, density {v.get('density_t_mm3')} t/mm3. In the setup use \"material\": {{\"name\": \"{lk}\"}}.\n"
        if ech := materials.echo(bm): out += f"Material: {ech}\n"
    if (pd / partzip.HELD).is_file(): out += "This part came from a zip with a CAD script of its own, which is not run until the user allows it on the part's page: do not rename or run it yourself.\n"
    if (pd / "setup.json").exists(): out += f"A setup is saved for this part (the user may have built it on the Ratchet page): get_setup(\"{pd.name}\") returns it.\n"
    if (pd / "inputs" / "part.step").exists(): return out + f"The STEP file is already uploaded. Call inspect_part(\"{pd.name}\")."
    if console.is_frame(pd): return out + "This is a frame and takes no STEP file. Re-run it with solve_frame(part_id=...)."
    if (pd / "cad" / "part.py").exists(): return out + "This part's geometry comes from its own cad/part.py, so there is no upload link: an upload would overwrite it."
    return out + upload_ticket(pd)


def new_part(name, objective="analysis"):
    """A new part folder under PARTS with its brief; returns its path."""
    slug = re.sub(r"[^a-z0-9]+", "-", str(name).lower())[:34].strip("-") or "part"
    pd = console.PARTS / f"{slug}-{secrets.token_hex(3)}"
    for d in ("inputs", "cad", ".mcp"): (pd / d).mkdir(parents=True)
    console.wj(pd / "brief.json", {"part": pd.name, "title": str(name)[:80], "objective": objective, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "by": "mcp", "format": partfmt.FORMAT})
    return pd


def local_step(path):
    """(Path, bytes) of a STEP file on this PC that a tool was given by absolute path, or a ToolError that says what is wrong with it."""
    given, path = path, os.path.expandvars(str(path))  # %LOCALAPPDATA%; the errors quote what was given, never the value of a variable
    f = Path(path).expanduser()
    if path.replace("/", "\\").startswith("\\\\") or f.drive.startswith(("\\\\", "//")):  # before any file access: opening a UNC or WebDAV path makes Windows sign in to that host
        raise ToolError("network (UNC) paths are refused: copy the STEP file to a local drive and give that path")
    if not f.is_absolute(): raise ToolError("path must be an absolute path to a STEP, IGES or BREP file")
    if not f.is_file(): raise ToolError(f"{given!r} is not an existing file")
    if no := filetypes.refused(f.name): raise ToolError(no)
    if f.suffix.lower() not in filetypes.CAD: raise ToolError(f"{f.name}: Ratchet reads STEP, IGES and BREP files.")
    if f.stat().st_size > MAX_UPLOAD: raise ToolError("file too large (50 MB max)")
    data, no = filetypes.as_step(f.read_bytes(), f.name)
    if no: raise ToolError(no)
    if bad := console.step_error(data): raise ToolError(bad[1])
    return f, data


@mcp.tool(structured_output=False)
async def import_step(path: str, name: str = "") -> list:
    """Make a part from a STEP, IGES or BREP file on this PC: `path` is its absolute path. Returns the part_id and everything inspect_part returns (faces, picture, several solids and how they touch), so inspect_part need not be called. Use it instead of create_upload when you can name the file."""
    f, data = local_step(path)
    pd = new_part(name or f.stem)
    with events.writes(pd, "ai", f"STEP imported from {f.name}", opens=True): console.save_step(pd, data)
    console.append_log(pd, f"STEP imported from {f.name} ({len(data)} bytes)", "mcp")
    out = f"part_id: {pd.name}\nimported {f.name}."
    try: said, *pic = await inspect_part(pd.name)
    except ToolError as e: return [f"{out} inspect_part(\"{pd.name}\") did not work: {e}"]  # the part is there, so the reply names it
    return [f"{out} What inspect_part says (do not call it again, only with an offset for more faces):\n{said}", *pic]


async def solids_words(pd):
    """What a reply says about several solids, or bodies that touch: the count, the touching faces with their gaps, the proposed connections ([] for one solid alone)."""
    if ((jread(pd / "cad" / "props.json", {}) or {}).get("solids") or 0) < 2 and not mating(pd): return []
    try: return (await _run_script("assembly.py", str(pd), timeout=180, label="comparing the solids"))[1].strip().splitlines()
    except ToolError as e: return [f"The solids were not compared: {e}"]


@mcp.tool(structured_output=False)
def create_upload(name: str = "", part_id: str = "", frame: bool = False) -> str:
    """Create a new part; `name` is a short label such as "bracket". Returns the part_id, an upload_page link for the user (they drop the STEP file there and say "done") and a put_url for a shell (curl -T part.step <put_url>) or for a CAD bridge tool such as export_active_part. The links work once and expire in 1 hour. Then call inspect_part. `part_id` instead of a name: a part the user already made on the Ratchet page; returns the brief they typed and, while it has no STEP file, the links. frame=true: a tube frame for solve_frame, no STEP file."""
    if part_id: return open_part(mine(part_id))
    pd = new_part(name, "frame analysis" if frame else "analysis"); pid = pd.name
    if frame: return f"part_id: {pid}\nA frame takes no STEP file (no upload links). Ask the setup-gate Questions (ask_question), then solve_frame(name, setup, part_id=\"{pid}\")."
    return f"part_id: {pid}\n" + upload_ticket(pd)


@mcp.tool(structured_output=False)
def add_mating_part(part_id: str, name: str) -> str:
    """Add another body that touches the part (a bolted plate, a pin, a housing), after the part's own STEP is uploaded. `name`: capital letters, digits and underscores, at most 24, e.g. PLATE (not PART); at most 5 per part. Returns an upload_page link and a put_url (they work once, for 1 hour). The user must export the body from the assembly IN PLACE, in the part's coordinate frame, not re-centred or turned (STEP, up to 50 MB). Then inspect_part(part_id, body=name), and name it in the setup under mating_parts and connections: get_workflow("assembly"). Not for a solid that is already in the part's own file: that one is named with "solid" in the setup."""
    pd = mine(part_id); m = pd / ".mcp"
    if not isinstance(name, str) or not MATE_RE.match(name) or name == "PART": raise ToolError("name must be capital letters, digits and underscores, starting with a letter, at most 24 characters, and not PART (e.g. PLATE, BOLT_2)")
    if not (pd / "inputs" / "part.step").exists(): raise ToolError("the part's STEP file is not uploaded yet: have the user drop it on the upload_page from create_upload (or run curl -T part.step <put_url>), then call add_mating_part again")
    not_busy(pd)
    pend = {f.stem[7:] for f in m.glob("upload-*.json") if (u := jread(f)) and not u["used"] and u["expires"] > time.time()}
    if name not in (names := set(mating(pd)) | pend) and len(names) >= MAX_MATING: raise ToolError(f"at most {MAX_MATING} mating parts per part ({', '.join(sorted(names))})")
    ticket = f"{pd.name}.{name}.{secrets.token_urlsafe(16)}"
    console.wj(m / f"upload-{name}.json", {"sha256": sha(ticket), "expires": time.time() + TICKET_TTL, "used": False})
    return (f"part_id: {pd.name}\nmating part: {name}\nupload_page: {BASE}/u/{ticket}\nput_url: {BASE}/u/{ticket}\n"
            f"Give the user the upload_page link (or with a shell: curl -T {name.lower()}.step <put_url>). Ask them to export {name} from the assembly in place, in the same frame as the part (no re-centring or re-orienting). Links work once and expire in 1 hour. "
            f"When the user says done, call inspect_part(\"{pd.name}\", body=\"{name}\").")


@mcp.tool(structured_output=False)
async def split_assembly(part_id: str, bodies: list[str] | None = None) -> str:
    """Make each body of a solved assembly a part of its own that keeps the forces the assembly puts on it, so it can be checked and optimized alone. Needs a finished static run of the assembly as it is now. `bodies`: names of the bodies wanted, PART for the main one; leave it out for all. Every new part has its STEP file, material, mesh size, its own loads and supports, and per joint a load of type "joint" with the force and moment of each load case. A body held only by its joints gets a support that carries nothing ("balance"). Then submit_job on each new part_id, then optimize_topology. The joint forces stay as they were in the assembly: when a part became much softer or stiffer, put it back into the assembly and check that."""
    pd = mine(part_id); not_busy(pd); code, r = await asyncio.to_thread(split.apart, console, pd, list(bodies or []))
    if code != 201: raise ToolError(r["error"])
    out = []
    for x in r["parts"]:
        out.append(f"part_id: {x['part']} ({x['title']}), body {x['body']}" + (", held only by its joints" if x["balance"] else ""))
        out += [f"  joint {j['name']}: " + "; ".join((f"{c}: " if c else "") + f"force {[round(v, 1) + 0.0 for v in f]} N" for c, f in zip(r["cases"] or [""], j["force"])) for j in x["joints"]]
    return "\n".join(out + ["Next: submit_job(part_id) on each to check it alone, then optimize_topology."])


def render(pd, labelled):
    """Inspect picture (PNG bytes). Only faces visible in each view get their id drawn (pics.face_label_picture)."""
    import pics
    return pics.face_label_picture(json.load(open(pd / "viz" / "cad.json", encoding="utf-8")), labelled)


def split_holes(faces):
    """Cylinder faces that share one axis and radius (a hole the CAD split in two halves) -> {face id: [the other face ids]}."""
    key = lambda f: (round(f["radius"], 3), tuple(round(abs(x), 4) for x in f["axis_dir"]), tuple(round(x, 2) + 0.0 for x in f["axis_point"]))
    grp = {}
    for f in faces:
        if f.get("radius") and f.get("axis_point") and f.get("axis_dir"): grp.setdefault(key(f), []).append(f["id"])
    return {i: [j for j in ids if j != i] for ids in grp.values() if len(ids) > 1 for i in ids}


def cyl_words(f, holes):
    """The axis part of a cylinder's inspect_part line: '| axis through [..] along [..] | 180 deg arc, with face 135 one hole'."""
    if not f.get("axis_point"): return ""
    sw, oth = f.get("sweep_deg"), holes.get(f["id"], [])
    arc = "" if sw is None else " | full circle" if sw >= 359.9 else f" | {fmt(sw)} deg arc" + (f", one hole with face{'s' if len(oth) > 1 else ''} {', '.join(map(str, oth))}" if oth else " (a partial cylinder)")
    return f" | axis through {[round(x, 3) + 0.0 for x in f['axis_point']]} along {[round(x, 4) + 0.0 for x in f['axis_dir']]}" + arc


def round_groups(faces, holes):
    """Lines for round faces of one diameter and direction, such as the holes of a bolt pattern: every face id of them, ready for a region."""
    grp = {}
    for f in faces:
        if f.get("radius") and f.get("axis_dir") and ((f.get("sweep_deg") or 0) >= 359.9 or holes.get(f["id"])):
            grp.setdefault((round(2 * f["radius"], 3), tuple(round(abs(x), 3) + 0.0 for x in f["axis_dir"])), []).append(f["id"])
    out = []
    for (d, ax), ids in sorted(grp.items()):
        n = len({min([i, *holes.get(i, [])]) for i in ids})
        if n > 1: out.append(f"{n} x Ø {fmt(d)} mm along {list(ax)}: {json.dumps({'faces': sorted(ids)})}")
    return ["Full round faces (holes or pins) of the same size and direction, each line one region:", *out[:12]] if out else []


_FACES = {}  # part folder: what faces_state said after the last reading of its faces by this server


def _stats(fs):
    out = []
    for f in fs:
        try: st = f.stat(); out.append((str(f), st.st_mtime_ns, st.st_size))
        except OSError: out.append((str(f), None, None))
    return out


def faces_from(wd, src):
    """The files the face list of wd is made from."""
    return _stats([src, wd / "inputs" / "part.step", wd / "cad" / "part.py", wd / "cad" / "params.json", wd / "setup.json"])


def faces_state(wd, src):
    """What the face list, the drawing and the properties of wd were made from and are now, to see that nothing has changed. None: only the engine can tell (a script
    that may read other files than cad/cad.key lists, or a step back in History that brings another face table back)."""
    k = jread(wd / "cad" / "cad.key")
    if not isinstance(k, dict) or not (wd / "viz" / "cad.json").exists() or events.faces_back(wd): return None
    if "reads" in k:
        if not cadreads.same(k["reads"], str(wd / "cad")): return None
    elif own_cad(wd): return None
    return faces_from(wd, src) + _stats([wd / "cad" / n for n in ("cad.key", "part.step", "props.json", "faces.json", "facemap.json")] + [wd / "viz" / "cad.json"])


@mcp.tool(structured_output=False)
async def inspect_part(part_id: str, body: str = "", offset: int = 0, limit: int = 80) -> list:
    """Bounding box, volume (mm, mm3), the CAD faces (id, type, area, centroid, normal) and a picture with the face ids. Waits up to 50 s for the upload. Choose the supports and loaded faces from it. `body`: a mating part instead; compare its bounding box with the part's to see that they share one frame. With several solids, or mating parts, it also says which faces touch and proposes the setup parts for them: use that only after the user says which pairs are bonded and which can slide or lift. Faces come largest first, `limit` per call (default 80); the reply says which range it lists, `offset` skips that many. The picture labels only the listed faces."""
    pd = mine(part_id); wd = pd / ".mcp" / f"body-{body}" if body else pd; step = pd / "inputs" / "part.step"; src = pd / "inputs" / f"{body or 'part'}.step"
    if body and body not in mating(pd): raise ToolError(f"{body!r} is not an uploaded mating part ({', '.join(mating(pd)) or 'none yet'}); add_mating_part uploads one")
    known = (was := _FACES.get(str(wd))) is not None and was == faces_state(wd, src)  # the same shape as at the last call (the next faces of a long list): the engine need not read it again
    at = _stats([src])  # before the copy
    if body and not known:
        (wd / "inputs").mkdir(parents=True, exist_ok=True); (wd / "cad").mkdir(exist_ok=True)  # engine.py faces on a scratch copy: the mating STEP as its part
        shutil.copyfile(pd / "inputs" / f"{body}.step", wd / "inputs" / "part.step"); (wd / "cad" / "part.py").write_text(STUB, encoding="utf-8")
        for n_ in ("faces.json", "facemap.json"): (wd / "cad" / n_).unlink(missing_ok=True)  # a mating part is meshed under gmsh's own face numbers, so its list never carries ids over from an earlier file
        console.wj(wd / "brief.json", {"part": wd.name})
    if body: step = wd / "inputs" / "part.step"
    for _ in range(50):
        if step.exists() or not body and own_cad(pd): break
        await asyncio.sleep(1)
    else: return [f"No STEP file has arrived yet for {part_id}. Ask the user to open the upload_page link from create_upload and drop the file (links last 1 hour), then call inspect_part again."]
    if not known:
        _FACES.pop(str(wd), None); before = at + faces_from(wd, src)
        try: await _run_script("engine.py", str(wd), "faces", timeout=180, label="reading the STEP file", tail=10)
        except ToolError as e:
            if "timed out" in str(e) or not step.exists(): raise  # a part with its own cad/part.py: the error is its own
            raise ToolError(unreadable(pd, body, str(e)))
        if before == _stats([src]) + faces_from(wd, src): _FACES[str(wd)] = faces_state(wd, src)  # not when a file was replaced meanwhile
    if not body: (pd / ".mcp" / "inspected").write_text("1", encoding="utf-8")
    props, faces = jread(wd / "cad" / "props.json", {}), jread(wd / "cad" / "faces.json", [])
    holes = split_holes(faces)
    ranked = sorted(faces, key=lambda f: -f["area_mm2"]); start = max(0, int(offset)); top = ranked[start:start + max(1, int(limit))]
    more = start + len(top) < len(faces)  # ranks by area, not face ids, and how to get the rest
    span = (f"faces ranked {start + 1}-{start + len(top)} of {len(faces)} by area, largest first (ranks, not face ids)" + (f"; call inspect_part again with offset {start + len(top)} for the rest" if more else "")) if top else f"no faces at offset {start} ({len(faces)} in all)"
    lines = [f"part_id {part_id}{f', mating part {body}' if body else ''}: {props.get('solids')} solid(s), volume {fmt(props.get('volume_mm3'))} mm3, bbox min {[round(x, 6) + 0 for x in props.get('bbox', [[]])[0]]} max {[round(x, 6) + 0 for x in props.get('bbox', [[], []])[1]]} (mm)",  # CAD round-off reads as 0 / 8.0, not -3.3e-15 / 8.000000000000004
             f"{len(faces)} faces" + (f", {span}" if len(faces) > len(top) or start else "") + " (id | type | area mm2 | area centroid | plane normal, not guaranteed outward; a cylinder adds its CAD diameter, its axis and the arc it spans: a curved face's area centroid is off its axis, so place a cylinder region on the axis point):"]
    lines += [f"{f['id']} | {f['type']} | {fmt(f['area_mm2'])} | {[round(x, 3) + 0.0 for x in f['centroid']]} | {f['normal']}" + (f" | Ø {fmt(2 * f['radius'])} mm" if f.get("radius") else "") + cyl_words(f, holes) for f in top]
    lines += round_groups(faces, holes)
    pb, gap = (jread(pd / "cad" / "props.json", {}) or {}).get("bbox"), 0.0
    if body and pb and props.get("bbox"):  # two boxes that do not overlap: the bodies cannot touch (a misplaced export)
        (a0, a1), (b0, b1) = pb, props["bbox"]
        gap = sum(max(0.0, b0[i] - a1[i], a0[i] - b1[i]) ** 2 for i in range(3)) ** 0.5
        if gap > 1e-3: lines.insert(1, f"WARNING: {body} does not touch the part: their bounding boxes are {gap:.3g} mm apart. If they should touch, ask the user to export {body} again in place, in the part's frame; a bonded, contact or pin connection needs the faces to meet (a large tol_mm only hides the gap).")
    if body:  # the Activity log names the mating part's own faces and gap, once per uploaded file (not the part's face count)
        mk, stamp = wd / "logged", str((pd / "inputs" / f"{body}.step").stat().st_mtime_ns)
        if not mk.exists() or mk.read_text(encoding="utf-8") != stamp:
            console.append_log(pd, f"Mating part {body}: {props.get('solids')} solid{'' if props.get('solids') == 1 else 's'}, {len(faces)} CAD faces listed" + (f"; it does not touch the part (bounding boxes {gap:.3g} mm apart)" if gap > 1e-3 else ""), "mcp"); mk.write_text(stamp, encoding="utf-8")
    if sw := await solids_words(pd): lines += ["", *sw]
    res = ["\n".join(lines)]
    try: res.append(picture(await asyncio.to_thread(render, wd, top)))
    except Exception as e: res[0] += f"\n(picture not available: {e})"
    if not body and oskit.roomy(): check.warm()  # submit_job comes next: its setup check need not wait for Python, numpy and engine.py
    return res


def unreadable(pd, body, err):
    """inspect_part could not read the uploaded STEP: plain words, and the bad file is set aside so a fresh upload link works (create_upload(part_id) or add_mating_part)."""
    cleaned = _clean_err(err, tail_n=3)
    why = ("it has no solid body (the file may be cut off, or exported as surfaces only)" if re.search(r"nothing to export|Compound is empty|no solid|0 solid", err)
           else "it could not be read as a solid (" + next((l.strip() for l in reversed(cleaned.splitlines()) if l.strip()), "unknown error")[:160] + ")")
    name = body or "part"; f = pd / "inputs" / f"{name}.step"
    if f.exists(): os.replace(f, pd / "inputs" / f"{name}.unreadable")
    if not body:
        (pd / ".mcp" / "inspected").unlink(missing_ok=True)
        cp = pd / "cad" / "part.py"  # the upload's stub (console.save_step), not CAD source: without it the part takes a new upload
        if cp.exists() and cp.read_text(encoding="utf-8") == console.STEP_STUB: cp.unlink()
    console.append_log(pd, f"uploaded {'mating part ' + body if body else 'STEP file'} unreadable: {why}", "mcp")
    if body: return f"The STEP file for mating part {body} cannot be used: {why}. Ask the user to export {body} again as a solid body (in place, in the part's frame) and call add_mating_part(\"{pd.name}\", \"{body}\") for a new upload link."
    return f"The uploaded STEP file cannot be used: {why}. Ask the user to export the part again as a solid body and upload it with this new link:\n" + upload_ticket(pd)


def walk(x):  # the engine evals "=expr" strings: never allowed from outside
    if (bad := contract.formula_string(x)) is not None: raise ToolError(f"string values starting with '=' are not allowed ({bad!r}); use numbers")


def check_setup(S, pd):
    """The server's own setup checks. Returns every problem found (a list of lines), so the caller can list them with the
    engine's in one 'fix all of these' reply; only a setup that is not an object, or an '=expr' string, raises at once."""
    if not isinstance(S, dict): raise ToolError("setup must be a JSON object (the setup.json content)")
    walk(S); contract.upper_all(S)
    errs, filled = [], True
    for x in [S, *(y for y in S.get("mating_parts") or [] if isinstance(y, dict))]:  # a library name alone ("6061-T6" or {"name": "PLA"}) gets its numbers here; numbers the caller gave win
        try:
            if isinstance(x.get("material"), (str, dict)): x["material"] = materials.fill(x["material"])
        except ValueError as e: errs.append(f"{e} (list_materials shows the library)"); filled = filled and x is not S
    m = S.get("material"); heat = S.get("analysis") == "thermal"  # temperatures only: no stiffness, no yield, and a film alone can hold the temperature
    given = {k for x in (m.get("by_temperature") or [] if isinstance(m, dict) else []) if isinstance(x, dict) for k in x}  # a key given only by temperature
    if filled and not heat and not (isinstance(m, dict) and ("hyperelastic" in m or "orthotropic" in m)) and (not isinstance(m, dict) or not all(isinstance(m.get(k), (int, float)) or k in given for k in ("E_MPa", "nu"))): errs.append("material needs numeric E_MPa and nu (e.g. steel E_MPa 200000, nu 0.3), or a library name (list_materials)")
    if filled and S.get("criteria") and not heat and not (isinstance(S["criteria"], dict) and "stress_probe" not in S["criteria"] and (S.get("analysis") == "thermal_stress" or "plastic_strain_max" in S["criteria"])) and not (isinstance(m, dict) and (strength.fibre(m) or isinstance(strength.limit(m), (int, float)) or "yield_MPa" in given and "hyperelastic" not in m)): errs.append(strength.missing(m if isinstance(m, dict) else {}))
    if not S.get("bcs") and not heat and (S.get("analysis") != "modal" or S.get("preload")): errs.append("bcs is empty: at least one support is needed, e.g. {\"region\": \"ROOT\", \"dofs\": [1, 2, 3]} with a region ROOT defined in regions")
    if S.get("analysis", "static") in ("static", "buckle") and not (S.get("loads") or S.get("steps")): errs.append("a static or buckle analysis needs loads (or steps)")
    if S.get("analysis") == "harmonic" and not S.get("loads"): errs.append("a harmonic analysis needs loads (a base_accel or a sine load)")
    if S.get("analysis") == "transient" and not S.get("loads") and "preload" not in S: errs.append("a transient analysis needs loads (or a preload it starts from)")
    mp = S.get("mating_parts", [])  # the files are the ones uploaded with add_mating_part; the server sets step, so a path from outside never reaches the engine
    if not isinstance(mp, list) or not all(isinstance(x, dict) for x in mp): errs.append('mating_parts must be a list of {"name", "material", "mesh_scale"} objects'); mp = []
    for x in mp:
        if x.get("solid") and "step" not in x and x.get("name") not in mating(pd): continue  # a solid of the part's own STEP: the engine checks it
        if x.get("solid") and x.get("step") in {f"inputs/{n}.step" for n in mating(pd)}: continue  # one solid of an uploaded file, as inspect_part proposes it
        if not isinstance(x.get("name"), str) or x["name"] not in mating(pd): errs.append(f"mating part {x.get('name')!r} was not uploaded (uploaded: {', '.join(mating(pd)) or 'none'}); add_mating_part uploads one, and a solid of the part's own STEP is named with \"solid\": its number")
        elif x.get("step") not in (None, f"inputs/{x['name']}.step"): errs.append("do not set step on a mating part: the server uses the file uploaded with add_mating_part")
        else: x["step"] = f"inputs/{x['name']}.step"
    return errs


def as_meant(S, pd):
    """(S, said): a setup with the usual short forms written out, where only one meaning is possible: a face number for a region, "fixed", a size and a direction for a force, the
    probe and the mesh size the Ratchet page takes by itself. said: what was filled in, for the reply. What it does not know stays as it is, for the checks to name."""
    if not isinstance(S, dict) or S.get("frame"): return S, []
    S, said = json.loads(json.dumps(S)), []; whole_ = lambda v: isinstance(v, int) and not isinstance(v, bool); num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    xyz = lambda v: isinstance(v, list) and len(v) == 3 and all(num(x) for x in v)
    faces = lambda v: {"faces": [v]} if whole_(v) else {"faces": v} if isinstance(v, list) and v and all(whole_(x) for x in v) else None
    def place(x):  # the region of a support or a load, given as face numbers
        if "region" not in x and (r := faces(x.get("faces"))): x.pop("faces"); x["region"] = r
        elif r := faces(x.get("region")): x["region"] = r
    def load(l):
        place(l)
        if "type" not in l and xyz(l.get("force")) and "at" not in l and "moment" not in l: l["type"] = "force"
        if "type" not in l and "p_MPa" in l: l["type"] = "pressure"
        k = l.get("type")
        if k in ("moment", "torque") and (v := next((n for n in ("vector", "moment") if xyz(l.get(n))), None)): l["moment"] = l.pop(v); l["type"] = "remote"; said.append(f"{k} as a remote load with that moment in N mm")
        if k in ("force", "distributed") and "vector" not in l:
            n = next((n for n in ("force", "force_N", "value", "magnitude", "magnitude_N") if n in l), None)
            if n and xyz(l[n]) and "direction" not in l: l["vector"] = l.pop(n)
            elif n and num(l[n]) and l[n] > 0 and xyz(d := l.get("direction")) and any(d): q = math.sqrt(sum(x * x for x in d)); l["vector"] = [l[n] * x / q for x in d]; del l[n], l["direction"]; said.append(f"{k} as vector {[round(x, 3) + 0.0 for x in l['vector']]} N")
        if k == "gravity" and "vector" not in l and num(g := l.get("g")) and xyz(d := l.get("direction")) and any(d) and (f := 1000 if 9.7 < g < 9.9 else 1 if 9700 < g < 9900 else 0): q = math.sqrt(sum(x * x for x in d)); l["vector"] = [g * f * x / q for x in d]; del l["g"], l["direction"]; said.append(f"gravity as {[round(x, 3) + 0.0 for x in l['vector']]} mm/s2")
        if k == "pressure" and "p_MPa" not in l and (n := next((n for n in ("pressure_MPa", "value_MPa") if num(l.get(n))), None)): l["p_MPa"] = l.pop(n)
    if isinstance(S.get("regions"), dict): S["regions"] = {k: faces(v) or v for k, v in S["regions"].items()}
    if "bcs" not in S and isinstance(S.get("supports"), list): S["bcs"] = S.pop("supports")
    for b in S["bcs"] if isinstance(S.get("bcs"), list) else []:
        if not isinstance(b, dict): continue
        place(b); d = b.get("dofs")
        if d is None and str(b.get("type")).lower() == "fixed": b.pop("type"); b["dofs"] = [1, 2, 3]; said.append("fixed as held in x, y and z")
        elif isinstance(d, str) and d and set(d.lower()) <= set("xyz"): b["dofs"] = sorted({"xyz".index(c) + 1 for c in d.lower()})
    for group in [S.get("loads"), *(t.get("loads") for t in (S.get("steps") if isinstance(S.get("steps"), list) else []) if isinstance(t, dict))]:
        for l in group if isinstance(group, list) else []:
            if isinstance(l, dict): load(l)
    m, c = S.get("mesh"), S.get("criteria")
    if num(m): S["mesh"] = m = {"size_mm": m}
    if isinstance(c, dict) and "sf_required" not in c and len(n := [n for n in ("safety_factor", "sf", "min_safety_factor", "required_safety_factor", "sf_min") if num(c.get(n))]) == 1: c["sf_required"] = c.pop(n[0]); said.append(f"criteria.sf_required {c['sf_required']:g}")
    pr = jread(pd / "cad" / "props.json", {}) or {}
    if (m is None or isinstance(m, dict) and "size_mm" not in m) and pr.get("bbox"):
        h = float(f"{estimate.given_size({}, pr.get('volume_mm3'), [b - a for a, b in zip(*pr['bbox'])]):.2g}"); S["mesh"] = {**(m or {}), "size_mm": h}; said.append(f"mesh.size_mm {h:g}, the usual size for this part")
    if S.get("analysis", "static") == "static" and isinstance(c, dict) and "sf_required" in c and "stress_probe" not in c and isinstance(P := S.get("probes", {}), dict):
        whole_part = {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}; n = next((k for k, v in P.items() if v == whole_part), None)
        if n or "vm_max" not in P:
            n = n or "vm_max"; S["probes"] = {**P, n: whole_part}; c["stress_probe"] = n; S.setdefault("convergence", {"probes": [n], "tol_pct": 2}); said.append(f"criteria.stress_probe {n}, the highest von Mises stress of the part, as on the Ratchet page")
    return S, list(dict.fromkeys(said))


def no_open_questions(pd):
    """A run never starts while a blocking Question is unanswered: the answer may change the setup."""
    still = [q for q in console.get_questions(pd) if q["answer"] is None and q.get("blocking", True) is not False]
    if still: raise ToolError("blocking Question(s) still unanswered: " +"; ".join(f"{q['id']} ({q.get('step') or 'no gate'}): {console.clip_words(' '.join(str(q.get('text')).split()), 200)}" for q in still) + f". The user answers with a click on the part's page, or in the AI chat while it is closed (record each reply with record_answer); then call get_answers until open_blocking is empty, then submit.")


def material_echo(S):
    """The material names a setup gives, as "steel -> A36" (materials.echo), so a reply shows what each name became; "" when none is a library alias."""
    if not isinstance(S, dict): return ""
    names = [S.get("material"), *(y.get("material") for y in (S.get("mating_parts") if isinstance(S.get("mating_parts"), list) else []) if isinstance(y, dict))]
    def one(n):  # numbers the setup gives itself win over the library's, so then the name did not become that entry
        own = [w for k, w in (("E_MPa", "stiffness"), ("yield_MPa", "yield strength"), ("Sut_MPa", "tensile strength")) if isinstance(n, dict) and n.get(k) is not None]; e = materials.echo(n.get("name") if isinstance(n, dict) else n)
        return e and (f"{e}, with your own {' and '.join([', '.join(own[:-1])] * (len(own) > 1) + own[-1:])}" if own else e) if "stiffness" not in own or "yield strength" not in own else f"{n.get('name') or 'the part'}, with your own numbers"
    ech = list(dict.fromkeys(e for n in names if (e := one(n))))
    return f" Material: {'; '.join(ech)}." if ech else ""


def order_line(pd):
    """The zip for a shop and what it still lacks, for a tool's reply."""
    code, r = console.order_zip(pd, 1)
    return f"{CONSOLE_URL}/api/parts/{pd.name}/order.zip?qty=1" + ("" if console.drawings(pd) else " (no drawing in it yet: export_part with targets [\"drawing\"] adds one)") if code == 200 else f"not ready: {r['error']}"

def launch(pd, mode=""):
    """Starts jobs.py on pd in the background (it survives an app restart); mode "" is the two-level solve, else a jobs.CHAINS name.
    jobs.py writes .mcp/rc itself when it ends. It leads its own process group, so cancel_job can stop it and its solvers together."""
    m = pd / ".mcp"
    if said := space.before_run(pd): raise ToolError(f"{said} Nothing was started.")
    with console.LOCK, events.locked(pd):
        if console.settle(pd): raise ToolError("a job is already running for this part (one at a time); poll job_status, or cancel_job to stop it")  # started from the console while this one was checked
        rec = {"started": time.time(), "setup": jobs.setup_mark(pd), **({"mode": mode} if mode else {})}
        for f in (m / "rc", m / "engine.out", m / "progress.json", m / "stage", m / "cancel", m / "kept-prev"): f.unlink(missing_ok=True)
        console.wj(m / "job.json", {**oskit.process(), **rec})  # this server answers for the job until its own process is there, so nobody takes it for one that died
        try:
            jobs.set_aside(pd, mode)
            p = check.launch(pd, [mode] if mode else [], {**live.lent(), "RATCHET_LOOK": "1"}, m / "engine.out")  # the AI reads the result as soon as the check ends: its pictures' process loads then (picwait.soon)
        except OSError as ex:
            jobs.keep_prev(pd); console.wj(m / "job.json", {**rec, "lost": True, "lost_at": console.now()}); raise ToolError(f"the solver could not start ({ex}); nothing was run. Try again.")
        JOBS[pd.name] = p; console.wj(m / "job.json", {**oskit.process(p.pid), **rec})


def to_analysis(pd):
    """A submitted FEA run is the Analysis step: a part still at an earlier gate moves there, so the console never shows a
    finished run of the current geometry as "previous rev." or Analysis as "Not started" when the agent skipped set_status."""
    st = jread(pd / "status.json", {}) or {}
    if (GATES.index(st["gate"]) if st.get("gate") in GATES else -1) < GATES.index("analysis"):
        put_status(pd, gate="analysis", state="running", msg="FEA run submitted", waiting_on=None, redo_from=None)


def surface_now(pd):
    """The part's drawn surface (viz/cad.json), or None when it is older than the geometry."""
    f = pd / "viz" / "cad.json"; made = [x.stat().st_mtime for x in (pd / "cad" / "part.step", pd / "inputs" / "part.step") if x.is_file()]
    return jread(f) if f.is_file() and f.stat().st_mtime >= max(made, default=0) else None


def with_setup_picture(text, S, vz):
    """A reply about setup S, with the picture of its supports and loads on the part: a load on a wrong face is seen before the run, not after it."""
    if not isinstance(vz, dict): return [text]
    f = Path(tempfile.mkdtemp(prefix="ratchet-setup-")) / "setup.png"
    try: setuppic.draw(S, vz, str(f)); return [text + " The picture shows the supports (blue) and the loads (red): compare it with what the user asked for.", picture(f)]
    except Exception: return [text]  # the run does not wait for a picture
    finally: shutil.rmtree(f.parent, ignore_errors=True)


@mcp.tool(structured_output=False)
@one_submit_per_part
def submit_job(part_id: str, setup: dict | str = "", reason: str = "", confirm: int = 0) -> list:
    """Check a setup and start the full analysis, after inspect_part and once you know material, supports and loads. `setup` is the setup.json object: get_workflow has the format, and its chapters every kind other than plain static. Leave it out to check the saved setup, as after edit_step, update_part or a change on the page. Returns at once, with every error listed or "Submitted."; then poll job_status. It solves a coarse and a fine mesh and refines by itself when they differ. One job per part. Refused while a blocking Question is unanswered. A mesh over the node limit is refused later, in job_status, before the solve, with the mesh.size_mm to use. Only criteria, probes, checks or combinations changed: judged from the stored stresses, no new solve. When loads, supports or material differ from the saved setup, nothing runs until the user agrees; the reply says whether they click on the open page or answer in the chat. `confirm` is the number from that reply, sent only after the user said yes in the chat. `reason`: one short sentence the user reads next to the change."""
    pd = mine(part_id)
    if setup == "":
        whole(pd, "cad/params.json"); setup = jread(pd / "setup.json")
        if not isinstance(setup, dict): raise ToolError(f"{part_id} has no saved setup yet: give `setup` (get_workflow has the format, inspect_part the faces)")
    try: S = json.loads(setup) if isinstance(setup, str) else setup
    except ValueError as ex: raise ToolError(f"setup is not valid JSON ({ex})")  # the parser message names the line and column
    if (st := state(pd)[0]) in BUSY: raise ToolError(f"a job is already {st} for this part (one at a time); poll job_status, or cancel_job to stop it")  # first, so a fixed setup is never refused for a busy part next
    S, said = as_meant(S, pd); read_as = f" Read or filled in: {'; '.join(said)}." if said else ""
    mat_echo = material_echo(S)  # before check_setup fills the numbers in: the names as the user typed them
    S, renewed = events.renewed(pd, S) if isinstance(S, dict) else (S, [])
    ch = chapters_for(S)  # before the fill too: the library's curve would name the nonlinear chapter for a plain static setup
    errs = check_setup(S, pd)
    pre = ("no STEP file uploaded yet: use create_upload, then inspect_part" if not (pd / "inputs" / "part.step").exists() and not own_cad(pd)
           else "call inspect_part first, so the face ids and geometry are known" if not (pd / ".mcp" / "inspected").exists() else "")
    if not pre: no_open_questions(pd)
    p = check.run(pd, S)  # the engine's own validate: every setup error at once, free (no CAD, mesh or queue)
    if p.returncode:
        eng = [l.removeprefix("ERROR: ") for l in p.stdout.splitlines() if l.startswith("ERROR: ")]
        covered = lambda e: any(x.startswith(e) for x in errs) or (e == "no bcs (rigid body motion)" and any(x.startswith("bcs is empty") for x in errs))  # the server's line says the same, with a hint
        errs += [e for e in eng if e not in errs and not covered(e)] or ([] if errs or pre else _clean_err(p.stdout + "\n" + p.stderr, tail_n=12).splitlines())
    if len(errs) > 1: errs = [e for e in errs if not re.match(r"malformed setup: (Attribute|Type)Error ", e)] or errs  # what the problem named above did to the checks behind it
    if pre: errs.append(pre)  # the engine's schema problems (mesh.size_mm ...) are listed with it, not one round trip later
    if errs: raise ToolError("the setup was rejected (fix all of these and submit again):\n" + "\n".join(errs) + (f"\nThe format is in get_workflow(\"{', '.join(ch)}\")." if ch else ""))  # the server's and the engine's problems in one list
    whole(pd, "setup.json")
    with plain(): e = events.change(pd, "ai", setup=S, reason=reason, confirm=confirm)
    shown = surface_now(pd)  # before the launch, which writes the geometry again
    if e and e["status"] == "pending": return with_setup_picture(events.waiting_words(e, f'call submit_job("{part_id}") with the same setup') + read_as, S, shown)
    rough = None if (pd / "results.json").is_file() else estimate.forecast(pd)  # before the launch, which sets the last result aside
    console.append_log(pd, "job submitted over MCP", "mcp"); launch(pd)  # logged first: it heads the run its engine lines join
    to_analysis(pd)
    nj_ = (S.get("analysis") or "static") in ("static", "harmonic", "random", "shock") and not S.get("criteria") and not S.get("fatigue") and not S.get("fdm") and not S.get("checks") and not S.get("bolts") and not S.get("welds")  # say so before the run, not only in the result
    return with_setup_picture(f"Submitted.{read_as} " + (f"{', '.join(renewed)} named a place from before an edit of the shape, so the face numbers of that edit were saved instead (get_setup). " if renewed else "") + f"Call job_status(\"{part_id}\", wait=50) until it is done: each call answers when the run ends, after 50 s at the latest, and the last one brings the result." + (f" {rough['text']}" if rough else "") + (" Note: this setup has no criteria (no sf_required), fatigue or checks, so the result is not judged against a limit and reads 'CHECKED', not PASS; add criteria {stress_probe, sf_required} for a verdict." if nj_ else "") + (" A buckle run takes longer than a static run on the same mesh: a level whose buckling factors land outside the eigensolver's accurate range is solved again with the load rescaled (job_status says so)." if S.get("analysis") == "buckle" else "") + neg_pressure_note(S) + mat_echo, S, shown)


@mcp.tool(structured_output=False)
def get_dimensions(part_id: str) -> str:
    """The dimensions of a part that declares them: name, label, unit, value, default, min, max, step, and the face or edge its drag handle sits on. Change them with update_part(params={name: value}); a value outside min to max is refused. An uploaded STEP file has none until edit_step gives it one per edit."""
    pd = mine(part_id)
    with plain(): D = dims.read(pd)
    if D: return json.dumps(D, indent=1)
    return "This part declares no dimensions." + (" cad/params.json holds: " + json.dumps(dims.values(pd)) + ". update_part changes them; nothing limits their values." if own_cad(pd) and dims.values(pd) else "")


@mcp.tool(structured_output=False)
@one_submit_per_part
async def update_part(part_id: str, params: dict | str | None = None, step_path: str = "", nodes: int = 0, refine: bool = False, reason: str = "") -> str:
    """Change the geometry of a part that already has a setup and get a stress preview in seconds, without inspect_part or the queue. Give `params` ({name: value}, for a part with dimensions: get_dimensions) or `step_path` (absolute path of a new STEP export of the same part), or neither to repeat the preview. Supports, loads and probes stay on the same physical faces; when a face cannot be matched it stops with an error and solves nothing (then inspect_part and submit_job again). `nodes`: size of the preview mesh (0 = about 7000). `refine`: solve once more with smaller elements at the stress peaks. The preview is one coarse mesh with no convergence check: compare changes with it, never accept a design on it; submit_job checks the one you keep. Dimensions change without asking; the user sees each change and can undo it, with `reason`, one short sentence, next to it."""
    pd = mine(part_id); not_busy(pd); e, dropped = None, []
    whole(pd, *(["cad/params.json"] if params else []))
    if not (pd / "setup.json").exists(): raise ToolError("this part has no setup yet: call inspect_part and submit_job once; update_part then repeats that setup on the changed geometry")
    try: P = json.loads(params) if isinstance(params, str) else (params or {})
    except ValueError as ex: raise ToolError(f"params is not valid JSON ({ex})")
    if not isinstance(P, dict) or not all(isinstance(k, str) and num(v) for k, v in P.items()): raise ToolError('params must be an object of numbers, for example {"t": 6.5}')
    if P and step_path: raise ToolError("give params or step_path, not both")
    if nodes != 0 and not num(nodes, 1000, 200000, integer=True): raise ToolError("nodes must be a whole number from 1000 to 200000 (0 = the default, about 7000)")
    if step_path:
        if own_cad(pd) and not console.can_upload_step(pd): raise ToolError("this part's geometry comes from its own cad/part.py, not from a STEP file: change it with params")
        dropped = stepedit.edits(pd)
        f, data = local_step(step_path)
        with plain(), events.writes(pd, "ai", f"STEP replaced from {f.name}", reason, ("inputs/part.step",)) as w: console.save_step(pd, data)
        e = w["event"]; console.append_log(pd, f"STEP replaced from {f.name} ({len(data)} bytes)", "mcp")
    if P:
        if not own_cad(pd): raise ToolError("this part is a STEP file, so it has no parameters to change: edit_step moves a flat face or changes a hole, or give the changed STEP file as step_path, or have the user upload it to the same part (create_upload with its part_id)")
        with plain(): e = await asyncio.to_thread(events.change, pd, "ai", params=P, reason=reason)
        if e and e["status"] == "pending": return events.waiting_words(e, f'call update_part("{part_id}")')
    return await previewed(pd, e, P, nodes, refine, dropped)


def doubts(level):
    """What the engine doubts about a level, for the AI: whether its numbers mean anything, why, and what to do."""
    return [("NO VALID RESULT: " if r["void"] else "WARNING: ") + flags.words(r) for r in flags.of(level)]


async def previewed(pd, e, P, nodes=0, refine=False, dropped=()):
    """The stress preview after change e of a part with a setup, as text (update_part, edit_step)."""
    part_id = pd.name; r = await asyncio.to_thread(live.run_change, pd, e, nodes=nodes or None, refine=bool(refine))
    if r.get("rc") != 0:
        if r.get("rc") == 5: raise ToolError("the update stopped: " + str(r.get("error") or "the setup or the geometry was refused"))
        raise ToolError("the update failed: " + str(r.get("error") or "no message") + "".join("\n" + l for l in (r.get("log") or [])[-6:-1]))
    L, tm = r.get("level") or {}, r.get("times") or {}
    console.append_log(pd, f"preview update over MCP: {L.get('nodes')} nodes, {fmt(tm.get('total_s'))} s" + (f", params {json.dumps(P)}" if P else ""), "mcp")
    out = [f"Preview of {part_id}: one coarse mesh, {L.get('nodes')} nodes, element size {fmt(L.get('size_mm'))} mm, {fmt(tm.get('total_s'))} s. Geometry {'rebuilt' if r.get('geometry') == 'rebuilt' else 'unchanged'}."]
    if dropped: out.append(f"The new STEP file replaced the old one with its direct edits ({'; '.join(dropped)}); make them again with edit_step if they are still wanted.")
    N = flags.numbers(L, "probes", "sf", "temperature")
    out += [f"{k} = {fmt(v)}" + (f" @ {(L.get('probe_at') or {})[k]}" if k in (L.get("probe_at") or {}) else "") for k, v in (N.get("probes") or {}).items()]
    if N.get("sf") is not None:
        need, had = ((jread(pd / "setup.json") or {}).get("criteria") or {}).get("sf_required"), ((jread(pd / "results.json") or {}).get("sf") or {}).get("value")
        out.append(f"safety factor = {fac(N['sf'], need)}" + "".join(f"; {w} {say(v)}" for w, v, say in (("required", need, fmt), ("in the last full check, on a finer mesh,", had, lambda v: fac(v, need))) if isinstance(v, (int, float))))
    if N.get("temperature"): out.append(f"hottest point = {fmt(N['temperature']['value'])} C")
    out += doubts(L)
    if L.get("too_coarse") and not flags.void(L): out.append(COARSE)
    if L.get("too_stiff") and not flags.void(L): out.append(STIFF)
    if L.get("mass_kg") is not None: out.append(f"mass_kg = {fmt(L['mass_kg'])}")
    R = r.get("refined")
    if R: out += [f"Refined at the stress peaks: {R.get('nodes')} nodes, element size down to {fmt(R.get('size_min_mm'))} mm, {fmt(tm.get('refined_result_s'))} s."] + [f"{k} = {fmt(v)}" for k, v in (flags.numbers(R, "probes").get("probes") or {}).items()] + ([f"safety factor = {fac(R['sf'])}"] if R.get("sf") is not None and not flags.void(R) else []) + [x for x in doubts(R) if x not in out] + ([COARSE] if R.get("too_coarse") and not flags.void(R) else []) + ([STIFF] if R.get("too_stiff") and not flags.void(R) else [])
    elif refine: out.append("No refined level: no element of the preview asks for a smaller size (or the model is a shell model).")
    out += [l for l in r.get("log") or [] if l.startswith("[faces]")]
    return "\n".join(out) + "\nA preview, not a checked result: no convergence check ran. Compare design changes with it, then call submit_job(\"" + part_id + "\") on the design you keep: without a setup it checks the saved one."


@mcp.tool(structured_output=False)
@one_submit_per_part
async def edit_step(part_id: str, face: int, by: float | None = None, diameter: float | None = None, radius: float | None = None, reason: str = "") -> list:
    """Change the shape of an uploaded STEP part without a CAD program. `face`: its id from inspect_part. Give one of: `by` (mm) moves a flat face along its normal, positive = outward (adds material), negative = inward; `diameter` (mm) gives the round hole of that face a new diameter (its countersink, chamfer or flat bottom keep their width); `radius` (mm) rounds the edge of that rounded face at a new radius. The edit becomes a dimension with limits, for update_part, optimize_size and Undo. Supports, loads and probes stay on the same faces. An edit that breaks the solid or a neighbouring face is refused with the range that works. With a setup the reply is a stress preview, as in update_part: submit_job checks the design you keep. `reason`: one short sentence for the user."""
    pd = mine(part_id); not_busy(pd)
    if not (pd / ".mcp" / "inspected").exists(): raise ToolError("the faces of this part are not known yet: call inspect_part first")
    with plain(): e = await asyncio.to_thread(stepedit.make, pd, "ai", face, by, diameter, reason, radius)
    if e is None: return ["Nothing changed: the part already has this size."]
    d = next((x for x in dims.read(pd) if x["name"] in e["after"].get("params", {})), None); console.append_log(pd, f"{e['what']} over MCP", "mcp")
    said = f"{e['what']}." + (f" Dimension {d['name']} = {fmt(d['value'])} mm, limits {fmt(d['min'])} to {fmt(d['max'])} mm." if d else "")
    def size(): B = [f["bbox"] for f in jread(pd / "cad" / "faces.json", []) or [] if len(f.get("bbox") or []) == 6]; return " Outer size now " + " x ".join(f"{max(b[i + 3] for b in B) - min(b[i] for b in B):.4g}" for i in range(3)) + " mm." if B else ""
    if (pd / "setup.json").exists() and not console.is_frame(pd): t = await previewed(pd, e, e["after"].get("params", {})); return [said + size() + "\n" + t]
    try: await _run_script("engine.py", str(pd), "faces", timeout=180, label="building the edited part", tail=10)
    except ToolError as ex: events.failed(pd, e, str(ex)[-400:]); raise
    p = jread(pd / "cad" / "props.json", {})
    said += f"\nVolume now {fmt(p.get('volume_mm3'))} mm3.{size()} The face ids stay the same; inspect_part shows the new sizes."
    try: return [said, picture(await asyncio.to_thread(render, pd, jread(pd / "cad" / "faces.json", [])))]
    except Exception as ex: return [f"{said}\n(picture not available: {ex})"]


async def scripted(pd, script, dimensions, reason, confirm, rebuild, again):
    """The AI's CAD script on part pd (cadscript.py): what waits for the user, or what the part is now, a new part with its faces and picture."""
    if console.is_frame(pd): raise ToolError("this part is a frame; make a new part with create_part")
    with plain(): r = await asyncio.to_thread(cadscript.submit, pd, script, dimensions, reason, confirm, rebuild)
    if r.get("wait"): return [cadscript.waiting(r["wait"], again)]
    e = r["event"]
    if e is None: return ["Nothing changed: the part already is this script with these dimensions."]
    console.append_log(pd, f"{e['what']} over MCP", "mcp"); said = "\n".join([f"{e['what']}: " + ("it matches the STEP file, and every dimension was tried." if rebuild else "it builds, and every dimension was tried."), *r["log"]])
    if (pd / "setup.json").exists(): return [said + "\n" + await previewed(pd, e, {})]
    try: faces, *pic = await inspect_part(pd.name)
    except ToolError as ex: return [f"{said}\ninspect_part(\"{pd.name}\") did not work: {ex}"]  # the part is made, so the reply says so
    return [f"{said}\nWhat inspect_part says (do not call it again, only with an offset for more faces):\n{faces}", *pic]


@mcp.tool(structured_output=False)
async def create_part(name: str = "", script: str = "", dimensions: list[dict] | str = "", reason: str = "", part_id: str = "", confirm: int = 0) -> list:
    """Make a new parametric part from a build123d script you write, without a STEP file or CAD program. `script`: Python that sets `part` to one solid, e.g. from build123d import *\\npart = Box(P["L"], 30, P["T"]) - Pos(P["L"]/2 - 10, 0, 0) * Cylinder(P["R"], P["T"]). `dimensions` (mm), which the user can drag, type and optimise: [{"name": "L", "label": "Length", "value": 80, "min": 60, "max": 120, "step": 1, "kind": "linear", "radius" or "diameter"}]; the script must use each one as P["name"]. Imports: only build123d, math, numpy, itertools, functools; no reading, writing or starting anything. The script runs on the user's PC, so the first one of a part waits for the user's yes: the reply says how to ask, then call again with its part_id (and `confirm` when it says so). It must build one valid solid at every value, min and max within 120 s, or nothing changes and the reply says why. To redesign the part later pass its `part_id`: supports and loads stay on the same faces, and a lost face is reported. `reason`: one short sentence for the user."""
    with plain():
        if t := cadscript.trouble(script): raise events.Refused(t)
        D = cadscript.listed(dimension_rows(dimensions))
    if not part_id and confirm: raise ToolError("give the part_id that the first call returned together with confirm")
    pd = mine(part_id) if part_id else new_part(name)
    if part_id: not_busy(pd)
    said, *pic = await one_script(part_id=pd.name, script=script, D=D, reason=reason, confirm=confirm, rebuild=False, again=f'call create_part(part_id="{pd.name}")')
    return [f"part_id: {pd.name}\n{said}", *pic]


@mcp.tool(structured_output=False)
async def rebuild_part(part_id: str, script: str, dimensions: list[dict] | str, reason: str = "", confirm: int = 0) -> list:
    """Turn an uploaded STEP part into a parametric one with a build123d script that draws the same part. Take sizes and positions from inspect_part and keep the file's coordinates; `script`, `dimensions`, `reason` and the user's yes are as in create_part. It is taken only when it matches the file: volume within 0.1 %, bounding box within 0.05 mm, each face paired with one of its type (centre within 0.1 % of the diagonal, area within 0.5 %). Otherwise nothing changes and the reply lists the differences with face ids: correct the script and call again. Supports and loads stay on the same faces, and the user can undo it."""
    pd = mine(part_id); not_busy(pd)
    if not (pd / "inputs" / "part.step").is_file(): raise ToolError("this part has no STEP file to rebuild: create_part makes a part from a script alone")
    if not (pd / ".mcp" / "inspected").exists(): raise ToolError("the faces of this part are not known yet: call inspect_part first")
    return await one_script(part_id=part_id, script=script, D=dimension_rows(dimensions), reason=reason, confirm=confirm, rebuild=True, again=f'call rebuild_part("{part_id}")')


def dimension_rows(d):
    try: return json.loads(d) if isinstance(d, str) and d.strip() else d
    except ValueError as ex: raise ToolError(f"dimensions is not valid JSON ({ex})")


@one_submit_per_part
async def one_script(part_id, script, D, reason, confirm, rebuild, again): return await scripted(mine(part_id), script, D, reason, confirm, rebuild, again)


def neg_pressure_note(S):
    """A negative p_MPa pulls the surface outward (suction or tension); name each such load so a sign typed by mistake shows before the run."""
    ls = [(f"loads[{i}]", l) for i, l in enumerate(S.get("loads") or [])] + [(f"steps[{j}] loads[{i}]", l) for j, s in enumerate(S.get("steps") or []) if isinstance(s, dict) for i, l in enumerate(s.get("loads") or [])]
    neg = [f"{lb} (p_MPa {l['p_MPa']:g})" for lb, l in ls if isinstance(l, dict) and l.get("type") == "pressure" and isinstance(l.get("p_MPa"), (int, float)) and l["p_MPa"] < 0]
    return f" Note: {', '.join(neg)} {'is a negative pressure' if len(neg) == 1 else 'are negative pressures'}: it pulls the surface outward (suction or tension); a positive p_MPa pushes into the surface. If the sign was a typo, cancel_job and submit again." if neg else ""


@mcp.tool(structured_output=False)
def cancel_job(part_id: str) -> str:
    """Stop this part's queued or running job at once. A finished job cannot be cancelled."""
    pd = mine(part_id)
    if live.serving() == os.path.abspath(pd):
        live.stop(); console.append_log(pd, "preview update cancelled over MCP", "mcp")
        return f"Stopped the update_part preview for {part_id}."
    if state(pd)[0] not in BUSY: raise ToolError("no queued or running job for this part; nothing to cancel")
    r = console.stop_run(pd, "mcp")
    if p := JOBS.get(pd.name): p.poll()
    if not r: return f"The run of {part_id} ended just now, before it was stopped; job_status says how."
    console.append_log(pd, "job cancelled over MCP" if r["started_by"] == "mcp" else f"the run started on the Ratchet page was stopped by {console.AI_NAME} (cancel_job)", "mcp")
    return f"Cancelled the {'job' if r['started_by'] == 'mcp' else 'run the user started on the Ratchet page'} for {part_id}: its solver is stopped and the engine queue is free." + (" It wrote no result, so the previous finished result and its pictures are kept (job_results shows it)." if r["kept_previous"] else "")


@mcp.tool(structured_output=False)
@one_submit_per_part
def optimize_topology(part_id: str, topology: dict | str, process: str) -> str:
    """Make a part lighter for its loads by removing material. Needs a finished static job; its setup is reused. `topology`: {"volume_fraction": share of the volume kept, 0 to 1, from the user, "keep": [regions that stay solid], "extrude": "x"|"y"|"z", "cyclic", "mirror", "filter_mm", "max_iter" ...}: get_workflow("optimize"). `process`: profile_2d (waterjet, laser), cnc_3axis, turning, mill_turn, sheet_metal, am_fdm, am_sla, am_sls or am_metal; cnc_3axis, turning, mill_turn and sheet_metal need topology.extrude. ONE background job: optimisation, a rebuild that can be made, a confirming solve, a DFM check and the CAD files. Poll job_status, then job_results."""
    pd = mine(part_id); no_open_questions(pd); whole(pd)
    try: T = json.loads(topology) if isinstance(topology, str) else topology
    except ValueError as ex: raise ToolError(f"topology is not valid JSON ({ex})")  # as submit_job
    S, job = jread(pd / "setup.json"), jread(pd / ".mcp" / "job.json") or {}
    if not isinstance(S, dict) or S.get("analysis", "static") != "static" or not ((jread(pd / "results.json") or {}).get("analysis") == "static" or job.get("mode") == "topology"):
        raise ToolError("optimising needs a finished static job for this part first: submit_job with the load case, then job_results; the optimiser reuses that setup")
    try: lighten.check(T, S); lighten.check_process(T, process)
    except ValueError as ex: raise ToolError(str(ex))
    if state(pd)[0] in BUSY: raise ToolError(f"a job is already {state(pd)[0]} for this part (one at a time); poll job_status, or cancel_job to stop it")
    if not any((pd / d / "part.step").exists() for d in ("inputs", "cad")): raise ToolError("this part has no geometry yet: upload a STEP file or make it with create_part first")
    with plain(): events.hold_ai(pd)
    def enough_rounds():  # before anything is deleted: topo.py check mode exits 5 when max_iter is below what this layout needs
        try: ck = subprocess.run([sys.executable, str(HERE / "topo.py"), str(pd), "check"], capture_output=True, text=True, timeout=900, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired: raise ToolError("the max_iter check timed out; nothing was run. Try again.")
        if not ck.returncode: return
        lines = _clean_err(ck.stdout + "\n" + ck.stderr, tail_n=6).splitlines() or ["no output"]
        if ck.returncode == 5: raise ToolError(next((l for l in lines if "max_iter" in l), lines[-1]) + ". Nothing was run. Raise topology.max_iter or adjust volume_fraction/er and retry.")
        raise ToolError(f"could not check max_iter (topo.py rc {ck.returncode}): {lines[-1]}. Nothing was run. Check setup.json (get_setup) and retry optimize_topology.")
    with plain(): lighten.ready(pd, T, process, "ai", f"Topology optimisation started ({process})", enough_rounds)
    console.append_log(pd, f"topology job submitted over MCP ({process})", "mcp"); launch(pd, "topology")
    return (f"Submitted: topology, rebuild, confirming solve, DFM ({process}) and export as one job. Call job_status(\"{part_id}\", wait=50) until it is done; it shows the stage and takes much longer than a plain run. The last answer brings the result.")


def _json_safe(x):
    """Convert non-finite floats (inf/nan) to strings so json.dumps always emits strict RFC 8259 JSON."""
    if isinstance(x, float):
        if x != x: return "nan"
        if x == float("inf"): return "infinite"
        if x == float("-inf"): return "-infinite"
        return x
    if isinstance(x, dict): return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, list): return [_json_safe(v) for v in x]
    return x


@mcp.tool(structured_output=False)
def get_dfm_rules(process: str, material: str = "", thickness_mm: float | None = None, supports: bool | None = None) -> str:
    """The rules of a manufacturing process (Hard Rules and advice), to read before you propose concepts or build CAD. `process`: profile_2d, cnc_3axis, turning, mill_turn, sheet_metal, am_fdm, am_sla, am_sls or am_metal. Optional: `material` ("6061-T6", "PLA"), `thickness_mm` (for rules that scale with the plate), `supports` (3D printing). Needs no part."""
    try: return harness.dfm_playbook(process, material=material, thickness_mm=thickness_mm, supports=supports)
    except ValueError as e: raise ToolError(str(e))


@mcp.tool(structured_output=False)
def hand_calc(calc: str = "list", params: dict | str | None = None) -> str:
    """A classical hand calculation (mm, N, MPa, tonne/mm3, Hz, cycles) to size a part before CAD or to get a target for setup.checks. hand_calc("list") gives all 24 with their parameters: sections, bending, torsion, von Mises, stress concentration, beams, bolted lug, column and plate buckling, first frequency of a cantilever, fatigue strength, planar frame. Returns JSON."""
    if isinstance(params, str):
        try: params = json.loads(params) if params.strip() else {}
        except ValueError as ex: raise ToolError(f"params is not valid JSON ({ex})")
    if params is not None: walk(params)
    try: res = handcalc.run(calc, params)
    except (ValueError, TypeError) as e: raise ToolError(str(e))
    return json.dumps(_json_safe(res), indent=1)


def check_optimize(O, S, pd):
    """Validates the optimize block that size.py reads, catching bad bounds, probes or missing constraints before queuing."""
    if not isinstance(O, dict): raise ToolError('optimize must be a JSON object with "params": {"name": [lo, hi], ...}')
    walk(O)
    if set(O) - OPT_KEYS: raise ToolError(f"unknown optimize key(s) {sorted(set(O) - OPT_KEYS)}; allowed: {', '.join(sorted(OPT_KEYS))}")
    pr = O.get("params")
    if not isinstance(pr, dict) or not pr: raise ToolError('optimize.params is required: a non-empty object {"param": [lo, hi], ...}')
    for n, v in pr.items():
        if not isinstance(n, str) or not n.strip(): raise ToolError("optimize.params keys must be non-empty parameter names")
        if not (isinstance(v, list) and len(v) == 2 and num(v[0]) and num(v[1]) and v[0] < v[1]):
            raise ToolError(f"optimize.params[{n!r}] must be [lo, hi] with numeric lo < hi")
    rd = O.get("round", {})
    if not isinstance(rd, dict) or set(rd) - set(pr): raise ToolError('optimize.round must be {"param": step in mm or [sizes]}, with names from optimize.params')
    for n, r in rd.items():
        try: dims.sizes(*pr[n], r)
        except ValueError as ex: raise ToolError(f"optimize.round[{n!r}] {ex}")
    if O.get("objective", "mass") != "mass": raise ToolError('optimize.objective must be "mass"')
    if "runs" in O and not num(O["runs"], 2, 100, True): raise ToolError("optimize.runs must be an integer from 2 to 100 (default 12)")
    if "confirm" in O and not num(O["confirm"], 1, 10, True): raise ToolError("optimize.confirm must be an integer from 1 to 10 (default 2)")
    limits = O.get("limits", [])
    if not isinstance(limits, list): raise ToolError("optimize.limits must be a list of limit objects {probe, min/max, setup?}")
    lim_keys = {"probe", "min", "max", "setup"}
    for i, l in enumerate(limits):
        if not isinstance(l, dict): raise ToolError(f"optimize.limits[{i}] must be a JSON object")
        if set(l) - lim_keys: raise ToolError(f"optimize.limits[{i}] has unknown key(s) {sorted(set(l) - lim_keys)}; allowed: probe, min, max, setup")
        f, T = l.get("setup"), S
        if f is not None:
            if not isinstance(f, str) or not f or Path(f).name != f or not (pd / f).is_file():
                raise ToolError(f"optimize.limits[{i}].setup {f!r} must name an existing setup file in the part folder")
            T = jread(pd / f)
            if not isinstance(T, dict): raise ToolError(f"optimize.limits[{i}].setup {f!r} is not valid JSON")
        N = T.get("buckle" if T.get("analysis") == "buckle" else "modes", 0) if T.get("analysis") in ("buckle", "modal", "harmonic", "random", "shock") else 0
        ok_probes = set(T.get("probes") or {}) | {f"{'bf' if T.get('analysis') == 'buckle' else 'f'}{k}" for k in range(1, int(N or 0) + 1)}
        if not isinstance(l.get("probe"), str) or l["probe"] not in ok_probes:
            raise ToolError(f"optimize.limits[{i}].probe {l.get('probe')!r} is not defined" + (f" in {f}" if f else " in setup.json") + f" (available: {', '.join(sorted(ok_probes)) or 'none'})")
        if "min" not in l and "max" not in l: raise ToolError(f"optimize.limits[{i}] on {l['probe']!r} needs min or max")
        if "min" in l and not num(l["min"]): raise ToolError(f"optimize.limits[{i}].min must be a finite number")
        if "max" in l and not num(l["max"]): raise ToolError(f"optimize.limits[{i}].max must be a finite number")
        if "min" in l and "max" in l and l["min"] > l["max"]: raise ToolError(f"optimize.limits[{i}]: min must be <= max")
    if not (S.get("criteria") or S.get("fatigue") or limits):
        raise ToolError("optimize needs at least one constraint: add criteria (sf_required), fatigue, or optimize.limits")


@mcp.tool(structured_output=False)
@one_submit_per_part
def optimize_size(part_id: str, optimize: dict | str) -> str:
    """Find the lightest dimensions of a parametric part (cad/part.py reading cad/params.json, not an uploaded STEP) that keep every limit. Needs a setup with at least one limit (criteria, fatigue or optimize.limits). `optimize`: {"params": {"h": [8, 16]}, "objective": "mass", "runs": 12, "confirm": 2, "limits": [{"probe": "tip_uz", "min": -1.5}]}; more in get_workflow("optimize"). Runs in the background; poll job_status, then job_results."""
    pd = mine(part_id); no_open_questions(pd); whole(pd)
    try: O = json.loads(optimize) if isinstance(optimize, str) else optimize
    except ValueError as ex: raise ToolError(f"optimize is not valid JSON ({ex})")
    if state(pd)[0] in BUSY: raise ToolError(f"a job is already {state(pd)[0]} for this part (one at a time); poll job_status, or cancel_job to stop it")
    cp = pd / "cad" / "part.py"
    if not cp.is_file() or cp.read_text(encoding="utf-8", errors="replace").strip() == STUB.strip():
        raise ToolError("optimize_size needs a parametric cad/part.py that reads parameters from cad/params.json (this part only has an uploaded STEP stub); edit_step or rebuild_part gives a STEP part dimensions; optimize_topology works on its shape as it is")
    S = jread(pd / "setup.json")
    if not isinstance(S, dict): raise ToolError("no setup.json saved for this part: run submit_job first (or save a valid setup.json)")
    if S.get("analysis") == "frame" or console.is_frame(pd): raise ToolError("optimize_size applies to parametric solid parts, not tube frames")
    if S.get("shell"): raise ToolError("optimize_size does not support shell setups")
    check_optimize(O, S, pd)
    with plain():
        events.hold_ai(pd)
        for i in (0, 1): dims.check(pd, {n: v[i] for n, v in O["params"].items()})
        events.unlocked(pd, O["params"])
        events.change(pd, "ai", setup={**S, "optimize": O}, what=f"Size optimisation started over {', '.join(O['params'])}")
    (pd / "optimize" / "size.json").unlink(missing_ok=True)
    console.append_log(pd, f"size optimisation submitted over MCP ({', '.join(O['params'])})", "mcp")
    launch(pd, "size")
    return (f"Submitted parametric size optimisation over {', '.join(O['params'])} ({int(O.get('runs', 12))} coarse runs, up to {int(O.get('confirm', 2))} fine confirm run(s)). "
            f"Call job_status(\"{part_id}\", wait=50) until it is done; the last answer brings the result.")


@mcp.tool(structured_output=False)
async def check_dfm(part_id: str, process: str = "", build_dir: list[float] | None = None, supports: bool | None = None) -> str:
    """Check the part's current geometry against the rules of a manufacturing process (names as in get_dfm_rules; default the one in the brief). Seconds, after inspect_part. Returns pass or each broken rule with value, limit, place and fix, and the advice it does not check. The process is recorded for the part. 3D printing (am_*): `build_dir` [x, y, z] is the direction the layers stack in (default the last one given, else the setup's fdm.build_dir, else +z); `supports` true when it may print with supports (overhangs are then allowed). Both are kept for the part: omit them to keep the last ones. While a job or a preview runs for the part it checks the geometry built last and saves nothing."""
    pd = mine(part_id); process = process or (jread(pd / "brief.json", {}) or {}).get("process_key") or ""
    if process not in dfm.PROCESSES: raise ToolError(("" if process else "check_dfm needs the manufacturing process, and the part's brief names none: ") + f"process must be one of {', '.join(dfm.PROCESSES)}")
    if supports is not None and not process.startswith("am_"): raise ToolError("supports applies to 3D printing (am_*) only")
    if build_dir is not None:
        if not process.startswith("am_"): raise ToolError("build_dir applies to 3D printing (am_*) only")
        if not (isinstance(build_dir, list) and len(build_dir) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in build_dir) and any(build_dir)): raise ToolError("build_dir needs three numbers, not all 0, e.g. [1, 0, 0] for layers stacking along x")
    if not (pd / "cad" / "part.step").exists(): raise ToolError("no geometry yet: call inspect_part first")
    try: not_busy(pd); running = ""
    except ToolError as ex: running = str(ex).split(";")[0]  # a job or a preview owns the part's files: check a copy of the last built geometry and leave the part alone
    b = jread(pd / "brief.json", {}) or {}
    if build_dir is not None: b["dfm"] = {**(b.get("dfm") or {}), "build_dir": [float(x) for x in build_dir]}
    if supports is not None: b["dfm"] = {**(b.get("dfm") or {}), "supports": bool(supports)}
    if set_ := [k for k, v in (("build_dir", build_dir), ("supports", supports)) if v is not None]: b["dfm_by_check"] = sorted(set(b.get("dfm_by_check") or []) | set(set_))  # the report names these as set by check_dfm, not as brief overrides
    with tempfile.TemporaryDirectory(prefix="dfm-check-") if running else contextlib.nullcontext(pd) as wd:
        wd = Path(wd)
        if running:
            (wd / "cad").mkdir(); shutil.copy2(pd / "cad" / "part.step", wd / "cad" / "part.step")
            if (pd / "setup.json").exists(): shutil.copy2(pd / "setup.json", wd / "setup.json")
        console.wj(wd / "brief.json", {**b, "process_key": process})
        if not running: events.record(pd, "ai")
        await _run_script("dfm.py", str(wd), timeout=300, ok_rcs=(0, 1), label="the DFM check", hint=f"{running[:1].upper()}{running[1:]} and may be writing the geometry: retry check_dfm in a few seconds." if running else "Verify the part is a single valid solid (inspect_part) and retry check_dfm.")
        D = jread(wd / "dfm.json") or {}; V = D.get("violations") or []
    o = [f"DFM {D.get('process', process)}: " + ("PASS, no Hard Rule violated" if D.get("pass") else f"{len(V)} Hard Rule violation(s)")]
    if running: o.append(f"Note: {running}, so this read the geometry built last (cad/part.step, saved {datetime.fromtimestamp((pd / 'cad' / 'part.step').stat().st_mtime):%Y-%m-%d %H:%M:%S}) and saved nothing to the part. Run check_dfm again afterwards to put the result in the report.")
    L = D.get("limits") or {}
    if process.startswith("am_") and L.get("build_dir"): o.append(f"build direction (layers stack along) {[round(float(x), 4) for x in L['build_dir']]}, from {L.get('build_dir_source', 'the default (+z)')}; pass build_dir to check another orientation")
    o += [f"- {v.get('rule')}: value {fmt(v.get('value'))}, limit {fmt(v.get('limit'))}, at {[round(x, 2) for x in (v.get('where') or {}).get('point', [])]} mm. Fix: {v.get('fix')}" for v in V[:200]]  # every violation is listed (no tool serves dfm.json)
    if len(V) > 200: o.append(f"... {len(V) - 200} more of the same rules at other places")
    return "\n".join(o + ["Advisory notes (not checked):"] + [f"- {a}" for a in (D.get("advisories") or [])[:12]])


def export_verdict(rc, out, chk, targets):
    """The first sentence of export_part: what export.py said (its [export] lines: the file and the % off of a mismatch) and which requested native rebuilds were not written (export/check.json), so the reply never claims a target that is not there."""
    lines = [l[len("[export] "):] for l in out.splitlines() if l.startswith("[export] ")]
    if rc == 0: head = "Export passed."
    else:
        why = next((l for l in reversed(lines) if "does not match" in l or "do not match" in l or "MISMATCH" in l), None)
        head = "Export finished with a mismatch: " + (why or "an exported file differs from the analysed volume (export/check.json)") + "."
    vol = [f"{k} {c['volume_mm3']:.6g} mm3 ({c['d_volume_pct']:+.3f} %{'' if c.get('match') else ', MISMATCH'})" for k, c in (chk or {}).items()
           if k not in ("ir_rebuild", "native", "analysed") and isinstance(c, dict) and "file" in c and "volume_mm3" in c and "d_volume_pct" in c]
    if vol and (chk.get("analysed") or {}).get("volume_mm3"): head += f" Volume check against the analysed {chk['analysed']['volume_mm3']:.6g} mm3: " + "; ".join(vol) + "."  # the check the tool description promises
    nat = {k: v for k, v in ((chk or {}).get("native") or {}).items() if k in targets}
    done = [k for k, v in nat.items() if str(v).startswith("written")]
    notw = [f"{k} ({v})" for k, v in nat.items() if not str(v).startswith("written")]
    if done: head += " Native rebuilds written: " + ", ".join(done) + "."
    if notw: head += " Native rebuilds NOT written: " + "; ".join(notw) + "."
    return head


@mcp.tool(structured_output=False)
async def export_part(part_id: str, targets: list[str] | None = None, shop: dict | None = None) -> str:
    """Write the part's CAD files into its export folder (the Ratchet page's .zip has them too). `targets`: neutral (STEP, IGES, STL, 3MF, BREP; the default), drawing (one overview sheet for an order as PDF and DXF: three views, outer sizes, round holes with their count, material, mass; the STEP file stays the master), and rebuild scripts for fusion, onshape, solidworks and freecad, which need the feature model an optimisation job writes and are written only when it rebuilds the analysed part (the reply names what does not match). The freecad script and the solidworks graph are tested in those programs; fusion and onshape are experimental, never run there: write one only when the user asks and tell them to check the rebuilt volume. solidworks also needs the separate SolidPilot connector. `shop`: what the user told you for the order, kept for the drawing and ORDER.txt: {"tolerance": "ISO 2768-m", "finish": "Ra 3.2", "threads": {"5": "M6"} (by hole diameter in mm), "note": "..."}; never your own guess. Returns the files and the volume check."""
    pd = mine(part_id); native = (pd / "cad" / "features.json").exists()
    t = list(dict.fromkeys(targets or ("neutral",)))  # native rebuilds are experimental: only when asked for
    if not all(x in (*EXPORT_TARGETS, "drawing") for x in t): raise ToolError(f"targets must be from: {', '.join((*EXPORT_TARGETS, 'drawing'))}")
    draw = "drawing" in t; t = [x for x in t if x != "drawing"]
    if set(t) - {"neutral"} and not native: raise ToolError("native targets need the feature model that optimize_topology writes; use targets [\"neutral\"] (STEP, IGES, STL, 3MF, BREP) for this part")
    if not (pd / "cad" / "part.step").exists(): raise ToolError("no geometry yet: call inspect_part first")
    not_busy(pd); drawn = ""
    if shop:
        if no := set(shop) - {*console.ORDER, "threads"}: raise ToolError(f"shop has no {', '.join(sorted(map(str, no)))}: use tolerance, finish, threads, note")
        code, r = await asyncio.to_thread(console.save_brief, pd.name, {"order": shop})
        if code != 200: raise ToolError(r["error"])
    if draw:
        code, r = await asyncio.to_thread(console.write_drawing, pd)
        if code != 200: raise ToolError(r["error"])
        drawn = f"Drawing written: {', '.join(r['files'])}. An overview for the order: the STEP file is the master, send both. "
        if not t: return drawn + f"They are in the deliverable .zip ({CONSOLE_URL}/api/parts/{pd.name}/deliverable.zip) and in the zip for a shop: {order_line(pd)}."
    rc, out = await _run_script("export.py", str(pd), *t, timeout=600, ok_rcs=(0, 1), label="the export", hint='Verify geometry with inspect_part and retry export_part with targets=["neutral"].')
    manifest = pd / "export" / "manifest.json"
    files = [f"{x['path']} ({x.get('bytes', '?')} bytes)" for x in (jread(manifest, {}) or {}).get("files", [])]
    if manifest.exists(): files.append("manifest.json")  # export.py writes it after the list, so it is not in the list: count it like the console feed does
    return (f"{drawn}{export_verdict(rc, out, jread(pd / 'export' / 'check.json', {}) or {}, t)} {len(files)} files in the part's export folder: " + "; ".join(files[:30])
            + f". They are in the deliverable .zip, folder export/ (File > Download deliverable on {link(pd.name)}"
            + f", or {CONSOLE_URL}/api/parts/{pd.name}/deliverable.zip).")  # the page has no per-file list


@mcp.tool(structured_output=False)
async def export_results(part_id: str) -> str:
    """Write the raw results of the last run to export/raw/ in the part's folder: the solver input file with the mesh (<part>.inp, Abaqus/CalculiX format), <part>.vtu for ParaView (displacement and stress of every load case and combination; the mode shapes; for harmonic, random and shock also the peak or RMS displacement, stress and acceleration and the preload) and CSV tables of probes, support and connection forces and load cases. Solves nothing. A new run removes them: call it again. Not for tube frames."""
    pd = mine(part_id); not_busy(pd)
    rc, out = await _run_script("rawout.py", str(pd), timeout=600, ok_rcs=(0, 5), label="the export of the raw results")
    if rc: raise ToolError(next((l[7:] for l in out.splitlines() if l.startswith("ERROR: ")), "no result to export"))
    files = [l[6:] for l in out.splitlines() if l.startswith("[raw] ")]
    return f"{len(files)} files written: " + "; ".join(files) + f". Folder: {pd / rawout.DIR}. They are also in the deliverable .zip, folder {rawout.DIR}/ ({CONSOLE_URL}/api/parts/{pd.name}/deliverable.zip)."


@mcp.tool(structured_output=False)
def list_materials() -> str:
    """The material library: metals, plastics and 3D-printed plastics with E, nu, yield, ultimate strength, density, compressive strength of brittle ones, the strength in each direction (strength_MPa) of fibre ones, layer (Z) strength of printed ones and the source of every number; the user's own (save_material) come last, marked "your value". Use a key as "material": {"name": "<key>"}; numbers you add win. Tell the user which entries are marked NOT fully verified, and that printed values depend on printer and settings."""
    return materials.table()


SHOWN, SHOWN_S = {}, 1800  # what a first save_material / delete_material call showed, and how long its yes may take


def shown(key):
    """Remember that the draft `key` was shown to the user, so a confirmed call with the very same arguments may follow."""
    t = time.time()
    for k in [k for k, at in SHOWN.items() if t - at > SHOWN_S]: SHOWN.pop(k, None)
    SHOWN[key] = t


def was_shown(key):
    """True once for a draft that a first call showed within SHOWN_S: a confirmed call never comes first."""
    at = SHOWN.pop(key, None)
    return at is not None and time.time() - at <= SHOWN_S


@mcp.tool(structured_output=False)
def save_material(name: str, material: dict, source: str, change: bool = False, confirmed: bool = False) -> str:
    """Keep a material of the user's own under a name that any setup can use. `material`: {"E_MPa", "nu", "yield_MPa", "Sut_MPa", "density_t_mm3", optional heat, damping, plastic_curve, by_temperature}; one that breaks without yielding (cast iron, ceramic) takes "brittle": true, "Sut_MPa" and "Suc_MPa" in place of yield; one that differs from direction to direction (fibre, wood, print) takes "orthotropic" and "strength_MPa" {"1_tension", "1_compression", "2_tension", "2_compression", "12_shear", and for a solid "3_tension", "3_compression", "13_shear", "23_shear"} (guide "nonlinear"). `source`: where the user has the numbers from. Never invent a number or a source: ask. The first call saves nothing: show the user what it returns, wait for their yes, then call again with confirmed = true. change = true changes an existing one (only the fields sent; null removes one); parts that use it keep the old numbers until their setup is submitted again."""
    key = ("save", str(name).strip().lower(), json.dumps([material, source, change], sort_keys=True, default=str))
    try:
        if not confirmed:
            n, x = mymaterials.draft(name, material, source, change); shown(key)
            return f"NOT saved yet. Show the user this and ask for their yes, then call save_material again with the same arguments and confirmed = true:\n{'change' if change else 'new material'} {n}: {json.dumps(x)}\nsource: {source}" + "".join(f"\ncheck: {d}" for d in mymaterials.doubts(x))
        if not was_shown(key): raise ToolError("not saved: call save_material first without confirmed, show the user what it returns, and only after their yes call it again with the same arguments and confirmed = true")
        x = mymaterials.save(name, material, source, change, by="chat")
    except mymaterials.Refused as ex: raise ToolError(f"not saved: {ex}")
    return f"Saved, confirmed in the chat. Use it as \"material\": {{\"name\": {json.dumps(x['name'])}}}.\n{materials._line(x['name'], x)}"


@mcp.tool(structured_output=False)
def delete_material(name: str, confirmed: bool = False) -> str:
    """Delete a material of the user's own (never a library one). The first call deletes nothing: show the user the entry it returns, wait for their yes, then call again with confirmed = true. Parts that use it keep their numbers."""
    key = ("delete", str(name).strip().lower())
    try:
        if confirmed:
            if not was_shown(key): raise ToolError("not deleted: call delete_material first without confirmed, show the user the entry, and only after their yes call it again with confirmed = true")
            x = mymaterials.delete(name); return f"Deleted {x['name']}. Parts that use it keep their numbers; to have it back, save_material with: {json.dumps({k: v for k, v in x.items() if k in mymaterials.FIELDS})}"
        n = mymaterials.find(name)
        if not n: raise mymaterials.Refused(f"you have no material named {name!r}")
        shown(key)
    except mymaterials.Refused as ex: raise ToolError(str(ex))
    return f"NOT deleted yet. Ask the user, then call again with confirmed = true:\n{materials._line(n, materials.get(n))}"


MAX_MEMBERS = 300  # ponytail: frame.py is a dense eigen-solve (4 elements per member), sparse solver if someone needs a bigger frame


@mcp.tool(structured_output=False)
@one_submit_per_part
async def solve_frame(name: str, setup: dict | str, part_id: str = "", reason: str = "", confirm: int = 0) -> str:
    """Solve a tube frame or truss with beam elements: no STEP file, no mesh, seconds. `setup`: {"analysis": "frame", "material", "frame": {"nodes", "sections", "members", "supports", "loads" or "steps", "gravity"}, "criteria": {"sf_required", "buckle_required"}}; read get_workflow("frame") first. `name` labels a new frame, `part_id` runs an existing one (create_upload frame=true) again. `reason` and `confirm` as in submit_job. Then job_status and job_results. No strength of joints or welds."""
    try: S = json.loads(setup) if isinstance(setup, str) else setup
    except ValueError as ex: raise ToolError(f"setup is not valid JSON ({ex})")
    if not isinstance(S, dict) or not isinstance(S.get("frame"), dict): raise ToolError('setup needs a "frame" object with nodes, sections, members, supports and loads')
    walk(S)
    if not isinstance(S["frame"].get("members"), list) or len(S["frame"]["members"]) > MAX_MEMBERS: raise ToolError(f"frame.members must be a list of at most {MAX_MEMBERS} members")
    mat_echo = None
    try:
        if isinstance(S.get("material"), (str, dict)):
            mat_echo =materials.echo(S["material"].get("name") if isinstance(S["material"], dict) else S["material"])  # the name as typed, before fill
            S["material"] = materials.fill(S["material"])
    except ValueError as e: raise ToolError(f"{e} (list_materials shows the library)")
    S["analysis"] = "frame"
    if part_id:
        pd = mine(part_id)
        if (pd / "inputs" / "part.step").exists(): raise ToolError(f"{part_id} is a solid part, not a frame; leave part_id empty to start a new frame")
        if state(pd)[0] in BUSY: raise ToolError(f"a job is already {state(pd)[0]} for this frame (one at a time); poll job_status, or cancel_job to stop it")
        no_open_questions(pd)
    with tempfile.TemporaryDirectory(prefix="ratchet-frame-") as d:  # setup errors come back before anything is written or run
        console.wj(Path(d) / "setup.json", S)
        p = await asyncio.to_thread(subprocess.run, [sys.executable, str(HERE / "frame.py"), d, "check"], capture_output=True, text=True, timeout=60)
    if p.returncode: raise ToolError("the frame setup was rejected:\n" + _clean_err(p.stdout + "\n" + p.stderr, tail_n=12, hint="Check nodes, sections, members, supports and loads against get_workflow(\"frame\") (or ratchet://examples/tube-frame) and retry solve_frame."))
    if not part_id: pd = new_part(name or "frame", "frame analysis")
    with plain(): e = events.change(pd, "ai", setup=S, reason=reason, confirm=confirm)
    if e and e["status"] == "pending": return events.waiting_words(e, f'call solve_frame with part_id="{pd.name}" and the same setup')
    console.append_log(pd, "frame job submitted over MCP", "mcp"); launch(pd, "frame")
    return f"part_id: {pd.name}\nSubmitted. Call job_status(\"{pd.name}\", wait=50): it answers with the result; a frame solves in seconds." + (f" Material: {mat_echo}." if mat_echo else "")


def queue_state():
    """The engine queue in words: which part's run holds it and which wait. The lock itself says whether anything runs: its .run file outlives the run."""
    with oskit.open_lock() as f: free = oskit.try_lock(f)
    runs = [(q.name, console.run_phase(q)) for q in console.part_dirs()]
    waits, goes = [n for n, p in runs if p in ("queued", "starting")], [n for n, p in runs if p == "running"]
    if free: return "empty: " + (", ".join([f"{n} is starting" for n in waits] + [f"{n} runs without it" for n in goes]) or "nothing is running")  # a tube frame takes no queue
    q = console.queue_info()
    return (f"{q['part']} is running; " if q.get("part") else "") + console.queue_words(q) + (f"; waiting: {', '.join(waits)}" if waits else "; nothing waits")


@mcp.tool(structured_output=False)
def status() -> str:
    """The app's version, the engine queue (what runs, what waits) and the folder of the parts."""
    return json.dumps({"version": contract.version(), "queue": queue_state(), "parts_dir": str(console.PARTS), "console": CONSOLE_URL}, indent=1)


@mcp.tool(structured_output=False)
def manufacturing_options(part_id: str) -> str:
    """Where a finished part can be made: the process it was checked for, the CAD files to send (absolute paths), order_zip (one download for a shop: the STEP file, the drawing and ORDER.txt with material, process, size and quantity; set qty in the link), the vendors (name, what they do, link) and the referral disclosure, which you must tell the user. Call it after a PASS."""
    pd = mine(part_id)
    if console.is_frame(pd): raise ToolError("manufacturing_options applies to solid/sheet parts with CAD files, not tube frames (solve_frame has no STEP/DXF export)")
    o = referrals.options(pd); o["files"] += console.drawings(pd)
    if not o.get("files"): raise ToolError("no STEP or exported CAD files exist for this part yet: upload a STEP file (create_upload / import_step) or run export_part first")
    R, D, notes = contract.older(jread(pd / "results.json"), jread(pd / "setup.json")), console.dfm_of(pd), []
    if not isinstance(R, dict): notes.append("No FEA result yet (submit_job has not finished): verify structural safety before ordering.")
    elif not R.get("pass") or contract.fails(R) or contract.unlimited(R): notes.append("The latest FEA result is not PASS: resolve structural or convergence issues before ordering.")
    if isinstance(D, dict) and D.get("pass") is False: notes.append(f"The part {console.dfm_why(D)}: fix that before ordering (check_dfm lists each rule).")
    return json.dumps({**{k: v for k, v in o.items() if k != "processes"}, "files": [str(pd / f) for f in o["files"]], "order_zip": order_line(pd), **({"note": " ".join(notes)} if notes else {})}, indent=1)


def outdated(pd):
    """The sentence for a result that was solved for another setup or shape than the part has now, else "": Studio calls the same result out of date."""
    return "" if not (pd / "results.json").is_file() or events.current(console.THIS, pd) else "OUT OF DATE: the setup or the shape changed after this result, so it does not judge the part as it is now; submit_job checks it again"


@mcp.tool(structured_output=False)
async def job_status(part_id: str, wait: int = 0) -> list:
    """Poll after submit_job, with `wait` 50: the reply then comes as soon as the run ends, after 50 s at the latest. Says: queued, running (percent and step), done or failed, the time and the last lines of the engine. A finished run says its verdict: passed, failed, not proven (mesh not converged) or no safety factor and why (exit code 0 or 1; 2 is a tool failure, 5 an invalid setup). An optimisation shows its stage. With `wait`, an ended run brings its result and pictures along, as job_results gives them: no further call is needed."""
    pd = mine(part_id); until = time.time() + max(0, min(wait, 50))  # AI programs give up on a call after about a minute
    while time.time() < until and (await asyncio.to_thread(state, pd, False))[0] in BUSY: await asyncio.sleep(0.2)
    st, text = (await asyncio.to_thread(state, pd, False))[0], await asyncio.to_thread(status_text, pd)
    if not wait or st not in ("done", "failed"): return [text]
    return [text.split("\nlast output:")[0], *await asyncio.to_thread(job_results, part_id)]  # the result says what the engine's last lines say


def status_text(pd):
    """What job_status answers now."""
    st, det = state(pd); job = jread(pd / ".mcp" / "job.json")
    out = [f"state: {st}" + (f" ({det})" if det else "")]
    if (qs := console.queue_of(pd)) and not console_run(pd): out.append(f"queue: {qs}")  # queued | stopped-in-queue | started, the same field the console API serves (queue_state)
    if st in BUSY and not console_run(pd) and isinstance(prog := jread(pd / ".mcp" / "progress.json"), dict) and prog.get("pct") is not None:  # jobs.py writes it while the job runs
        out.append(f"progress: {prog.get('pct')}% ({prog.get('phase') or 'running'}): {prog.get('label') or ''}".rstrip(": "))
    D, R = console.dfm_of(pd) or {}, contract.older(jread(pd / "results.json"), jread(pd / "setup.json")) or {}
    if st == "done" and R.get("pass") and contract.fails(R, D):
        out[0] += "; overall FAIL: " + ", ".join(x for x in (console.dfm_why(D), console.result_fail_why(R) if contract.fails(R) else "the FEA itself passed") if x) + " (job_results has the details)"  # the verdict job_results and the console give
    if cr := console_run(pd):  # a solve the user ran from the console
        out.append(f"elapsed since the solve on the Ratchet page started: {int((cr[3] or time.time()) - cr[2])} s")
        out += ["last output:"] + tail(cr[4])
    elif job:
        if sat := job.get("stopped") and iso_ts(job.get("stopped_at")):  # a stopped job is ended too: it took until its stop
            out.append(f"took {max(0, int(sat - job['started']))} s from submit to stop (includes time waiting in the queue); stopped {int(time.time() - sat)} s ago")
        elif (pd / ".mcp" / "rc").exists():  # an ended job: how long it took, not a clock that stopped at its end
            end = (pd / ".mcp" / "rc").stat().st_mtime
            out.append(f"took {int(end - job['started'])} s from submit to finish (includes time waiting in the queue); finished {int(time.time() - end)} s ago")
        else: out.append(f"elapsed since submit: {int(time.time() - job['started'])} s (includes time waiting in the queue; the run itself is shorter)")
        out += ["last output:"] + tail(pd / ".mcp" / "engine.out")
    if st in ("failed", "stopped") and (pd / ".mcp" / "kept-prev").exists(): out.append("The previous finished result is kept: job_results still shows it (this run wrote none).")
    if st not in BUSY and (old := outdated(pd)): out.append(old)
    return "\n".join(out)


def topo_lines(pd):
    T, M = jread(pd / "fea" / "topo" / "topo.json") or {}, jread(pd / "export" / "manifest.json") or {}
    o = [f"topology: {T.get('iterations')} iterations, {'converged' if T.get('converged') else 'NOT converged'}, kept volume {fmt(T.get('volume_fraction'))} (target {fmt(T.get('volume_fraction_target'))}), compliance x{fmt(T.get('compliance_ratio'))} of the domain" + (f", mass {fmt(T['mass_kg'])} kg" if T.get("mass_kg") else "")] if T else []
    if T.get("built_volume_fraction") is not None:  # the manufactured Part, not the layout, is what the user gets
        bvf, tgt = T["built_volume_fraction"], T.get("volume_fraction_target")
        o.append(f"built Part: volume fraction {fmt(bvf)} of the domain" + (f", mass {fmt(T['built_mass_kg'])} kg" if T.get("built_mass_kg") is not None else "") + (f" (layout {fmt(T.get('volume_fraction'))}, mass {fmt(T.get('mass_kg'))} kg)" if T.get("mass_kg") else ""))
        if tgt and abs(bvf / tgt - 1) > 0.02: o.append(f"WARNING: the built Part keeps {bvf * 100:.0f}% of the domain volume, not the {tgt * 100:.0f}% target: the rebuild (web thickness, fillets, keep zones) added material; tell the user the real mass saving is {(1 - bvf) * 100:.0f}%, not {(1 - tgt) * 100:.0f}%")
    if M.get("files"): o.append(f"export: {len(M['files']) + (pd / 'export' / 'manifest.json').exists()} files (manifest.json included) in the part's export folder (in the deliverable .zip, export/ folder)")  # manifest.json is not in its own list, as in the job_status log
    ch = {k: v for k, v in ((jread(pd / "setup-static.json") or {}).get("face_map") or {}).items() if str(k) != str(v)}
    if ch: o.append("face ids changed on the rebuilt part (setup.json now uses the new ids; inspect_part shows the rebuilt part): " + ", ".join(f"face {k} is now face {v}" for k, v in ch.items())
                    + ". The original setup is kept in setup-static.json: optimize_topology starts from it again.")
    return o


def size_lines(pd):
    """Summary lines of optimize/size.json for job_results when mode == 'size'."""
    S = jread(pd / "optimize" / "size.json")
    if not isinstance(S, dict): return []
    runs, atts = S.get("runs") or [], S.get("confirm_attempts") or []
    o = [f"size optimisation: {S.get('status', 'unknown')} ({len(runs)} coarse run(s), {len(atts)} confirm attempt(s))"]
    b0 = S.get("baseline") or {}
    if b0.get("infeasible_reason"):
        o.append(f"  baseline infeasible (coarse): {b0['infeasible_reason']} (mass change is the cost of becoming feasible)")
    bs = S.get("best")
    if isinstance(bs, dict):
        pstr = ", ".join(f"{k}={fmt(v)}" for k, v in (bs.get("params") or {}).items())
        chg = f" ({bs['mass_change_pct']:+.1f}% vs baseline)" if isinstance(bs.get("mass_change_pct"), (int, float)) else ""
        o.append(f"  best confirmed design: {pstr}; mass {fmt(bs.get('mass_kg'))} kg{chg}; fine converged: {bs.get('converged')}")
        if bs.get("margins"):
            mstr = ", ".join(f"{k}={fmt((bs.get('values') or {}).get(k))} (margin {fmt(m)})" for k, m in bs["margins"].items())
            o.append(f"  best fine margins (>= 1 passes): {mstr}")
    for at in atts:
        pstr = ", ".join(f"{k}={fmt(v)}" for k, v in (at.get("params") or {}).items())
        if at.get("rc") not in (0, 1):
            o.append(f"  confirm {at.get('attempt')} ({at.get('run')}, {pstr}): engine exit {at.get('rc')}")
        else:
            mstr = ", ".join(f"{k} margin {fmt(m)}" for k, m in (at.get("margins") or {}).items())
            o.append(f"  confirm {at.get('attempt')} ({at.get('run')}, {pstr}): {'PASS' if at.get('pass') else 'FAIL'} ({mstr})")
    if S.get("results_stale"):
        o.append("  WARNING: results_stale is true — the restore engine run failed after confirm failed, so results.json does not match cad/params.json; re-run submit_job.")
    return o


PICTURES, PICTURE_BYTES = 3, 100_000  # per reply: some MCP clients refuse a message over 1 MB


def picture(png, most=PICTURE_BYTES):
    """A PNG (a path or bytes) for the chat: 128 colours, then a smaller size, until it is within `most` bytes. The part folder keeps the full one."""
    im = PIL.Image.open(io.BytesIO(png) if isinstance(png, bytes) else png).convert("RGBA")
    im = PIL.Image.alpha_composite(PIL.Image.new("RGBA", im.size, "white"), im).convert("RGB"); w = im.width
    while True:
        b = io.BytesIO(); im.resize((w, max(1, round(im.height * w / im.width))), PIL.Image.LANCZOS).quantize(128, dither=0).save(b, "PNG", optimize=True)
        if b.tell() <= most or w < 300: return Image(data=b.getvalue(), format="png")
        w = int(w * max(0.5, min(0.92, 0.97 * (most / b.tell()) ** 0.5)))


def picture_names(pd, send=None):
    """The part's result pictures (pics/<name>.png), the most telling first: each field (pics.FIELDS, the order of the report), the deflection of each other load step, each mode shape.
    Those to be sent (send, else the first PICTURES) are drawn when it returns; the others may still be owed."""
    if (pd / "pics" / "frame.png").exists(): return ["frame"]
    import pics, picwait
    def listed(owed):  # owed is read before the folder: a drawing that ends in between leaves no name out
        have = {Path(n).stem for n in owed if n.startswith("fine-")} | {p.stem for p in (pd / "pics").glob("fine-*.png")}; fields = [f"fine-{k}" for k in pics.FIELDS if f"fine-{k}" in have]
        shapes = sorted((n for n in have if re.match(r"fine-+mode-\d+-umag$", n)), key=lambda n: int(re.search(r"\d+", n)[0]))  # modal / buckle; "fine--mode-N" in older runs
        return fields + sorted(n for n in have if n.endswith("-umag") and n not in fields and n not in shapes) + shapes
    end = time.monotonic() + 120; names = listed(picwait.owed(pd)); send = names[:PICTURES] if send is None else send
    if not set(send) <= set(names): return names  # the caller refuses the call: nothing to wait for
    for n in send: picwait.wait(pd, f"{n}.png", end - time.monotonic())
    if all((pd / "pics" / f"{n}.png").is_file() for n in send): return names
    picwait.wait(pd, limit=end - time.monotonic()); return listed([])  # one was not drawn: only what is there


def peak_lines(pd, R, failed):
    """Where the governing stress sits, as faces the other tools take, and for a safety factor that fails the call that changes the shape there."""
    at = (R.get("sf") or {}).get("at") or {}; F = jread(pd / "cad" / "faces.json", []) or []; by = {f.get("id"): f for f in F if isinstance(f, dict)}
    on = [by[i] for i in at.get("faces") or [] if i in by]
    if not on: return []
    holes = split_holes(F); full = lambda f: (f.get("sweep_deg") or 0) >= 359.9 or f["id"] in holes
    what = lambda f: f"face {f['id']} (" + (f"{'round face Ø' if full(f) else 'rounded edge, radius'} {fmt(f['radius'] * (2 if full(f) else 1))} mm" if f.get("radius") else "flat" if f.get("type") == "Plane" else str(f.get("type")).lower()) + ")"
    o = [f"  the governing stress is on {' and '.join(what(f) for f in on[:4])}" + (f" at {at['xyz']}" if at.get("xyz") else "")]
    if not failed or at.get("connection") or at.get("support") or zones.advice(R) or R.get("parts"): return o  # there the joint, the support or the corner is the subject, not the size
    if own_cad(pd) and not read_text(pd / "cad" / "part.py").startswith(stepedit.HEAD): return o + [f"  to change it: get_dimensions(\"{pd.name}\"), then update_part"]
    r, flat = next((f for f in on if f.get("radius") and not full(f)), None), next((f for f in on if f.get("type") == "Plane"), None)
    if r: way = f"a larger radius lowers the stress in an inside corner: edit_step(\"{pd.name}\", {r['id']}, radius={fmt(1.5 * r['radius'])})"
    elif flat: way = f"more material there: edit_step(\"{pd.name}\", {flat['id']}, by=1) moves that flat face 1 mm outward"
    else: return o
    return o + [f"  one way to change it, when the user agrees: {way}. The reply is a stress preview; submit_job(\"{pd.name}\") then checks the design with the saved setup"]


SAID = ("| Check |", "| Probe |", "| Equilibrium", "| Load case, fine mesh |", "![")  # blocks of the engine report that job_results says in its own lines or sends as pictures


def report_rest(t):
    """The engine report without the blocks the reply has already."""
    t = re.sub(r"(?ms)^## Support forces[^\n]*\n.*?(?=^## |\Z)", "", t)  # supports.text_lines
    return "\n\n".join(b for b in re.split(r"\n{2,}", t) if not b.lstrip().startswith(SAID))


@mcp.tool(structured_output=False)
def job_results(part_id: str, pictures: list[str] | None = None) -> list:
    """The result of a finished job: safety factor against the required one, convergence, checks, probes, support forces, fatigue if asked for, the report, a link to the 3D viewer and the first three pictures; `pictures` (up to three of the names it lists) returns those alone. A failed job returns its error lines. Explain the result and its limits to the user."""
    pd = mine(part_id); st, det = state(pd)
    if st in BUSY: return [f"The job is {st}; call job_status and try again when it is done."]
    if pictures:
        have = picture_names(pd, pictures)
        if (bad := [n for n in pictures if n not in have]) or len(pictures) > PICTURES: raise ToolError((f"no picture {', '.join(map(repr, bad))}" if bad else f"at most {PICTURES} pictures per call") + f"; the result has {', '.join(have) or 'none'}")
        return [f"{part_id}: {', '.join(pictures)}", *(picture(pd / "pics" / f"{n}.png") for n in pictures)]
    R = contract.older(jread(pd / "results.json"), jread(pd / "setup.json"))
    cr = console_run(pd); out_ = cr[4] if cr else pd / ".mcp" / "engine.out"
    job_mode = None if cr else (jread(pd / ".mcp" / "job.json") or {}).get("mode")
    if st == "stopped" and not R: return [f"The last job for {part_id} was stopped before it finished ({det}), so it has no result. Submit again when ready."]
    if st not in ("done", "failed", "stopped"): return [f"No job has been submitted for {part_id} (state: {st})."]
    if job_mode == "size" and st == "done" and (not R or (pd / ".mcp" / "kept-prev").exists()) and (pd / "optimize" / "size.json").is_file():
        return ["\n".join([f"Result for {part_id}: FAIL ({det})", *size_lines(pd), DISCLAIMER, f"3D viewer: {link(part_id)}"])]
    kept = (st == "failed" or (st == "done" and job_mode)) and R and (pd / ".mcp" / "kept-prev").exists()  # a run that was refused, failed or ended with no result of its own kept the previous one (jobs.keep_prev)
    if (st == "failed" and not kept) or not R:
        raw_tail = "\n".join(tail(out_, 40))
        hint = ("Fix the setup (get_setup) and resubmit with submit_job, optimize_size, or solve_frame." if "exit 5" in det
                else "Inspect the error line above; check geometry (inspect_part), mesh.size_mm and setup.json (get_setup), then resubmit.")
        return [f"Job failed: {det}\n" + _clean_err(raw_tail, tail_n=20, hint=hint)]
    if kept: det = (f"the last run {'failed' if st == 'failed' else 'gave no result of its own'} ({det}): " + next((l for l in reversed(tail(out_, 60)) if "ERROR" in l), "see job_status").strip()
                    + "; it wrote no result, so this is the PREVIOUS finished result, kept")
    if st == "stopped": det = f"the last run was stopped before it finished ({det}); " + ("this is the previous finished result, kept" if (pd / ".mcp" / "kept-prev").exists() else "this is the last result that finished")  # never "previous" without one
    if old := outdated(pd): det += f"; {old}"
    if R.get("analysis") == "frame":
        sf, bk = R.get("sf") or {}, R.get("buckling") or {}
        o = [f"Frame result for {part_id}: {'PASS' if R.get('pass') else 'FAIL'} ({det})",
             f"lowest yield safety factor {fac(sf.get('value'), sf.get('required'))} (required {sf.get('required')}, {'pass' if sf.get('pass') else 'FAIL'}) in member {sf.get('member')}, step {sf.get('step')}",
             f"buckling (required {bk.get('required')}, {'pass' if bk.get('pass') else 'FAIL'}): whole frame {fmt((bk.get('global') or {}).get('value'))}, weakest member (Euler) {fmt((bk.get('member') or {}).get('value'))} in {(bk.get('member') or {}).get('member')}",
             *([f"largest displacement {fmt(R['max_disp']['value'])} mm at node {R['max_disp']['node']}, step {R['max_disp']['step']}"] if R.get("max_disp") else []),
             f"mass {fmt(R.get('mass_kg'))} kg; worst equilibrium residual {fmt(R.get('equilibrium_max_pct'))}%"]
        hyp = lambda x, y: (x * x + y * y) ** 0.5  # |V| = hypot(Vy, Vz), |M| = hypot(My, Mz), as in the report
        mem = sorted((m for m in R.get("members") or [] if m.get("steps")), key=lambda m: (m.get("sf") is None, m.get("sf") or 0))
        if mem: o.append("member end forces at the governing step (N end a / b in N; |V| end a / b in N; |M| end a / b in N mm):")
        for m in mem[:40]:  # the same members and step as the report table, lowest SF first
            gs, v = min(m["steps"].items(), key=lambda kv: kv[1]["sf"] if kv[1]["sf"] is not None else 1e99)
            a, b = v["a"], v["b"]
            o.append(f"{m['name']} step {gs}: N {fmt(a['N'])} / {fmt(b['N'])}; |V| {fmt(hyp(a['Vy'], a['Vz']))} / {fmt(hyp(b['Vy'], b['Vz']))}; |M| {fmt(hyp(a['My'], a['Mz']))} / {fmt(hyp(b['My'], b['Mz']))}")
        if len(mem) > 40: o.append(f"{len(mem) - 40} more members are in results.json.")
        rep = re.search(r"<!-- frame:begin -->(.*?)<!-- frame:end -->", (pd / "report.md").read_text(encoding="utf-8", errors="replace") if (pd / "report.md").exists() else "", re.S)
        if rep: o.append("frame report (trimmed):\n" + trim_at_row(rep.group(1).strip(), 4000))
        o.append("Beam theory only: joints, welds and local tube-wall buckling are not checked, and there is no mesh, so no convergence check applies. Not a certified analysis.")
        o.append(f"Ratchet page: {link(part_id)}")
        return ["\n".join(o)] + [picture(pd / "pics" / f"{n}.png") for n in picture_names(pd)[:PICTURES]]
    D = console.dfm_of(pd) or {}; dfail = D.get("pass") is False  # the console's verdict counts a failed DFM check (check_dfm) too
    said = lambda ok, sf=None: (contract.verdict(ok, R, sf) or "not judged").replace("fail", "FAIL")  # one word for a judged number, here and in the report
    dwhy, np_ = console.dfm_why(D), console.not_proven(R, D)  # the one rule and the words of every surface (contract.fails)
    nosf = contract.unlimited(R) and not dfail and not np_  # nothing judged is never a bare PASS
    word = "NOT PROVEN" if np_ else contract.unjudged(R)[0] if nosf else "PASS" if R.get("pass") and not contract.fails(R, D) else "FAIL"
    fine = (R.get("levels") or {}).get("fine", {}); o = [f"Result for {part_id}: {word} (" + (f"{dwhy}; the FEA itself passed; " if R.get("pass") and dfail and not contract.fails(R) else f"{dwhy}; " if dfail else "") + f"{det}" + (f"; {contract.unjudged(R)[1]} (set one in criteria)" if nosf else "") + f"); analysis {R.get('analysis')}; mesh converged: {('not checked (no convergence probes; add ' + ('the frequencies that matter, for example f1, ' if R.get('analysis') == 'modal' else 'the load factor bf1 ' if R.get('analysis') == 'buckle' else 'the criteria stress probe ') + 'to convergence.probes)') if R.get('mesh_note') and R.get('converged') else 'not at the contact edge' if R.get('edge_open') else R.get('converged')}"]  # the engine's mesh_note is the one rule
    if near_ := contract.closest(R): o.append(f"closest to its limit: {near_}. Name this one to the user, not the part's safety factor alone")
    if D: o.append(f"DFM {D.get('process')}: " + ("PASS" if D.get("pass") else f"FAIL, {len(D.get('violations') or [])} Hard Rule violation(s): " + ", ".join(sorted({str(v.get('rule')) for v in D.get('violations') or []})) + " (check_dfm lists them with fixes; the Ratchet page shows the part as FAIL until the DFM check passes)"))
    if R.get("analysis") == "buckle" and not R.get("sf"):  # the governing factor is the lowest POSITIVE one per level (engine lowest_buckle, stored as levels.<tag>.buckle); mesh convergence is judged on it; a negative factor is the reversed load's mode
        lb, lc = fine.get("buckle"), (R.get("levels") or {}).get("coarse", {}).get("buckle")
        neg = sorted(((k, v) for k, v in (fine.get("probes") or {}).items() if re.fullmatch(r"bf\d+", k) and isinstance(v, (int, float)) and v <= -0.01), key=lambda x: int(x[0][2:]))
        bj = R.get("buckling") if isinstance(R.get("buckling"), dict) and R["buckling"].get("required") is not None else None
        o.append((f"Buckling factor judged against criteria.buckle_required {bj['required']}: {'not proven' if bj.get('pass') is None else said(bool(bj['pass']))}. " if bj else "PASS/FAIL here covers mesh convergence and checks only: the buckling load factor is not judged against a required value (set criteria.buckle_required to judge it). ")
                 + (f"Governing buckling load factor = {fmt(lb['factor'])} (mode {lb['mode']}, the lowest positive factor) on the fine mesh" + (f", {fmt(lc['factor'])} (mode {lc['mode']}) on the coarse mesh" if lc else "") + "; mesh convergence is judged on this factor" if lb else "no positive buckling load factor on the fine mesh")
                 + ("" if bj else ". Compare it with the factor agreed with the user")
                 + (f". Negative factors ({', '.join(f'{k} {fmt(v)}' for k, v in neg)}) are buckling modes of the REVERSED load, not the governing factor: the part buckles only if the load is reversed, at |factor| times the applied load" if neg else ""))
        if w := contract.pressure_note(jread(pd / "setup.json"), R): o.append(w)
    if ka := R.get("keep_away"): o.append("Frequencies to stay away from (criteria.keep_away): " + "; ".join(f"{fmt(x['hz'])} Hz by {fmt(x['pct'])} %: " + (f"nearest {fmt(x['nearest_Hz'])} Hz (mode {x['mode']}), {fmt(x['off_pct'])} % away, " if x.get("nearest_Hz") is not None else "") + (said(x["pass"]) if x["pass"] is not None else "not proven") for x in ka["rows"]) + (f". {ka['words']} (setup: modes)" if ka.get("words") else ""))
    if fine: o.append(f"fine mesh: {fine.get('nodes')} nodes, {fine.get('elements')} elements")
    if isinstance(R.get("solver"), dict):  # which program gave these numbers and why (solvers.py); results of an older engine have no such block
        said_ = lambda s: f"{s.get('name')} {s.get('version') or ''}".strip()
        co_ = ((R.get("levels") or {}).get("coarse") or {}).get("solver") or {}
        o.append(f"solver: {said_(R['solver'])} ({R['solver'].get('why')})" + (f"; the coarse mesh ran on {said_(co_)} ({co_.get('why')})" if R["solver"].get("mixed") else ""))
    if isinstance(R.get("mesher"), dict): o.append(f"mesher: {R['mesher'].get('name')} ({R['mesher'].get('why')})")  # only there when an external mesher is in use (meshers.py)
    if console.mesh_passes_line(R): o.append(console.mesh_passes_line(R))
    if np_: o.insert(0, np_)  # the result's first line, the same words as the console
    o += contract.edge_words(R)
    o += [w_ for w_ in contract.side_notes(R) if w_ not in np_]
    if (wm := R.get("wide_margin")) and not flags.void(fine): o.append(f"{'Safe' if wm.get('pass') else 'Too weak'} by a wide margin. {wm.get('words')} Say so to the user: the safety factor shown is measured, and it is an estimate")
    if (w_ := R.get("rim_only")) and not flags.void(fine): o.append(f"{w_} It still fails: say both to the user")
    sf = R.get("sf")
    if sf:  # the stress is the criteria stress (stress_probe), separate from the probe values below; the step says which load case governs
        at = sf.get("at") or {}
        ex, pk = sf.get("exclude_names") or [x if isinstance(x, str) else json.dumps(x) for x in sf.get("exclude") or []], (fine.get("probes") or {}).get(sf.get("probe"))
        stv = [(v_[sf.get("probe")], k_) for k_, v_ in (fine.get("steps") or {}).items() if isinstance(v_, dict) and isinstance(v_.get(sf.get("probe")), (int, float))]
        pks = max(stv)[1] if len(stv) > 1 else None  # the whole-part peak is the worst step's, and its step is named when it differs from the verdict step
        if pks: pk = max(stv)[0]
        if R.get("analysis") in contract.SHAKEN: pk = None if (fine.get("judged") or {}).get("steady_MPa") is not None else ((fine.get("random") or {}).get("probes") or {}).get(sf.get("probe"), {}).get("sigma", pk)  # the probe holds the swing alone
        exw = (f" ({sf.get('probe')} outside {', '.join(ex)}" + (f"; {fmt(pk)} MPa including {'it' if len(ex) == 1 else 'them'}" + (f" @ {pks}" if pks and pks != at.get("step") else "") if isinstance(pk, (int, float)) and pk > (sf.get("stress_MPa") or 0) * 1.0001 else "") + ")") if ex else ""  # the excluded zone is named where the number is, as the console does
        by_ = "from the mean contact pressure at the sharp contact edge" if sf.get("by") == "pressure" else f"= {strength.name(sf)} {fmt(sf.get('yield_MPa'))} / criteria stress {sf.get('probe')} {fmt(sf.get('stress_MPa'))} MPa{exw}" + (f" @ {sf.get('step') or at['step']}" if sf.get("step") or at.get("step") else "")
        o.append(f"safety factor {fac(sf['value'], sf.get('required'))}{' of the main part' if near_ else ''} {by_}" + f" (required {sf['required']}, {'not proven' if sf.get('pass') and contract.left_open(R, 'sf') else said(bool(sf.get('pass')), sf['value'])})")
        if not old: o += peak_lines(pd, R, sf.get("pass") is False)
        if at.get("step") == "preload": o.append("  the governing stress is in the bolt preload step, where the external load is zero: the safety factor is not a multiple of the external load (say so to the user)")
        if w_ := strength.words(sf): o.append("  " + w_ + " Say so to the user")
        if R.get("reused"): o.append("  made from the solve of the run before: nothing that the solver works with changed, so nothing was solved again")
        o += ["  " + l for l in zones.lines(sf)]  # what is left out is always named: the size of each zone and the peak inside it
        ad_ = zones.advice(R)
        if at.get("rounded"): o.append(f"  governing peak at node {at.get('node')} is in the joint {at['connection']}, where what presses is rounded: a real stress, no singular point. If it has not settled, refine the mesh there (a mesh.local box around it)")
        elif at.get("connection"):  # name the region criteria.exclude takes; the connection name is not a region
            g_ = at.get("connection_region"); cr_txt = g_ if isinstance(g_, str) else json.dumps(g_) if g_ else None
            o.append(f"  governing peak at node {at.get('node')} is in connection/coupling {at['connection']}" + (f" (region {cr_txt})" if cr_txt else "") + ": likely singular (a stress concentration at a glued, bolted or pinned joint), not a real failure point"
                     + (f"; to leave it out of the verdict add {cr_txt} to criteria.exclude (the connection name {at['connection']} is not a region)" if cr_txt and not ad_ else ""))
        if at.get("support"): o.append(f"  governing peak at node {at.get('node')} is on support region {at['support']} (a held face): often a support singularity that grows with mesh refinement")
        if ad_: o.append("  " + ad_ + " Say so to the user")
        ne_ = at.get("near_excluded") or {}
        if console.unproven(R) and not ad_ and isinstance(ne_.get("gap_mm"), (int, float)) and isinstance(ne_.get("limit_mm"), (int, float)) and ne_["gap_mm"] <= ne_["limit_mm"]:  # "near" is two mesh sizes (engine sets limit_mm), not a fixed 3 mm
            g_ = ne_["gap_mm"]; rn_ = ne_.get("region") if isinstance(ne_.get("region"), str) else json.dumps(ne_.get("region"))
            vc_ = (R.get("change_pct") or {}).get("verdict"); wh_ = f"  the verdict stress sits {'at the edge of' if g_ <= 0.05 else f'{g_:.1f} mm from'} the excluded region {ne_.get('name') or rn_}"
            if isinstance(vc_, (int, float)) and vc_ < 0:  # a peak that FELL with refinement is a node-based exclusion-boundary effect, not a singularity (fea-model.js nearExcludedAdvice)
                o.append(f"{wh_} and fell {abs(vc_):.1f} % from coarse to fine: it is read on the nodes just outside {rn_}, which move as the mesh changes (an exclusion-boundary effect, not a growing singularity). Widening {rn_} only moves the peak to its new edge: refine the mesh there (a mesh.local box around {rn_} with a smaller size_mm) and solve again, or check that stress with a hand calc (say so to the user)")
            else: o.append(f"{wh_}: a peak that close to a support or bolt seat is likely its singularity, which grows as the mesh refines" + (f" (+{vc_:.1f} % here)" if isinstance(vc_, (int, float)) else "") + f", so a finer mesh will not settle it. A zone wider than 0.4 x the wall thickness starts to hide the part's own stress, so do not widen it to chase the peak: round the corner or refine there, or check that stress with a hand calc, then solve again (say so to the user)")
        if sf.get("convergence_probe") is False: o.append(f"  NOT mesh-checked: {sf.get('probe')} is not in convergence.probes, so the safety factor has no convergence check; add it to convergence.probes")
    if (R.get("solids") or {}).get("note"): o.append(f"solids: {R['solids'].get('note')}")
    held_ = contract.held(R)
    for n_, b_ in (R.get("parts") or {}).items():
        o.append(f"body {n_} ({b_.get('material') or 'no material name'}): largest {strength.rule_words(b_)} {fmt(b_.get('stress_max_MPa'))} MPa at {(b_.get('at') or {}).get('xyz')}" + (f" @ {b_['at']['step']}" if b_.get("steps") or str((b_.get("at") or {}).get("step")).startswith("t=") else "") + f", displacement {fmt(b_.get('umag_max_mm'))} mm, "
                 + ("no yield, so no safety factor" if b_.get("sf") is None else f"safety factor {fac(b_['sf'], held_[n_][0])}" + (f" (required {held_[n_][0]}{'' if b_.get('required') else ' by the setup, it has no criteria of its own'}, {'not proven' if held_[n_][1] and contract.left_open(R, f'body {n_}') else said(held_[n_][1], b_['sf'])})" if held_[n_][0] is not None else " (not judged: this body has no criteria)")))
        if w_ := strength.words(b_): o.append(f"  {n_}: {w_} Say so to the user")
        o += [f"  {n_}: {l}" for l in zones.lines(b_)]
        if len(b_.get("steps") or {}) > 1: o.append(f"  {n_} in every step: " + "; ".join(f"{s_}{' (governs)' if s_ == b_['at']['step'] else ''} {fmt(v_['stress_max_MPa'])} MPa" + (f", safety factor {fac(v_['sf'])}" if v_.get("sf") is not None else "") for s_, v_ in b_["steps"].items()))
    if t := fine.get("temperature"):
        at, T = t["at"], R.get("temperature"); o.append(f"hottest point {fmt(t['value'])} C at node {at['node']} {at['xyz']}" + (f" at t={fmt(at['time_s'])} s" if "time_s" in at else "") + (f" (limit {fmt(T['limit'])} C, {'not proven' if T['pass'] and contract.left_open(R, 'temperature') else said(T['pass'])})" if T else " (no limit given: criteria.T_max_C judges it)"))
    for r in flags.of(fine): o.append(("NO VALID RESULT, do not report any stress, safety factor or deflection of this run: " if r["void"] else "WARNING: ") + (next((f["msg"] for f in fine["plausibility"] if f.get("code") == r["code"]), "") if r["code"] in ("time_step", "temperature_range") else flags.words(r)))
    if n := fine.get("nonlinear"):
        if (v := n.get("plastic_strain_max")) is not None:
            at, L = n["plastic_strain_at"], R.get("plastic"); o.append((f"largest plastic strain {fmt(v)}{' of ' + at['body'] if at.get('body') else ''} at node {at['node']} {at['xyz']}, step {at['step']}" if v > 1e-6 else "the part does not yield") + (f" (limit {fmt(L['limit'])}, {said(L['pass']) if L['pass'] is not None else 'not proven'})" if L else ""))
        o += [f"NOTE: {x}" for x in n.get("notes", [])]
    if h := fine.get("history"):
        ts = h["times_s"]; ks = sorted({round(i * (len(ts) - 1) / 7) for i in range(8)}) if len(ts) > 1 else [0]
        o += [f"over time, {len(ts)} result times to {fmt(ts[-1])} s" + (f" ({len(ks)} shown, the report has more)" if len(ks) < len(ts) else "") + ":"] + [f"  {n}: " + ", ".join(f"{fmt(v[k])} @ {fmt(ts[k])} s" for k in ks) for n, v in {**h["probes"], **({"hottest point C": h["T_max_C"]} if "T_max_C" in h else {})}.items()]
    pat, chat = fine.get("probe_at") or {}, R.get("change_at") or {}; in_ = lambda s: f" @ {s}" if s else ""  # the load case or step each number was read in (CONTRACT.md "Load cases and steps")
    if fine.get("probes"): o.append("fine-level probes: " + ", ".join(f"{k}={fmt(v)}{in_(pat.get(k))}" for k, v in fine["probes"].items()))
    if fine.get("load_cases") == "separate" and len(fine.get("steps") or {}) > 1:
        o.append("The steps are separate load cases: each probe above without its own step is shown in the case that governs it. Every case:")
        o += [f"  case {s_}: " + ", ".join(f"{k}={fmt(v)}" for k, v in p_.items()) for s_, p_ in fine["steps"].items()]
    elif fine.get("load_cases") == "in_order" and len(fine.get("steps") or {}) > 1: o.append("Each step starts from the state the step before it left: a probe above without its own step is shown in the last state.")
    if any(fine.get(k) for k in ("modes", "preload")):
        import vibration
        o += vibration.summary(fine)
    if R.get("change_pct"):
        o.append("change coarse to fine (%): " + ", ".join(f"{k} {fmt(v)}{in_(chat.get(k))}" for k, v in R["change_pct"].items()) + (" (the worst of every load case)" if chat else ""))
        if "verdict" in R["change_pct"] and sf and sf.get("probe"):  # the verdict stress took the stress probe's place in that line; give the probe's own change too
            c0_, f0_ = ((R.get("levels") or {}).get("coarse") or {}).get("probes", {}).get(sf["probe"]), ((R.get("levels") or {}).get("fine") or {}).get("probes", {}).get(sf["probe"])
            own_ = fmt(100 * (f0_ / c0_ - 1)) + "%" if isinstance(c0_, (int, float)) and isinstance(f0_, (int, float)) and c0_ else "n/a"
            o.append(f"  the verdict stress (outside criteria.exclude) replaced {sf['probe']} in that change; {sf['probe']} itself: coarse {fmt(c0_)}, fine {fmt(f0_)}, change {own_}")
    for c in R.get("checks") or []:
        res_ = "not comparable: the setup changed since the hand calculation" if c.get("pass") is None else ("not proven" if c["pass"] and contract.left_open(R, c["probe"]) else said(c["pass"])) if "max" in c else f"error {fmt(c.get('err_pct'))}% (tol {c.get('tol_pct')}%) {said(c['pass'])}"
        o.append(f"check {c.get('probe')}{in_(c.get('step'))}: fea {fmt(c.get('fea'))} {'at most' if 'max' in c else 'vs target'} {fmt(c.get('target'))}, {res_}" + (f" ({c['note']})" if c.get("note") and c.get("pass") is not None else ""))
    if (R.get("fdm") or {}).get("n_min") is not None:
        F = R["fdm"]; o.append(f"FDM layer check: safety factor {fmt(F['n_min'])} across the layers (required {F.get('required')}, {said(bool(F.get('pass')))}) for build direction {F.get('build_dir')}; by print axis: " + ", ".join(f"{k} {fmt(v)}" for k, v in (F.get("by_axis") or {}).items()) + " (higher is stronger; 100 means no load across the layers)")
    if (R.get("fatigue") or {}).get("n_min") is not None: o.append(f"fatigue n_min {fmt(R['fatigue']['n_min'])} (required {R['fatigue'].get('required')}{', ' + said(R['fatigue']['pass']) if R['fatigue'].get('pass') is not None else ''})")
    for s, e in (fine.get("equilibrium") or {}).items():
        pct = lambda v: "n/a (no applied load)" if v is None else f"{fmt(v)}%"  # None means no applied load to balance, not 0% or an error
        ref = lambda v, r: pct(v) + (f" {r}" if v is not None and r else "")  # the reference each % is a share of
        o.append(f"equilibrium step {s}: force residual {ref(e.get('force_residual_pct'), e.get('force_residual_ref'))}, moment residual {'not compared (the loads move with the part)' if 'large deflection' in (fine.get('equilibrium_note') or '') else ref(e.get('moment_residual_pct'), e.get('moment_residual_ref'))}")
    o += combine.text_lines(R, fine) + supports.text_lines(fine.get("reactions")) + connections.text_lines(fine.get("connections")) + joints.text_lines(R.get("joints"))
    if not fine.get("equilibrium") and fine.get("equilibrium_note"): o.append(f"equilibrium: {fine['equilibrium_note']}")
    if job_mode == "topology": o += topo_lines(pd)
    size_stale = False
    if job_mode == "size":
        o += size_lines(pd)
        if (jread(pd / "optimize" / "size.json") or {}).get("results_stale"):
            size_stale = True
            o.insert(0, "WARNING: size optimisation failed to restore results.json (results_stale=true); re-run submit_job before trusting these numbers.")
    rep = re.search(r"<!-- engine:begin -->(.*?)<!-- engine:end -->", console.report_md(pd, R), re.S)  # the report's one verdict (DFM, nothing judged), as the zip and report.html give it
    if rep:
        er_ = report_rest(rep.group(1).strip())
        o.append("engine report (trimmed):\n" + trim_at_row(er_, 3000))
    o.append(DISCLAIMERS.get(R.get("analysis"), DISCLAIMER))
    o.append(f"3D viewer: {link(part_id)}")
    if word == "PASS" and not size_stale and not old: o.append("It can be made: call manufacturing_options(part_id) for the processes, the CAD files to send, the vendors and the referral disclosure, and tell the user the disclosure.")
    names = picture_names(pd); more = names[PICTURES:]
    if more: o.append(f"More pictures, at most {PICTURES} per call: job_results(\"{part_id}\", pictures=[...]) with names from {', '.join(more)}.")
    return ["\n".join(o)] + [picture(pd / "pics" / f"{n}.png") for n in names[:PICTURES]]


@mcp.tool(structured_output=False)
def list_parts() -> str:
    """The parts with their state (awaiting upload, own CAD script (needs no upload), uploaded, inspected, queued, running, done, failed)."""
    ps = console.part_dirs()
    def row(p):
        st, s0 = jread(p / "status.json", {}) or {}, state(p, False)[0]  # one state read per part, no queue estimate (list_parts timed out at 300 s while runs were queued)
        cg = console.change_gate(p, st)  # an answered redo the agent has not picked up yet reads as the console says it
        # an answered Question is no longer waited on, even before get_answers moves the status on
        done_q = {q["id"] for q in console.get_questions(p) if q["answer"] is not None}
        wo = [w for w in (st.get("waiting_on") or []) if w not in done_q]
        return f"{p.name} | {(jread(p / 'brief.json', {}) or {}).get('title', '')} | {'done' if accepted(p, st, s0) else s0}{KEPT if accepted(p, st, s0) else failnote(p, s0)} | gate: {console.gate_of(p, st) or 'none'} | waiting on: {', '.join(wo) or ('agent' if cg else 'nothing')}" + \
            (f" | changes requested: back to {cg} (get_answers has the reason)" if cg else "") + verdict_of(p)
    def accepted(p, st, s0):  # the agent marked the part done after a run that gave no result: the console's rule (job_status) says done
        return s0 == "failed" and (p / ".mcp" / "kept-prev").exists() and (p / "results.json").exists() and (console.job_status(p, st) or {}).get("state") == "done"
    KEPT = " (the last rerun gave no result; the earlier result is kept and current)"
    def failnote(p, s0):  # every failed row that still shows a result says which result it is
        if s0 != "failed" or not (p / "results.json").exists(): return ""
        if (p / ".mcp" / "kept-prev").exists(): return " (the last run gave no result; the earlier result is kept and current)"
        return " (the last run failed after it wrote this result; the result is kept, job_status says why)"
    def verdict_of(p):  # the last result's verdict with every margin (SF, buckling, fatigue, DFM): the zip's START_HERE line too (console.verdict_line)
        v = console.verdict_line(p)
        return f" | result: {v}{' (OUT OF DATE: the setup or the shape changed after it)' if outdated(p) else ''}" if v else ""
    with console.read_memo():  # each file of a part is read once per call, not once per helper
        return "\n".join(row(p) for p in ps) or "No parts yet. Use create_upload."


@mcp.tool(structured_output=False)
def get_setup(part_id: str) -> str:
    """The part's saved setup.json (from the Ratchet page's Setup tab or the last one submitted). To check it as it is, call submit_job without a setup; otherwise edit it, submit it and tell the user what you changed."""
    pd = mine(part_id); S = jread(pd / "setup.json")
    if d := next((d for d in events.damaged(pd) if d["file"] == "setup.json"), None): return d["text"] + (f" It is:\n{json.dumps(d['good'], indent=1)}" if d["good"] else "")
    if not isinstance(S, dict): return f"No setup is saved for {part_id} yet. Build one from inspect_part and the user's answers (get_workflow has the reference)."
    by = "the Ratchet page (the user's Setup tab)" if any((l.get("msg") or "").startswith("Setup saved from the console") for l in console.read_log(pd, 0)["lines"][-200:]) else "the last submit_job or the Ratchet page"
    return f"setup.json of {part_id}, last saved from {by}:\n" + json.dumps(S, indent=1)


# ---------------------------------------------------------------- Questions, answers and status: files in the part folder (CONTRACT.md); the user answers in the AI chat or in Studio
GATES, NOTE_RE = console.GATE_ORDER, re.compile(r"^n-\d{3,}$")


def link(pid): return f"{CONSOLE_URL}/studio.html?part={pid}"


def put_status(pd, **kw):
    """Merge kw into status.json; a None value removes that key."""
    st = {**(jread(pd / "status.json", {}) or {}), **kw, "updated": console.now()}
    console.wj(pd / "status.json", {k: v for k, v in st.items() if v is not None})


def action_id(option):
    """A stable action id for a Question option, stored with it: the console reads the id, never the option's words.
    'change' | 'optimise' (runs the Optimize step) | 'accept_optimise' (accepts, and runs Optimize only before one has run) | 'decline_optimise' | 'other'."""
    if option == "change": return "change"
    if not re.search(r"topolog|optimi|lighten|size it|sizing", option, re.I): return "other"
    if re.search(r"\bno\b|without|skip|\bnot\b|don't|instead of", option, re.I): return "decline_optimise"
    if re.search(r"accept|approve|keep|as is|finish|done|sign|optimi[sz]ed", option, re.I) and not re.search(r"again|further|more|another|re-?optimi", option, re.I): return "accept_optimise"
    return "optimise"

@mcp.tool(structured_output=False)
def ask_question(part_id: str, text: str, options: list[str], gate: str = "", blocking: bool = True, recommended: str = "", why: str = "", face: int = 0) -> str:
    """Ask the user a decision you must not make alone (material, supports, loads, safety factor, accepting a result). Ask it in your chat too and call record_answer with the reply; when the user clicks an answer in Studio instead, the reply to your next call says so. `options`: 2 to 8 short choices; add "change" when the user may want something else (they then give a reason). `gate`: brief, concepts, cad, cad_review, setup, analysis, optimize, report or done (default the current one). `blocking` true (default): the part waits for the answer. `face`: a face id from inspect_part the Question is about, marked on the model. Returns the Question id."""
    pd = mine(part_id); text = (text or "").strip()
    if not text or len(text) > 4000: raise ToolError("text is required, at most 4000 characters")
    if not isinstance(options, list) or not all(isinstance(o, str) for o in options): raise ToolError("options must be a list of strings")
    options = [o.strip() for o in options]
    if not 2 <= len(options) <= 8 or not all(0 < len(o) <= 200 for o in options) or len(set(options)) != len(options):
        raise ToolError('options must be 2 to 8 distinct, non-empty choices of at most 200 characters, e.g. ["A", "B", "change"]')
    gate = gate or (jread(pd / "status.json", {}) or {}).get("gate") or "setup"
    if gate not in GATES: raise ToolError("gate must be one of: " + ", ".join(GATES))
    if recommended and recommended not in options: raise ToolError("recommended must be one of the options")
    face = a_face(pd, face); qd = pd / "questions"; qd.mkdir(exist_ok=True)
    while True:  # "x" mode: two calls at once never get the same id
        nums = [int(m.group(1)) for f in qd.glob("q-*.json") if (m := re.fullmatch(r"q-(\d+)", f.stem))]
        qid = f"q-{max(nums, default=0) + 1:03d}"
        try:
            with open(qd / f"{qid}.json", "x", encoding="utf-8") as f:
                json.dump({"id": qid, "step": gate, "text": text, "options": options, "action_ids": [action_id(o) for o in options], "recommended": recommended, "why": why.strip()[:1000],
                           "blocking": bool(blocking), "created": console.now(), **({"face": face} if face else {})}, f, indent=1)
            break
        except FileExistsError: continue
    console.append_log(pd, f"{qid} asked", "mcp")
    if blocking: put_status(pd, gate=gate, state="waiting", waiting_on=(oq := console.open_questions(pd)), msg=console.waiting_msg(oq))
    opts = " | ".join(options)
    with events.locked(pd): on_page = events.page_open(pd)  # record_answer is refused while it is open
    rec = (f"Recommended: {recommended}" + (f" ({why.strip()})" if why.strip() else "") + ".\n") if recommended else ""
    return (f"Asked {qid}. Now ask the user this in your chat, here and now, with every option and the recommendation: \"{text}\"\n"
            f"Options: {opts}\n{rec}"
            + (f"{pd.name}'s page is open: tell the user to click the answer there and to tell you when it is done; then call get_answers(\"{pd.name}\"). record_answer counts only while the page is closed." if on_page
               else f"It blocks: wait for the user's reply in the chat. Then call record_answer(\"{pd.name}\", \"{qid}\", choice, reason): choice must be one of the options, and \"change\" needs the user's reason. Then call get_answers(\"{pd.name}\")." if blocking
               else f"It does not block: carry on, and when the user replies in the chat call record_answer(\"{pd.name}\", \"{qid}\", choice, reason)."))


def settle(pd, qs):
    """The blocking Questions still open (ids), and the part's status once they are answered: it leaves the waiting state, or moves back to the step that redoes a change."""
    still = [q["id"] for q in qs if q["answer"] is None and q.get("blocking", True) is not False]
    st = jread(pd / "status.json", {}) or {}
    if st.get("state") == "waiting" and not still:
        # an answer asking for changes (or a rerun at Report) sends the part back to the step that redoes it, so list_parts,
        # the home list and the part page all name that step once the agent has picked the answer up
        if cg := console.change_gate(pd, st):
            put_status(pd, state="running", gate=cg, waiting_on=None, redo_from=st.get("gate"), msg=f"changes requested at the {str(st.get('gate')).replace('_', ' ')} gate: back to {cg}")
        else: put_status(pd, state="running", waiting_on=None, msg="answers received")
    elif still and st.get("waiting_on") != still: put_status(pd, state="waiting", waiting_on=still, msg=console.waiting_msg(still))
    return still


@mcp.tool(structured_output=False)
def record_answer(part_id: str, question_id: str, choice: str, reason: str = "", replace: bool = False) -> str:
    """Record the user's reply in your chat to a Question. While the part's page is open only the user's click there counts. `choice` is one of its options; "change" needs the user's `reason`. The part stops waiting when every blocking Question is answered. `replace` true: the user changed their mind; the newest answer is reopened and replaced (refused once you have moved past its gate). Then call get_answers."""
    pd = mine(part_id); qid = str(question_id or "").strip(); choice = str(choice or "").strip(); reason = (reason or "").strip()
    q = console.rj(pd / "questions" / f"{qid}.json") if re.fullmatch(r"q-\d{3,}", qid) else None
    if not isinstance(q, dict): raise ToolError(f"no Question {qid!r} on {pd.name}; ask_question creates them")
    if choice not in (q.get("options") or []): raise ToolError(f"choice must be one of the options: {' | '.join(q.get('options') or [])}")
    if choice == "change" and not reason: raise ToolError('a "change" answer needs the user\'s reason')
    with events.locked(pd):  # page_open is asked with the change lock held
        if events.page_open(pd): raise ToolError(f"the user has {pd.name}'s page open: they answer {qid} there with a click, which get_answers then shows you; nothing was recorded")
    if replace and (pd / "answers" / f"{qid}.json").exists():
        code, res = console.reopen_answer(pd.name, qid)
        if code != 200: raise ToolError(str(res.get("error") or "the answer was not reopened"))
    code, res = console.add_answer(pd.name, qid, {"answer": choice, "reason": reason, "via": "chat"})
    if code != 200: raise ToolError(str(res.get("error") or "the answer was not recorded"))
    still = settle(pd, console.get_questions(pd))
    return f"{qid} recorded as {choice}." + (f" Still waiting on {', '.join(still)}." if still else " No blocking Question is open.") + f" Call get_answers({pd.name!r}) for the full list."


@mcp.tool(structured_output=False)
def get_answers(part_id: str) -> str:
    """Every Question on the part with its answer (null while open), the blocking ones still open and the number of pending Notes."""
    pd = mine(part_id); qs = console.get_questions(pd)
    still = settle(pd, qs)
    out = [{"id": q["id"], "gate": q.get("step"), "text": q.get("text"), "options": q.get("options"), "blocking": q.get("blocking", True) is not False,
            "answer": q["answer"] and {k: q["answer"][k] for k in ("answer", "reason", "at") if k in q["answer"]}} for q in qs]
    pending = sum(n["status"] == "pending" for n in console.notes_with_status(pd))
    return json.dumps({"questions": out, "open_blocking": still, "pending_notes": pending, "console": link(pd.name)}, indent=1)


CONCEPT_BYTES, CONCEPT_MAX, CONCEPT_NAME_MAX = 200 * 1024, 8, 80


def sanitize_svg(svg):
    """A concept sketch made safe to show and to draw: no script, foreignObject or image, no @import, no link to anything outside the file
    (an href or url() that is not a #id), no on* event attributes, no entity or DOCTYPE declarations. Returns the cleaned markup; ToolError when it is not an SVG."""
    if not isinstance(svg, str) or not svg.strip(): raise ToolError("svg is required: the sketch as SVG markup")
    if len(svg.encode("utf-8")) > CONCEPT_BYTES: raise ToolError("svg is over 200 KB; simplify the sketch")
    if re.search(r"<!ENTITY|@import", svg, re.I): raise ToolError("svg may not declare entities or @import")
    s = re.sub(r"<!DOCTYPE[^>]*>", "", svg, flags=re.I)
    for tag in ("script", "foreignObject", "image"):
        s = re.sub(rf"<{tag}\b[^>]*/>", "", s, flags=re.I)
        s = re.sub(rf"<{tag}\b.*?</{tag}\s*>", "", s, flags=re.I | re.S)
    s = re.sub(r"\s+on[a-z]+\s*=\s*(?:\"[^\"]*\"|'[^']*')", "", s, flags=re.I)
    s = re.sub(r"\s(?:xlink:)?href\s*=\s*(?:\"([^\"]*)\"|'([^']*)')",
               lambda m: m.group(0) if ((m.group(1) or m.group(2) or "").strip().startswith("#")) else "", s, flags=re.I)
    s = re.sub(r"url\(\s*(['\"]?)(?!#)[^)]*\)", "none", s, flags=re.I)
    try: root = ET.fromstring(s)
    except ET.ParseError as e: raise ToolError(f"svg does not parse: {e}")
    if root.tag.rsplit("}", 1)[-1] != "svg": raise ToolError("the svg root element must be <svg>")
    return s


@mcp.tool(structured_output=False)
def show_concepts(part_id: str, concepts: list[dict]) -> list:
    """Show design concepts as pictures before the user picks one. `concepts`: 1 to 8 of {name (short, it names the files), summary (one line), svg (SVG markup, at most 200 KB; no script, foreignObject, image or outside links)}. Returns a picture of each and its absolute path. Show every picture in your chat (a markdown image with the PNG path), then ask_question(part_id, ..., gate="concepts")."""
    pd = mine(part_id)
    if not isinstance(concepts, list) or not 1 <= len(concepts) <= CONCEPT_MAX: raise ToolError(f"concepts must be a list of 1 to {CONCEPT_MAX} items {{name, summary, svg}}")
    rows, slugs = [], set()
    for c in concepts:
        if not isinstance(c, dict): raise ToolError("each concept is an object {name, summary, svg}")
        name, summary = str(c.get("name") or "").strip(), str(c.get("summary") or "").strip()
        if not name or len(name) > CONCEPT_NAME_MAX: raise ToolError(f"each concept needs a name of 1 to {CONCEPT_NAME_MAX} characters")
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60]
        if not slug: raise ToolError(f"concept name {name!r} needs a letter or digit")
        if slug in slugs: raise ToolError(f"two concepts are named {slug!r}; give each a different name")
        slugs.add(slug)
        svg = sanitize_svg(c.get("svg"))
        if resvg_py is None: raise ToolError("resvg_py is not installed in this Python environment, so concept SVGs cannot be rendered to PNG")
        try: png = bytes(resvg_py.svg_to_bytes(svg_string=svg))
        except Exception as e: raise ToolError(f"concept {name!r}: the SVG could not be drawn ({str(e)[:200]})")
        rows.append((name, summary, slug, svg, png))
    d = pd / "concepts"; d.mkdir(exist_ok=True)
    lines, pics = [], []
    for name, summary, slug, svg, png in rows:
        (d / f"{slug}.svg").write_text(svg, encoding="utf-8"); (d / f"{slug}.png").write_bytes(png)
        lines.append(f"- {name}: {summary}\n  svg: {(d / f'{slug}.svg').resolve()}\n  png: {(d / f'{slug}.png').resolve()}")
        pics.append(picture(png, min(PICTURE_BYTES, 500_000 // len(concepts))))
    console.append_log(pd, f"{len(rows)} concept sketch(es) shown: " + ", ".join(r[0] for r in rows), "mcp")
    text = (f"Showed {len(rows)} concept(s) for {pd.name}. Absolute paths:\n" + "\n".join(lines) +
            "\nShow every picture in your chat before you ask which concept to build: write a markdown image for each PNG with its absolute path, e.g. ![name](C:/.../concepts/name.png). "
            f"Then ask which one to build with ask_question(\"{pd.name}\", ..., gate=\"concepts\").")
    return [text, *pics]


@mcp.tool(structured_output=False)
def get_notes(part_id: str) -> str:
    """The user's Notes from the Ratchet page with their status (pending, applied, rejected) and your reply. A Note may carry `anchor` (a face or point), `setup` (a merge patch for setup.json: null deletes a key, lists are replaced whole), `kind` (keep: this face stays as it is, clear: no material may come into the space at this face, change: you may change it; each holds until its status is withdrawn) and `stop` (true: stop and read it first). Answer each pending one with reply_to_note."""
    return json.dumps(console.notes_with_status(mine(part_id)), indent=1)


@mcp.tool(structured_output=False)
def reply_to_note(part_id: str, note_id: str, status: str, reply: str) -> str:
    """Record what you did with a Note: status "applied" or "rejected" and one line on what changed or why not. A later call replaces the reply."""
    pd = mine(part_id); reply = (reply or "").strip()
    if not NOTE_RE.match(str(note_id)) or not (pd / "notes" / f"{note_id}.json").is_file(): raise ToolError(f"no Note {note_id!r} on {pd.name}; get_notes lists them")
    if status not in ("applied", "rejected"): raise ToolError('status must be "applied" or "rejected"')
    if not reply: raise ToolError("reply is required: one line on what you changed or why not")
    f = pd / "notes" / "status.json"
    with events.locked(pd):  # the page's server writes this file too (withdraw): read, change and write it under the lock both processes share
        st = jread(f, {}); st = st if isinstance(st, dict) else {}
        st[note_id] = {"status": status, "reply": reply[:2000], "at": console.now()}; console.wj(f, st)
    note = jread(pd / "notes" / f"{note_id}.json", {}); note = note if isinstance(note, dict) else {}
    # the Activity log says why the solve differs from an earlier answer; it quotes the user's note, then the reply, each labelled
    console.append_log(pd, f"Agent {status} Note {note_id}: {console.cut_words(str(note.get('text') or '').strip(), 80)} | reply: {console.cut_words(reply, 120)}", "mcp",
                       ev="note-applied" if status == "applied" else "note-rejected", note={"id": note_id, "text": str(note.get("text") or "").strip(), "reply": reply[:2000]})
    return f"{note_id} marked {status}."


def trim_at_row(t, n):
    """At most n characters of a report, cut at a section break (blank line) or else a line end, never mid table row."""
    if len(t) <= n: return t
    cut = t.rfind("\n\n", 0, n + 1)
    if cut < n // 2: cut = t.rfind("\n", 0, n + 1)
    return (t[:cut] if cut > 0 else t[:n]).rstrip() + "\n[... rest of the report in report.md and on the Ratchet page]"


@mcp.tool(structured_output=False)
def mark_face(part_id: str, face: int, note: str = "") -> str:
    """Pin a short note to a face on the user's screen, to show which place you mean (a thin wall, the face you would thicken). `face`: a face id from inspect_part. `note`: one short sentence, at most 300 characters; an empty note takes the pin of that face away. One note per face, at most 12 on the part; each stays until you or the user takes it away. To ask something about a face use ask_question with `face`."""
    pd = mine(part_id); note = (note or "").strip()
    if not face or (note and len(note) > 300): raise ToolError("mark_face needs a face id and a note of at most 300 characters")
    if note: a_face(pd, face)
    studio.mark(pd, face, note); write_agent(pd, "mark_face", f"Pointing at face {face}" if note else "Taking a note away")
    return f"Your note is on face {face} on the user's screen." if note else f"The note of face {face} is gone."


@mcp.tool(structured_output=False)
def set_status(part_id: str, gate: str, msg: str, face: int = 0) -> str:
    """Show progress on the Ratchet page: the gate you are at (brief, concepts, cad, cad_review, setup, analysis, optimize, report, done) and a short line on what you are doing. `face`: a face id from inspect_part the line is about; the user's model lights it up."""
    pd = mine(part_id)
    if gate not in GATES: raise ToolError("gate must be one of: " + ", ".join(GATES))
    write_agent(pd, "set_status", (msg or "").strip()[:300], a_face(pd, face))
    still = console.open_questions(pd)
    if gate == "done" and still: raise ToolError("blocking Questions are still open: " + ", ".join(still))
    put_status(pd, gate=gate, msg=(msg or "").strip()[:300], state="done" if gate == "done" else "waiting" if still else "running", waiting_on=still or None, redo_from=None)
    return f"status: {gate}" + (f", still waiting on {', '.join(still)}" if still else "")


# ---------------------------------------------------------------- Prompts and resources (Design Loop harness, DFM playbooks, validated gold examples)
@mcp.prompt(name="design_part", description="Step-by-step Ratchet Design Loop for designing or redesigning a mechanical part (grilling, upfront DFM, hand calcs, concepts, CAD review, converged FEA, optimization, export).")
def design_part(description: str = "", process: str = "", material: str = "") -> str:
    return harness.prompt_design_part(description=description, process=process, material=material)


@mcp.prompt(name="analyse_part", description="Step-by-step workflow to inspect, set up, solve, triage and report an FEA analysis on an existing STEP file or part.")
def analyse_part(part_id: str = "", goal: str = "") -> str:
    return harness.prompt_analyse_part(part_id=part_id, goal=goal)


def steps(title, ctx, *lines):
    """A workflow prompt: what is known, the numbered steps, and what holds for every one of them."""
    known = "".join(f"- {k}: {v}\n" for k, v in ctx.items() if v)
    return (f"{title}\n{known}\nExecute in order:\n" + "\n".join(f"{i}. {x}" for i, x in enumerate([
        "Call `get_workflow`. Without a part_id, call `list_parts` and ask which part, or take a new file with `import_step(path)` or `create_upload(name)`. Then call `inspect_part(part_id)`.", *lines], 1))
        + "\n\nAsk the user for every input you do not have (`ask_question`, then `record_answer`); never invent a load, a material or a limit. Poll with `job_status(part_id, wait=50)`, then read `job_results`. Never call a run that is Not proven a pass.")


@mcp.prompt(name="dfm_audit", description="Check whether a part can be made by its process (milling, turning, sheet metal, laser or waterjet, 3D printing), and fix each broken rule.")
def dfm_audit(part_id: str = "", process: str = "") -> str:
    return steps("Audit how well this part can be made, with Ratchet:", {"part_id": part_id, "process": process},
        "Find out the process and the material. Read `get_dfm_rules(process, material)`: Hard Rules must hold, the advice is judgment.",
        "Call `check_dfm(part_id, process)`. For 3D printing (am_*) also give `build_dir`, and `supports` when it may print with supports; compare the build directions that make sense.",
        "List each broken rule with its place, value, limit and the smallest change that fixes it. Say which advice was not checked.",
        "With the user's yes make the changes: `update_part` for a part with dimensions, `edit_step` for a face of an uploaded STEP. Then call `check_dfm` again.",
        "If the shape changed and the part had a strength result, that result is out of date: submit the check again before you say it holds.",
        "On a pass offer `export_part` (STEP and an overview drawing) and `manufacturing_options`.")


@mcp.prompt(name="assembly_check", description="Check parts that touch: bolts with preload, contact with friction, bonded faces, pins, slip, joint opening and the force through each joint.")
def assembly_check(part_id: str = "", goal: str = "") -> str:
    return steps("Check this assembly with Ratchet:", {"part_id": part_id, "goal": goal},
        "Read `get_workflow(\"assembly\")`. Several solids in one file: `inspect_part` lists them, which faces touch, and the setup parts it proposes. A body in its own file: `add_mating_part(part_id, NAME)`, exported in place, in the same frame.",
        "Show the user every touching pair and ask which are bonded, which are only in contact (with what friction) and which are bolted (size, preload, washer, nut or tapped hole).",
        "Every body needs a material with a strength and something that holds it. Start with bonded where a joint cannot open; contact takes several times longer.",
        "Call `submit_job`. A static run also judges the pressure under each bolt head and nut and whether bolted parts slide or come apart. For the bolts and welds by formula read `get_workflow(\"joints\")`.",
        "Tell the user the verdict of each body, the force through every connection, whether a joint slips or opens, and which bodies were not judged.",
        "To lighten one body, `split_assembly` makes it a part of its own with the forces of its joints; check the assembly again afterwards.")


@mcp.prompt(name="topology_optimization", description="Remove the material a part does not need, rebuild it as a shape that can be made, and confirm it with a full solve and a DFM check.")
def topology_optimization(part_id: str = "", process: str = "", volume_fraction: str = "") -> str:
    return steps("Make this part lighter by topology optimization with Ratchet:", {"part_id": part_id, "process": process, "volume_fraction (share of the volume to keep)": volume_fraction},
        "Read `get_workflow(\"optimize\")`. The model should be the full block the part may fill, not a part that is thin already.",
        "It needs a finished static job with every load case and `criteria`: `submit_job` first if there is none. Not for shells, gravity or centrifugal loads.",
        "Ask the user for the process, the `volume_fraction` to keep and the regions that must stay solid (`keep`: bolt bosses, bearing seats, clamp areas). cnc_3axis, turning, mill_turn and sheet_metal also need `extrude`.",
        "Call `optimize_topology(part_id, topology, process)`: one background job with the optimisation, a rebuild that can be made, a full solve, a DFM check and the CAD files.",
        "Tell the user the mass before and after, whether the rebuilt part passed its own solve and the DFM check, and what is still open.")


@mcp.prompt(name="multiphysics_check", description="Check a part beyond static strength: temperatures and thermal stress, natural frequencies and vibration, buckling.")
def multiphysics_check(part_id: str = "", concern: str = "") -> str:
    return steps("Check this part for heat, vibration and buckling with Ratchet:", {"part_id": part_id, "concern": concern},
        "Ask what acts on the part: heat sources, fluid temperatures and film coefficients; motor or pump speeds; compression of slender or thin places. Run only what applies and say why the rest was left out.",
        "Heat: `get_workflow(\"heat\")`. `thermal` for temperatures against `T_max_C`, `thermal_stress` for the stresses they cause together with the loads. Radiation is not modelled, and bolts are refused in thermal_stress.",
        "Vibration: `get_workflow(\"modal\")`. Put each speed (rpm / 60 = Hz) into `criteria.keep_away`. For the response to shaking or a shock read `get_workflow(\"vibration\")`.",
        "Buckling: `get_workflow(\"buckle\")` with `criteria.buckle_required`. It is the ideal elastic load, so ask for a margin and check the strength with a static run too. Contact, bolts and pins are refused.",
        "A part keeps one setup: give each kind of analysis its own part, so no result replaces another. Compare each with a `hand_calc` where one fits.",
        "Answer with one table: analysis, governing value, limit, verdict, and what was not checked.")


@mcp.prompt(name="design_iteration", description="Improve a part in a loop: measure, change one thing, check again, keep what helps, until the target is met (lighter, stiffer or stronger).")
def design_iteration(part_id: str = "", target: str = "") -> str:
    return steps("Improve this part step by step with Ratchet:", {"part_id": part_id, "target": target},
        "Agree on the target and the limits (safety factor, movement, mass, process) and on what must not change. Read `get_notes` and `get_dimensions`; locked dimensions stay.",
        "Get a finished result of the part as it is: that is the baseline for mass and safety factor.",
        "Look at where the stress is and is not. Change one thing, with a `reason`: `update_part` for a dimension, `edit_step` for a face of an uploaded STEP, `rebuild_part` to give a STEP file dimensions. The preview takes seconds and is no verdict.",
        "Keep a change that helps, take back one that does not, and tell the user each step as before and after. With more than two dimensions let `optimize_size` search (`get_workflow(\"optimize\")`).",
        "Stop when the target is met or two changes in a row bring nothing. Then call `submit_job` for the full check and `check_dfm` for the process.",
        "Answer with a table of the steps (change, mass, safety factor), the final verdict and what limits the part now.")


@mcp.resource("ratchet://guide/{chapter}", name="guide_chapter", description="One chapter of the setup guide, as get_workflow gives it: " + ", ".join(CHAPTERS) + ".", mime_type="text/markdown")
def res_guide(chapter: str) -> str:
    return get_workflow(chapter)


@mcp.resource("ratchet://dfm/index", name="dfm_index", description="Index of all 9 manufacturing processes supported by Ratchet upfront DFM playbooks.", mime_type="text/markdown")
def res_dfm_index() -> str:
    return harness.dfm_index()


@mcp.resource("ratchet://dfm/{process}", name="dfm_process", description="Upfront DFM Hard Rules and Advisory Notes for one manufacturing process (profile_2d, cnc_3axis, turning, mill_turn, sheet_metal, am_fdm, am_sla, am_sls, am_metal).", mime_type="text/markdown")
def res_dfm_process(process: str) -> str:
    return harness.dfm_playbook(process)


@mcp.resource("ratchet://workflow/design-loop", name="design_loop", description="The full 9-gate Ratchet Design Loop methodology (grilling, upfront DFM, hand calcs, concepts, CAD review, FEA triage, optimization, report).", mime_type="text/markdown")
def res_design_loop() -> str:
    return harness.DESIGN_LOOP_MD


@mcp.resource("ratchet://examples/index", name="examples_index", description="Index of 4 validated gold-standard Ratchet FEA examples (cantilever-bracket, cnc-bell-crank, fdm-mount, tube-frame).", mime_type="text/markdown")
def res_examples_index() -> str:
    return harness.examples_index()


@mcp.resource("ratchet://examples/{name}", name="example_detail", description="One validated gold-standard example with hand_calc calls, verified setup.json, and modeling notes.", mime_type="text/markdown")
def res_example(name: str) -> str:
    return harness.format_example(name)


# ---------------------------------------------------------------- upload routes (the one-time ticket is the only credential)
def wants_page(request):
    """A GET of an upload link is a person opening it: an HTML page, unless the client asks for JSON and not HTML."""
    acc = request.headers.get("accept", "").lower()
    return "text/html" in acc or "application/json" not in acc


def reply(code, msg, ok=False): return JSONResponse({"ok": ok, ("message" if ok else "error"): msg}, code)


@mcp.custom_route("/u/{ticket}", methods=["GET", "PUT", "POST"])
async def upload(request: Request):
    if not oskit.local_request_ok(request.headers.get("host"), request.headers.get("origin"), PORT):  # custom routes skip the SDK's /mcp Host/Origin check: refuse a foreign Host or Origin (DNS rebinding, cross-site form posts) here too
        return Response("Refused: this server only answers requests from this computer.", status_code=403, media_type="text/plain")
    ticket = request.path_params["ticket"]; seg = ticket.split("."); pid = seg[0]; pd = console.PARTS / pid
    nm = seg[1] if len(seg) == 3 else ""  # pid.secret = the part; pid.NAME.secret = a mating part
    uf = pd / ".mcp" / (f"upload-{nm}.json" if nm else "upload.json")
    up = jread(uf) if PART_RE.match(pid) and len(seg) in (2, 3) and (not nm or MATE_RE.match(nm)) else None
    if not up or not secrets.compare_digest(sha(ticket), up["sha256"]): return reply(404, "unknown upload link")
    if up["used"] or up["expires"] < time.time():
        msg = "this upload link was already used or has expired; ask for a new one"
        if request.method == "GET" and wants_page(request):  # a browser (or any client not asking for JSON) gets a page that says why; JSON clients keep JSON
            return HTMLResponse(PAGE.format(t="Upload link used", b=f"<h1>Upload link used or expired</h1><p>{msg}</p>"), 410)
        return reply(410, msg)
    if request.method == "GET":
        what, note = (f"mating part {html.escape(nm)}", f"<p>Export {html.escape(nm)} from the assembly in place, in the same coordinate frame as the part: do not re-centre or re-orient it, or the bodies will not line up.</p>") if nm else ("your STEP file", "")
        return HTMLResponse(PAGE.format(t="Upload STEP file", b=f"<h1>Upload {what}</h1>{note}" + """<div id=drop><p>Drop the STEP, IGES or BREP file here</p><input id=f type=file accept=".step,.stp,.stpz,.igs,.iges,.brep,.brp"></div><p id=msg role=status></p>
<script>const m=document.getElementById('msg'),f=document.getElementById('f'),d=document.getElementById('drop');
async function go(file){if(!file)return;m.className='';m.textContent='Uploading...';try{const r=await fetch(location.pathname+'?name='+encodeURIComponent(file.name),{method:'PUT',body:file});const j=await r.json();
if(j.ok){const mb=file.size<1048576?(file.size/1024).toFixed(1)+' KB':(file.size/1048576).toFixed(1)+' MB';m.textContent='Uploaded '+file.name+' ('+mb+'). Go back to the chat and say: done.';f.disabled=true;d.style.opacity='.5';d.style.pointerEvents='none';d.ondragover=null;d.ondrop=null;f.onchange=null}else{m.className='err';m.textContent='Error: '+j.error}}catch(e){m.className='err';m.textContent='Upload failed: '+e}}
f.onchange=()=>go(f.files[0]);d.ondragover=e=>{e.preventDefault();d.className='over'};d.ondragleave=()=>d.className='';d.ondrop=e=>{e.preventDefault();d.className='';go(e.dataTransfer.files[0])};</script>"""))
    try: size = int(request.headers.get("content-length") or 0)
    except ValueError: return reply(400, "Content-Length is not a number")
    if size > MAX_UPLOAD + (1 << 20): return reply(413, "file too large (50 MB max)")
    buf = bytearray()
    async for chunk in request.stream():
        buf += chunk
        if len(buf) > MAX_UPLOAD + (1 << 20): return reply(413, "file too large (50 MB max)")
    data, ct = bytes(buf), request.headers.get("content-type", "")
    if ct.startswith("multipart/"):
        files = console.parse_multipart(ct, data)[1]
        if not files: return reply(400, "no file in the form")
        data, sent = files[0][2], files[0][1]
    else:
        sent = request.query_params.get("name", "")
    data, no = await asyncio.to_thread(filetypes.as_step, data, sent)  # reading IGES takes seconds: not on the server's loop
    if no: return reply(400, no)
    if bad := console.step_error(data): return reply(*bad)
    with events.locked(pd):  # the ticket is checked and spent under the part's lock, so two PUTs with one link (or two server processes) save one file
        up = jread(uf)
        if not isinstance(up, dict) or up.get("used"): return reply(410, "this upload link was already used")
        console.wj(uf, {**up, "used": True})
        try:
            with events.writes(pd, "user", "STEP uploaded" + (f" as mating part {nm}" if nm else ""), opens=True): console.save_step(pd, data, nm)
        except BaseException:
            console.wj(uf, up); raise  # nothing was saved: the link still works
    console.append_log(pd, f"STEP uploaded ({len(data)} bytes)" + (f" as mating part {nm}" if nm else ""), "mcp")  # neutral: the server cannot tell the browser upload page from a curl PUT
    return reply(200, "uploaded", True)


def main(argv=None):
    """python mcp_server.py: streamable HTTP on 127.0.0.1:PORT/mcp with DNS-rebinding protection. python mcp_server.py --stdio: the MCP client starts the app and talks over stdin/stdout (nothing else may print there)."""
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv != ["--stdio"]: sys.exit("usage: python mcp_server.py [--stdio]")
    atexit.register(console.stop_children)  # the live worker and CAD bridges this server started end with it (uvicorn turns SIGTERM into a normal exit)
    for pd in console.part_dirs():
        try: state(pd)  # jobs cut off by an app or PC restart are marked failed now, not when someone next asks
        except Exception as e: print(f"startup check of {pd.name} failed: {e!r}", file=sys.stderr, flush=True)
    if argv: return mcp.run("stdio")
    print(f"MCP server on {BASE}/mcp  parts={console.PARTS}", flush=True)
    mcp.run("streamable-http", host=HOST, port=PORT, transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=ALLOWED_HOSTS, allowed_origins=ALLOWED_ORIGINS))


if __name__ == "__main__":
    main()
