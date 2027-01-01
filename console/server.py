#!/usr/bin/env python3
"""Ratchet console: the local single-user server. Stdlib only. Run from the repository folder: python console/server.py
Binds 127.0.0.1 only and refuses any request that fails oskit.local_request_ok (a foreign Host or Origin)."""
import base64
import email
import errno
import email.policy
import hashlib
import io
import json
import math
import mmap
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the repository folder: contract.py (queue markers, refusal wording, run limit)
import care
import connect_ai
import mymaterials
import check
import contract
import events
import examples
import jobs
import lighten
import live
import oskit
import partfmt
import filetypes
import flags
import partzip
import picwait
import referrals
import settings
import space
import thumb
from console import terminal
import stepedit


def rest():
    """Loads the modules that load numpy. Ratchet's console opens its port and shows the parts list before them; whoever needs them waits here.
    studio comes first, so two threads never load the modules that import each other from two ends: the second one waits for studio."""
    global areas, cadlink, estimate, joints, report, studio
    import studio
    import areas, cadlink, estimate, joints, report


if __name__ != "__main__":  # the MCP server, a job, a test: at once
    rest()

AI_NAME = "your AI"   # the one name of the AI helper in user-visible text (static/names.js has the same two constants)
AI_NAME_CAP = "Your AI"
HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent
INSTALL_MARK = APP_DIR.parent / "install.json"  # written by the one-click installers: such a copy updates by running a newer installer
STATIC = HERE / "static"
PARTS = contract.parts_dir().resolve()
HOST = "127.0.0.1"  # never configurable: the console is for this PC only
PORT = int(os.environ.get("PORT", "8080"))
VERSION_URL = "https://ratchetdesign.com/version.json"
VERSION_TTL = 3600  # seconds a fetched "latest version" is reused
VERSION_TIMEOUT = 3  # seconds to wait for the site
VERSION_RE = re.compile(r"[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}")  # the only answer accepted from VERSION_URL (fullmatch): x.y.z

STUDIO_RE = re.compile(r"/(studio/(?:(?:ui|view)/)?[a-z0-9-]+\.(?:js|css))")  # the files of the live page (fullmatch): two known folders deep, lower-case names only
STATIC_NAME_RE = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,80}")  # a servable static file name (fullmatch)
PART_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")
QID_RE = re.compile(r"^q-\d{3,}$")
FILE_RE = re.compile(r"^(viz/[A-Za-z0-9_.-]+\.json|analyses/[A-Za-z0-9_-]+/viz/[A-Za-z0-9_.-]+\.json|pics/[^/]+\.png|cad/part\.step|report\.md|fea/[A-Za-z0-9_-]+/(?:ccx|external)\.log"
                     r"|export/(?:[A-Za-z0-9_-]+/)?[A-Za-z0-9_-][A-Za-z0-9_.-]*)$")
FAVICON = (b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#2CCBFF"/>'  # the mark of the website
           b'<path d="M16 3.5V7.4L24.84 7.16 22.08 9.92 28.5 16H24.6L24.84 24.84 22.08 22.08 16 28.5V24.6L7.16 24.84 9.92 22.08 3.5 16H7.4L7.16 7.16 9.92 9.92Z'
           b'M20 16a4 4 0 1 0-8 0 4 4 0 1 0 8 0z" fill="#03141C" fill-rule="evenodd"/></svg>')
MAX_UPLOAD = 50 * 1024 * 1024
MAX_BODY = 300 * 1024 * 1024
TEXT_FIELDS = ["title", "material", "objective"]
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".json": "application/json", ".png": "image/png",
         ".md": "text/markdown; charset=utf-8", ".step": "application/octet-stream", ".woff2": "font/woff2",
         ".log": "text/plain; charset=utf-8"}

def _inline_script_hashes():
    """CSP source list for the inline <script> blocks of the static pages (the part page's importmap, the 404 page's script),
    hashed at start so an edit to one never needs a matching header edit."""
    out = set()
    for f in STATIC.glob("*.html"):
        for body in re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", f.read_text(encoding="utf-8"), re.S):
            if body.strip():
                out.add("'sha256-" + base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode() + "'")
    return " ".join(sorted(out))


# every page and its assets come from this server: no third-party script, style, font or request (the console works offline)
CSP = ("default-src 'self'; script-src 'self' " + _inline_script_hashes() + "; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; "
       "frame-ancestors 'none'; form-action 'self'")

LOCK = threading.RLock()  # one global lock for answers/notes/intake/solves; fine for one user
MCP_URL = (os.environ.get("MCP_URL", "").rstrip("/").removesuffix("/mcp") or f"http://127.0.0.1:{os.environ.get('MCP_PORT') or 8081}") + "/mcp"  # the local MCP server's address (ratchet.py sets MCP_URL to its base)
SEEN = PARTS.parent / "mcp_seen.json"  # time of the user's AI's last MCP request: mcp_server.py writes {"last_request": iso}, the console shows it


def ai_last_request():
    """When the user's AI last called the MCP server (ISO time), or None. Reads {"last_request": t}."""
    try:
        d = json.loads(SEEN.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict):
        return None
    t = d.get("last_request")
    return t if isinstance(t, str) and t else None


def log(*a):
    print(datetime.now().strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")  # with the UTC offset, so browsers convert it right


# Windows refuses to read or replace a file while another thread has it open (PermissionError): wait out that moment
# instead of reading nothing or losing the write (a lost solve.json write read as "The server restarted during the solve")
WIN_BUSY = 50 if os.name == "nt" else 1


_MEMO = threading.local()  # one request's file reads (read_memo); the parts list and detail read each file once, not once per helper
_MISSING = object()


@contextmanager
def read_memo():
    """Within this block a file's text is read from disk once per (path, errors). Read-only requests only: a write inside the block is not seen."""
    prev = getattr(_MEMO, "d", None); _MEMO.d = {}
    try: yield
    finally: _MEMO.d = prev


def once(fn):
    """fn(pd) worked out once per part within a read_memo() block; its callers only read what they get. Outside a block, or with a second argument, it always runs.
    A call in which settle() closed a run is not kept: that starts the block's memory anew, and the next call looks again."""
    @wraps(fn)
    def call(pd, *a, **k):
        d = getattr(_MEMO, "d", None)
        if d is None or a or k: return fn(pd, *a, **k)
        key = (fn, str(pd)); got = d.get(key, _MISSING)  # one look: another thread's wj() may clear d at any time
        if got is _MISSING:
            got = fn(pd)
            if _MEMO.d is d: d[key] = got
        return got
    return call


TAIL_BYTES = 128 * 1024


def tail_text(path, n=TAIL_BYTES):
    """The last n bytes of a run's output file as text ("" when unreadable), read once per request (read_memo). A running solve's
    output grows by megabytes; the status reads (newest [step] line, queue lines) need only its end, and the parts list reads
    it for every running or queued part on every poll, so reading it whole made that list take over 30 s while a solve ran."""
    d = getattr(_MEMO, "d", None); key = ("tail", str(path), n)
    if d is not None and key in d: return d[key]
    text = ""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); size = f.tell(); f.seek(max(0, size - n))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        pass
    if d is not None: d[key] = text
    return text


def read_file(path, errors="strict"):
    """The file's text, or None when it cannot be read (retried while Windows holds it)."""
    d = getattr(_MEMO, "d", None); key = (str(path), errors)
    if d is not None and key in d: return d[key]
    text = None
    for _ in range(WIN_BUSY):
        try:
            text = Path(path).read_text(encoding="utf-8", errors=errors); break
        except PermissionError:
            time.sleep(0.01)
        except (OSError, ValueError):
            break
    if d is not None: d[key] = text
    return text


def rj(path, default=None):
    text = read_file(path)
    if text is None: return default
    try: return json.loads(text)
    except ValueError: return default


def wj(path, obj):
    """Writes a JSON file whole: after a crash or a power cut it is the old one or the new one (oskit.save)."""
    oskit.save(path, json.dumps(obj, indent=1))
    if (d := getattr(_MEMO, "d", None)) is not None: d.clear()  # a read_memo() block sees it


def json_safe(obj):
    """obj with every NaN or infinite float replaced by None, so a response is always valid JSON (a NaN probe in results.json
    would otherwise make the whole parts list unreadable)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


_VERSION_CACHE = {"at": 0.0, "latest": None}


def latest_version():
    """The newest released version from VERSION_URL, fetched here (the browser never calls out), reused for VERSION_TTL seconds.
    None when the site cannot be reached or answers anything but {"version": "x.y.z"} (a plain dotted number, so the site cannot put
    text in the banner); a failed try is cached too, so an offline PC is not retried on every page load.
    RATCHET_NO_UPDATE_CHECK=1 turns the check off: None, and no request is made."""
    if os.environ.get("RATCHET_NO_UPDATE_CHECK") == "1":
        return None
    with LOCK:
        if time.time() - _VERSION_CACHE["at"] < VERSION_TTL:
            return _VERSION_CACHE["latest"]
    latest = None
    try:
        req = urllib.request.Request(VERSION_URL, headers={"User-Agent": "ratchet-console"})
        with urllib.request.urlopen(req, timeout=VERSION_TIMEOUT) as r:
            v = json.loads(r.read(65536)).get("version")
        latest = v if isinstance(v, str) and VERSION_RE.fullmatch(v) else None
    except (OSError, ValueError, AttributeError):
        latest = None
    with LOCK:
        _VERSION_CACHE.update(at=time.time(), latest=latest)
    return latest


UPDATE_EXIT = 75  # the console exits with this code after an update that ratchet.py can restart (ratchet.py RESTART_EXIT)
UPDATE_LOCK = threading.Lock()  # one update at a time


def git(*args):
    """One git command in this checkout: (returncode, stdout, stderr). update_now() uses only this; tests replace it."""
    try:
        p = subprocess.run(["git", *args], cwd=APP_DIR, capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, GIT_TERMINAL_PROMPT="0"))
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, "", repr(e)
    return p.returncode, p.stdout, p.stderr


def last_line(text):
    """git's last stderr line, the one that says what failed."""
    return next((x.strip() for x in reversed((text or "").splitlines()) if x.strip()), "git failed")


def newer_than(version, latest):
    """True when latest is a strictly newer dotted version than version (the rule of console/static/version.js isNewer)."""
    def parts(v):
        try:
            return tuple(int(x) for x in str(v).strip().removeprefix("v").split("-")[0].split("+")[0].split("."))
        except ValueError:
            return None
    a, b = parts(version), parts(latest)
    if not a or not b:
        return False
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)) < b + (0,) * (n - len(b))


def job_running():
    """True while a console solve or an MCP run is going (its process is alive): a restart would stop it."""
    return any(_alive(SOLVES, k) for k in list(SOLVES)) or any(settle(pd) for pd in part_dirs())


def schedule_restart_exit():
    """Exit with UPDATE_EXIT about 1 s from now, so the reply reaches the browser first."""
    threading.Timer(1.0, lambda: (stop_children(), os._exit(UPDATE_EXIT))).start()  # os._exit skips atexit


def stop_children():
    """Ends what this process started that would outlive it: the live worker (its own process group, idle for up to 15 minutes) and the CAD bridges.
    Only modules already loaded are asked, so a quick exit loads nothing."""
    for name, fn in (("live", "stop"), ("cadlink", "close_all")):
        if (m := sys.modules.get(name)) is not None:
            try: getattr(m, fn)()
            except Exception: pass  # leaving anyway: the next start finds and replaces what is left


def end_with_children():
    """stop_children at every exit: a normal one, Ctrl+C, and a SIGTERM (which Python otherwise ends on without running atexit)."""
    import atexit, signal
    atexit.register(stop_children)
    if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGTERM"):
        try: signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
        except (ValueError, OSError): pass


def update_now():
    """POST /api/update: move this checkout to the newest release tag. Returns (code, body)."""
    if INSTALL_MARK.is_file():
        return 409, {"error": "Download the newest installer from ratchetdesign.com and run it. Your parts and settings stay."}
    if not UPDATE_LOCK.acquire(blocking=False):
        return 409, {"error": "An update is already running."}
    try:
        if job_running():
            return 409, {"error": "A solve or AI run is going. Let it finish or stop it, then update."}
        code, out, _ = git("rev-parse", "--is-inside-work-tree")
        if code != 0 or out.strip() != "true":
            return 409, {"error": "This Ratchet folder cannot update itself. Get the newest release by hand, then restart Ratchet."}
        code, out, err = git("status", "--porcelain", "--untracked-files=no")
        if code != 0:
            return 502, {"error": last_line(err)}
        if out.strip():
            return 409, {"error": "You have changed Ratchet's files. Commit or stash those changes, then update."}
        latest = latest_version()
        if not latest or not newer_than(contract.version(), latest):
            return 409, {"error": "No newer version is available."}
        tag = f"v{latest}"
        code, _, err = git("fetch", "--tags", "origin")
        if code != 0:
            return 502, {"error": last_line(err)}
        code, out, err = git("diff", "--name-only", "HEAD", tag, "--", "pixi.lock")
        if code != 0:
            return 502, {"error": last_line(err)}
        lock_changed = bool(out.strip())
        code, _, err = git("checkout", "--quiet", tag)
        if code != 0:
            return 502, {"error": last_line(err)}
        auto = bool(os.environ.get("RATCHET_LAUNCHER")) and not lock_changed  # ratchet.py starts the servers again; a new pixi.lock needs pixi run start
        if auto:
            schedule_restart_exit()
        return 200, {"updated": True, "version": latest, "restart": "auto" if auto else "manual"}
    finally:
        UPDATE_LOCK.release()


def part_dirs():
    if not PARTS.is_dir():
        return []
    return sorted(p for p in PARTS.iterdir() if p.is_dir() and PART_RE.match(p.name))


def summaries():
    """summary() of every part, 8 at a time: each reads ~17 small files, and on a slow disk (or with solves
    running) one by one took over 10 s for 90 parts. One read_memo shared by the workers (read-only request)."""
    from concurrent.futures import ThreadPoolExecutor
    with read_memo():
        memo = _MEMO.d
        def one(p):
            _MEMO.d = memo
            try: return summary(p)
            finally: _MEMO.d = None
        with ThreadPoolExecutor(8) as ex: return list(ex.map(one, part_dirs()))


def get_questions(pd):
    out = []
    for f in sorted((pd / "questions").glob("q-*.json")):
        q = rj(f)
        if isinstance(q, dict) and "id" in q:
            q["answer"] = rj(pd / "answers" / f"{q['id']}.json")
            out.append(q)
    return out


def open_questions(pd):
    return [q["id"] for q in get_questions(pd) if q["answer"] is None and q.get("blocking", True) is not False]


def waiting_msg(ids):
    """The status line while blocking Questions are open: every one is named, so 4 open read as 4, not as the newest."""
    ids = list(ids or [])
    return f"waiting on the answer to {ids[0]}" if len(ids) == 1 else f"waiting on {len(ids)} answers ({', '.join(ids)})" if ids else "waiting on your answer"


def open_count(pd):
    return len(open_questions(pd))


def change_gate(pd, st):
    """The change rule: answered (still "waiting", none open) and the newest answer at this gate asked for
    changes, so the part goes back to the step that redoes it (CAD review is redone at CAD)."""
    gate = st.get("gate", "brief")
    if st.get("state") != "waiting" or open_count(pd):
        return None
    ans = sorted((q["answer"] for q in get_questions(pd) if q["answer"] and q.get("step") == gate), key=lambda a: str(a.get("at", "")))
    return {"cad_review": "cad", "report": "analysis"}.get(gate, gate) if ans and is_redo(gate, ans[-1].get("answer")) else None


def is_redo(gate, a):
    """fea-model.js redoGate: 'change' at any gate, or at Report an option asking for a rerun or redo (not optimise, not accept as is)."""
    a = str(a or "")
    return a == "change" or (gate == "report" and bool(re.search(r"rerun|re-run|change|redo", a, re.I))
                             and not re.search(r"topolog|optimi|lighten|size it|sizing", a, re.I) and not re.search(r"accept|approve|as is|\bno\b|without", a, re.I))


# engine.py cap_check's machine fields ahead of its sentence: read as fields (node_limit), never shown as words
NODE_LIMIT_RE = re.compile(r"NODE_LIMIT level=(\w+) nodes=(\d+) cap=(\d+) size_mm=([\d.]+)(?: lo_mm=([\d.]+))?:\s*")


def node_limit(text):
    """{"code": "node_limit", "limit": {level, nodes, cap, size_mm}} from the engine's node-limit refusal in text, else {}. The console solve
    and the agent's run (submit_job) both set it, so the part page reads one field (fea-model.js nodeLimit), never the words."""
    m_ = NODE_LIMIT_RE.search(text or "")
    return {"code": "node_limit", "limit": {"level": m_[1], "nodes": int(m_[2]), "cap": int(m_[3]), "size_mm": float(m_[4]), **({"lo_mm": float(m_[5])} if m_[5] else {})}} if m_ else {}


def fail_cause(text):
    """Why a run failed, from its output: the last ERROR line, else the last stage line ([export] ..., [recon] ...) that is not the job
    runner's or the queue's own. jobs.py's feed line and the console's Solve error box share it, so both name the cause."""
    ls = [l.strip() for l in (text or "").splitlines() if l.strip()]
    pick = [l for l in ls if "ERROR" in l] or [l for l in ls if re.match(r"\[\w+\] ", l) and not re.match(r"\[(jobs|queue)\] ", l)]
    return clip_words(NODE_LIMIT_RE.sub("", re.sub(r"^(?:\[\w+\]\s*|ERROR:\s*)+", "", pick[-1])), 700) if pick else ""


def end_words(lines):
    """The end of a failed run for its record: "[step] the cause", or the last lines when none has a stage tag."""
    c = fail_cause("\n".join(lines)); m = [t for l in lines if (t := re.match(r"\[(?!jobs\]|queue\])\w+\]", l.strip())) and ("ERROR" in l or not any("ERROR" in x for x in lines))]
    return f"{m[-1][0]} {c}" if c and m else c or " | ".join(lines[-3:])


def clip_words(t, n):
    """t cut to at most n characters at a sentence, clause or word end, with an ellipsis: never mid-word."""
    if len(t) <= n: return t
    h = t[:n]; k = max(h.rfind(". "), h.rfind("; "))
    return (h[:k + 1] if k > n // 2 else h[:h.rfind(" ")] if " " in h else h).rstrip(" ,;:(") + " …"


def mcp_fail_note(pd):
    """The cause line of a failed MCP job for the Solve error box: what failed and whether the earlier result is kept."""
    try: out = (pd / ".mcp" / "engine.out").read_text(encoding="utf-8", errors="replace")
    except OSError: return ""
    c = fail_cause(out)
    if not c: return ""
    refused = setup_refused(pd) or bool(node_limit(out))  # every refusal (exit 5) is named as one, for any cause, not only the node limit
    lead = (contract.refusal(pd) + (" (mesh over the node limit)" if node_limit(out) else "")) if refused else "The run failed"  # a refusal is never called a failed run
    return (f"{lead}: {c.rstrip('.').rstrip(' …')}{' …' if c.endswith('…') else '.'}"
            + (" The previous result is kept." if (pd / ".mcp" / "kept-prev").exists() else ""))




def queue_info():
    """The run holding the engine queue, for a queued run's wait: {"head_min": minutes it has held the queue,
    "limit_min": the time limit setting}. jobs.wait_turn and engine.queue write <oskit.lock_path()>.run (a start time only, no part) when a
    run gets the queue; without it only the limit is known. One rule for the MCP job_status text and the console's queued lines."""
    q = {"limit_min": settings.value("time_limit_min")[0]}  # engine.py stops a run this long after it gets the queue
    try: t = float(Path(str(oskit.lock_path()) + ".run").read_text().strip())
    except (OSError, ValueError): return q
    holder = queue_holder(t)
    return {**q, "since": t, "head_min": max(0, int((time.time() - t) // 60)), **({"part": holder} if holder else {"outside": True})}


def _ts(v):
    """Parse an ISO timestamp string to a UTC-comparable float epoch, or None."""
    if not isinstance(v, str) or not v.strip():
        return None
    try:
        dt = datetime.fromisoformat(v)
        return dt.timestamp()
    except (ValueError, OSError, OverflowError):
        return None


def iso_gt(a, b):
    """True when ISO timestamp a is strictly newer than b (parsed when possible; falls back to string compare)."""
    if not a:
        return False
    if not b:
        return True
    ta, tb = _ts(a), _ts(b)
    if ta is not None and tb is not None:
        return ta > tb
    return str(a) > str(b)


def queue_holder(t):
    """The console part whose run holds the queue, named from the lock's start time t: the latest console solve, mesh build, or MCP
    job that started at or before t and is not itself waiting in the queue (or still starting). None when no part matches."""
    best = None
    for pd in (PARTS.iterdir() if PARTS.is_dir() else []):
        for fname in ("solve.json", "meshrun.json"):
            s = rj(pd / ".console" / fname)
            if not isinstance(s, dict) or s.get("state") != "running" or not s.get("at"):
                continue
            try: st = datetime.fromisoformat(s["at"]).timestamp()
            except (ValueError, TypeError): continue
            out = tail_text(pd / ".console" / "solve.out")
            if st <= t + 5 and out.rfind(contract.QUEUE_WAIT) <= out.rfind(contract.QUEUE_TURN) and (best is None or st > best[0]):
                best = (st, pd.name)
    for pd in (PARTS.iterdir() if PARTS.is_dir() else []):  # an AI's job holds the same queue
        j, mj = rj(pd / ".mcp" / "job.json"), mcp_job(pd)
        st = j.get("started") if isinstance(j, dict) else None
        if mj and mj[0] == "running" and worker_answered(pd, pd / ".mcp" / "engine.out") and isinstance(st, (int, float)) and st <= t + 5 and (best is None or st > best[0]):
            best = (st, pd.name)
    return best[1] if best else None


def queue_words(q, ahead=None):
    """The wait of a queued run in words from queue_info() and the number of runs ahead of it (None: unknown). The limit bounds it."""
    lim = q["limit_min"]; h = q.get("head_min")
    head = f"the run holding the queue has run {h} min" if h is not None else "another run holds the queue"
    if h is not None and ahead is not None:
        most = max(1, round(lim - min(h, lim))) + max(0, ahead - 1) * round(lim)
        return f"{head}; a run is stopped at its {lim:g} min time limit, so this one starts within about {most} min at most (usually far sooner)"
    return f"{head}; a run is stopped at its {lim:g} min time limit"


@once
def mcp_job(pd):
    """The job submitted over MCP (submit_job, optimize_topology, solve_frame), read from the part folder the way
    mcp_server.state reads it: (state, finished_at) with state queued | running | done | failed, None when no job was submitted.
    finished_at is "" until the job has an exit code (.mcp/rc)."""
    settle(pd); m = pd / ".mcp"
    job = rj(m / "job.json")
    if not isinstance(job, dict):
        return None
    if job.get("stopped"):  # cancel_job or the console's Stop job
        return "stopped", job.get("stopped_at") or datetime.fromtimestamp((m / "job.json").stat().st_mtime).astimezone().isoformat(timespec="seconds")
    if job.get("lost"):  # its process went without an exit code (a restart): settle() marks it
        return "failed", job.get("lost_at") or datetime.fromtimestamp((m / "job.json").stat().st_mtime).astimezone().isoformat(timespec="seconds")
    try:
        rc = int((m / "rc").read_text().strip())
    except (OSError, ValueError):
        rc = None
    if rc is not None:
        at = datetime.fromtimestamp((m / "rc").stat().st_mtime).astimezone().isoformat(timespec="seconds")
        return ("done" if rc in (0, 1) else "failed"), at
    out = tail_text(m / "engine.out")
    return ("queued" if out.rfind(contract.QUEUE_WAIT) > out.rfind(contract.QUEUE_TURN) else "running"), ""


ENGINE_LINE = re.compile(r"^\[(queue|cad|faces|setup|mesh|fea|results|viz)\](?: \[(\w+))?", re.M)


def worker_answered(pd, out_file):
    """The one proof that a run's worker is alive and past the queue, read from the run itself, never from a clock: the worker's own
    state write (jobs.py writes .mcp/progress.json when it leaves the queue; every launch clears the last run's file first, so a file is
    this run's), or any line the engine printed to out_file. A run with neither is "Starting". It ends the moment the worker writes progress,
    for every run kind: a console full / coarse / mesh run, an AI job, a topology chain, and a frame job (which has no queue and prints no line)."""
    return (pd / ".mcp" / "progress.json").is_file() or bool(ENGINE_LINE.search(tail_text(out_file)))


def run_phase(pd):
    """starting | queued | running while the part has a run in flight (a console solve or mesh build, or an AI job), else None. The one
    place that tells the three apart: the status the API serves (queue_state), the parts list (phase) and job_status read it."""
    s = solve_state(pd)
    if isinstance(s, dict) and s.get("state") == "running":
        return "queued" if s.get("queued") else "starting" if s.get("starting") else "running"
    mj = mcp_job(pd)
    if not mj or mj[0] not in ("queued", "running"): return None
    return "queued" if mj[0] == "queued" else "running" if worker_answered(pd, pd / ".mcp" / "engine.out") else "starting"


def queue_of(pd):
    """The engine-queue state of the part's MCP job, as one structured field for the API and job_status: "queued" while it
    waits behind another part's run, "stopped-in-queue" when it was stopped before it got the queue, "started" once it has the queue
    (or never had to wait). None when no job was submitted. Reads the same "[queue] waiting" / "[queue] our turn" lines as mcp_job."""
    mj = mcp_job(pd)
    if not mj: return None
    if mj[0] == "queued": return "queued"
    if mj[0] == "running" and not worker_answered(pd, pd / ".mcp" / "engine.out"): return "starting"  # submitted, the worker has not answered yet
    out = tail_text(pd / ".mcp" / "engine.out")
    if mj[0] == "stopped" and out.rfind(contract.QUEUE_WAIT) > out.rfind(contract.QUEUE_TURN): return "stopped-in-queue"
    return "started"


def setup_refused(pd):
    """The last MCP run was refused before solving (exit 5): setup.json holds the refused setup, not the one the
    results shown came from. rc is cleared when a new run starts, so this is the last run only."""
    try: return int((pd / ".mcp" / "rc").read_text().strip()) == 5
    except (OSError, ValueError): return False


def gate_of(pd, st):
    """The part's gate: the agent's set_status, else "analysis" once an agent job exists (a submit without set_status is
    the Analysis step, not Brief). One rule for the console's Loop steps and list_parts."""
    return st.get("gate") or ("analysis" if mcp_job(pd) else None)


def job_status(pd, st):
    """The status the API serves, with the MCP job's queue_state (queue_of) when a job was submitted."""
    s = job_status_body(pd, st)
    return {**s, "queue_state": q} if isinstance(s, dict) and (q := queue_of(pd)) else s


def job_status_body(pd, st):
    """The status the API serves. The job decides the state while it is queued, running or has just finished: the agent's
    set_status can lag it (a submit does not set one), so the header, loop step, Results, report and parts list agree
    with the job. A part waiting on the user stays waiting; the gate is kept.
    A console solve that has ended wins over a status still running."""
    if not isinstance(st, dict):
        return st
    mj = mcp_job(pd)
    if mj and not st.get("gate"):
        st = {**st, "gate": gate_of(pd, st)}
    if mj and st.get("state") != "waiting":
        state, at = mj
        if state in ("queued", "running"):
            # when the agent's job started, so Solution Information says since when it has waited or run
            js = (rj(pd / ".mcp" / "job.json") or {}).get("started")
            try: jat = datetime.fromtimestamp(js).astimezone().isoformat(timespec="seconds") if isinstance(js, (int, float)) else None
            except (OSError, ValueError, OverflowError): jat = None  # a time Windows cannot localise (tests write started 1)
            return {**st, "state": state, **({"job_started": jat} if jat else {}), **({"queue": queue_info()} if state == "queued" else {})}
        # a run that gave no result with the earlier one kept (kept-prev) is failed, as list_parts and the part header say, even when the agent's
        # status says done at the gate; a newer agent status ("running" at a later gate) still wins below
        # the agent marking the part done (gate done) AFTER that failed run is the agent accepting the kept result: Done wins then
        if state == "failed" and st.get("state") == "done" and (pd / ".mcp" / "kept-prev").exists() and not (st.get("gate") == "done" and iso_gt(st.get("updated"), at)):
            return {**st, "state": "failed", **({"cause": c} if (c := mcp_fail_note(pd)) else {})}
        # an ended job wins only over a status set before it ended: set_status after the job (e.g. report) is the agent at work
        if not iso_gt(st.get("updated"), at):  # in the same second too: a job stopped right after its submit
            return {**st, "state": state, "updated": at, **({"cause": "The job was stopped before it finished (Stop job or cancel_job)."} if state == "stopped" else {}),
                    **({"cause": c} if state == "failed" and (c := mcp_fail_note(pd)) else {}),  # the Solve error box names the cause, not the agent's last status
                    # the run is done but the agent, which was at work, has not moved the part on yet: the console says Agent working at this gate, not "Done at X"
                    **({"agent": True} if state == "done" and st.get("state") == "running" else {})}
    s = solve_state(pd)
    # a run of the page that gave no result decides as the AI's own job does: the parts list, job_status and the part's status say one state. solve_state() leaves out one that a later run replaced
    if isinstance(s, dict) and s.get("state") in ("failed", "stopped") and st.get("state") in ("done", "failed", "stopped") and s.get("end") and not iso_gt(st.get("updated"), s["end"]) and not (mj and iso_gt(mj[1], s["end"])):
        return {**st, "state": s["state"], "updated": s["end"], "cause": s.get("msg") or ""}
    if st.get("state") != "running":
        return st
    if not isinstance(s, dict) or s.get("state") not in ("done", "failed"):
        # "running" from set_status / get_answers is the agent working: no solver job is queued or running unless one says so,
        # so the console reads "Agent working" and offers no Stop job for a job that does not exist
        if isinstance(s, dict) and s.get("queued"): return {**st, "state": "queued", "queue": queue_info()}  # a console solve waiting for the engine
        return st if (isinstance(s, dict) and s.get("state") == "running") or (mj and mj[0] in ("queued", "running")) else {**st, "agent": True}
    at = s.get("end") or s.get("at") or ""
    if not at or not iso_gt(at, st.get("updated")):
        return {**st, "agent": True}
    return {**st, "state": s["state"], "updated": at, **({"agent": True} if s["state"] == "done" else {})}


def title_of(pid, brief):
    """The name a person reads: the brief's, and for a part named by its id only ("frame-truss") the words of that id: "Frame truss"."""
    t = str((brief or {}).get("title") or "").strip() or pid
    return re.sub(r"[-_]+", " ", t)[:1].upper() + re.sub(r"[-_]+", " ", t)[1:] if re.fullmatch(r"[a-z0-9]+([-_][a-z0-9]+)*", t) and (t == pid or re.search("[-_]", t)) else t


def summary(pd):
    st = job_status(pd, rj(pd / "status.json", {}) or {})
    brief = rj(pd / "brief.json", {}) or {}
    row = {"part": pd.name, "title": title_of(pd.name, brief), "pic": thumb.stamp(pd, is_frame(pd)), "gate": st.get("gate", "brief"),
            "state": st.get("state", "new"), "agent": bool(st.get("agent")), "open_questions": open_count(pd), "change_gate": change_gate(pd, st),
            "updated": st.get("updated") or brief.get("created", ""),
            "archived": (pd / ".console" / "archived").exists(), "needs_rerun": consistency(own_results(pd)) is not None,
            # the console's re-run request is a pending Note: home says "Re-run requested" until the AI answers it
            "rerun_requested": any(n.get("status") == "pending" and str(n.get("text", "")).startswith("Re-run request from the console:") for n in notes_with_status(pd)),
            "phase": run_phase(pd),  # starting | queued | running | None: the one function every count and filter of parts by run state reads
            "by": brief.get("by", ""),  # "user" = New part form, "mcp" = the user's AI
            "sample": bool(brief.get("sample")),  # a seeded example, not the user's own work
            "kept_prev": (pd / ".mcp" / "kept-prev").exists() and own_results(pd) is not None,
            "stale": own_results(pd) is not None and not events.current(THIS, pd),  # the shape or the setup changed after the result: Studio's list says so instead of its verdict
            "changed": (f.stat().st_mtime if (f := pd / events.LOG).is_file() else None),  # the last change of the shape or the setup, in seconds
            "by_hand": bool(_judged(shown_results(pd) or {})),  # a hand calculation judged the result, so Pass has a reason also without a limit
            "main": main_number(shown_results(pd) or {}, rj(pd / "setup.json")),  # the one number of a result with no factor
            **verdict_summary(pd), **solve_summary(pd, st, brief)}
    # a console solve that is queued or running with no gate set is the Analysis step (gate_of's rule for an agent job), not Requirements
    if row["state"] in ("queued", "running") and row.get("solving", row["state"] == "queued") and not gate_of(pd, st):
        row["gate"] = "analysis"
    # solved by hand: no agent ever set a gate, so there is no step it stopped at. The finished part sits at Done, not at the Brief default
    if row["state"] == "done" and not gate_of(pd, st):
        row["gate"] = "done"
    if row["state"] == "failed" and cut_short(pd, agent_failed_run(pd, solve_state(pd))): row["interrupted"] = True
    if any((pd / f).is_file() and not isinstance(rj(pd / f), dict) for f in ("setup.json", "cad/params.json")): row["damaged"] = True  # events._bad, through read_memo
    return {**row, **detail_fields(pd, row["state"])}


def detail_fields(pd, state):
    """What the parts list reads from a part's detail and log, so /api/parts answers the whole list in one request:
    the answer and re-run times (ans_ats), a failed run's solve message and start (solve_msg, run_at), and a done run's
    model and safety factor (no_model, no_sf). Same rules as the part page and the list's old per-part reads."""
    out = {"ans_ats": [q["answer"]["at"] for q in get_questions(pd) if isinstance(q.get("answer"), dict) and q["answer"].get("at")]
           + [n["at"] for n in notes_with_status(pd) if n.get("status") == "pending" and n.get("at")]}
    if state == "failed":
        s = agent_failed_run(pd, solve_state(pd))   # the agent's newer failed run (a node-limit refusal) is the row's failure, as on the part page
        at = ""
        for l in read_log(pd, 0)["lines"]:
            if not isinstance(l, dict):
                continue
            m = str(l.get("msg") or "")
            if re.match(r"(solve|mesh build) started", m, re.I) or (l.get("step") == "setup" and re.match(r"read ", m, re.I)):
                at = l.get("t") or at  # the newest run start in the feed: the run that failed
        out.update(solve_msg=str(s.get("msg") or "") if isinstance(s, dict) else "", solve_code=(s or {}).get("code") if isinstance(s, dict) else None, solve_limit=(s or {}).get("limit") if isinstance(s, dict) else None, run_at=at)
    if state == "done":
        R = shown_results(pd)
        R = R if isinstance(R, dict) else {}
        sf = R.get("sf") if isinstance(R.get("sf"), dict) else {}
        has_model = bool(rj(pd / "cad" / "props.json") or rj(pd / "cad" / "faces.json") or is_frame(pd) or R.get("analysis") == "frame")
        # sfMissing: a static run with no safety factor, no fatigue and no checks is unverified
        no_sf = R.get("analysis") == "static" and not isinstance(sf.get("value"), (int, float)) and not R.get("fatigue") and not _judged(R)
        out.update(no_model=not has_model, no_sf=bool(no_sf))
    return out


def _judged(R):
    """The analytical checks of a result that were compared (pass null = the setup changed since the hand calc: shown, never judged; fea-model.js judgedChecks),
    its bolts and welds (joints.py), its other bodies (assembly.py), its limits on plastic strain and temperature, and the frequencies it stays away from."""
    return [c for c in [*(R.get("checks") or []), *(x for k in ("bolts", "welds", "seats", "grips") for x in (R.get("joints") or {}).get(k) or []), *(R.get("parts") or {}).values(), R.get("plastic") or {}, R.get("temperature") or {}, R.get("keep_away") or {}] if c.get("pass") is not None]


def main_number(R, setup):
    """The number the parts list shows for a result with no safety or buckling factor: {what, kind, value}. The first frequency,
    else the highest temperature, stress or plastic strain, else the movement at a probe. None: nothing to show, or its numbers mean nothing."""
    F = (R.get("levels") or {}).get("fine") or {}; P = F.get("probes") or {}; ok = contract._num
    if flags.void(F) or (isinstance(R.get("sf"), dict) and ok(R["sf"].get("value"))) or R.get("analysis") == "buckle": return None
    f = P.get(f"f{len(F.get('rigid_modes') or []) + 1}")
    if R.get("analysis") in ("modal", "random"): return {"what": "First frequency", "kind": "freq", "value": f} if ok(f) and f > 0.1 else None  # about 0 Hz: the part moves freely, no vibration
    if ok((F.get("temperature") or {}).get("value")): return {"what": "Highest temperature", "kind": "temp", "value": F["temperature"]["value"]}
    specs = (setup if isinstance(setup, dict) else {}).get("probes"); specs = specs if isinstance(specs, dict) else {}
    of = lambda field, comp, how: [(k, abs(P[k])) for k, s in specs.items() if isinstance(s, dict) and s.get("field") == field and (comp is None or s.get("comp") == comp) and (how is None or s.get("reduce") == how) and ok(P.get(k))]
    stress = [v for _, v in of("S", "mises", "max")] or [p["stress_max_MPa"] for p in (F.get("parts") or {}).values() if isinstance(p, dict) and ok(p.get("stress_max_MPa"))]
    if stress: return {"what": "Highest stress", "kind": "stress", "value": max(stress)}
    if strain := of("PE", "peeq", "max"): return {"what": "Highest plastic strain", "kind": "strain", "value": max(v for _, v in strain)}
    if move := of("U", None, None): return (lambda m: {"what": f"Movement at {m[0]}", "kind": "len", "value": m[1]})(max(move, key=lambda m: m[1]))
    return None


def verdict_summary(pd):
    """The last verdict for the parts list: SF / required and pass, so a design below its SF reads apart from a solve error."""
    R, d = shown_results(pd) or {}, dfm_of(pd)
    sf, near = R.get("sf"), {"near": x} if (x := next(iter(contract.limits_of(R)), None)) else {}  # near: the factor closest to its limit, of the part, its bolts or anything else
    # a failed DFM check (the rebuilt part breaks a manufacturing Hard Rule) is a failed verdict too, apart from the SF
    dv = {"dfm_pass": False, "dfm_n": len(d.get("violations") or []), "dfm_why": dfm_why(d)} if isinstance(d, dict) and d.get("pass") is False else {}
    if dv and (dn := dfm_dir_note(R, d)): dv["dfm_note"] = dn  # checked for another build direction than the result's
    if bad := flags.void(((R.get("levels") or {}).get("fine"))): return {**dv, "res_pass": False, "res_why": result_fail_why(R), "void": flags.words(bad)}  # its numbers mean nothing: none is named
    # the other margins the result carries: fatigue n, the FDM layer check and a frame's buckling factor, so every surface can name the lowest
    fa = R.get("fatigue") or {}
    if isinstance(fa.get("n_min"), (int, float)): dv.update(fat_n=fa["n_min"], fat_req=fa.get("required"), fat_pass=fa.get("pass"))
    fd = R.get("fdm") or {}
    if isinstance(fd.get("n_min"), (int, float)): dv.update(layer_n=fd["n_min"], layer_req=fd.get("required"), layer_pass=fd.get("pass"))
    # the engine's overall FAIL (exit 1) is a failed verdict even with no SF behind it: an unconverged mesh, a failed check, a flagged level;
    # a FAIL that only a margin named above explains (the layer check) adds no vague "engine FAIL"
    # a failing SF does not hide the other failing items (an unconverged mesh): the line names every one
    if contract.fails(R):
        why, sf_fail = result_fail_why(R), isinstance(sf, dict) and sf.get("pass") is False
        if why != "engine FAIL" or (not sf_fail and dv.get("layer_pass") is not False): dv.update(res_pass=False, res_why=why)
    # the buckling judgement: a frame's or a buckle run's buckling dict is judged against criteria.buckle_required; one clause for both
    bk = R.get("buckling") if R.get("analysis") in ("frame", "buckle") and isinstance(R.get("buckling"), dict) else {}
    bv = [x["value"] for x in (bk.get("global"), bk.get("member")) if isinstance(x, dict) and isinstance(x.get("value"), (int, float))]
    if bv: dv["buckle"] = min(bv)
    if bv or bk.get("required") is not None: dv.update(buckle_req=bk.get("required"), buckle_pass=bk.get("pass"))
    lb_ = ((R.get("levels") or {}).get("fine") or {}).get("buckle") if R.get("analysis") == "buckle" else None  # the governing buckling factor is the lowest positive one, with its mode (engine lowest_buckle)
    if isinstance(lb_, dict) and isinstance(lb_.get("factor"), (int, float)): dv.update(buckle=lb_["factor"], buckle_mode=lb_.get("mode"))
    if "buckle_mode" in dv and any(p_.get("code") == "mode_local" and p_.get("mode") in (None, dv["buckle_mode"]) for p_ in ((R.get("levels") or {}).get("fine") or {}).get("plausibility") or []):
        dv["buckle_local"] = True  # the governing mode is local (engine mode_local), as the console header says
    if unproven(R):  # its numbers still move with the mesh: neither pass nor fail, whatever the engine wrote beside them. "Not proven yet" only while nothing else fails (contract.fails)
        dv.update({k: None for k in ("fat_pass", "layer_pass", "buckle_pass") if k in dv}, **({"unproven": True, "unproven_stop": stop_of(R)} if contract.not_proven(R, d) else {"estimate": True}), **({"open_why": contract.open_why(R)} if contract.unbalanced(R) else {}))  # unproven_stop: why the engine's own refinement ended, which picks the first line (status.js notProven)
    elif contract.not_proven(R, d): dv.update(unproven=True, unproven_stop=stop_of(R), open_why=contract.open_why(R))  # contract.near_limit: the other numbers keep their verdict
    if not isinstance(sf, dict) or not isinstance(sf.get("value"), (int, float)):
        if R.get("pass") is True and not dv:  # a passing run with no SF (modal, buckling) still has a result line: its first mode
            fl_ = (R.get("levels") or {}).get("fine") or {}; p_ = fl_.get("probes") or {}; k_ = f"f{len(fl_.get('rigid_modes') or []) + 1}"  # the rigid-body modes of a part with no support come first and are no vibration
            first = f"{k_} {p_[k_]:.5g} Hz" if isinstance(p_.get(k_), (int, float)) else ""
            dv.update(res_pass=True, res_why=", ".join(x for x in (first, "mesh not checked" if R.get("mesh_checked") is False else "converged" if R.get("converged") else "") if x))
        if sf_missing(R): dv["sf_missing"] = True
        if contract.unlimited(R): dv["unjudged"] = contract.unjudged(R)  # list_parts and START_HERE read these words, not PASS
        return {**dv, **near}
    if R.get("wide_margin"): dv.update(unsettled=R["wide_margin"].get("words"), **({} if R["wide_margin"].get("pass") else {"too_weak": True}))  # a verdict all the same; the number shown is marked as not settled
    if R.get("mesh_note") and R.get("pass") is not False: dv["mesh_note"] = R["mesh_note"]  # a PASS with no convergence probes says so (engine sets mesh_note: one rule)
    return {"sf": sf["value"], "sf_req": sf.get("required"), "sf_pass": None if unproven(R) and "sf" not in contract.fails(R) else sf.get("pass"), **near, **dv}


def dfm_of(pd):
    """dfm.json, the manufacturing check, while it is about the part as it is: None once the shape, the process chosen for it or how it is printed changed after it."""
    d = rj(pd / "dfm.json")
    return d if isinstance(d, dict) and geom_newer(pd, ref=pd / "dfm.json") is not True and d.get("process") in (None, referrals.process_of(pd)) and _printed_so(pd, d) else None


def same_way(a, b):
    """Whether two directions are one and the same; None when one of them is no direction."""
    try:
        na, nb = (sum(float(x) ** 2 for x in v) ** 0.5 for v in (a, b))
        return sum(float(x) * float(y) for x, y in zip(a, b)) / (na * nb) > 0.9999
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def print_of(pd):
    """How the part is printed: the direction the layers stack in, who said so (dfm.DIR_FROM), whether supports are allowed. "other": the setup's own direction where an AI left two different ones."""
    import dfm
    b, S = rj(pd / "brief.json"), rj(pd / "setup.json"); D = dfm.build_dirs(b if isinstance(b, dict) else {}, S); k = referrals.process_of(pd)
    return {"build_dir": D[0][0], "source": D[0][1], "supports": bool(((b or {}).get("dfm") or {}).get("supports")), "z_factor": dfm.TABLE.get(k, {}).get("z_strength_factor"), **({"other": D[1][0]} if len(D) > 1 and same_way(D[0][0], D[1][0]) is False else {})}


def _printed_so(pd, d):
    L = d.get("limits") or {}
    if not str(d.get("process")).startswith("am_") or not L.get("build_dir"): return True
    P = print_of(pd); return same_way(L["build_dir"], P["build_dir"]) is not False and bool(L.get("supports")) == P["supports"]


def dfm_dir_note(R, d):
    """When the DFM check (dfm.json) used another print direction than the result's FDM layer check, words that say so:
    the two numbers then belong to different builds. "" when they agree or either has no direction."""
    a = ((R or {}).get("fdm") or {}).get("build_dir")
    b = ((d or {}).get("limits") or {}).get("build_dir") if isinstance(d, dict) else None
    if same_way(a, b) is not False: return ""
    g = lambda v: "[" + ", ".join(f"{float(x):g}" for x in v) + "]"
    return f"current DFM check for build direction {g(b)}; the result was solved for {g(a)}"


WARN_ONLY = contract.WARN_ONLY


def sf_missing(R):
    """A static result that judged nothing (no SF, fatigue, layer or analytical check) and so reads contract.unjudged's words, never PASS (fea-model.js sfMissing)."""
    R = R or {}
    if isinstance(R.get("sf_missing"), bool): return R["sf_missing"]  # the engine's own answer; the rule below is for results from before it was always written
    return (R.get("pass") is True and (R.get("analysis") or "static") == "static" and not isinstance((R.get("sf") or {}).get("value"), (int, float))
            and not any(R.get(k) for k in ("fatigue", "fdm", "plastic", "temperature")) and not any(p.get("pass") for p in (R.get("parts") or {}).values() if isinstance(p, dict)) and not _judged(R))


dfm_why = contract.dfm_why


def report_md(pd, R=None):
    """report.md as every surface gives it (MCP job_results, the deliverable zip): the engine wrote its 'Overall' from the FEA alone,
    so a failed DFM check (check_dfm, often run after the solve), a mesh that has not settled or a result that judged nothing rewrites that
    verdict, as report.html does. '' when there is no report."""
    t = read_file(pd / "report.md", "replace") or ""
    R = R if R is not None else (shown_results(pd) or {})
    d = dfm_of(pd); why = dfm_why(d); say = lambda w: re.sub(r"Overall: \*\*(?:PASS|FAIL|CHECKED|SF NOT COMPUTED|NOT JUDGED|NOT PROVEN)\*\*(?: \([^)]*\))?", lambda m: f"Overall: {w}", t, count=1)
    if R.get("pass") and contract.fails(R): return say(f"**FAIL** ({', '.join(x for x in (why, result_fail_why(R)) if x)})")
    if R.get("pass") and why: return say(f"**FAIL** ({why}; the FEA itself passed)")
    if contract.not_proven(R, d): return say(f"**NOT PROVEN** ({contract.open_why(R)})")
    if R.get("pass") is False and (why or unproven(R)): return say(f"**FAIL** ({', '.join(x for x in (why, result_fail_why(R)) if x and x != 'engine FAIL') or 'the FEA failed'}{'; the stress is an estimate, ' + contract.open_why(R) if unproven(R) else '; the FEA failed too' if result_fail_why(R) == 'engine FAIL' else ''})")
    if not why and contract.unlimited(R): return say("**%s** (%s)" % contract.unjudged(R))
    return t


def result_fail_why(R):
    """Short words for why an engine result failed (contract.fails), apart from the SF: 'check failed', 'flagged: buckle_rigid'. '' when only its mesh has not settled."""
    fine, ids = (R.get("levels") or {}).get("fine") or {}, contract.fails(R)
    if not ids and contract.open_why(R): return ""
    flags = sorted({f.get("code") for f in fine.get("plausibility") or [] if f.get("code") not in WARN_ONLY and not (f.get("code") == "buckle" and unproven(R))})
    B = [c for c in R.get("checks") or [] if c.get("pass") is False]
    w = [x for k, x in (("checks", "moves too far" if B and all("max" in c and c.get("field") == "U" for c in B) else "check failed"), ("fatigue", "fatigue"), ("buckling", "buckling"), ("temperature", "temperature over its limit"), ("plastic", "plastic strain over its limit")) if k in ids] + (contract.too_near(R) if "away" in ids else []) \
        + [f'{k} "{x["name"]}"' for k in ("bolts", "welds", "seats", "grips") for x in (R.get("joints") or {}).get(k) or [] if x.get("pass") is False] + [f"body {contract.body_title(n, R['parts'][n])} safety factor {under(sf, need)} of {need:g}" if contract._num(sf) and contract._num(need) else f"body {contract.body_title(n, R['parts'][n])}" for n, (sf, need) in contract.low_bodies(R).items() if "bodies" in ids] + (["flagged: " + ", ".join(flags)] if flags else [])
    return ", ".join(w) or "engine FAIL"


def verdict_line(pd):
    """One line for the last verdict with every margin it rests on: 'NOT PROVEN (SF 5.7525 of 1.3, mesh not converged, fatigue n 2.501 of 1.2)'.
    list_parts and the zip's START_HERE.txt both use it, so they never disagree."""
    v = verdict_summary(pd)
    if not v: return ""
    if set(v) <= {"dfm_pass", "dfm_n", "dfm_why", "dfm_note"}:  # only a DFM check so far: it reads as a DFM check, not as a failed run result
        return f"no FEA result yet (DFM check FAIL: {v['dfm_why']}{', ' + v['dfm_note'] if v.get('dfm_note') else ''})"
    f = lambda x, need=None: contract.shown(x, need) if contract._num(x) else str(x)  # the digits of the page
    ok = lambda b: "pass" if b else "FAIL" if b is False else ""
    w = [f"SF {f(v['sf'], v.get('sf_req'))} of {v.get('sf_req')} {ok(v.get('sf_pass'))}".rstrip()] if "sf" in v else []
    if not v.get("unjudged") and ((x := v.get("near") or {}).get("of") or x.get("kind") in ("bolts", "welds", "seats", "grips")): w.insert(0, f"{x['name']} {f(x['sf'], x['need'])}" + (f" of {x['need']:g}" if x["need"] else ""))  # closer to its limit than the main part: it leads
    if "buckle" in v: w.append(f"buckling factor {f(v['buckle'], v.get('buckle_req'))}" + (f" (mode {v['buckle_mode']}{', local mode, likely a mesh artefact' if v.get('buckle_local') else ''})" if v.get("buckle_mode") else "") + (f" of {v['buckle_req']} {ok(v.get('buckle_pass'))}".rstrip() if v.get("buckle_req") is not None else ""))  # no "of None" when nothing is required
    if v.get("mesh_note"): w.append(v["mesh_note"])
    if v.get("unsettled"): w.append("mesh not settled, " + ("too weak" if v.get("too_weak") else "safe") + " by a wide margin")
    if v.get("unproven") or v.get("estimate"): w.append(v.get("open_why") or "mesh not converged")
    if v.get("res_pass") is False: w.append(v.get("res_why") or "engine FAIL")  # a flagged run, a check
    elif v.get("res_pass") and v.get("res_why"): w.append(v["res_why"])  # a modal or buckling PASS: its first mode
    if "fat_n" in v: w.append(f"fatigue n {f(v['fat_n'], v.get('fat_req'))} of {v.get('fat_req')} {ok(v.get('fat_pass'))}".rstrip())
    if "layer_n" in v: w.append(f"layer n {f(v['layer_n'], v.get('layer_req'))} of {v.get('layer_req')} {ok(v.get('layer_pass'))}".rstrip())
    if v.get("dfm_pass") is False: w.append(v["dfm_why"] + (f" ({v['dfm_note']})" if v.get("dfm_note") else ""))
    bad = v.get("sf_pass") is False or v.get("dfm_pass") is False or v.get("res_pass") is False or v.get("buckle_pass") is False or v.get("fat_pass") is False or v.get("layer_pass") is False
    if v.get("unjudged") and not bad and not v.get("unproven"): w.insert(0, v["unjudged"][1])
    return ("FAIL" if bad else "NOT PROVEN" if v.get("unproven") else v["unjudged"][0] if v.get("unjudged") else "PASS") + (f" ({', '.join(dict.fromkeys(w))})" if w else "")


def solve_summary(pd, st, brief):
    """A console solve shows on the parts list: Running while it runs, and Updated moves to its start or end time."""
    s = solve_state(pd)
    if not isinstance(s, dict):
        return {}
    upd = st.get("updated") or brief.get("created", "")
    if s.get("state") == "running":
        # estimate_s: the same figure as the part page's solve timer (solve_with_estimate), so the home row and the page agree
        if s.get("queued"):  # waiting for another part's run (the engine lock): the row says Queued, as job_status does
            return {"state": "queued", "updated": s.get("at") or upd}
        est = solve_estimate(s)
        return {"state": "running", "solving": s.get("mode") or "full", "updated": s.get("at") or upd, **({"estimate_s": est} if est else {})}
    end = s.get("end") or ""
    fresh = bool(end) and str(end) > str(upd)
    out = {"updated": end} if fresh else {}
    # a console solve on a part the agent hasn't started still moves its row off "Not started";
    # a failed solve newer than the saved state reads as a solve error, never as the saved "done" (the part page's rule too)
    if s.get("state") in ("done", "failed", "stopped") and (st.get("state", "new") == "new" or (s["state"] == "failed" and fresh)):
        out["state"] = s["state"]
        # the agent's own step stays known, so a no-solver attempt on a part waiting for its AI still reads Paused
        out["agent_state"] = st.get("state", "new")
    return out


def notes_with_status(pd):
    """Notes plus the agent's verdict from notes/status.json ({"n-003": {"status": "applied|rejected", "reply": "..."}}); default pending."""
    st = rj(pd / "notes/status.json", {})
    st = st if isinstance(st, dict) else {}
    out = []
    for f in sorted((pd / "notes").glob("n-*.json")):
        n = rj(f)
        if not n:
            continue
        s = st.get(n.get("id")) if isinstance(st.get(n.get("id")), dict) else {}
        n["status"] = s.get("status") if s.get("status") in ("applied", "rejected", "withdrawn") else "pending"
        if s.get("reply"):
            n["reply"] = str(s["reply"])[:2000]
        if s.get("at"):
            n["replied_at"] = s["at"]  # when the agent applied or rejected it (the Note's own "at" is when it was written)
        out.append(n)
    return out


def solve_tol(pd):
    """The setup's coarse-to-fine convergence limit in % (engine.py default 2)."""
    su = rj(pd / "setup.json")
    cv = su.get("convergence") if isinstance(su, dict) else None
    t = cv.get("tol_pct", 2) if isinstance(cv, dict) else 2
    return t if isinstance(t, (int, float)) and not isinstance(t, bool) and t > 0 else 2


NOT_PROVEN_BY = {None: "Not proven yet: refine the mesh", "pass_cap": "Not proven yet: refine the mesh", "node_limit": "Not proven yet: node limit reached",
                 "singular": "Not proven yet: the peak keeps growing as the mesh gets finer", "stalled": "Not proven yet: result still changing", "edge_width": "Not proven yet: the result depends on how much is left out at the contact edge", "edge_pressure": "Not proven yet: the pressure at the contact edge is too close to the limit", "edge_open": "Not proven yet: the highest stress sits on a sharp contact edge", "time_limit": "Not proven yet: time limit reached",
                 "balance": "Not proven yet: the forces do not balance", **{k: f"Not proven yet: {w}" for k, (_, w) in contract.OPEN_WHY.items()}}  # the same strings as console/static/status.js notProven(stop)


unproven = contract.unproven  # the one rule: every surface asks it


def stop_of(R):
    """What picks the first line of a result that is no verdict: "balance", "strain", "modes", else why the engine's own refinement ended. status.js stopOf is the same."""
    return "balance" if contract.unbalanced(R) else contract.near_stop(R) if contract.near_stop(R) and not unproven(R) else (R.get("mesh_passes") or {}).get("stop")


def not_proven(R, dfm=None):
    """First line of a result that is no verdict (stop_of picks the words), then the sentence about the forces or the engine's own stop_reason; '' when proven or unknown, and when something fails (contract.fails)."""
    if not contract.not_proven(R, dfm): return ""
    mp = R.get("mesh_passes") if isinstance(R.get("mesh_passes"), dict) else {}
    line = NOT_PROVEN_BY.get(stop_of(R), NOT_PROVEN_BY[None])
    if w := contract.unbalanced(R) or not unproven(R) and contract.near_limit(R): return f"{line}\n{w}"
    return line + (f"\n{mp['stop_reason']}" if isinstance(mp.get("stop_reason"), str) and mp["stop_reason"] else "")


def mesh_passes_line(R):
    """One plain line for the engine's own refinement: passes run and the element size of each, or '' when the run did one pass."""
    mp = (R or {}).get("mesh_passes") if isinstance((R or {}).get("mesh_passes"), dict) else {}
    ps = [q for q in mp.get("passes") or [] if isinstance(q, dict) and isinstance(q.get("fine_mm"), (int, float))]
    if len(ps) < 2: return ""
    line = f"Mesh refined by the engine: {len(ps)} passes, element size " + ", then ".join(f"{q['local_mm']:.3g} mm where the stress is highest" if q.get("local_mm") else f"{q['fine_mm']:.3g} mm" for q in ps) + (" (proven)" if mp.get("proven") else "")
    own = mp.get("start_size_mm")
    return line + (f"; the finer mesh of each pass, below your element size of {own:.3g} mm" if isinstance(own, (int, float)) and ps[0]["fine_mm"] < own else "")


def check_fail_msg(R, tol_pct=2, dfm=None):
    """'Solved, but a check failed: ...' naming every check a finished result failed: a safety factor below the required one, fatigue, print layers, analytical checks, plausibility
    flags, make rules (dfm.json); 'Solved, not proven: ...' when nothing fails and only the mesh did not converge (with its coarse-to-fine change against tol_pct). '' for a pass."""
    if not isinstance(R, dict) or R.get("pass") is not False and not contract.fails(R): return ""
    sf, w, ids, np_ = R.get("sf") or {}, [], contract.fails(R, dfm), not_proven(R, dfm)
    if "make" in ids: w.append(dfm_why(dfm))
    if "sf" in ids and contract._num(sf.get("value")): w.append(f"safety factor {under(sf['value'], sf.get('required'))} is below the required {sf.get('required')}")
    if off := contract.unbalanced(R): np_ = np_.split("\n")[0]; w.append(f"forces do not balance: {off.rstrip('.')}")
    if (near := contract.near_limit(R)) and not unproven(R): np_ = np_.split("\n")[0]; w.append(near.rstrip("."))
    if "mesh" in contract.open_why(R):
        ch = {k: v for k, v in (R.get("change_pct") or {}).items() if isinstance(v, (int, float)) and math.isfinite(v)}
        k = "verdict" if "verdict" in ch else max(ch, key=lambda x: abs(ch[x])) if ch else None
        w.append("mesh not converged" + (f" ({'verdict stress' if k == 'verdict' else k.replace('_', ' ')} {ch[k]:+.2f}% from coarse to fine, over the {tol_pct:g}% limit)" if k and abs(ch[k]) >= tol_pct else ""))
    for key, nm in (("fatigue", "fatigue"), ("fdm", "print-layer")):
        x = R.get(key) or {}
        if key in ids: w.append(f"{nm} safety factor {under(x['n_min'], x.get('required'))} is below the required {x.get('required')}" if contract._num(x.get("n_min")) else f"{nm} check failed")
    w += [x for x in result_fail_why(R).split(", ") if x not in ("", "fatigue", "engine FAIL")]
    return (np_.replace("\n", ". ") + ". Solved, not proven: " if np_ else "Solved, but a check failed: ") + ("; ".join(w) or "the engine judged the result FAIL") + (f". {wm['words']}" if (wm := R.get("wide_margin") or {}).get("pass") is False and wm.get("words") else "")  # the number is not exact, the verdict is


# A mesh-only build ("Build mesh") has its own record, .console/meshrun.json: written by start_solve and its watcher and stop_solve, read by
# mesh_run_state, cleared by the next solve. It never touches solve.json, so no mesh outcome (built, failed, stopped) changes what the page says about the last solve.
def run_file(pd, mode):
    return pd / ".console" / ("meshrun.json" if mode == "mesh" else "solve.json")


def live_run(pd):
    """The run that is going on this part, whoever started it: ("page", its record file, the record) for one of the page (a mesh build too), ("mcp", job.json, the job) for one of
    the AI, or None. A record alone proves nothing: the run's process or the app that watches it must be there (oskit.alive), so every surface, in every process, says the same."""
    for f in (run_file(pd, "mesh"), run_file(pd, "full")):
        s = rj(f)
        if isinstance(s, dict) and s.get("state") == "running" and (_alive(SOLVES, pd.name) or SOLVE_WATCH.get(pd.name, threading.Thread()).is_alive() or oskit.alive(s.get("run"))
                                                                    or (oskit.alive(s.get("app")) and s["app"]["pid"] != os.getpid())): return "page", f, s
    f = pd / ".mcp" / "job.json"; j = rj(f)
    if isinstance(j, dict) and not j.get("stopped") and not j.get("lost") and not (pd / ".mcp" / "rc").exists() and (oskit.alive(j) or ("born" not in j and oskit.cmdline_runs(j.get("pid"), "jobs.py", pd))): return "mcp", f, j  # no "born": submitted before an update of the app
    return None


@once
def settle(pd):
    """live_run(), after the record of a run that was cut off (the app, the run or the PC went down) is closed for good, and the last finished result, which stood aside for it,
    is put back. Every read of a run's state goes through here, so no part stays "running" or locked by a run that is not there."""
    def cut():
        page = [(f, s) for f in (run_file(pd, "mesh"), run_file(pd, "full")) if isinstance(s := rj(f), dict) and s.get("state") == "running"]
        j = rj(pd / ".mcp" / "job.json")
        lost = j if isinstance(j, dict) and not j.get("stopped") and not j.get("lost") and not (pd / ".mcp" / "rc").exists() else None
        d = jobs.aside(pd)
        return (page, lost, d) if page or lost or (d and not oskit.alive(rj(d / "run.json"))) else None  # a run started by hand has no record: it answers for the result it set aside
    if (r := live_run(pd)) or not cut(): return r
    try:
        with LOCK, events.locked(pd):  # start_solve and launch() write their record under these, so a run that is just starting is not taken for one that died
            if getattr(_MEMO, "d", None) is not None: _MEMO.d = {}  # a request that remembers its reads looks again: the run may have ended, and said how, since its first look
            if (r := live_run(pd)) or not (c := cut()): return r
            page, lost, _ = c; rc = None
            for f, s in page:
                mesh = f.name == "meshrun.json"
                try: rc = int((pd / ".mcp" / "rc").read_text().strip()) if not mesh and (pd / ".mcp" / "rc").stat().st_mtime >= _ts(s["at"]) else None  # it went on without the app and ended
                except (OSError, ValueError, KeyError, TypeError): rc = None
                end = now() if rc is None else datetime.fromtimestamp((pd / ".mcp" / "rc").stat().st_mtime).astimezone().isoformat(timespec="seconds")
                msg = f"The server restarted during the {'mesh build' if mesh else 'solve'}." if rc is None else check_fail_msg(rj(pd / "results.json"), solve_tol(pd), dfm_of(pd)) if rc == 1 else "" if rc == 0 else f"exit {rc}: {fail_cause(tail_text(pd / '.console' / 'solve.out'))}"
                none = s.get("mode") == "size" and rc == 1  # a search that found nothing, as start_solve writes it
                if none: msg = lightest_msg(pd, rc)
                wj(f, {**{k: v for k, v in s.items() if k not in ("run", "app")}, "state": "done" if rc in (0, 1) and not none else "failed", "end": end, "msg": msg, **({} if rc is None else {"rc": 2 if none else rc})})
                if rc is None: append_log(pd, msg, "console")
            if lost:
                wj(pd / ".mcp" / "job.json", {**lost, "lost": True, "lost_at": now()})
                append_log(pd, "the job stopped without a result (the app or the PC restarted during the run). Submit again.", "mcp"); end_status(pd, "failed")
            rest()  # the result that is put back is drawn by them
            if jobs.close(pd, rc) and lost and jobs.untouched(pd): jobs.restore_solved(pd)
    except OSError as e: log("run state of", pd.name, "not written", repr(e))
    return live_run(pd)


def end_status(pd, state):
    """status.json says "running" from the AI's submit on: the run is over, so it says how it ended."""
    st = rj(pd / "status.json")
    if isinstance(st, dict) and st.get("state") in ("running", "queued"): wj(pd / "status.json", {**st, "state": state, "updated": now()})


def stop_run(pd, by):
    """Stops the part's queued or running run, whoever started it, and puts the last finished result back. by: "console" (the user) or "mcp" (the user's AI).
    The run's own files are only touched once its processes are gone. None when no run is going."""
    with LOCK, events.locked(pd):
        if not (r := settle(pd)): return None
        kind, f, rec = r; who = rec.get("run") if kind == "page" else rec
        if kind == "page":  # before the kill, so its watcher keeps it (also stops a retry between two attempts)
            wj(f, {**{k: v for k, v in rec.items() if k not in ("run", "app")}, "state": "stopped", "stopped_by": by, "end": now(), "msg": "Stopped by you." if by == "console" else f"Stopped by {AI_NAME} (cancel_job)."})
            p = SOLVES.get(pd.name)
            if p and p.poll() is None: oskit.kill_tree(p.pid)
        else: wj(f, {**rec, "stopped": True, "stopped_by": by, "stopped_at": now()}); (pd / ".mcp" / "cancel").write_text(now()); end_status(pd, "stopped")
        if oskit.alive(who) or (kind == "mcp" and oskit.cmdline_runs(who.get("pid"), "jobs.py", pd)): oskit.kill_tree(who["pid"])  # its whole tree: jobs.py, the engine, the mesher and the solver, also while it waits in the queue. A pid given out again is never killed
        kept = restore_prev(pd) if kind == "mcp" else jobs.keep_prev(pd)  # a run of the page leaves the user's setup as they have it
        return {"stopped": True, "kept_previous": kept, "started_by": kind}


def mesh_run_live(pd):
    r = settle(pd)
    return r[2] if r and r[1].name == "meshrun.json" else None


def mesh_run_state(pd):
    """The last mesh-only build that did not succeed ({state failed|stopped, ...}), else None. A built mesh is bundle.mesh; a running one is solve_state's active run."""
    settle(pd); mr = rj(run_file(pd, "mesh"))
    return mr if isinstance(mr, dict) and mr.get("state") in ("failed", "stopped") else None


@once
def solve_state(pd):
    s = mesh_run_live(pd) or rj(pd / ".console" / "solve.json")  # a running mesh build is the active run; ended, it is not the solve's record
    # a failed or stopped console solve that a later finished run (the agent's submit_job) replaced is history, not the part's state
    if isinstance(s, dict) and s.get("state") in ("failed", "stopped") and s.get("end") and (pd / "results.json").is_file() and own_results(pd) is not None:
        try:
            if (pd / "results.json").stat().st_mtime > datetime.fromisoformat(s["end"]).timestamp() + 1:  # "end" has whole seconds, and a search that found nothing puts the result back just before it
                return None
        except (ValueError, OSError):
            pass
    # a finished console solve that a later agent run (submit_job) replaced: the Solve line gives that run's time, not the console solve's
    if isinstance(s, dict) and s.get("state") == "done" and s.get("end") and (pd / "results.json").is_file():
        try:
            if (pd / "results.json").stat().st_mtime > datetime.fromisoformat(s["end"]).timestamp() + 2:
                j, rc = rj(pd / ".mcp" / "job.json") or {}, pd / ".mcp" / "rc"
                t0 = j.get("started") if isinstance(j, dict) else None
                took = round(rc.stat().st_mtime - t0) if isinstance(t0, (int, float)) and rc.is_file() and rc.stat().st_mtime >= t0 else None
                # the Message is the newest run's own (a later run's pass clears the console solve's failed check)
                return {**s, "agent_run": True, "run_took_s": took, "msg": check_fail_msg(rj(pd / "results.json"), solve_tol(pd), dfm_of(pd))}
        except (ValueError, OSError):
            pass
    if isinstance(s, dict) and (why := resolve_blocked(pd, s)):
        return {**s, "blocked": why}
    if isinstance(s, dict) and s.get("state") == "running" and s.get("by") != "agent":
        # engine.py prints "[step] [mesh level] ..." as it goes; the newest known step is the progress shown
        out = tail_text(pd / ".console" / "solve.out")
        if not worker_answered(pd, pd / ".console" / "solve.out"):
            return {**s, "starting": True}  # the run was pressed but the engine has not answered (queued or running) yet: the first state, "Starting"
        if m := ENGINE_LINE.findall(out):
            # waiting for another part's run (the engine lock): queued, not running, as job_status and list_parts say
            q = out.rfind(contract.QUEUE_WAIT) > out.rfind(contract.QUEUE_TURN) and m[-1][0] == "queue"
            # contract.QUEUE_TURN as the last line means the run has left the queue: the step is "start", not "queue"
            return {**s, "step": "start" if m[-1][0] == "queue" and not q else m[-1][0], "level": m[-1][1], **({"queued": True, "queue": queue_info()} if q else {})}
    return s


def resolve_blocked(pd, s):
    """A mesher failure repeats on the same inputs. When the last solve failed in the mesher and the log shows no geometry
    (STEP upload) or mesh-setting change since, a re-solve would only fail again: refuse it. A save of other setup
    fields (loads, supports, criteria) does not change the mesh, so it does not unlock."""
    if s.get("state") != "failed" or "[mesh]" not in (s.get("msg") or "") or (s.get("msg") or "").startswith(ENGINE_BUG):
        return None  # an engine crash is our bug, not the geometry: it never gets the geometry or mesh wording
    reason = s["msg"].split("[mesh]", 1)[1].split("|")[0].strip()
    geo = GEOM_DEFECT.search(reason)  # bad geometry: only a new STEP can fix it, so a mesh-setting change does not unlock
    try:  # log order, not timestamps: everything after the last recorded mesher failure
        changed = False
        for raw in (pd / "log.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                m = json.loads(raw).get("msg", "")
            except (ValueError, AttributeError):
                continue
            if m.startswith("Solver or mesher failed") and "[mesh]" in m:
                changed = False
            elif "STEP uploaded" in m or ("mesh settings changed" in m and not geo):
                changed = True
        if changed:
            return None
    except OSError:
        return None
    if geo:
        face = re.search(r"(?:surface|face) (\d+)", reason)
        if face:
            return (f"Face {face.group(1)} crosses itself. Mesh settings can't fix that. Ask {AI_NAME} to fix face "
                    f"{face.group(1)} in CAD and upload the new STEP (Copy for {AI_NAME}).")
        return "The shape crosses itself. Mesh settings can't fix that. Ask " + AI_NAME + " to fix it in CAD and upload the new STEP (Copy for " + AI_NAME + ")."
    return (f"The mesher failed: {reason}. Change the shape or the mesh settings.")


TIMEOUT_RE = re.compile(r"timed out after \d+(?:\.\d+)? s")
TIMEOUT_MSG = "The 3D model step timed out twice because the PC was busy. Your setup is fine: check again in a moment."
ENGINE_BUG = "Engine error, a bug on our side (not your setup or geometry): "
GEOM_DEFECT = re.compile(r"self[- ]?intersect|crosses itself", re.I)


def under(v, need):
    """A failed factor in words, with as many digits as show that it is below what is needed (1.1989 against 1.2)."""
    return next((t for n in (3, 4, 5, 6) if (t := f"{v:.{n}g}") and not (contract._num(need) and float(t) >= need)), f"{v!r}")


def consistency(r):
    """The results record's own safety-factor check, mirrored from report.js stressNote. None when consistent (or nothing
    to check). Otherwise the verdict stress, the finest-mesh vm_max it should match, and the SF the record itself implies."""
    if not isinstance(r, dict):
        return None
    sf = r.get("sf") if isinstance(r.get("sf"), dict) else {}
    if sf.get("rule") in ("brittle", "fibre"):  # the verdict stress follows the rule of the material, never the von Mises peak
        return None
    stress, yld = sf.get("stress_MPa"), sf.get("yield_MPa")
    fine = (r.get("levels") or {}).get("fine") or {}
    vm = contract.judged_stress(r)
    if not (contract._num(stress) and contract._num(vm)) or vm == 0:
        return None
    if abs(stress - vm) / vm * 100 <= 1:
        return None
    if r.get("analysis") in contract.SHAKEN and fine.get("judged"): return {"ok": False, "verdict_mpa": round(stress, 2), "results_mpa": round(vm, 2), "sf_from_results": round(yld / vm, 2) if contract._num(yld) else None}
    probe, step = sf.get("probe") or "vm_max", (sf.get("at") or {}).get("step")
    ref = (fine.get("probes") or {}).get(probe, vm)
    near = lambda v: contract._num(v) and v != 0 and abs(stress - v) / abs(v) <= 0.01
    if near(ref):
        return None  # the SF used its own probe on the finest mesh (a single-step run has no levels.fine.steps), with or without exclude
    if sf.get("exclude") and contract._num(ref) and stress <= max(ref, vm) * 1.01:
        return None  # criteria.exclude: the SF uses the peak outside those regions, at or below the probe over the whole part
    if step and near(((fine.get("steps") or {}).get(step) or {}).get(probe)):
        return None  # the SF used the probe at its own step: explained, not a mismatch
    return {"ok": False, "verdict_mpa": round(stress, 2), "results_mpa": round(vm, 2), "sf_from_results": round(yld / vm, 2) if contract._num(yld) else None}


def engine_name():
    """File name of the engine a console solve runs: SOLVE_ENGINE, else jobs.py. Each console start line in log.jsonl names it."""
    return Path(os.environ.get("SOLVE_ENGINE") or APP_DIR / "jobs.py").name


def solve_estimate(s):
    """Seconds this part's last finished console solve of the same kind (s["mode"]: Quick look or Full check) took, from the
    solve record's took[mode] (queue wait left out). None when the part has no such run: no generic or averaged figure."""
    took = s.get("took") if isinstance(s, dict) else None
    n = took.get(s.get("mode") or "full") if isinstance(took, dict) else None
    return n if isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0 else None


def ui_setup(pd):
    """The console's copy of the saved setup with its suppressed items (setup.json leaves them out); None without any. An edit from elsewhere keeps them."""
    return events.shown(pd, rj(pd / "setup.json"), rj)[0]


def agent_failed_run(pd, s):
    """The agent's last run (submit_job, optimize_topology, solve_frame) failed or was refused (exit 2 or 5) after the last console
    solve ended: Solution Information shows that run as failed, with its error line, not "not solved". s is the console solve record."""
    mj = mcp_job(pd)
    if not mj or mj[0] != "failed" or not mj[1]: return s
    if isinstance(s, dict) and (s.get("state") == "running" or not iso_gt(mj[1], s.get("end") or s.get("at"))): return s
    try: rc = int((pd / ".mcp" / "rc").read_text().strip())
    except (OSError, ValueError): rc = None
    msg = mcp_fail_note(pd) or AI_NAME_CAP + "'s run failed; the Activity log has its error lines."
    try: nl_ = node_limit((pd / ".mcp" / "engine.out").read_text(encoding="utf-8", errors="replace")) if rc == 5 else {}
    except OSError: nl_ = {}
    return {"state": "failed", "by": "agent", "end": mj[1], "msg": (f"exit {rc}: " if rc is not None else "") + msg, **({"rc": rc} if rc is not None else {}), **nl_}  # a node-limit refusal reads as one, as a console solve's does


def solve_with_estimate(pd):
    s = agent_failed_run(pd, solve_state(pd))
    if not isinstance(s, dict):
        return s
    est = solve_estimate(s)
    return {**s, **({"estimate_s": est} if est else {}), **({"interrupted": True} if cut_short(pd, s) else {})}


def cut_short(pd, s):
    """The part's last run neither ended nor was stopped: Ratchet or the PC went away under it (settle). s: solve_with_estimate's record of that run."""
    if not isinstance(s, dict) or s.get("state") != "failed" or "rc" in s: return False
    return bool((rj(pd / ".mcp" / "job.json") or {}).get("lost")) if s.get("by") == "agent" else str(s.get("msg") or "").startswith("The server restarted during")


def setup_key(pd):
    """Names the setup on disk: a page sends back the one its edit began with (save_setup, based_on). None without a setup."""
    try: return hashlib.sha1((pd / "setup.json").read_bytes()).hexdigest()[:16]
    except OSError: return None


def load_vec(L):
    """A load's force and moment, six numbers: "vector" (force and distributed loads) or "force" (bearing and remote loads); only a remote load has a "moment"."""
    if L.get("type") == "pressure": return [0] * 6  # the setup gives MPa; the force in a result (pressure that grows with depth) is what the engine made of it
    return [*(L.get("vector") or L.get("force") or [0, 0, 0]), *(L.get("type") == "remote" and L.get("moment") or [0, 0, 0])]


@once
def results_mismatch(pd, S=None):
    """Why results.json is not the saved setup.json's (its applied load per step and region differs), else None. S: another setup to compare with.
    The engine stamps each load in results.json; a result from another setup or part must never be shown as this one's."""
    r, S = rj(pd / "results.json"), S if S is not None else rj(pd / "setup.json")
    if not isinstance(r, dict) or not isinstance(S, dict) or not isinstance(r.get("loads"), list):
        return None
    if S.get("analysis") == "modal": return None  # natural frequencies take no load: the engine solves without the setup's loads
    # a single-step setup (top-level "loads") is one unnamed step; its results carry step None
    steps = S.get("steps") if isinstance(S.get("steps"), list) else [{"name": None, "loads": S.get("loads") if isinstance(S.get("loads"), list) else []}]
    pre = S.get("preload") if isinstance(S.get("preload"), dict) else None  # loaded first (vibration, buckling): the engine calls that step "preload", or "preload loads" after its bolts
    if pre: steps = [*steps, {"name": "preload", "loads": pre.get("loads") if isinstance(pre.get("loads"), list) else []}]
    want, got = {}, {}
    # an inline region ({"faces": [...]}) has no name in setup.json; engine.py names it LD<step>_<i>. Both count as one unnamed region
    named = lambda g: g if isinstance(g, str) and not re.fullmatch(r"LD\d+_\d+", g) else None
    for st in steps:
        for L in (st.get("loads") or []) if isinstance(st, dict) else []:
            if not isinstance(L, dict) or L.get("suppressed"):
                continue
            k = (st.get("name"), named(L.get("region")))
            want[k] = [a + b for a, b in zip(want.get(k, [0] * 6), load_vec(L))]
    for L in r["loads"]:
        if not isinstance(L, dict):
            continue
        k = ("preload" if pre and L.get("step") == "preload loads" else L.get("step"), named(L.get("region")))
        got[k] = [a + b for a, b in zip(got.get(k, [0] * 6), load_vec(L))]
    for k in set(want) | set(got):
        w, g = want.get(k, [0] * 6), got.get(k, [0] * 6)
        if any(abs(a - b) > 1e-6 * max(1.0, abs(a)) for a, b in zip(w, g)):
            return f"the load on {k[1]} at step {k[0]} differs from setup.json"
    return None


def material_mismatch(pd):
    """Why results.json was not computed with the saved material (its verdict yield differs from setup.json's), else None.
    Checked when a solve ends: a stored result for another material must not clear the out-of-date state."""
    r, S = rj(pd / "results.json"), rj(pd / "setup.json")
    y = ((r or {}).get("sf") or {}).get("yield_MPa") if isinstance(r, dict) else None
    m = (S or {}).get("material") if isinstance(S, dict) else None
    if isinstance(m, dict) and "orthotropic" in m:
        had, now = (r.get("sf") or {}).get("ply_strengths_MPa") if isinstance(r, dict) else None, m.get("strength_MPa")
        return "the strengths of the material changed" if isinstance(had, dict) and isinstance(now, dict) and any(isinstance(now.get(q), (int, float)) and abs(now[q] - v) > 1e-6 * abs(v) for q, v in had.items()) else None
    k = "Sut_MPa" if isinstance(m, dict) and m.get("brittle") is True else "yield_MPa"
    w = m.get(k) if isinstance(m, dict) else None
    if isinstance(m, dict) and "by_temperature" not in m:  # the engine takes the list's values over temperature when the setup writes none
        import materials
        try: m = materials.fill(m)
        except ValueError: pass
    hot = [r_["yield_MPa"] for r_ in (m.get("by_temperature") or [] if k == "yield_MPa" and (S or {}).get("analysis") == "thermal_stress" else []) if isinstance(r_, dict) and isinstance(r_.get("yield_MPa"), (int, float))] if isinstance(m, dict) else []
    if hot and isinstance(y, (int, float)) and min(hot) - 1e-6 * abs(y) <= y <= max(hot) + 1e-6 * abs(y): return None  # a heated part is judged by the strength it has at the temperature of its weakest place
    if isinstance(y, (int, float)) and isinstance(w, (int, float)) and abs(y - w) > 1e-6 * max(1.0, abs(w)):
        return f"the material changed ({'tensile strength' if k == 'Sut_MPa' else 'yield'} {w:g} MPa, stored results use {y:g} MPa)"
    return None


@once
def own_results(pd):
    """results.json when it is this setup's (see results_mismatch), else None: home, part page and report never show another's."""
    return None if results_mismatch(pd) else contract.older(rj(pd / "results.json"), rj(pd / "setup.json"))


def set_aside(pd):
    """The last finished result while a rerun, of the page or over MCP, has it set aside (jobs.set_aside: .mcp/prev): it stays the part's result, with its
    pictures, until the run writes its own or puts it back, so the page, list_parts and the pictures never go blank for the length of a rerun. None when none is."""
    if (pd / "results.json").exists(): return None
    r = contract.older(rj(jobs.aside(pd) / "results.json"), rj(pd / "setup.json")) if jobs.aside(pd) else None
    return r if isinstance(r, dict) else None


def shown_results(pd):
    """The result every surface shows: this setup's results.json, else the one a running rerun set aside (set_aside)."""
    r = own_results(pd)
    return r if r is not None else set_aside(pd)


def results_at(pd):
    """When the shown results were written: the time of the last results line in log.jsonl, else results.json's file time."""
    at = None
    for raw in (read_file(pd / "log.jsonl", "replace") or "").splitlines():
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("step") == "results" and row.get("t"):
            at = row["t"]
    return at or datetime.fromtimestamp((pd / "results.json").stat().st_mtime).astimezone().isoformat(timespec="seconds")



def results_step(pd, res):
    """The change (events.py) the shown result was solved for: the solve notes where it started, and a search the change it made in the end. None for a result of an older version."""
    n = (res or {}).get("for_step"); m = rj(pd / ".mcp" / "result-step.json") or {}
    return m["to"] if n is not None and m.get("from") == n else n


def is_frame(pd):
    """A tube frame or truss part (MCP solve_frame): no STEP file, faces or mesh (the same rule as fea-model.js isFrame)."""
    return (rj(pd / "setup.json", {}) or {}).get("analysis") == "frame" or (rj(pd / "brief.json", {}) or {}).get("objective") == "frame analysis"


def geom_newer(pd, prev=False, ref=None):
    """The geometry was changed after the shown results were written: True, False, or None when unknown.
    A frame's geometry is its setup (solve_frame writes both), so its results are never of an earlier geometry. A solid part's geometry
    is its sources: the uploaded inputs/part.step and the CAD script cad/part.py with cad/params.json. cad/part.step itself is rebuilt
    from them by every inspect and solve, so its time says nothing. ref: another file the geometry is compared with (the built mesh)."""
    if is_frame(pd): return False
    rf = ref or (pd / ".mcp" / "prev" / "results.json" if prev else pd / "results.json")
    at = referrals.shaped_at(pd)
    if at is None or not rf.is_file(): return None
    return at > rf.stat().st_mtime + 1.0


def shown_analysis(folder, brief):
    """False for a console-run extra analysis (marked contract.EXTRA_MARK) whose checkbox is no longer ticked: it is hidden until the next solve removes it. Any other analyses/<name>/ folder, AI-made over MCP included, is shown."""
    if folder.name not in contract.EXTRA_ANALYSES or not (folder / contract.EXTRA_MARK).is_file(): return True
    return folder.name in ((brief or {}).get("analyses") or [])


def job_live(pd):
    """"queued" or "running" while the part's job is in the engine queue or solving (an MCP job or a console solve), else None."""
    p = run_phase(pd)
    return "running" if p == "starting" else p


def run_facts(pd, since):
    """Facts of the run now in the engine, read from the part's own files (nothing forecast): the pass it is on, each finished pass
    (mesh size, mesh points, seconds it took), and when the solver last wrote output (newest solver file or log line), as epoch seconds."""
    cur, done, t_prev = None, [], since
    try: lines = (pd / "log.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError: lines = []
    for ln in lines[-400:]:
        try: e = json.loads(ln)
        except ValueError: continue
        if not isinstance(e, dict) or not isinstance(e.get("at"), (int, float)) or e["at"] < since - 1: continue
        if e.get("ev") == "pass-start": cur = {"n": e.get("n"), "of": e.get("of"), "mesh_mm": e.get("mesh_mm"), "at": e["at"], **({"faces": e["faces"]} if e.get("faces") else {})}; t_prev = e["at"]
        elif e.get("ev") == "pass-done": done.append({"n": e.get("n"), "of": e.get("of"), "mesh_mm": e.get("mesh_mm"), "nodes": e.get("nodes"), "took_s": max(0, round(e["at"] - t_prev))}); cur = None
    newest = 0.0
    for f in [pd / "log.jsonl", *pd.glob("fea/*/*.stdout.tmp"), *pd.glob("fea/*/*.sta")]:
        try: newest = max(newest, f.stat().st_mtime)
        except OSError: pass
    return {"pass": cur, "passes": done, "output_at": newest if newest >= since else None}


def progress_of(pd):
    """"progress": the part's .mcp/progress.json plus elapsed_s while its job is queued or running, else None.
    Queued: a 0 percent line, "Queued: N job(s) ahead" (N = other parts' runs in the engine now). Running before the engine's first write: 0 percent."""
    live = job_live(pd)
    if not live: return None
    mj = mcp_job(pd)
    mcp_live = bool(mj and mj[0] in ("queued", "running"))
    job = (rj(pd / ".mcp" / "job.json") or {}) if mcp_live else {}
    started = job.get("started") if isinstance(job.get("started"), (int, float)) else None
    if started is None:  # a console solve or mesh build uses its own run record's "at", never a stale MCP job.json or "now"
        try: started = datetime.fromisoformat((solve_state(pd) or {}).get("at")).timestamp()
        except (TypeError, ValueError): started = time.time()
    if live == "queued":
        ahead = sum(1 for d in (PARTS.iterdir() if PARTS.is_dir() else []) if d != pd and d.is_dir() and run_phase(d) == "running")
        qi = queue_info()  # who holds the engine and for how long, so a long wait says what it is waiting for
        hold = f" behind {'part ' + qi['part'] if qi.get('part') else 'another run'}" + (f" (running {qi['head_min']} min)" if qi.get("head_min") is not None else "") if (qi.get("part") or qi.get("head_min") is not None) else ""
        if qi.get("outside"): hold += ", which is not one of the parts listed here (another program or session on this PC)"
        p = {"pct": 0, "label": (f"Queued: {ahead} job(s) ahead" if ahead else "Queued: waiting for the engine") + (hold + ". Stop cancels this run" if hold else ""), "phase": "queued", "step": 0, "steps": 0, "started": started, "updated": started}
    else:
        p = rj(pd / ".mcp" / "progress.json")
        # a progress file left by the previous run is not this run's progress. A finished one belongs to this run only when it was written after its start (the process ends a moment later)
        if isinstance(p, dict):
            at = p["updated"] if isinstance(p.get("updated"), (int, float)) else None
            if isinstance(started, (int, float)) and at is not None and at < started - (0 if p.get("phase") == "done" else 1) or p.get("phase") == "done" and at is None: p = None
        if not isinstance(p, dict):
            p = {"pct": 0, "label": "Starting the run", "phase": "mesh", "step": 0, "steps": 0, "started": started, "updated": started}
        started = p.get("started") if isinstance(p.get("started"), (int, float)) else started
    first = rj(pd / ".mcp" / "first.json") if live == "running" else None  # the highest stress of the coarser mesh, once it is there (engine.py first_value)
    if isinstance(first, dict) and isinstance(first.get("at"), (int, float)) and first["at"] >= started: p = {**p, "first": first.get("stress")}
    return {**p, **(run_facts(pd, started) if live == "running" else {}), "elapsed_s": max(0, round(time.time() - started))}


def running_jobs():
    """Every part's run that waits or solves now, for the live page's list. Each stops with POST /api/parts/<part>/solve/stop.
    One read_memo for all parts: the page polls this, and a queued run looks through every part for the one that holds the queue."""
    out = []
    with read_memo():
        for pd in part_dirs():
            if p := progress_of(pd): out.append({"part": pd.name, "title": title_of(pd.name, rj(pd / "brief.json")), "what": "waiting" if p.get("phase") == "queued" else "", "label": p.get("label"), "share": (p.get("pct") or 0) / 100, "seconds": p.get("elapsed_s"), "left": studio.left(pd, p)})
    return out


def agent_of(pd):
    """"agent": the AI's .mcp/agent.json plus age_s and working (age_s <= 90), else None."""
    a = rj(pd / ".mcp" / "agent.json")
    if not isinstance(a, dict) or not isinstance(a.get("at"), (int, float)): return None
    age = max(0.0, time.time() - a["at"])
    return {**a, "age_s": round(age), "working": age <= 90}


def bundle(pd):
    pics =sorted(({"name": p.name, "mtime": p.stat().st_mtime} for p in (pd / "pics").glob("*.png")),
                  key=lambda x: -x["mtime"])
    have = {p["name"] for p in pics}; owed = [n for n in picwait.owed(pd) if n not in have]  # not drawn yet: a request for one has them drawn and waits until it is there
    pics += [{"name": n, "mtime": picwait.since(pd)} for n in owed]
    rep = pd / "report.md"
    # a results.json from another setup (a donor's, a stale run) is never shown as this part's, nor its report, pictures or contours
    res = own_results(pd)
    if res is None and results_mismatch(pd):
        pics, rep = [], pd / ".no-report"
    prev = set_aside(pd) if res is None else None
    if prev is not None:  # a rerun is queued or running: the result it set aside is still shown, with its pictures
        res, have = prev, {p["name"] for p in pics}
        pics += sorted(({"name": p.name, "mtime": p.stat().st_mtime} for p in (pd / ".mcp" / "prev" / "pics").glob("*.png") if p.name not in have), key=lambda x: -x["mtime"])
        have = {p["name"] for p in pics}; pics += [{"name": n, "mtime": picwait.since(pd / ".mcp" / "prev")} for n in picwait.owed(pd / ".mcp" / "prev") if n not in have]
    brief = rj(pd / "brief.json", {})
    mesh_old = geom_newer(pd, ref=pd / ".console" / "mesh.json") is True  # the model (STEP, CAD script, parameters) changed after the mesh was built: that mesh is of an earlier model, never shown or reused
    b = {"part": pd.name, "brief": brief, "title": title_of(pd.name, brief), "status": job_status(pd, rj(pd / "status.json", {})),
            "progress": progress_of(pd), "agent": agent_of(pd),  # the job's progress while it runs, the AI's last tool call
            # the library keys the brief's and the setup's material names stand for (the MCP maps "steel" to A36 the same way)
            "material_keys": material_keys(brief, rj(pd / "setup.json")),
            "questions": get_questions(pd),
            "notes": notes_with_status(pd), "marks": studio.marks(pd),
            "zip_report": "report.md" in (names := [r for _, r in zip_files(pd)]),  # the download's own answer: the page says "no written report" only when the zip has none
            "zip": [what.split(":")[0] for _, what in zip_contents(names + [f"pics/{n}" for n in owed], (res or {}).get("analysis"))],
            "make": {**(o := referrals.options(pd)), "files": o["files"] + drawings(pd), "order": {**order_text(pd), "given": order_of(brief), "rounds": rounds(pd)}},  # where the part can be made: process, files, vendors and the disclosure line
            "handcalc": rj(pd / "handcalc.json"), "results": res, "other_version": contract.other_version(res), "flags": [r for f_ in (flags.of, flags.told) for r in f_(((res or {}).get("levels") or {}).get("fine"))],  # flags: what the engine doubts about this result, in words for a person
            # the static verdict an optimise run (topology) replaced in results.json: the Analysis step shows it, Optimize shows results
            "static_results": rj(pd / ".mcp" / "results-static.json"),
            # when the shown results were written: a failed solve names the run it still shows
            "results_at": (datetime.fromtimestamp((pd / ".mcp" / "prev" / "results.json").stat().st_mtime).astimezone().isoformat(timespec="seconds") if prev is not None else results_at(pd)) if res is not None else None,
            "results_step": results_step(pd, res),
            "consistency": consistency(res),
            "coarse": rj(pd / "fea" / "coarse" / "level.json"), "mesh": None if mesh_old else rj(pd / ".console" / "mesh.json"), "mesh_geom_old": mesh_old,
            "size": rj(pd / "optimize" / "size.json"), "topo": rj(pd / "fea" / "topo" / "topo.json"),
            "lighter": lighten.built(pd),  # the part is one that Remove material rebuilt: topo and recon are about it
            # a console-run extra analysis whose checkbox is unticked is hidden until the next solve removes it (shown_analysis)
            "analyses": {f.parent.name: rj(f) for f in sorted(pd.glob("analyses/*/results.json")) if shown_analysis(f.parent, brief)},
            "faces": rj(pd / "cad" / "faces.json") or [],
            "lost_faces": studio.lost_faces(THIS, pd), "areas": areas.of(pd), "solids": studio.solids(THIS, pd),
            "setup": rj(pd / "setup.json"), "setup_key": setup_key(pd), "damaged": events.damaged(pd), "newer": partfmt.newer(brief), "script_held": (pd / partzip.HELD).is_file(), "estimate": estimate.forecast(pd), "setup_ui": ui_setup(pd), "setup_kept": rj(pd / ".console" / "setup-kept.json"), "solve": solve_with_estimate(pd), "mesh_run": mesh_run_state(pd),  # the last failed or stopped mesh build, apart from the solve
            # the last MCP run refused the setup now in setup.json (not solved): the results shown are from the setup before it
            "setup_refused": setup_refused(pd),
            "report": rep.read_text(encoding="utf-8", errors="replace") if rep.is_file() else "",
            "props": props_of(pd, brief), "brief_material": brief_material(brief), "cad_step": (pd / "cad" / "part.step").is_file(),
            "cad_src": (pd / "cad" / "part.py").is_file(), "step_export": step_state(pd),
            "can_upload_step": can_upload_step(pd), "cad": cadlink.shown(cadlink.read(pd)) if (pd / cadlink.RECORD).is_file() else None, "sample_geometry": is_sample(pd), "nut_end": contract.NUT_END,
            "dfm": dfm_of(pd), "dfm_old": (pd / "dfm.json").is_file() and dfm_of(pd) is None, "dfm_run": dfm_run(pd), "print": print_of(pd), "recon": rj(pd / "recon.json"), "export_check": rj(pd / "export" / "check.json"),
            "exports": [{"path": f.relative_to(pd / "export").as_posix(), "bytes": f.stat().st_size}
                        for f in sorted(pd.glob("export/**/*")) if f.is_file()],
            "pics": pics, "viz": [t for t in ("fine", "coarse", "topo", "mesh", "cad") if (pd / "viz" / f"{t}.json").is_file() and not (t == "mesh" and mesh_old)],
            # when each 3D data file was last written: a solve rewrites viz/fine.json under the same name, so the page reloads the view when this changes
            "viz_stamp": {f"{d}{t}": (pd / d / f"{t}.json").stat().st_mtime_ns
                          for d in ["viz/"] + [f"analyses/{a.name}/viz/" for a in sorted((pd / "analyses").glob("*")) if a.is_dir()]
                          for t in ("fine", "coarse", "topo", "mesh", "cad") if (pd / d / f"{t}.json").is_file() and not (t == "mesh" and mesh_old)},
            "extra_viz": [{"id": f"analyses/{a.name}/viz/{t}", "dir": f"analyses/{a.name}/viz/", "tag": t,
                           "label": f"{a.name.capitalize()} ({t})"}
                          for a in sorted(p for p in (pd / "analyses").glob("*") if p.is_dir() and shown_analysis(p, brief))
                          for t in ("fine", "coarse", "topo", "cad") if (a / "viz" / f"{t}.json").is_file()],
            "setup_stale": (pd / ".console" / "setup-unsolved.json").is_file(),
            # the geometry sources are newer than the shown results: they belong to an earlier geometry revision (status.js revStale)
            "geom_newer": geom_newer(pd, prev is not None) if res is not None else None,
            # the saved material differs from the one the stored results used: the report says so (None when they agree)
            "material_stale": material_mismatch(pd),
            # the last run (refused, failed or stopped) wrote no result and the earlier one was put back (jobs.keep_prev): not a solve error over a good result
            "kept_prev": (pd / ".mcp" / "kept-prev").exists() and res is not None,
            # a queued or running MCP rerun set the last result aside (.mcp/prev): it comes back if the run gives none
            "prev_kept": prev is not None,
            "dfm_note": dfm_dir_note(res, dfm_of(pd)),
            "frame": is_frame(pd),
            # mating parts uploaded (add_mating_part) but maybe not in setup.json yet: the Geometry tree lists them from the upload on
            "mating_uploads": sorted(f.stem for f in (pd / "inputs").glob("*.step") if f.stem != "part")}
    # results written after the status was last set, on unchanged geometry (a console solve at an earlier gate) are current (status.js revStale)
    if b["results_at"] and b["geom_newer"] is False and b["status"].get("updated") and iso_gt(b["results_at"], b["status"].get("updated")):
        b["status"] = {**b["status"], "results_current": True}
    if res is None and results_mismatch(pd):
        b.update(analyses={}, extra_viz=[], viz=[t for t in b["viz"] if t in ("cad", "mesh")])
        b["results_off"] = results_mismatch(pd)  # the report page says why it shows no current results
        # a change of the setup, or a step back, put them out of date: the report page and Studio still show them, marked as the previous setup's
        mk, old, txt = rj(pd / ".console" / "setup-unsolved.json"), rj(pd / "results.json"), pd / "report.md"
        if old and (isinstance(mk, dict) and mk.get("own") or (was := events.setup_of(pd, pd / "results.json")) and not results_mismatch(pd, was)):
            old = contract.older(old, rj(pd / "setup.json")); b["earlier"] = {"results": old, "consistency": consistency(old), "flags": [r for f_ in (flags.of, flags.told) for r in f_((old.get("levels") or {}).get("fine"))],
                            "report": txt.read_text(encoding="utf-8", errors="replace") if txt.is_file() else ""}
    return b


DELIVER = ["inputs/*.step", "inputs/*.stp", "inputs/joints.npz", "cad/part.step", "cad/part.py", "cad/params.json", "cad/props.json", "cad/faces.json", "cad/facemap.json", "cad/features.json", "cad/topo.stl", "fea/topo/topo.json", "report.md", "results.json", "title.json", "report-pics/*", "example.json", "brief.json", "setup.json",
           "setup-*.json", "handcalc.json", "concepts.md", "optimize/size.json", "analyses/*/results.json",
           "analyses/*/report.md", "pics/*.png", "recon.json", "dfm.json", "export/*", "export/**/*", "questions/*.json", "answers/*.json", "notes/*.json", "log.jsonl"]


ZIP_ITEMS = [("report.md", "written report"), ("results.json", "solve results: pass or fail, safety factor, probes"),
             ("export/", "CAD exports for your own CAD or printer"), ("cad/", "CAD source and geometry data"),
             ("inputs/", "the STEP files analysed: the part and every mating part (cad/part.py reads inputs/part.step)"),
             ("pics/", "result pictures"), ("analyses/", "extra analyses"), ("brief.json", "what you asked for"),
             ("setup.json", "FEA inputs: material, supports, loads"), ("handcalc.json", "hand calc estimate"),
             ("setup-static.json", "the static setup the optimisation reused (face ids of the uploaded part)"),
             ("concepts.md", "design concepts"), ("optimize/", "sizing optimisation result"),
             ("fea/topo/", "topology optimisation: the element layout, volume fraction and compliance per iteration"),
             ("recon.json", "rebuild of the topology layout as a CAD part: cutouts, volume fraction, measured web, corner radius and hole sizes"),
             ("dfm.json", "manufacturing check (DFM): process, rules checked, violations"),
             ("questions/", "questions the agent asked"), ("answers/", "your answers"), ("notes/", "your notes"),
             ("log.jsonl", "run log")]


def zip_files(pd):
    """The Part files the deliverable zip takes as (file, path in the zip), export/ first (a duplicate STEP keeps its export/ path).
    While a rerun is queued or running, the result it set aside (set_aside) is still the part's shown result, so its results.json and
    pictures (.mcp/prev) go in under their own names."""
    files = [(f, f.relative_to(pd).as_posix()) for pat in DELIVER for f in sorted(pd.glob(pat)) if f.is_file() and not f.is_symlink()]
    if set_aside(pd) is not None:
        have = {r for _, r in files}
        files += [(f, r) for f, r in [(pd / ".mcp" / "prev" / "results.json", "results.json")] + [(p, f"pics/{p.name}") for p in sorted((pd / ".mcp" / "prev" / "pics").glob("*.png"))] if r not in have and f.is_file() and not f.is_symlink()]
    return sorted(files, key=lambda x: not x[1].startswith("export/"))


RESULTS_WHAT = {"modal": "solve results: pass or fail, natural frequencies, probes", "buckle": "solve results: pass or fail, buckling factors, probes"}


def zip_contents(names, analysis=None, part="part"):
    """The ZIP_ITEMS entries that these file names hold, as (path, plain words). After a topology job's rebuild (recon.json: recon.py
    replaced cad/part.py by the rebuilt part) the part analysed is the rebuilt one, so inputs/ is the uploaded design domain, not the
    part analysed; cad/topo.stl is the raw layout. analysis (results.json "analysis"): a modal or buckling result has
    no safety factor, so results.json is described by what it holds."""
    rebuilt = "recon.json" in names
    out, built = [], next((n for n in (f"export/{part}.step", "export/part.step", "cad/part.step") if n in names), "cad/part.step")  # a cad/part.step equal to the export is stored once
    for k, what in ZIP_ITEMS:
        if not any(n == k or k.endswith("/") and n.startswith(k) for n in names): continue
        if rebuilt and k == "inputs/":
            what = f"the STEP files uploaded: inputs/part.step is the original design domain the topology job started from (the optimised part analysed is {built}), plus every mating part"
        if rebuilt and k == "cad/":
            what += " of the optimised part" + ("; cad/topo.stl is the raw topology layout (faceted, before the rebuild)" if "cad/topo.stl" in names else "")
        if k == "results.json": what = RESULTS_WHAT.get(analysis, what)
        out.append((k, what))
    return out


def pic_rank(n):
    """The picture the verdict is judged on comes first: the SF picture, then fatigue, stress, frame, mode 1 deflection; other steps and modes last."""
    b = n.rsplit("/", 1)[-1]; rank = ["fine-sf.png", "fine-fatigue_n.png", "fine-mises.png", "frame.png", "fine-umag.png", "fine-mode-1-umag.png"]  # a modal / buckle run's mode 1
    return (rank.index(b) if b in rank else len(rank), "-mode-" in b, b)


def start_here(pd, names):
    """START_HERE.txt for the zip: the result, what to open first, what is inside (only what this zip holds)."""
    o = [f"{pd.name}: deliverable", ""]
    if is_sample(pd):
        o += ["WARNING: made with the sample bar (200 x 20 x 10 mm), not your part.", ""]
    # the verdict names what failed and every margin, as list_parts does (one function: verdict_line); a failed DFM check fails it too
    vl = verdict_line(pd)
    if vl: o.append(f"Result: {vl}")
    # open first: results, never a mating part's input STEP: the exported part, else the part's own STEP
    steps = [n for n in names if n.lower().endswith((".step", ".stp")) and (n.startswith(("export/", "cad/")) or n in ("inputs/part.step", "inputs/part.stp"))]
    first = (["report.md (any text editor)"] if "report.md" in names else []) \
        + sorted((n for n in names if n.startswith("pics/")), key=pic_rank)[:1] \
        + sorted(steps, key=lambda n: (n != f"export/{pd.name}.step", not n.startswith("export/"), not n.startswith("cad/")))[:1]
    if "report.md" not in names:
        o.append("This zip has no written report." + (" The results are in results.json." if "results.json" in names else ""))
    if first:
        o += ["", "Open first:"] + [f"  {i}. {f}" for i, f in enumerate(first, 1)]
    o += ["", "Inside:"] + [f"  {k}: {what}" for k, what in zip_contents(names, (shown_results(pd) or {}).get("analysis"), pd.name)]
    return "\n".join(o) + "\n"


def send_name(pd, rel):
    """What a file of the part is called once it leaves: part.step goes out as <part>.step (make.js sendName), so a shop reads which part it is. None: under its own name."""
    n = rel.rsplit("/", 1)[-1]
    return f"{pd.name}{n[4:]}" if re.fullmatch(r"part(-drawing)?\.[A-Za-z0-9]+", n) else None


def zip_name(pd):
    """A zip of sample bar results says so in its file name: a colleague sees the name before anything inside."""
    return f"{pd.name}{'-SAMPLE-BAR-not-your-part' if is_sample(pd) else ''}.zip"


def shop_names(pd, files):
    """The files of the zip as a shop reads them: export/part.* is export/<part>.*, and with no export of this shape cad/part.step goes in as export/<part>.step.
    export/part.step stays beside it when the folder of a CAD program is there, which opens ../part.step. partzip.unpack takes the names back."""
    now = drawings(pd); files = [(f, r) for f, r in files if not (r.startswith("export/part.") and r.count("/") == 1 and geom_newer(pd, ref=f) or r.startswith("export/part-drawing.") and r not in now)]  # an export of an earlier shape is not the part
    packs, out = any(r.startswith("export/") and r.count("/") > 1 for _, r in files), []
    if referrals.step_old(pd, 2): files = [(f, r) for f, r in files if r != "cad/part.step"]
    if not any(r == "export/part.step" for _, r in files): out = [(f, f"export/{pd.name}.step") for f, r in files if r == "cad/part.step"]
    for f, r in files:
        n = send_name(pd, r) if r.startswith("export/") and r.count("/") == 1 else None
        if n: out.append((f, f"export/{n}"))
        if not n or packs and r == "export/part.step": out.append((f, r))
    return out


def deliverable(pd):
    """Zip of what the user keeps: the Part, its report and results, and the full Question and answer record."""
    picwait.wait(pd); why = fresh_shape(pd)
    buf = io.BytesIO()
    seen = set()
    names, lost = [], ""
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f, rel in shop_names(pd, zip_files(pd)):
            arc = f"{pd.name}/{rel}"
            # identical STEP copies (part.step vs export/*.step) are stored once; other files keep every path
            # inputs/ always stays: cad/part.py and setup.json mating_parts name those paths
            h = hashlib.sha256(f.read_bytes()).hexdigest() if f.suffix.lower() in (".step", ".stp") and not rel.startswith("inputs/") and rel != "export/part.step" else arc
            if arc not in seen and h not in seen:
                seen.update((arc, h))
                names.append(rel)
                if rel == "report.md": z.writestr(arc, report_md(pd))  # the report's Overall carries the DFM verdict too
                else: z.write(f, arc)
        if not {f"export/{pd.name}.step", "export/part.step"} & set(names) and (why or referrals.step_old(pd, 2)): lost = why or MOVED
        z.writestr(f"{pd.name}/START_HERE.txt", start_here(pd, names) + (f"\nThere is no STEP file of the present shape in this zip. {lost}\n" if lost else ""))
    return buf.getvalue()


ORDER = {"tolerance": 60, "finish": 60, "note": 240}  # what the user tells a shop, and how long it may be: one line of the drawing


def order_of(brief, errors=None):
    """The brief's "order": tolerance, finish, note, threads {diameter in mm as text: "M6"} and qty, only what is given. What cannot be used is left out, and named in errors."""
    o = brief.get("order") if isinstance(brief, dict) else None; o = o if isinstance(o, dict) else {}; out, errors = {}, {} if errors is None else errors
    line = lambda v: " ".join(str(v).split()) if isinstance(v, (str, int, float)) else ""
    for k, n in ORDER.items():
        if len(v := line(o.get(k, ""))) > n: errors["order"] = f"At most {n} letters."
        elif v: out[k] = v
    T = o.get("threads") if isinstance(o.get("threads"), dict) else {}
    if any(len(line(v)) > 24 for v in T.values()): errors["order"] = "A thread or fit has at most 24 letters."
    if t := {k: line(v) for k, v in T.items() if re.fullmatch(r"\d{1,5}(\.\d{1,3})?", str(k)) and line(v) and len(line(v)) <= 24}: out["threads"] = dict(sorted(t.items(), key=lambda x: float(x[0])))
    q = o.get("qty")
    if isinstance(q, int) and not isinstance(q, bool) and 1 < q < 10 ** 7: out["qty"] = q
    return out


def rounds(pd):
    """The full round faces of the part by diameter, [{"d": mm as the drawing writes it, "n": how many}]: what can carry a thread or a fit. A CAD program may cut one bore into halves."""
    import drawing
    at = {}
    for f in rj(pd / "cad" / "faces.json") or []:
        if not isinstance(f, dict) or f.get("type") != "Cylinder" or not all(f.get(k) for k in ("radius", "axis_point", "axis_dir", "bbox", "sweep_deg")): continue
        d, p, b = f["axis_dir"], f["axis_point"], f["bbox"]; i = max(range(3), key=lambda j: abs(d[j])); k = [p[j] - p[i] * d[j] / d[i] for j in range(3)]  # where the axis meets the plane 0 of its main direction
        key = (drawing.size(2 * f["radius"]), i, *(round(x, 2) + 0.0 for x in k), round(b[i], 2), round(b[i + 3], 2)); at[key] = at.get(key, 0) + f["sweep_deg"]
    n = {}
    for key, deg in at.items():
        if deg > 359: n[key[0]] = n.get(key[0], 0) + 1
    return [{"d": d, "n": n[d]} for d in sorted(n, key=float)]


def order_text(pd):
    """What a shop needs to know beside the files: {"text", "material"}. {qty} in the text is the quantity, which only the page knows; material "": none is chosen, so nothing can be ordered yet."""
    import drawing
    F = draw_facts(pd); O = order_of(rj(pd / "brief.json")); n, at = events.revision(pd); P = {} if referrals.step_old(pd, 2) else props_of(pd, rj(pd / "brief.json")) or {}; b, many = P.get("bbox"), P.get("solids") or 1; at = at or ((t := referrals.shaped_at(pd)) and datetime.fromtimestamp(t).isoformat(" ", "minutes")); mat = "" if F["material"] == NO_MATERIAL else F["material"]
    return {"material": mat, "text": "\n".join(x for x in (f"Part: {F['name']}", f"Material: {mat or 'not chosen'}", f"Process: {F['process'] if referrals.chosen(pd) else 'not chosen'}", "Quantity: {qty}" + (f", each of {many} bodies" if many > 1 else ""), b and "Size: " + " × ".join(drawing.size(abs(q - p)) for p, q in zip(*b)) + " mm", b and F["mass"] != "not known" and f"Mass: {F['mass']}",
        f"Revision: {n}" + (f" ({at})" if at else ""), f"File: {pd.name}.step is the master. All sizes in mm." + ("" if drawings(pd) else " There is no drawing with it."), *drawing.order_lines(O, {r["d"]: r["n"] for r in rounds(pd)})) if x)}


def order_zip(pd, qty):
    """The zip for a shop, (status, bytes or error): one STEP file named after the part, the files its process likes, the drawing, and ORDER.txt."""
    seen = made_from(pd)
    if draw_facts(pd)["material"] != NO_MATERIAL and (why := fresh_shape(pd)): return 409, {"error": why}
    o = order_text(pd); files = referrals.options(pd)["files"] + drawings(pd); steps = [f for f in files if f.lower().endswith((".step", ".stp"))]
    if not o["material"]: return 409, {"error": "No material is chosen for this part, so a shop cannot quote it. Choose one first."}
    if not steps: return 409, {"error": "This part has no STEP file of its shape yet. Make it first."}
    one = "export/part.step" if "export/part.step" in steps else steps[0]; buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(pd / one, f"{pd.name}.step"); [z.write(pd / f, send_name(pd, f) or f.rsplit("/", 1)[-1]) for f in files if f not in steps]; z.writestr("ORDER.txt", o["text"].replace("{qty}", str(qty)).replace("\n", "\r\n") + "\r\n")
    if made_from(pd) != seen: return 409, {"error": MOVED}
    return 200, buf.getvalue()


def read_log(pd, since):
    try:
        data = (pd / "log.jsonl").read_bytes()
    except OSError:
        data = b""
    lines = data.split(b"\n")[:-1]  # last chunk is empty or a partial line
    out = []
    for raw in lines[since:]:
        try:
            out.append(json.loads(raw))
        except ValueError:
            out.append({"t": "", "step": "", "msg": raw.decode("utf-8", "replace")})
    return {"lines": out, "next": len(lines)}


def append_log(pd, msg, step="console", **extra):  # extra: structured fields (ev, note) written into the line; msg is the text the feed shows
    try:
        with open(pd / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": now(), "step": step, "msg": msg, **extra}) + "\n")
    except OSError:
        pass


# ---------- multipart (cgi is gone in 3.13) ----------
def multipart_parts(body, boundary):
    """(start, end) of each part of a multipart body: its headers, an empty line, its content. body: bytes or an mmap, searched where it is."""
    mark, at, start = b"--" + boundary, 0, None
    while (i := body.find(mark, at)) >= 0:
        at = i + len(mark)
        tail = re.match(rb"(--)?[ \t]*(\r?\n|\Z)", body[at:at + 100])
        if not tail or i and body[i - 1:i] != b"\n":  # the same text inside a file, or a longer boundary
            continue
        if start is not None:
            yield start, max(start, i - (2 if body[i - 2:i] == b"\r\n" else 1))
        if tail[1]:
            return
        start = at + tail.start(2)  # with the line end, so a part without headers has its empty line too
    if start is not None:
        yield start, len(body)


def parse_multipart(ctype, body, most=None):
    """({field: text}, [(name, file name, bytes)]). body: bytes, or an open file, which is not read into memory as a whole.
    most: of a longer part only most + 1 bytes are kept, enough for the caller to see that it is too large."""
    if not isinstance(body, (bytes, bytearray)):
        if not body.seek(0, 2):
            return {}, []
        with mmap.mmap(body.fileno(), 0, access=mmap.ACCESS_READ) as m:
            return parse_multipart_in(ctype, m, most)
    return parse_multipart_in(ctype, body, most)


def parse_multipart_in(ctype, body, most):
    boundary = email.message_from_bytes(b"Content-Type: " + ctype.encode() + b"\r\n\r\n", policy=email.policy.default).get_boundary()
    fields, files = {}, []
    for a, b in multipart_parts(body, boundary.encode("utf-8", "surrogateescape")) if boundary else ():
        head = re.search(rb"\r?\n\r?\n", body[a:min(b, a + (64 << 10))])
        if not head:
            continue
        part = email.message_from_bytes(bytes(body[a:a + head.start()]).lstrip(b"\r\n") + b"\r\n\r\n", policy=email.policy.default)
        name = part.get_param("name", header="content-disposition")
        fn = part.get_filename()
        a += head.end()
        cte = str(part.get("content-transfer-encoding", "")).strip().lower()
        if cte in ("base64", "quoted-printable"):  # no browser sends it
            part.set_payload(bytes(body[a:b]).decode("ascii", "surrogateescape"))
            data = part.get_payload(decode=True) or b""
            if most is not None:
                data = data[:most + 1]
        else:
            data = bytes(body[a:b if most is None else min(b, a + most + 1)])
        if fn is not None:
            if fn:
                files.append((name, fn, data))
        elif name:
            fields[name] = data.decode("utf-8", "replace").strip()
    return fields, files


def free_part_id(part):
    """The first of <part>-2 .. <part>-99 that no part directory uses (checked against every directory in PARTS)."""
    for n in range(2, 100):
        cand = f"{part[:41 - len(str(n)) - 1].rstrip('-')}-{n}"
        if not (PARTS / cand).exists():
            return cand
    return f"{part[:28].rstrip('-')}-{secrets.token_hex(4)}"


def free_title(title):
    """The title, with a number behind it when another part is called so: two "Block 100 × 30 × 10" in the list cannot be told apart."""
    used = {title_of(d.name, rj(d / "brief.json")).casefold() for d in PARTS.iterdir() if d.is_dir()} if PARTS.is_dir() else set()
    n, t = 1, title
    while t.casefold() in used:
        n += 1; t = f"{title} ({n})"
    return t


def box_step(data, size):
    """The sample bar stretched to size mm (the same edit as studio/more.js boxStep): every CARTESIAN_POINT scales per axis."""
    text = data.decode("utf-8", errors="replace")
    line = {m[1]: m[2] for m in re.finditer(r"(#\d+) = SURFACE_CURVE\('',(#\d+)", text)}
    text = re.sub(r"(EDGE_CURVE\('',#\d+,#\d+,)(#\d+)", lambda m: m[1] + line.get(m[2], m[2]), text)
    text = re.sub(r"(CARTESIAN_POINT\('',\()([^,()]+),([^,()]+),([^,()]+)\)",
                  lambda m: m[1] + ",".join(f"{float(v) * size[i] / s:.6f}" for i, (v, s) in enumerate(zip(m.groups()[1:4], (200, 20, 10)))) + ")", text)
    return text.encode()


def create_part(fields, files):
    errors = {}
    part = fields.get("part", "")
    if not PART_RE.match(part):
        errors["part"] = "Use 2-41 characters: lowercase letters, digits, hyphens; start with a letter or digit."
    for k in ("title", "objective"):
        if not fields.get(k):
            errors[k] = "Required."
    for k in TEXT_FIELDS:
        if len(fields.get(k, "")) > 20000:
            errors[k] = "Too long."
    sf = None
    if fields.get("sf_required"):
        try:
            sf = float(fields["sf_required"])
            if not (sf >= 1 and math.isfinite(sf)):
                raise ValueError
        except ValueError:
            errors["sf_required"] = "Must be a number of at least 1."
    # the part model: "block" = "L,W,T" in mm (Block by size), else the uploaded part_model STEP file
    block_size = None
    if (fields.get("block") or "").strip():
        try:
            block_size = [float(v) for v in fields["block"].split(",")]
        except ValueError:
            block_size = []
        if not (len(block_size) == 3 and all(0.5 <= v <= 2000 for v in block_size)):
            block_size = None
            errors["part_model"] = "A block needs a length, width and thickness from 0.5 to 2000 mm."
    model_bytes = next((d for n, _, d in files if n == "part_model" and d), None)
    if model_bytes is not None and block_size is None and "part_model" not in errors:
        model_bytes, no = filetypes.as_step(model_bytes, next(fn for n, fn, d in files if n == "part_model" and d))
        if no:
            errors["part_model"] = no
        elif bad := step_error(model_bytes):
            errors["part_model"] = bad[1][0].upper() + bad[1][1:] + "."
    if errors:
        return 400, {"errors": errors}
    with LOCK:
        pd = PARTS / part
        PARTS.mkdir(parents=True, exist_ok=True)
        fields = {**fields, "title": free_title(fields["title"])}
        try:
            pd.mkdir()
        except FileExistsError:
            return 409, {"errors": {"part": f"That id is already in use. Try {free_part_id(part)} instead."}}
        (pd / "inputs").mkdir()
        brief = {"part": part}
        for k in TEXT_FIELDS:
            if fields.get(k):
                brief[k] = fields[k]
        if sf is not None:
            brief["sf_required"] = sf
        brief.update(created=now(), by="user", format=partfmt.FORMAT)
        wj(pd / "brief.json", brief)
    if block_size is not None or model_bytes is not None:
        # the same path as a STEP dropped in the console: the block is the sample bar stretched to the sizes
        data = box_step((APP_DIR / "console" / "static" / "sample-block.step").read_bytes(), block_size) if block_size else model_bytes
        status, _ = upload_step(part, data, ",".join(repr(v) for v in block_size) if block_size else "")
        if status >= 400:
            log("part model not stored", part, status)
    log("part created", part)
    return 201, {"part": part}


QUESTION_TITLE = {"brief": "Confirm the brief", "concepts": "Pick a concept to build", "cad_review": "Check the CAD geometry",
                  "setup": "Approve the FEA inputs", "report": "Sign off the final report"}


def add_answer(part, qid, body):
    pd = PARTS / part
    qf = pd / "questions" / f"{qid}.json"
    q = rj(qf)
    if q is None:
        return 404, {"error": "no such question"}
    answer, reason = body.get("answer"), (body.get("reason") or "").strip()
    with LOCK:
        (pd / "answers").mkdir(exist_ok=True)
        af = pd / "answers" / f"{qid}.json"
        if af.exists():
            return 409, {"error": "already answered; reopen the newest answer to change it"}
        if body.get("own") is True and isinstance(answer, str) and 0 < len(answer.strip()) <= 2000:
            answer = answer.strip()  # the user's own words instead of a choice
        elif answer not in q.get("options", []):
            return 400, {"error": "answer must be one of: " + ", ".join(q.get("options", []))}
        if answer == "change" and not reason:
            return 400, {"error": "a reason is required when the answer is change"}
        rec = {"id": qid, "answer": answer, "by": "user", "at": now()}
        if reason:
            rec["reason"] = reason
        if body.get("via") == "chat":
            rec["via"] = "chat"  # said to the AI itself, so events.news does not tell it again
        with open(af, "x", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        # the Feed names the question by its title, as the part page does; an approval reads "You approved"
        title = QUESTION_TITLE.get(q.get("step"), str(q.get("text") or "").rstrip("?"))
        append_log(pd, f"You requested changes on {qid}: {reason[:160]}" if answer == "change" else f"You approved “{title}”" if answer == "approve" else f"You answered {qid}: {answer}")
    return 200, {"answer": rec}


def cut_words(text, n):
    """Text cut to n characters at a whole word, with an ellipsis when cut (the Feed line stays readable)."""
    if len(text) <= n:
        return text
    head = text[:n]
    if not text[n].isspace() and " " in head:
        head = head.rsplit(" ", 1)[0]
    return head.rstrip() + "…"


NOTE_KIND = {"keep": "Keep this as it is.", "clear": "Keep this space free.", "change": "This may change."}  # what a note asks of a face, besides free words


def add_note(part, body):
    kind = body.get("kind")
    if kind is not None and (kind not in NOTE_KIND or not body.get("anchor")):
        return 400, {"error": "kind must be one of " + ", ".join(NOTE_KIND) + ", on a face"}
    text = " ".join(x for x in (NOTE_KIND.get(kind), (body.get("text") or "").strip()) if x)
    if not text:
        return 400, {"error": "text required"}
    anchor = body.get("anchor")
    if anchor is not None:
        ok = isinstance(anchor, dict) and (
            isinstance(anchor.get("face"), int) or
            (isinstance(anchor.get("point"), list) and len(anchor["point"]) == 3))
        if not ok:
            return 400, {"error": "anchor must be {face: int} or {point: [x,y,z]}"}
    setup = body.get("setup")
    if setup is not None and (not isinstance(setup, dict) or len(json.dumps(setup)) > 50000):
        return 400, {"error": "setup must be an object (setup.json merge patch)"}
    pd = PARTS / part
    with LOCK:
        (pd / "notes").mkdir(exist_ok=True)
        nums = [int(m.group(1)) for f in (pd / "notes").glob("n-*.json") if (m := re.match(r"n-(\d+)", f.stem))]
        nid = f"n-{max(nums, default=0) + 1:03d}"
        rec = {"id": nid, "text": text[:20000], "anchor": anchor, "stop": bool(body.get("stop")),
               "by": "user", "at": now()}
        if setup is not None:
            rec["setup"] = setup
        if kind:
            rec["kind"] = kind
        wj(pd / f"notes/{nid}.json", rec)
        # a re-run request travels as a Note but is logged in the button's and header's words, never as "a note"
        append_log(pd, "You asked " + AI_NAME + " to re-run the analysis" if text.startswith("Re-run request from the console:")
                   else f"You added Note {nid}: {cut_words(text, 80)}", ev="note-added", note={"id": nid, "text": text[:20000], "reply": None})
    return 200, rec


def withdraw_note(part, note_id):
    """Take back a Note the agent has not yet applied or rejected: its status becomes withdrawn (409 otherwise). One with a `kind` holds until it is taken back, so the agent's reply does not end it."""
    pd = PARTS / part
    if not re.fullmatch(r"n-\d{3,}", note_id) or not (pd / "notes").is_dir():
        return 404, {"error": "no such note"}
    with events.locked(pd), LOCK:  # the MCP server's reply_to_note writes notes/status.json from another process: the part's lock keeps both changes (taken before LOCK, as events.writes does)
        note = rj(pd / "notes" / f"{note_id}.json")
        if not note:
            return 404, {"error": "no such note"}
        cur = next((n for n in notes_with_status(pd) if n.get("id") == note_id), {})
        if cur.get("status") != "pending" and not (note.get("kind") and cur.get("status") != "withdrawn"):
            return 409, {"error": f"Note {note_id} is {cur.get('status')}; only a pending Note can be withdrawn."}
        st = rj(pd / "notes/status.json", {})
        st = st if isinstance(st, dict) else {}
        st[note_id] = {"status": "withdrawn"}
        wj(pd / "notes/status.json", st)
        # the feed names the note by what it says, never by its internal id
        txt = str(note.get("text") or "").strip()
        append_log(pd, "You withdrew your re-run request" if txt.startswith("Re-run request from the console:")
                   else f"You withdrew your note: “{txt[:80]}{'…' if len(txt) > 80 else ''}”")
    return 200, {"id": note_id, "status": "withdrawn"}


GATE_ORDER = ["brief", "concepts", "cad", "cad_review", "setup", "analysis", "optimize", "report", "done"]


def reopen_answer(part, qid):
    """Take back the newest answer while the user's AI has not reached another gate: delete the answer and set the
    part waiting on the question again (the AI sees it open on its next get_answers). Older answers stay final (later work already built on them)."""
    pd = PARTS / part
    with LOCK:
        qs = get_questions(pd)
        q = next((x for x in qs if x["id"] == qid), None)
        if q is None or q["answer"] is None:
            return 404, {"error": "no answered question with that id"}
        st = rj(pd / "status.json", {}) or {}
        step = q.get("step", "")
        nxt = GATE_ORDER[GATE_ORDER.index(step) + 1] if step in GATE_ORDER[:-1] else step
        # newest answer by answer time ('at'), not question order; a later open question means the agent has moved on
        newest = max((x for x in qs if x["answer"]), key=lambda x: (str((x["answer"] or {}).get("at", "")), x["id"]))["id"]
        # get_answers moved a redo answer's part back (report -> analysis, redo_from): still the same gate for reopening
        back = st.get("gate") if st.get("redo_from") == step else None
        if newest != qid or any(not x["answer"] and x["id"] > qid for x in qs) or st.get("gate") not in (step, nxt, back) or st.get("gate") == "done":
            return 409, {"error": "the agent has moved past this gate"}
        (pd / "answers" / f"{qid}.json").unlink(missing_ok=True)
        st.update(state="waiting", gate=step or st.get("gate"), waiting_on=[qid], reopened_from={"q": qid, "answer": q["answer"].get("answer") if isinstance(q["answer"], dict) else q["answer"]},
                  msg=f"gate reopened by user: {qid} needs a new answer", updated=now())
        st.pop("cause", None); st.pop("redo_from", None)
        wj(pd / "status.json", st)
        append_log(pd, f"{qid} reopened by user; waiting for a new answer")
    return 200, {"reopened": qid}


def set_archived(part, on):
    f = PARTS / part / ".console" / "archived"
    f.parent.mkdir(exist_ok=True)
    if on:
        f.write_text(now(), encoding="utf-8")
    else:
        f.unlink(missing_ok=True)
    return 200, {"archived": bool(on)}


RAW_JOBS, DRAW_JOBS = set(), set()


def write_raw(pd):
    """The raw results of the last check for other programs, in export/raw/ (rawout.py): what the MCP tool export_results does. The page waits for it, some seconds."""
    with LOCK:
        if pd.name in RAW_JOBS: return 409, {"error": "The files are being written already."}
        RAW_JOBS.add(pd.name)
    try:
        if job_live(pd): return 409, {"error": "This part is being solved. Its files can be written when that is done."}
        r = subprocess.run([sys.executable, str(APP_DIR / "rawout.py"), str(pd)], cwd=APP_DIR, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
        if r.returncode == 5 and (said := re.search(r"^ERROR: (.+)$", r.stdout, re.M)): return 409, {"error": f"No files were written: {said[1].rstrip('.')}."}
        if r.returncode:
            log("raw results failed", pd.name, f"exit {r.returncode}: {(r.stdout + r.stderr)[-600:]}")
            return 500, {"error": "The files could not be written. Check again, then retry."}
        return 200, {"files": [{"path": f.relative_to(pd / "export").as_posix(), "bytes": f.stat().st_size} for f in sorted((pd / "export" / "raw").iterdir())]}
    except subprocess.TimeoutExpired: return 500, {"error": "Writing the files took more than ten minutes, so it was stopped."}
    finally: RAW_JOBS.discard(pd.name)


STEP_JOBS = {}
STEP_MORE = {}  # part -> the changes that arrived while its STEP build runs; no entry: that build takes no more
STEP_PROC = {}  # part -> the process of its running build, or None once the user stopped that build
DFM_JOBS = {}  # part: whether to look once more when the running look ends


def build_error(pd, code, tail, out=""):
    """The 3D view alert for a failed build. An uploaded STEP part has no code of the user's own to debug, so no traceback."""
    uploaded = can_upload_step(pd)
    if code == 5 and stepedit.edits(pd) and (m := re.search(r"\[cad\] ([^|]+)$", tail)):  # the CAD step's own sentence, for a direct edit that cannot be made
        return m[1].strip()
    if TIMEOUT_RE.search(tail):  # the PC was busy: the file is not at fault, and the build was already tried twice
        return "The 3D model took too long because the PC was busy. Your file is fine; try again in a moment."
    if "ModuleNotFoundError" in tail:
        return "Ratchet cannot build 3D models: its CAD library is not installed. Your part is saved." + (
            " Try a sample bar (not your part) to practice a Full check, or upload again later." if uploaded else "")
    said = re.findall(r"^\[(?:cad|faces)\] (.+)$", out, re.M) if uploaded and code == 5 else None  # exit 5: the engine refused the shape in words (which face, and what to do)
    if said:
        said = said[-1].removeprefix("ERROR: "); return said[0].upper() + said[1:].rstrip(".") + "."
    if uploaded:
        return "Your STEP file did not build. Export the part again as STEP (AP214 or AP242) or IGES."
    return f"The CAD source did not build (exit {code}): {tail}"


def made_from(pd):
    """The files a part's shape is made from, as they are now: another value once one of them was written again."""
    return [studio._stat(pd / f) for f in ("inputs/part.step", "cad/part.py", "cad/params.json")]


def step_run(part, a):
    """One run of the engine for the shape of a part, which halt_step can end: its result, or None when the user stopped it."""
    with LOCK:
        if part in STEP_PROC and STEP_PROC[part] is None: return None
        p = STEP_PROC[part] = subprocess.Popen(a, cwd=APP_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try: out, err = p.communicate(timeout=300)
    except subprocess.TimeoutExpired: oskit.kill_tree(p.pid); p.communicate(); raise
    return None if STEP_PROC[part] is None else subprocess.CompletedProcess(a, p.returncode, out, err)


def halt_step(part):
    """The user stops the drawing of the shape. The file stays, and export-step draws it again."""
    with LOCK:
        t = STEP_JOBS.get(part); runs = bool(t and t.is_alive() and part in STEP_MORE)
        if runs: p, STEP_PROC[part] = STEP_PROC.get(part), None
    if runs:
        if p: oskit.kill_tree(p.pid)
        t.join(3)
    return 200, {"stopped": runs}


def export_step(part, e=None, held=False):
    """Build cad/part.step from cad/part.py on this PC (engine.py faces mode: the same CAD step the agent runs),
    so the engineer can check the revision while the agent is parked at a gate. Status goes to .console/step-export.json.
    e: the change it follows (events.py); dimensions that cannot be built go back. A part that changes while it is built (another change, or Undo) is built
    again before the build ends, so the shape on disk is always the one its files name.
    held: an imported part, whose own script waits for the user's click: with no cad/part.py the engine reads cad/part.step itself."""
    pd = PARTS / part
    if not (pd / "cad" / "part.py").is_file() and not (held and (pd / "cad" / "part.step").is_file()):
        return 409, {"error": "This revision has no CAD source (cad/part.py), so no STEP file can be built. Check it in SOLIDWORKS and tick the box, or Request changes."}
    with LOCK:
        t = STEP_JOBS.get(part)
        if t and t.is_alive() and part in STEP_MORE:
            if e: STEP_MORE[part].append(e)
            return 409, {"error": "A STEP build is already running for this part."}
        (pd / ".console").mkdir(exist_ok=True); STEP_MORE[part] = []
        rec = {"state": "running", "at": now()}

        def build():
            """One build of the part as it stands: (its record, True when the shape itself was refused)."""
            halted = {"state": "failed", "at": rec["at"], "end": now(), "msg": "You stopped the drawing of the shape."}
            try:
                with LOCK: STEP_PROC[part] = False
                live.shape(pd)  # an uploaded file: the loaded worker writes cad/part.step, and the run below finds it current
                for attempt in (1, 2):  # a build step that timed out because the PC was busy is no fault of the file: it runs once more
                    r = step_run(part, [sys.executable, "-m", "engine", str(pd.resolve()), "faces"])  # -m: Python keeps the compiled file
                    if r is None: return halted, False
                    if r.returncode == 0 or attempt == 2 or not TIMEOUT_RE.search(r.stdout + r.stderr): break
                    append_log(pd, "A build step timed out because the PC was busy; building once more", "cad")
                ok = r.returncode == 0 and (pd / "cad" / "part.step").is_file()
                tail = " | ".join((r.stdout + r.stderr).strip().splitlines()[-3:])[:300]
                res = {"state": "done" if ok else "failed", "at": rec["at"], "end": now(),
                       "msg": "" if ok else build_error(pd, r.returncode, tail, r.stdout)}
                if not ok: log("STEP build failed", part, f"exit {r.returncode}: {tail}")  # the detail stays in the server log; the page and the Activity log say it in words
            except (OSError, subprocess.TimeoutExpired) as ex:
                res = {"state": "failed", "at": rec["at"], "end": now(), "msg": "The 3D model took too long and was stopped. Your file is fine; try again in a moment." if isinstance(ex, subprocess.TimeoutExpired) else "The 3D model could not be built; try again."}
                log("STEP build could not run", part, repr(ex)); return res, False
            return res, not ok and not TIMEOUT_RE.search(tail)

        def work():
            mine, bad = [e] if e else [], None  # the changes this build answers for, the newest last; the record of the last one refused
            while True:
                at, seen = time.time(), made_from(pd); res, refused = build()
                with LOCK:
                    more, STEP_MORE[part] = STEP_MORE[part], []; moved = made_from(pd) != seen
                    if more or moved: mine, bad = mine + more, None
                    if not moved and res["state"] == "done": built_at(pd, at)
                    if not moved and not (refused and mine):
                        del STEP_MORE[part]; res = bad or res; wj(pd / ".console" / "step-export.json", res); break
                if not moved: events.failed(pd, mine.pop(), res["msg"]); bad = res  # the newest change goes back, and the part without it is built
            append_log(pd, "STEP built from cad/part.py" if res["state"] == "done" else res["msg"], "cad")
        t = threading.Thread(target=work, daemon=True)
        STEP_JOBS[part] = t  # registered before the record says running, so step_state never sees it ownerless
        wj(pd / ".console" / "step-export.json", rec)
        t.start()
    return 200, rec


BUILDING, MOVED = "The shape is still being built. Try again in a moment.", "The shape was changed meanwhile. Try again in a moment."
UNBUILT = "The shape could not be built after its last change. Undo that change or repair it first."
SLOW = "The shape took over five minutes to build and was stopped."


def built_at(pd, at, moved=False):
    """The times of cad/part.step and cad/props.json after a good build begun at `at`. A build that found them current leaves them as they were, though their source is newer: they count from now on.
    moved: the source changed while it was built, so what was written is of the shape before, whatever its time says."""
    for f in (pd / "cad" / "part.step", pd / "cad" / "props.json"):
        if f.is_file() and (moved or f.stat().st_mtime < at): t = at - 10 if moved else at; os.utime(f, (t, t))  # 10: past the seconds step_old lets a zip be off


def fresh_shape(pd, mine=False):
    """Builds cad/part.step again when the shape on disk is the one before the last change: "" when it is the present one, else why it is not, in one sentence for the user.
    mine: asked by the part's own check, which has done its solve, so nothing else builds it."""
    for _ in range(3):  # a shape changed while it was built is built once more
        if (t := STEP_JOBS.get(pd.name)) and t.is_alive():  # it is being built
            t.join(300)
            if t.is_alive(): return BUILDING
        if is_frame(pd) or not referrals.step_old(pd): return ""
        if not mine and job_live(pd): return BUILDING  # by the check
        at, seen = time.time(), made_from(pd)
        try: bad = subprocess.run([sys.executable, "-m", "engine", str(pd.resolve()), "faces"], cwd=APP_DIR, stdin=subprocess.DEVNULL, capture_output=True, timeout=300).returncode
        except subprocess.TimeoutExpired: return SLOW
        moved = made_from(pd) != seen
        if moved or not bad: built_at(pd, at, moved)
        if not moved: return UNBUILT if bad or referrals.step_old(pd) else ""
    return MOVED


NO_MATERIAL = "not chosen yet"


def graded(m):
    """A metal by its family name alone cannot be quoted: the paper says that the grade is missing, and never picks one."""
    return f"{m} (grade not given)" if re.match(r"(?i)(stainless|steel|alumin|titanium|brass|bronze|copper|cast iron|iron)", m) and not re.search(r"\d", m) else m


def body_materials(pd, su, main):
    """The material for the papers of a shop. A file of several bodies names every body with its own; one without says so and never gets the material of another. A mating part with a STEP file of its own is no body of this file."""
    name = lambda m: graded(str((m.get("name") if isinstance(m, dict) else m) or "not given")); su = su if isinstance(su, dict) else {}; k = su.get("part_solid")
    if not isinstance(k, int): return main
    by = {k: main, **{p["solid"]: name(p.get("material")) for p in su.get("mating_parts") or [] if isinstance(p, dict) and isinstance(p.get("solid"), int) and not p.get("step")}}; n = max(*by, (rj(pd / "cad" / "props.json", {}) or {}).get("solids") or 1)
    all_ = [by.get(i, "not given") for i in range(1, n + 1)]; return main if set(all_) == {main} else ", ".join(f"body {i} {m}" for i, m in enumerate(all_, 1))


def mass_of(pd, su, main):
    """The mass (kg) of the STEP file where props_of does not say it: a thin sheet, and several bodies with a material each. None when a body has no material or the file is not measured."""
    import assembly, materials
    su = su if isinstance(su, dict) else {}; P = rj(pd / "cad" / "props.json", {}) or {}; vol = P.get("volume_mm3"); k = su.get("part_solid")
    if is_frame(pd) or referrals.step_old(pd, 2) or not isinstance(vol, (int, float)): return None
    def rho(m):
        try: r = materials.fill(m).get("density_t_mm3") if m else None
        except (ValueError, TypeError): r = m.get("density_t_mm3") if isinstance(m, dict) else None
        return r if isinstance(r, (int, float)) else None
    m = su.get("material") or main
    if not k:
        sh = su.get("shell"); sh = sh if isinstance(sh, dict) else {}; t = sh.get("thickness_mm"); L = [f for f in rj(pd / "cad" / "faces.json") or [] if isinstance(f, dict)]; on = sh.get("faces")
        if not vol and P.get("solids") == 0 and isinstance(t, (int, float)) and L: vol = t * sum(f.get("area_mm2") or 0 for f in L if on == "all" or f.get("id") in (on if isinstance(on, list) else ()))  # drawn as a surface
        return vol * rho(m) * 1000 if vol and rho(m) else None
    A = assembly.load(str(pd)); V = {s["solid"]: s["volume_mm3"] for s in (A or {}).get("solids", []) if s.get("file") == "PART"}
    by = {k: rho(m), **{p["solid"]: rho(p.get("material")) for p in su.get("mating_parts") or [] if isinstance(p, dict) and isinstance(p.get("solid"), int) and not p.get("step")}}
    return sum(v * by[s] for s, v in V.items()) * 1000 if V and len(V) == P.get("solids") and all(by.get(s) for s in V) else None


def draw_facts(pd):
    """What the title block of the part's drawing says."""
    brief, su = rj(pd / "brief.json"), rj(pd / "setup.json"); brief = brief if isinstance(brief, dict) else {}; m = su.get("material") if isinstance(su, dict) else None
    m = (m.get("name") if isinstance(m, dict) else None) or brief.get("material"); m = m.get("name") if isinstance(m, dict) else m; k = referrals.chosen(pd); kg = (props_of(pd, brief) or {}).get("mass_kg")
    import dfm
    o = {k: v for k, v in order_of(brief).items() if k != "qty"}; kg = kg or mass_of(pd, su, m)
    return {**({"order": o} if o else {}), "name": str(title_of(pd.name, brief) or pd.name), "step": f"{pd.name}.step", "material": body_materials(pd, su, graded(str(m))) if m else NO_MATERIAL, "process": dfm.NAMES[k] if k else "not chosen yet",
            "mass": "not known" if not kg else f"{kg:.3g} kg" if kg >= 1 else f"{1000 * kg:.3g} g"}


def drawings(pd):
    """The files of the part's drawing while it is of the shape, material and process the part has now."""
    fs = [f for f in (pd / "export" / "part-drawing.pdf", pd / "export" / "part-drawing.dxf") if f.is_file()]
    return [f.relative_to(pd).as_posix() for f in fs] if fs and not any(geom_newer(pd, ref=f) for f in fs) and rj(pd / ".console" / "drawing.json") == draw_facts(pd) else []


def write_drawing(pd):
    """The overview drawing of the part for an order, export/part-drawing.pdf and .dxf (drawing.py): what the MCP tool export_part does with "drawing". The page waits for it, some seconds."""
    if is_frame(pd): return 409, {"error": "A frame is made of bars, so there is no drawing of it."}
    if not (pd / "cad" / "part.step").is_file(): return 409, {"error": "This part has no shape yet."}
    with LOCK:
        if pd.name in DRAW_JOBS: return 409, {"error": "The drawing is being made already."}
        DRAW_JOBS.add(pd.name)
    try:
        if job_live(pd): return 409, {"error": "A check is running. The drawing can be made when it ends."}
        seen = made_from(pd)
        if why := fresh_shape(pd): return 409, {"error": why}
        t = time.time(); f = pd / ".console" / "drawing.json"; f.parent.mkdir(exist_ok=True); f.unlink(missing_ok=True); new = f.with_name("drawing-new.json"); wj(new, draw_facts(pd))
        r = subprocess.run([sys.executable, str(APP_DIR / "drawing.py"), str(pd), str(new)], cwd=APP_DIR, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        if made_from(pd) != seen: return 409, {"error": MOVED}
        if not r.returncode:
            for x in ("pdf", "dxf"): os.utime(pd / "export" / f"part-drawing.{x}", (t, t))  # a shape changed meanwhile is a later one
            new.replace(f); return 200, {"files": drawings(pd)}
        log("drawing failed", pd.name, f"exit {r.returncode}: {(r.stdout + r.stderr)[-600:]}"); return 500, {"error": "The drawing could not be made of this shape. Send the STEP file alone."}
    except subprocess.TimeoutExpired: return 500, {"error": "The drawing took over five minutes and was stopped. Send the STEP file alone."}
    finally: DRAW_JOBS.discard(pd.name)


def look_dfm(pd, mine=False):
    """The manufacturing check of the part as it stands (dfm.py), waited for: the page's button and every full check of a part with a chosen process (jobs.py) run it. A check that could not run leaves its reason in .console/dfm-run.json."""
    f, rec = pd / ".console" / "dfm-run.json", {"at": now(), "run": oskit.process()}
    f.parent.mkdir(exist_ok=True); wj(f, {"state": "running", **rec})
    try:
        why = fresh_shape(pd, mine); t = time.time(); why = why or (MOVED if not is_frame(pd) and referrals.step_old(pd) else "")
        if why: msg = why
        else:
            r = subprocess.run([sys.executable, str(APP_DIR / "dfm.py"), str(pd)], cwd=APP_DIR, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
            n = re.search(r"has (\d+) solids", r.stdout)
            msg = "" if r.returncode in (0, 1) else (f"This part is {n[1]} separate bodies; only one body can be looked at." if n and n[1] != "0" else "This part has no solid body to look at." if n else "It could not be worked out on this shape.")
            if not msg: os.utime(pd / "dfm.json", (t, t))  # about the shape at its start: a change made meanwhile is newer
            if msg: log("DFM check failed", pd.name, f"exit {r.returncode}: {r.stdout[-600:]} {r.stderr[-300:]}")
    except subprocess.TimeoutExpired: msg = "It took longer than 10 minutes, so it was stopped."
    except OSError as ex: msg = "It could not be started; try again."; log("DFM check could not run", pd.name, repr(ex))
    wj(f, {"state": "failed" if msg else "done", "at": rec["at"], "end": now(), "msg": msg})
    if msg: append_log(pd, f"The check of how it is made did not run: {msg}", "dfm")


def dfm_run(pd):
    """That check's record for the page, None when there is nothing to say: one that ended says it in dfm.json, one whose process is gone is over."""
    f = pd / ".console" / "dfm-run.json"; r = rj(f)
    if not isinstance(r, dict) or r.get("state") not in ("running", "failed"): return None
    if r["state"] == "running": return {"state": "running"} if oskit.alive(r.get("run")) else None
    return None if geom_newer(pd, ref=f) or dfm_of(pd) else {"state": "failed", "msg": r.get("msg", "")}


def looks_dfm(pd):
    """look_dfm, and again as long as somebody asked for it meanwhile."""
    try:
        while True:
            look_dfm(pd)
            with LOCK:
                if not DFM_JOBS[pd.name]: del DFM_JOBS[pd.name]; return
                DFM_JOBS[pd.name] = False
    except BaseException: DFM_JOBS.pop(pd.name, None); raise


def start_dfm(part):
    """POST /dfm: looks at how the part is made, in the background; dfm.json holds what it found."""
    pd = PARTS / part
    if job_live(pd): return 409, {"error": "A check is running. It looks at this too when it ends."}
    if is_frame(pd): return 409, {"error": "A frame is made of bars, so there is no shape to look at."}
    if not (pd / "cad" / "part.step").is_file(): return 409, {"error": "This part has no shape yet."}
    with LOCK:
        if part in DFM_JOBS: DFM_JOBS[part] = True; return 200, {"ok": True}  # a limit or the process may have changed since that look began: it looks once more
        DFM_JOBS[part] = False
        threading.Thread(target=looks_dfm, args=(pd,), daemon=True).start()
    return 200, {"ok": True}


def step_state(pd):
    """The STEP build record. "running" with no live build behind it (the server restarted mid-build) is settled from the
    files, so no page says "Building the 3D model" for ever."""
    f = pd / ".console" / "step-export.json"
    rec, t = rj(f), STEP_JOBS.get(pd.name)
    if not isinstance(rec, dict) or rec.get("state") != "running" or (t and (t.ident is None or t.is_alive())):
        return rec
    rec = rj(f)  # a build that just ended has written its final record
    if rec.get("state") != "running":
        return rec
    ok = (pd / "cad" / "part.step").is_file() and (pd / "cad" / "props.json").is_file()
    return {**rec, "state": "done" if ok else "failed", "msg": "" if ok else "The 3D model build was interrupted. Upload the STEP file again."}


STEP_STUB = contract.STEP_STUB  # cad/part.py of an uploaded part


def step_error(data):
    """(status, message) if these bytes are not an acceptable STEP upload, else None."""
    if len(data) > MAX_UPLOAD:
        return 413, "file too large (50 MB max)"
    if not data.strip():
        return 400, f"the file is empty ({len(data)} bytes): export the STEP file again"
    if not data.lstrip(b"\xef\xbb\xbf \r\n\t").startswith(b"ISO-10303-21"):
        return 400, "this is not a STEP file (it must start with ISO-10303-21)"
    if b"END-ISO-10303-21" not in data[-4096:]:  # every complete STEP file ends with this line: a file cut off in export, copy or download does not
        return 400, "this STEP file is incomplete: it does not end with END-ISO-10303-21. Export it again"


def save_step(pd, data, name=""):
    """Store a checked STEP upload as the part (name "") or as a mating part."""
    (pd / "inputs").mkdir(exist_ok=True)
    (pd / "cad").mkdir(exist_ok=True)
    (pd / "inputs" / "part.new").write_bytes(data)
    os.replace(pd / "inputs" / "part.new", pd / "inputs" / (f"{name}.step" if name else "part.step"))
    if not name:
        (pd / "cad" / "part.py").write_text(STEP_STUB)
        (pd / "cad" / "params.json").unlink(missing_ok=True)  # the dimensions of direct edits belong to the file they were made on


def upload_mating(part, name, data, filename=""):
    """STEP or IGES picked for a mating part: saved as inputs/<name>.step. A file that is there is never overwritten: a step back in History may need it, so another one of the same name is stored as name_2."""
    pd = PARTS / part
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name) or name == "part":
        return 400, {"error": "A mating part name uses letters, digits, - and _ (40 characters at most)."}
    setup = rj(pd / "setup.json")
    mps = setup.get("mating_parts") if isinstance(setup, dict) else None
    if any(isinstance(m, dict) and m.get("name") == name for m in mps or []):
        return 409, {"error": f"A mating part named {name} is already in the setup."}
    data, no = filetypes.as_step(data, filename)
    if no:
        return 400, {"error": no}
    if bad := step_error(data):
        return bad[0], {"error": bad[1][0].upper() + bad[1][1:] + "."}
    used, first, n = {m.get("name") for m in mps or [] if isinstance(m, dict)}, name, 1
    while name in used or (f := pd / "inputs" / f"{name}.step").is_file() and f.read_bytes() != data: n += 1; name = f"{first[:36]}_{n}"
    save_step(pd, data, name)
    append_log(pd, f"Mating STEP uploaded in the console: {name} ({len(data)} bytes)", "cad")
    return 200, {"ok": True, "name": name}


def can_upload_step(pd):
    """The console upload never overwrites CAD source the AI wrote. Direct edits of an upload (stepedit.py) go with the file they were made on; Undo brings both back."""
    f = pd / "cad" / "part.py"; t = f.read_text(encoding="utf-8", errors="replace") if f.is_file() else STEP_STUB
    return t == STEP_STUB or stepedit.is_edit(t)


def is_sample(pd):
    """The part's uploaded STEP is the sample bar, not the user's design. CAD source the AI wrote replaces it."""
    if not can_upload_step(pd):
        return False
    f, s = pd / "inputs" / "part.step", APP_DIR / "console" / "static" / "sample-block.step"
    return f.is_file() and f.stat().st_size == s.stat().st_size and f.read_bytes() == s.read_bytes()


def use_block(pd, size):
    """"Make a block by size" is the sample bar stretched, so its faces and 3D view are the shipped ones scaled:
    no CAD library needed."""
    src = APP_DIR / "console" / "sample-block"
    faces, props, viz = (rj(src / f) for f in ("cad/faces.json", "cad/props.json", "viz/cad.json"))
    k = [v / s for v, s in zip(size, props["bbox"][1])]
    scale = lambda xs: [x * k[i % 3] for i, x in enumerate(xs)]
    for f in faces:
        a = max(range(3), key=lambda i: abs(f["normal"][i]))  # the face's own axis; its area spans the other two
        f["area_mm2"] = size[a - 1] * size[a - 2]
        f["centroid"], f["bbox"] = scale(f["centroid"]), scale(f["bbox"])
    props.update(volume_mm3=size[0] * size[1] * size[2], bbox=[[0.0, 0.0, 0.0], size])
    viz["vertices"] = scale(viz["vertices"])
    for f, v in (("cad/faces.json", faces), ("cad/props.json", props), ("viz/cad.json", viz)):
        (pd / f).parent.mkdir(exist_ok=True)
        wj(pd / f, v)
    (pd / "cad" / "facemap.json").unlink(missing_ok=True)  # the shipped face list starts over: no ids carried from the part before
    shutil.copyfile(pd / "inputs" / "part.step", pd / "cad" / "part.step")
    return build_done(pd)


def upload_step(part, data, block="", filename=""):
    """STEP or IGES file dropped in the console (no AI needed): save it, then build faces and the 3D view.
    block is "L,W,T" in mm when data is the console's own "Make a block by size" STEP."""
    pd = PARTS / part
    if not can_upload_step(pd):
        return 409, {"error": "This part's CAD was made by " + AI_NAME + ", so the console will not overwrite it."}
    data, no = filetypes.as_step(data, filename)
    if no:
        return 400, {"error": no}
    if bad := step_error(data):
        return bad[0], {"error": bad[1][0].upper() + bad[1][1:] + "."}
    try:
        size = [float(v) for v in block.split(",")] if block else None
    except ValueError:
        size = []
    if size is not None and not (len(size) == 3 and all(0.5 <= v <= 2000 for v in size)):
        return 400, {"error": "A block needs a length, width and thickness from 0.5 to 2000 mm."}
    t = STEP_JOBS.get(part)
    if t and t.is_alive():
        return 409, {"error": "A STEP build is already running for this part."}
    mj = mcp_job(pd)
    if _alive(SOLVES, part) or (mj and mj[0] in ("queued", "running")):  # the run reads this geometry: it would mix two shapes
        return 409, {"error": "A solve is running for this part. Stop it first."}
    if is_sample(pd):
        with events.writes(pd, "user", "Sample part set aside"): set_aside_sample(pd)
    with events.writes(pd, "user", "STEP file uploaded", opens=True): save_step(pd, data)
    append_log(pd, f"STEP uploaded in the console ({len(data)} bytes)", "cad")
    if data == (APP_DIR / "console" / "static" / "sample-block.step").read_bytes():
        return use_sample(pd)
    return use_block(pd, size) if size else export_step(part)


def set_aside_sample(pd):
    """The user's own STEP replaces the sample bar: its setup (face ids) and results do not describe the new part.
    Moved, not deleted, to .console/sample-run/."""
    old = pd / ".console" / "sample-run"
    shutil.rmtree(old, ignore_errors=True)
    old.mkdir(parents=True)
    for n in ("setup.json", "results.json", "report.md", "fea", "viz", "pics", "analyses", "export", "optimize", "dfm.json",
              "recon.json", "cad/part.step", "cad/faces.json", "cad/facemap.json", "cad/props.json", ".console/solve.json"):
        if (pd / n).exists():
            (old / n).parent.mkdir(parents=True, exist_ok=True)
            os.replace(pd / n, old / n)


def use_sample(pd):
    """The sample block never changes, so its `engine.py faces` output ships in console/sample-block/: no CAD library needed."""
    for f in ("cad/part.step", "cad/faces.json", "cad/props.json", "viz/cad.json"):
        (pd / f).parent.mkdir(exist_ok=True)
        (pd / f).write_bytes((APP_DIR / "console" / "sample-block" / f).read_bytes())
    (pd / "cad" / "facemap.json").unlink(missing_ok=True)  # the shipped face list starts over: no ids carried from the part before
    return build_done(pd)


def build_done(pd):
    rec = {"state": "done", "at": now(), "end": now(), "msg": ""}
    (pd / ".console").mkdir(exist_ok=True)
    wj(pd / ".console" / "step-export.json", rec)
    return 200, rec


THIS = type("Console", (), {"__getattr__": lambda self, n: globals()[n]})()  # this module as studio.py and cadlink.py use it, under whatever name it was loaded
SOLVES = {}  # part -> Popen of the console solve (a user-started engine run)
SOLVE_WATCH = {}  # part -> thread that writes the solve's final state after the engine exits


def _alive(d, k):
    p = d.get(k)
    return bool(p and p.poll() is None)


def unknown_process(p):
    import dfm
    return f"{p[:60]} is not a process Ratchet has rules for. Choose one of these: {', '.join(dfm.NAMES.values())}."


def one_dir(pd, was, S):
    """The layer check reads the direction from the setup, the manufacturing check from the brief first. One that is set in the setup counts for both, so the brief's own goes; the block that is taken out leaves its direction there."""
    f = pd / "brief.json"; b = rj(f); of = lambda x: ((x or {}).get("fdm") or {}).get("build_dir") if isinstance((x or {}).get("fdm"), dict) else None
    a, c = of(was), of(S)
    if not isinstance(b, dict) or a == c: return
    d = {k: v for k, v in (b.get("dfm") or {}).items() if k != "build_dir"}
    if not c: d = {"build_dir": a, **d, **({"build_dir": x} if (x := (b.get("dfm") or {}).get("build_dir")) else {})}
    by = [k for k in b.get("dfm_by_check") or [] if k != "build_dir" or not c]
    wj(f, {**{k: v for k, v in b.items() if k not in events.PRINT}, **({"dfm": d} if d else {}), **({"dfm_by_check": by} if by else {})})


def save_dir(part, v):
    """The page's one control for the direction the layers stack in: afterwards both checks have it, whoever set one of them before."""
    pd = PARTS / part; S = rj(pd / "setup.json"); fd = S.get("fdm") if isinstance(S, dict) else None
    if isinstance(fd, dict) and same_way(fd.get("build_dir") or [0, 0, 1], v) is not True:
        T = [{**x, "fdm": {**fd, "build_dir": v}} for x in (S, ui_setup(pd)) if isinstance(x, dict)]
        return save_setup(part, {"setup": T[0], **({"ui": T[1]} if len(T) > 1 else {})})
    with LOCK, events.writes(pd, "user"):
        b = rj(pd / "brief.json"); d = {k: x for k, x in (b.get("dfm") or {}).items() if k != "build_dir"}; by = [k for k in b.get("dfm_by_check") or [] if k != "build_dir"]
        if not isinstance(fd, dict) or not fd.get("build_dir"): d["build_dir"] = v
        wj(pd / "brief.json", {**{k: x for k, x in b.items() if k not in events.PRINT}, **({"dfm": d} if d else {}), **({"dfm_by_check": by} if by else {})})
    return 200, {"ok": True}


DFM_KEYS = ("inside_corner_r_mm", "corner_r_depth_ratio", "min_wall_mm", "min_hole_d_mm")


def dfm_limits(fields, errors):
    """A shop's own limits from the fields dfm_<key>: the brief's "dfm" block, only for what is filled in."""
    dfm = {}
    for k in DFM_KEYS:
        v = (fields.get("dfm_" + k) or "").strip()
        if v:
            try:
                dfm[k] = float(v)
                if not (dfm[k] > 0 and math.isfinite(dfm[k])):
                    raise ValueError
            except ValueError:
                errors["dfm_" + k] = "Must be a number above 0."
    sd = (fields.get("dfm_setup_dirs") or "").strip()
    if sd:
        dirs = []
        for t in re.split(r"[\s,;]+", sd.lower()):
            m = re.fullmatch(r"([+-]?)([xyz])", t)
            if not m:
                errors["dfm_setup_dirs"] = "Use axis directions like +z, -z, +x."
                break
            dirs.append([(-1 if m[1] == "-" else 1) * int(m[2] == a) for a in "xyz"])
        else:
            dfm["setup_dirs"] = dirs
    return dfm


def save_brief(part, body):
    """Edit the brief's process, required safety factor, extra analyses and shop limits from the part's page; other brief keys stay."""
    f = PARTS / part / "brief.json"
    brief = rj(f) if f.is_file() else None
    if not isinstance(brief, dict):
        return 404, {"error": "this part has no brief"}
    import dfm
    errors = {}
    if "build_dir" in body:
        v = body["build_dir"]
        if not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v) and any(v)): return 422, {"error": "A direction is three numbers, not all 0."}
        return save_dir(part, v)
    if "supports" in body:
        if not isinstance(body["supports"], bool): return 422, {"error": "supports is true or false."}
        brief["dfm"] = {**(brief.get("dfm") or {}), "supports": body["supports"]}
        if by := [k for k in brief.pop("dfm_by_check", None) or [] if k != "supports"]: brief["dfm_by_check"] = by
    if "process" in body:
        proc = body["process"]
        if not isinstance(proc, str) or len(proc) > 20000:
            errors["process"] = "Too long."
        elif not (p := proc.strip()):
            brief.pop("process", None); brief.pop("process_key", None)
        elif not dfm.chosen({"process": p}):
            errors["process"] = unknown_process(p)
        elif key := next((k for k, n in dfm.NAMES.items() if p.lower() in (k, n.lower())), None):  # chosen from the list; the user's own words for the same process stay, they say more (laser or waterjet)
            if dfm.chosen({**brief, "process_key": None}) != key: brief["process"] = dfm.NAMES[key]
            brief["process_key"] = key
        else:
            brief["process"] = p; brief.pop("process_key", None)
    if "objective" in body:
        if not isinstance(body["objective"], str) or len(body["objective"]) > 20000:
            errors["objective"] = "Too long."
        else:
            brief["objective"] = body["objective"].strip()
    if "sf_required" in body:
        v = body["sf_required"]
        if v in (None, ""):
            brief.pop("sf_required", None)
        else:
            try:
                sf = float(v)
                if not (sf >= 1 and math.isfinite(sf)):
                    raise ValueError
                brief["sf_required"] = sf
            except (TypeError, ValueError):
                errors["sf_required"] = "Must be a number of at least 1."
    if "analyses" in body:
        an = body["analyses"]
        if not isinstance(an, list) or not all(a in ("fatigue", "modal", "buckle") for a in an):
            errors["analyses"] = "Choose from fatigue, modal and buckle."
        elif an:
            brief["analyses"] = list(dict.fromkeys(an))
        else:
            brief.pop("analyses", None)
    if sent := [k for k in (*DFM_KEYS, "setup_dirs") if "dfm_" + k in body]:   # the shop's own limits; one sent empty goes back to the usual number
        own = {k: v for k, v in (brief["dfm"] if isinstance(brief.get("dfm"), dict) else {}).items() if k not in sent}
        own.update(dfm_limits({"dfm_" + k: str(body["dfm_" + k]) for k in sent}, errors))
        if own:
            brief["dfm"] = own
        else:
            brief.pop("dfm", None)
    if "order" in body:
        brief["order"] = order_of({"order": {**order_of(brief), **(body["order"] if isinstance(body["order"], dict) else {})}}, errors)
        if not brief["order"]: brief.pop("order")
    if errors:
        return 422, {"error": " ".join(errors.values()), "errors": errors}
    with LOCK, events.writes(PARTS / part, "user") as w:  # another process is a step in History
        wj(f, brief)
    return 200, {"ok": True, "event": (w["event"] or {}).get("id"), "process": brief.get("process", ""), "objective": brief.get("objective", ""), "sf_required": brief.get("sf_required"), "analyses": brief.get("analyses", [])}


def save_setup(part, body):
    """Check a setup with `engine.py check` (stdin, nothing written), then save it as setup.json unless check_only."""
    pd = PARTS / part
    S = body.get("setup")
    if not isinstance(S, dict) or len(json.dumps(S)) > 200000:
        return 400, {"error": "setup must be a JSON object under 200 kB"}
    if (bad := contract.formula_string(S)) is not None:  # the engine evaluates '=expr' strings: refused before the engine check runs
        return 422, {"errors": [f"string values starting with '=' are not allowed ({bad[:60]!r}); use numbers"]}
    import dfm
    proc = body.get("process")
    if proc is not None and proc not in list(dfm.NAMES): return 422, {"errors": [unknown_process(str(proc)[:80])]}
    contract.upper_all(S); S, _ = events.renewed(pd, S)
    for attempt in (1, 2):  # a check that times out because the PC is busy is no fault of the user: it runs once more before they are told
        try:
            r = check.run(pd, S)
            break
        except (OSError, subprocess.TimeoutExpired) as e:
            log("setup check could not run", part, repr(e))
            if isinstance(e, subprocess.TimeoutExpired) and attempt == 1: continue
            cause = "it did not finish in time because the PC is busy, for example with a solve" if isinstance(e, subprocess.TimeoutExpired) else f"the checker did not start ({e.strerror or type(e).__name__})"
            return 500, {"error": f"The setup check could not run: {cause}. Your edit is kept in this browser and tried again."}
    if r.returncode:
        errs = [l[7:] for l in r.stdout.splitlines() if l.startswith("ERROR: ")] or [" | ".join((r.stdout + r.stderr).strip().splitlines()[-3:])[:300] or f"check failed (exit {r.returncode})"]
        # an unfinished setup (no supports yet, a load without a size) still saves as it is on the screen; only a solve needs it complete
        if body.get("check_only") == "ask": return 200, {"ok": False, "errors": contract.mistakes(errs)}  # a menu asks what would clash: "no" is an answer, not a failed request, and what is only still to do is no clash
        if body.get("check_only"): return 422, {"errors": errs}
        if wrong := contract.mistakes(errs): return 422, {"errors": wrong}  # what is only still to do does not stand in front of the mistake
    if body.get("check_only"):
        return 200, {"ok": True, "saved": False}
    with LOCK:
        if _alive(SOLVES, part):
            return 409, {"error": "A solve is running for this part. Stop it first."}
        f = pd / "setup.json"
        (pd / ".console").mkdir(exist_ok=True)
        prev = rj(f) if f.is_file() else None
        if "based_on" in body and isinstance(prev, dict) and setup_key(pd) != body["based_on"] and (L := events.lines_of({"setup": prev}, {"setup": S})):  # another window saved since this edit began: the user chooses, nothing is written
            return 412, {"error": "The setup was changed in another window while you edited it.", "setup": prev, "lines": L, "setup_key": setup_key(pd)}
        had = own_results(pd) is not None  # the shown results were this part's before this edit
        if isinstance(prev, dict):
            shutil.copyfile(f, pd / ".console" / "setup.prev.json")
        contract.stamp_check_basis(S, prev)  # a hand-calc target remembers the loads it was computed for
        with events.writes(pd, "user", str(body.get("what") or "")[:120]) as w:  # what: the page's words for a row turned off, which leaves setup.json as a removed one does
            wj(f, S); one_dir(pd, prev, S)
            # suppressed items never reach setup.json; the console keeps them beside it, in the same step of History, so a reload still lists them and Undo brings them back
            ui, uf = body.get("ui"), pd / events.UI
            if isinstance(ui, dict) and len(json.dumps(ui)) <= 200000: wj(uf, {"setup": S, "ui": ui})
            else: uf.unlink(missing_ok=True)
            # what the setup of another analysis of this part had: the Studio page puts it back when the user returns to that one (static/studio/switch.js)
            if isinstance(kept := body.get("kept"), dict) and len(json.dumps(kept)) <= 400000: wj(pd / events.KEPT, kept)
            if proc and isinstance(brief := rj(pd / "brief.json"), dict): wj(pd / "brief.json", {**brief, "process": dfm.NAMES[proc], "process_key": proc})  # a new part that starts like the last one (static/studio/last.js): all of it is one step
        studio.setup_saved(THIS, pd, w["event"])  # an open live page gets its stress solved again; it reads both files
        append_log(pd, "Setup saved from the console", "console")
        # results on disk are for an older setup until the next done solve; probes are post-processing, so a probe-only change keeps them current
        solve_keys = lambda s: {k: v for k, v in s.items() if k != "probes"} if isinstance(s, dict) else s
        # the marker keeps the setup the results were solved with, so saving that setup back clears it
        mk = pd / ".console" / "setup-unsolved.json"
        old = rj(mk) if mk.is_file() else None
        base = old.get("solved") if isinstance(old, dict) else solve_keys(prev)
        own = had or bool(isinstance(old, dict) and old.get("own"))
        if ((pd / ".console" / "solve.json").is_file() or (had and results_mismatch(pd))) and base != solve_keys(S):
            wj(mk, {"at": now(), "solved": base, "own": own})
        elif old is not None and (base == solve_keys(S) if base is not None else not results_mismatch(pd)):
            mk.unlink(missing_ok=True)
        if isinstance(prev, dict) and prev.get("mesh") != S.get("mesh"):
            append_log(pd, "mesh settings changed from the console", "console")
    return 200, {"ok": True, "saved": True, "setup_key": setup_key(pd), "event": (w["event"] or {}).get("id")}


def log_rows(pd):
    try:
        return (pd / "log.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def queue_wait(pd, at):
    """Seconds a run started at `at` (ISO) waited in the engine queue behind another part's run: the engine logs
    "[queue] waiting ..." then "[queue] our turn" (log.jsonl, timestamped). 0 when it never waited."""
    try:
        t0, waited, turn = datetime.fromisoformat(at).timestamp(), False, None
        for raw in (pd / "log.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                e = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(e, dict) or e.get("step") != "queue" or datetime.fromisoformat(e.get("t", "")).timestamp() < t0 - 1:
                continue
            ev = e.get("ev")
            if ev == "queue-wait": waited, turn = True, None
            elif ev == "queue-turn" and waited: turn = datetime.fromisoformat(e["t"]).timestamp()
        return max(0, round(turn - t0)) if turn else 0
    except (OSError, ValueError, TypeError):
        return 0


def drop_run_lines(pd, n0):
    """A run that ends as not used: the engine's own feed lines written after line n0 go (its mesh and results numbers are
    not this setup's). Console lines (the start, saves) stay."""
    rows = log_rows(pd)
    keep = rows[:n0]
    for raw in rows[n0:]:
        try:
            if json.loads(raw).get("step") == "console":
                keep.append(raw)
        except (ValueError, AttributeError):
            pass
    try:
        (pd / "log.jsonl").write_text("".join(r + "\n" for r in keep), encoding="utf-8")
    except OSError:
        pass


def run_lines_disagree(pd, n0):
    """True when a node count the engine logged after line n0 is not the node count stored in results.json for that level."""
    lv = (rj(pd / "results.json") or {}).get("levels") or {}
    for raw in log_rows(pd)[n0:]:
        try:
            m = re.match(r"\[(coarse|fine)\] (\d+) nodes", json.loads(raw).get("msg", ""))
        except (ValueError, AttributeError):
            continue
        if m and (lv.get(m[1]) or {}).get("nodes") not in (None, int(m[2])):
            return True
    return False


def results_line(pd):
    """One feed line with the stored result's own numbers (mesh sizes, peak stress, convergence, SF), so the feed and Details agree."""
    r = rj(pd / "results.json") or {}
    if not isinstance(r, dict):
        return ""
    lv, sf, out = r.get("levels") or {}, r.get("sf") or {}, []
    for k in ("coarse", "fine"):
        if (n := (lv.get(k) or {}).get("nodes")) is not None:
            out.append(f"{k} mesh {n:,} nodes")
    if isinstance(sf.get("stress_MPa"), (int, float)):
        out.append(f"verdict stress {sf['stress_MPa']:.4g} MPa")
    if isinstance(c := (r.get("change_pct") or {}).get("verdict", (r.get("change_pct") or {}).get("vm_max")), (int, float)):  # "verdict": judged with criteria.exclude
        out.append(f"coarse to fine {abs(c):.2g}%" + (" (converged)" if r.get("converged") else " (not converged)"))
    if near := contract.closest(r): out.append(f"closest to its limit: {near}")
    if isinstance(sf.get("value"), (int, float)): out.append(f"safety factor {'of the main part ' if near else ''}{sf['value']:.3g} (required {sf.get('required')})")
    return ("Stored results: " + ", ".join(out)) if out else ""


def lighter_msg(pd, rc, text=""):
    """What a finished "Remove material" run says when it is not a plain pass; '' leaves it to the words of every solve."""
    st = (pd / ".mcp" / "stage").read_text(encoding="utf-8").strip() if (pd / ".mcp" / "stage").is_file() else ""
    if rc == 1 and st == "topo": return "The layout did not settle, so the part was not changed. Keep a larger share, or allow more rounds."
    if rc == 1 and st == "dfm": return "The lighter part is ready, but it breaks a rule of how it is made. Make shows which."
    if rc == 1 and st == "export": return "The lighter part is ready, but one of its files failed its own check. Make shows which."
    if rc == 5 and st == "topo" and ">= target volume" in text: return "The faces with supports or loads and the ones to leave alone need more than that share. The part was not changed: keep a larger share."
    if rc == 5 and st == "recon" and "cannot reuse the setup's face ids" in text: return "A face with a support or load is missing on the lighter shape, so the part was not changed. Try another share or cutting direction."
    if rc in (2, 5) and st in ("topo", "recon") and not TIMEOUT_RE.search(text): return "No lighter part came out of this run, so the part was not changed. Try a larger share. The log has the details."
    return ""


def start_solve(part, body, job=""):
    """Run the saved setup.json (full or coarse) in the background through jobs.py, the same path as the MCP submit_job.
    Status in .console/solve.json; a mesh-only build's in .console/meshrun.json (run_file). job: "topology" on a part lighten.ready() prepared, "size" for the ranges in setup.optimize."""
    pd = PARTS / part
    mode, lighter = job or body.get("mode", "full"), job == "topology"
    if mode not in ("full", "coarse", "mesh") and not job:
        return 400, {"error": "mode must be full, coarse or mesh"}
    sj, so = run_file(pd, mode), pd / ".console" / "solve.out"
    args = ["frame"] if is_frame(pd) else [] if mode == "full" else [mode]
    more = {}
    def work():
        nonlocal proc
        rc = proc.wait()
        # the engine's own build step timing out is the PC being busy, not the user's setup: the console runs it once more before it says so
        if rc == 2 and not job and so.is_file() and TIMEOUT_RE.search(so.read_text(encoding="utf-8", errors="replace")):
            with LOCK:
                if (rj(sj, {}) or {}).get("state") == "stopped": return
                append_log(pd, "A step timed out because the PC was busy; running it once more", "console")
                drop_run_lines(pd, n0)
                (pd / ".mcp" / "progress.json").unlink(missing_ok=True)
                proc = check.launch(pd, args, {**live.lent(), **more}, so)
                SOLVES[part] = proc; wj(sj, {**(rj(sj, {}) or {}), "run": oskit.process(proc.pid)})
            rc = proc.wait()
        lines = [l for l in so.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()] if so.is_file() else []
        # the engine's node-limit refusal (engine.py cap_check) carries its numbers as fields: they go to solve.json as code and limit, and the words keep the rest
        nl_ = node_limit("\n".join(lines))
        lines = [NODE_LIMIT_RE.sub("", l) for l in lines]
        # an engine crash (a traceback) is our bug, not the mesh or the user's geometry: say so
        if rc not in (0, 1, 2, 5) and not any("ERROR" in l for l in lines): lines.append(f"ERROR: the {'mesh build' if mode == 'mesh' else 'solver'} ended unexpectedly: it was stopped from outside or crashed")  # the runner itself was ended: its last line of progress is not the reason
        bug = rc == 2 and any("unexpected failure" in l for l in lines)
        pre = {5: f"{contract.REFUSED} (invalid setup or over the mesh node limit): ", 2: ENGINE_BUG if bug else "Solver or mesher failed: ", 1: "Solved, but a check failed: "}.get(rc, f"The solver exited with code {rc}: ")
        with LOCK:  # jobs.py did it already, unless it was killed
            if mode != "coarse" and mode != "mesh" and (rj(sj, {}) or {}).get("state") != "stopped": jobs.close(pd, rc)
        # a result is this part's only when its loads are the saved setup's; otherwise the run is a failure, never Done
        said = lighter_msg(pd, rc, "\n".join(lines)) if lighter else lightest_msg(pd, rc) if job else ""
        if job == "size" and rc == 1: rc = 2  # no lighter one: the part and its result are as they were
        if lighter and rc == 1 and (pd / ".mcp" / "kept-prev").is_file(): rc = 5  # the layout did not settle: nothing was rebuilt
        off = (results_mismatch(pd) or material_mismatch(pd)) if rc in (0, 1) and mode != "mesh" else None  # a mesh-only run writes no result
        end_line = ""
        with LOCK:
            if (rj(sj, {}) or {}).get("state") == "stopped":
                return  # stop_solve already wrote the final status
            if off:  # the stored results are not this setup's: the run fails, and its feed lines go
                rc = 6
                msg = f"The run finished, but the stored results are not this setup's: {off}. Run the solve again."
                drop_run_lines(pd, n0)
            else:
                # a failed check is stated from the stored result in words; raw engine stdout (key=value, another run's numbers) never reaches the feed
                chk = check_fail_msg(rj(pd / "results.json"), solve_tol(pd), dfm_of(pd)) if rc == 1 else ""  # every failed check, not only the SF
                msg = "" if rc == 0 else (chk if chk else TIMEOUT_MSG if rc == 2 and TIMEOUT_RE.search("\n".join(lines)) else
                                              fail_cause("\n".join(lines)) if any(jobs.CRASHED in l for l in lines) else pre + end_words(lines))[:400]  # a crash is its own sentence: the lines before it would blame the mesh, and resolve_blocked would refuse the next try
                if job and rc: msg = said or (msg if rc == 1 else f"{msg} The part is as it was.")
                if c := (consistency(own_results(pd)) if mode != "mesh" else None):  # an untrusted result is not plain "Solved": the status and feed say why
                    msg = end_line = (f"Solved, but the result is inconsistent: verdict stress {c['verdict_mpa']:.4g} MPa vs results "
                                      f"{c['results_mpa']:.4g} MPa. Do not trust this verdict; check the setup and re-run.")
                if run_lines_disagree(pd, n0):  # the engine's progress numbers are not the stored result's: they go
                    drop_run_lines(pd, n0)
                if mode == "mesh":
                    mi = rj(pd / "fea" / "mesh" / "mesh.json") if rc == 0 else None
                    if isinstance(mi, dict):  # saved with the time it was built: the page reads it as "the built mesh" (bundle.mesh)
                        mqw = queue_wait(pd, rec["at"])  # the build time is the time since the run left the queue; the wait is its own number
                        wj(pd / ".console" / "mesh.json", {**mi, "at": now(), "took_s": max(1, round(time.time() - t0) - mqw), **({"queued_s": mqw} if mqw else {})})
                        msg = end_line = f"Mesh built: {mi.get('elements', 0):,} elements, {mi.get('nodes', 0):,} nodes. Nothing was solved."
                elif summ := results_line(pd):
                    append_log(pd, summ, "results")
            qw = queue_wait(pd, rec["at"])  # the queue wait is said apart from the run time, and kept out of the ETA ("took")
            res = {"state": "done" if rc in (0, 1) else "failed", "mode": mode, "at": rec["at"], "end": now(), "rc": rc, "msg": msg,
                   **(nl_ if rc == 5 else {}),  # the page reads code, never the words (fea-model.js nodeLimit)
                   **({"rejected": True} if rc == 5 else {}),  # exit 5: the setup was refused, so the saved setup is not a valid one (the tree marks it)
                   **({"queued_s": qw} if qw else {}),
                   "took": {**rec["took"], **({mode: max(1, round(time.time() - t0) - qw)} if rc in (0, 1) else {})}}
            wj(sj, res)  # a solve's own record, or a mesh build's own record: the two never share a file
            if res["state"] == "done" and (mode == "coarse" or mode != "mesh" and events.current(THIS, pd)):  # a change made while it ran is not solved
                (pd / ".console" / "setup-unsolved.json").unlink(missing_ok=True)
            append_log(pd, end_line or res["msg"] or "solve finished", "console")
        if job and rc not in (0, 1): studio.refresh(THIS, pd, None)
    with LOCK:
        if bad := next((d["text"] for d in events.damaged(pd) if "good" in d), None):
            append_log(pd, f"Solve not started: {bad}", "console")
            return 409, {"error": bad}
        if not (pd / "setup.json").is_file():
            append_log(pd, "Solve not started: this part has no saved setup yet", "console")
            return 409, {"error": "This part has no saved setup yet. Save a setup first."}
        import assembly
        if mode != "mesh" and (why := assembly.undecided(pd, rj(pd / "setup.json") or {})): return 409, {"error": why}
        if _alive(SOLVES, part) or settle(pd):
            append_log(pd, "Solve not started: a solve is already running for this part", "console")
            return 409, {"error": "A solve is already running for this part."}
        prior = rj(sj, {}) or {}
        if why := resolve_blocked(pd, prior) or (resolve_blocked(pd, rj(run_file(pd, "full"), {}) or {}) if mode == "mesh" else None):
            append_log(pd, f"Solve not started: {why}", "console")
            return 409, {"error": why}
        (pd / ".console").mkdir(exist_ok=True)
        prior_mesh_took = (rj(run_file(pd, "mesh"), {}) or {}).get("took") if mode != "mesh" else None
        prior_full_took = (rj(run_file(pd, "full"), {}) or {}).get("took") if mode == "mesh" else None
        for n in ("progress.json", "cancel", *(("rc", "stage") if job else ())): (pd / ".mcp" / n).unlink(missing_ok=True)  # the last run's state write is not this run's proof that its worker answered (worker_answered), nor is a stop asked of it this run's
        if mode != "mesh": run_file(pd, "mesh").unlink(missing_ok=True)  # a later solve never shows an earlier mesh build's line
        if (pd / "inputs" / "part.step").is_file() and not (pd / "cad" / "part.py").is_file() and not (pd / partzip.HELD).is_file():  # (with a script that waits for the user's click the run reads cad/part.step) an uploaded STEP part's CAD source is the stub: the engine refuses a run without it (exit 5)
            (pd / "cad").mkdir(exist_ok=True)
            (pd / "cad" / "part.py").write_text(STEP_STUB)
        # took: seconds of the last finished solve per mode, the time estimate for the next one (mesh duration kept in solve.json across meshrun unlinks)
        took0 = {**(prior_full_took or {}), **(prior_mesh_took or {}), **(prior.get("took") or {})}
        rec = {"state": "running", "mode": mode, "at": now(), "took": took0}
        next_s = (((rj(pd / "results.json") or {}).get("mesh_passes") or {}).get("next_s")) if mode == "full" and body.get("finer") else None  # the finer mesh the last check left out for its time (engine.py FINER)
        if next_s: rec["finer_s"] = next_s; more["RATCHET_FINER"] = "1"
        who = {"app": oskit.process()}  # who is there for the run (live_run): this app from here on, and the run's own process once it exists
        t0 = time.time()
        n0 = len(log_rows(pd))  # the engine's feed lines start after this line
        try:
            with events.locked(pd):
                wj(sj, {**rec, **who})
                if mode == "full" or job: jobs.set_aside(pd, job)
                proc = check.launch(pd, args, {**live.lent(), **more}, so)
                wj(sj, {**rec, **who, "run": oskit.process(proc.pid)})
        except OSError as e:
            log("solver could not start", part, repr(e)); jobs.keep_prev(pd)
            msg = "The solver could not start; try again."
            wj(sj, {**rec, "state": "failed", "end": now(), "msg": msg})
            return 500, {"error": msg}
        SOLVES[part] = proc
        SOLVE_WATCH[part] = threading.Thread(target=work, daemon=True)
        SOLVE_WATCH[part].start()
        append_log(pd, f"{'mesh build' if mode == 'mesh' else 'solve'} started from the console{'' if mode == 'mesh' else f' ({mode})'}, engine {engine_name()}", "console")
    return 200, rec


def lightest_msg(pd, rc):
    """What a "Find the lightest" run that changed nothing says; '' for one that found something."""
    if rc == 0: return ""
    R = rj(pd / "optimize" / "size.json") or {}; n = len(R.get("runs") or []); N = {str(c.get("name")) for c in R.get("constraints") or []}; more = bool(N - {"sf", "fatigue_n", "bf"}); f = more and all(re.fullmatch(r"f\d+", x) for x in N)   # f: only a first frequency to reach
    return {"no feasible run": f"None of the {n} shapes it tried {'reaches that frequency' if f else 'keeps every limit' if more else 'holds enough load before it folds' if 'bf' in N else 'is strong enough'}, so nothing was changed. Allow larger sizes{' or a lower frequency' if f else ' or a wider limit' if more else ''}.", "confirm failed": "No lighter shape passed the full check, so your sizes are as they were.",
            "no sensitivity": f"These dimensions change {'neither the weight nor the result' if f or 'bf' in N else 'neither the weight nor the stress'}, so nothing was changed."}.get(R.get("status"), "The search stopped without an answer, so your sizes are unchanged. The log has the details.")


def material_library():
    """The materials.py library as a list for the console picker: key (the name a setup resolves), family (the longest alias: "Aluminum 6061-T6", "Structural Steel (A36)"; the key when none), the numbers, and the Z strength of printed ones. Rubbers and materials that differ per direction follow ("special": true, no single E; "material" is what a setup takes). The user's own materials come last ("own": true, with their source and date)."""
    import materials
    return [{"key": k, "name": v["name"], "family": max((*v.get("aliases", ()), k), key=len), "aliases": v.get("aliases", []), "E_MPa": v["E_MPa"], "nu": v["nu"], "yield_MPa": v.get("yield_MPa"), "Sut_MPa": v["Sut_MPa"], "Suc_MPa": v.get("Suc_MPa"), "brittle": bool(v.get("brittle")),
             "density_t_mm3": v["density_t_mm3"], "z_strength_MPa": v.get("z_strength_MPa"), "verified": v["verified"],
             **{f: v[f] for f in ("conductivity_W_mK", "expansion_per_K", "specific_heat_J_kgK", "damping_ratio", "plastic_curve", "by_temperature") if f in v}}
            for k, v in materials.MATERIALS.items()] + [{"key": k, "name": k, "family": v["aliases"][0], "special": True, "verified": v["verified"], "density_t_mm3": v["density_t_mm3"], "damping_ratio": v.get("damping_ratio"), "strain_range": v.get("strain_range"),
             "material": {f: v[f] for f in materials._FS if f in v}} for k, v in materials._SPECIAL.items()] + mymaterials.rows()


def material_keys(brief, setup):
    """{"brief": key, "setup": key}: the material library key (materials.resolve) each name stands for, None when unknown."""
    import materials
    name = lambda m: m.get("name") if isinstance(m, dict) else m
    mat = lambda d: name(d.get("material")) if isinstance(d, dict) else None
    return {"brief": materials.resolve(mat(brief)), "setup": materials.resolve(mat(setup))}


def brief_material(brief):
    """The material_library() row of the brief's material when the library, or the user's own list, knows it by exactly that name; else None: a guess is never made."""
    import materials
    m = brief.get("material") if isinstance(brief, dict) else None; m = m.get("name") if isinstance(m, dict) else m
    k = materials.library_name(m) or materials.resolve(m)
    return next((r for r in material_library() if r["key"] == k), None) if k else None


def props_of(pd, brief):
    """cad/props.json with the mass of the material the part has now. The file holds the mass of the last run, and a new material changes no geometry.
    None without a material; for a shell and for one solid out of several the file's volume is not the part's, so only a result knows their mass."""
    P = rj(pd / "cad" / "props.json")
    if not isinstance(P, dict) or is_frame(pd): return P
    import materials
    su = rj(pd / "setup.json"); su = su if isinstance(su, dict) else {}; m, vol = su.get("material"), P.get("volume_mm3")
    try: rho = (brief_material(brief) or {}).get("density_t_mm3") if not su else materials.fill(m).get("density_t_mm3") if m else None
    except (ValueError, TypeError): rho = m.get("density_t_mm3") if isinstance(m, dict) else None
    whole = isinstance(vol, (int, float)) and isinstance(rho, (int, float)) and not su.get("shell") and not su.get("part_solid")
    return {**P, "mass_kg": vol * rho * 1000 if whole else None}


def restore_prev(pd):
    """The last finished result back in its place, whole, with the setup it came from (jobs.keep_prev, the same path as a refused run). True when there was one."""
    light = lighten.back(pd); kept = jobs.keep_prev(pd)
    if kept and not light and jobs.untouched(pd): jobs.restore_solved(pd)  # the setup the kept result came from, not the stopped run's; one the user changed during the run is newer work and stays
    return kept


def stop_solve(part, body):
    pd = PARTS / part
    shaped = (pd / lighten.BACK).is_file() or (rj(run_file(pd, "full"), {}) or {}).get("mode") == "size"  # a run that changes the part itself
    r = stop_run(pd, "console")
    if not r: return 409, {"error": "No solve is running for this part."}
    kept = "; the previous result is kept" if r["kept_previous"] else ""
    if shaped: studio.refresh(THIS, pd, None)
    append_log(pd, ("solve stopped by user" if r["started_by"] == "page" else "job stopped by user (Stop job)") + kept, "console")
    return 200, r


# ---------- HTTP ----------
class H(BaseHTTPRequestHandler):
    server_version = "LoopConsole/1"

    def log_message(self, fmt, *a):
        log(self.client_address[0], fmt % a)

    def send(self, code, body=b"", ctype="application/json", headers=(), length=None):
        """One response; length is the Content-Length of a body the caller streams itself after this (serve_part_file)."""
        if not isinstance(body, bytes):
            body = json.dumps(json_safe(body), allow_nan=False).encode()  # NaN/Infinity is not JSON: browsers would refuse the whole body
        self.sent = True
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body) if length is None else length))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def route(self, method):
        u = urlparse(self.path)
        path = u.path
        # a web page the user has open must not drive this server: only this PC's own name is accepted, on every method
        if not oskit.local_request_ok(self.headers.get("Host"), self.headers.get("Origin"), self.server.server_address[1]):
            return self.send(403, {"error": "this server answers only requests addressed to localhost"})
        if method != "GET": rest()  # an example, an import or a copy right after the start draws its shape with them
        if care.route(self, method, u, THIS):
            return
        if examples.route(self, method, u, THIS):  # small parts with a known answer to start from
            return
        if mymaterials.route(self, method, u, THIS):  # the user's own materials: save, change, delete
            return
        early = method == "GET" and (path in ("/", "/healthz", "/api/parts") or bool(STUDIO_RE.fullmatch(path) or STATIC_NAME_RE.fullmatch(path[1:])))  # the list and the files of the pages: none of the three routes below
        if not early: rest()
        if not early and report.route(self, method, u, THIS):  # the front part of the report page: title block, load cases, picture of the setup
            return
        if not early and cadlink.route(self, method, u, THIS):  # the links to SOLIDWORKS and Onshape
            return
        if not early and studio.route(self, method, u, THIS):  # the live page: dimensions, events, dragging, undo
            return
        if path == "/favicon.ico" and method == "GET":
            return self.send(200, FAVICON, "image/svg+xml")
        if path == "/healthz" and method == "GET":
            return self.send(200, {"ok": True})
        if path.startswith("/api/terminal"):  # the terminal pane: its own checks, on top of the one above
            return terminal.handle(self, method, path, MCP_URL)
        if method == "OPTIONS":  # nothing here is cross-origin
            return self.send(405, {"error": "method not allowed"})
        if method == "GET":
            if path == "/api/parts":
                return self.send(200, oskit.steady(summaries))
            if path == "/api/jobs":
                return self.send(200, {"jobs": running_jobs()})
            if path == "/api/materials":  # the picker's list: the materials.py library, the same one list_materials serves
                return self.send(200, material_library())
            if path == "/api/bolts":  # sizes, classes and proof loads for the bolt check on the page (joints.py)
                return self.send(200, joints.library())
            if path == "/api/version":  # this build, and the newest published one (null when offline)
                return self.send(200, {"version": contract.version(), "latest": latest_version(), "installed": INSTALL_MARK.is_file()})
            if path == "/api/ai":  # what the pages hand to the user's own AI: the local MCP address and when that AI last called
                manifest = str(APP_DIR / "pixi.toml")  # the real app folder, so the desktop command needs no placeholder
                own = INSTALL_MARK.is_file()  # an installed copy has no pixi: it starts its own Python, as the Connect button writes it
                stdio = connect_ai.entry(None) if own else {"command": "pixi", "args": ["run", "--manifest-path", manifest, "mcp-stdio"]}
                return self.send(200, {"url": MCP_URL, "last_request": ai_last_request(), "stdio": stdio, "stdio_cmd": " ".join(f'"{x}"' if Path(x).is_absolute() else x for x in [stdio["command"], *stdio["args"]]),
                                       "connect_cmd": None if own else f'pixi run --manifest-path "{manifest}" python "{APP_DIR / "connect_ai.py"}" add', "installed": own, "windows": os.name == "nt"})
            if m := re.fullmatch(r"/api/parts/([^/]+)", path):
                pd = self.part(m.group(1))
                def read():
                    with read_memo(): return bundle(pd)
                mark = pd and studio.stamp(pd)  # before the reading: what changes during it is read again
                return pd and self.send(200, {**oskit.steady(read), "stamp": mark, "archived": (pd / ".console" / "archived").exists()})
            if m := re.fullmatch(r"/api/parts/([^/]+)/picture\.png", path):  # the small picture in the parts list
                pd = self.part(m.group(1)); png = pd and thumb.picture(pd, is_frame(pd))
                return pd and (self.send(200, png, "image/png") if png else self.send(404, {"error": "no picture yet"}))
            if m := re.fullmatch(r"/api/parts/([^/]+)/pictures", path):  # the results were opened: the report's pictures are drawn from now on, not when the report asks for the first one
                pd = self.part(m.group(1)); pd and picwait.start(pd); return pd and self.send(200, {"owed": picwait.owed(pd)})
            if m := re.fullmatch(r"/api/parts/([^/]+)/deliverable\.zip", path):
                pd = self.part(m.group(1))
                return pd and self.send(200, deliverable(pd), "application/zip",
                                        [("Content-Disposition", f'attachment; filename="{zip_name(pd)}"')])
            if m := re.fullmatch(r"/api/parts/([^/]+)/order\.zip", path):  # what a shop gets, ?qty=<how many>
                if not (pd := self.part(m.group(1))): return
                n = parse_qs(u.query).get("qty", ["1"])[0]; code, got = order_zip(pd, max(1, int(n)) if re.fullmatch(r"\d{1,7}", n) else 1)
                return self.send(code, got, "application/zip", [("Content-Disposition", f'attachment; filename="{zip_name(pd)[:-4]}-order.zip"')]) if code == 200 else self.send(code, got)
            if m := re.fullmatch(r"/parts/([^/]+)/files/(.+)", path):
                return self.serve_part_file(m.group(1), unquote(m.group(2)))
            if path in ("/index.html", "/part.html"):  # a bookmark from before Studio: the list, or the part it named
                q = parse_qs(u.query)
                part = (q.get("part") or q.get("p") or [""])[0] if path == "/part.html" else ""
                there = f"/studio.html?part={quote(part, safe='')}" if part else "/"
                return self.send(302, b"", TYPES[".html"], [("Location", there)])
            # only a plain file name directly inside static/: no slash, backslash, drive, UNC or dot-dot can get through on Windows
            name = {"/": "parts.html"}.get(path, path[1:])  # the list of Studio
            if name == "studio.html" or name == "parts.html" and any(PARTS.glob("*/")): live.wake(name == "studio.html")  # loaded while the user chooses a part
            if name == "report.html" and PART_RE.match(n := (parse_qs(u.query).get("part") or [""])[0]) and (PARTS / n).is_dir(): picwait.start(PARTS / n)
            if STATIC_NAME_RE.fullmatch(name) and (f := (STATIC / name).resolve()).parent == STATIC.resolve() and f.is_file():
                return self.static(f)
            if (m := STUDIO_RE.fullmatch(path)) and (f := STATIC / m[1]).is_file():
                return self.static(f)
            if not path.startswith(("/api/", "/parts/")):  # a page URL that misses gets the branded page with a way back
                return self.send(404, (STATIC / "404.html").read_bytes(), TYPES[".html"])
            return self.send(404, {"error": "not found"})
        # POST
        if path == "/api/live/wake":  # the file picker of a page opened, or a file is dragged over it: the live worker loads now, so that it reads the shape as soon as it is here (live.shape)
            if self.json_body() is None: return
            live.wake(True); return self.send(200, {"ok": True})
        if path == "/api/update":  # the update banner's button: moves this checkout to the newest release (update_now)
            return self.send(*update_now())
        if path == "/api/parts":
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            ct = self.headers.get("Content-Type", "")
            if n < 0:  # a negative length would make rfile.read read past MAX_BODY
                return self.send(400, {"errors": {"_": "Bad request."}})
            if n > MAX_BODY:
                return self.send(413, {"errors": {"_": "Upload too large."}})
            if not ct.startswith("multipart/form-data"):
                return self.send(400, {"errors": {"_": "multipart/form-data expected."}})
            with tempfile.TemporaryFile() as f:  # up to 300 MB: on the disk, not in memory
                left = n
                while left and (b := self.rfile.read(min(left, 1 << 20))):
                    f.write(b)
                    left -= len(b)
                if left:  # the page went away in the middle
                    return self.send(400, {"errors": {"_": "The upload was cut off. Try again."}})
                f.flush()
                fields, files = parse_multipart(ct, f, MAX_UPLOAD)
            code, obj = create_part(fields, files)
            return self.send(code, obj)
        if m := re.fullmatch(r"/api/parts/([^/]+)/answers/([^/]+)", path):
            pd = self.part(m.group(1))
            if not pd:
                return
            if not QID_RE.match(m.group(2)):
                return self.send(404, {"error": "no such question"})
            body = self.json_body()
            return body is not None and self.send(*add_answer(pd.name, m.group(2), body))
        if m := re.fullmatch(r"/api/parts/([^/]+)/notes/([^/]+)/withdraw", path):
            pd = self.part(m.group(1))
            return pd and self.send(*withdraw_note(pd.name, m.group(2)))
        if m := re.fullmatch(r"/api/parts/([^/]+)/step", path):  # raw STEP bytes
            pd = self.part(m.group(1))
            if not pd or (data := self.cad_body()) is None:
                return
            q = parse_qs(u.query)
            return self.send(*upload_step(pd.name, data, q.get("block", [""])[0], q.get("name", [""])[0]))
        if m := re.fullmatch(r"/api/parts/([^/]+)/mating/([^/]+)", path):  # raw STEP bytes of one mating part
            pd = self.part(m.group(1))
            if not pd or (data := self.cad_body()) is None:
                return
            return self.send(*upload_mating(pd.name, unquote(m.group(2)), data, parse_qs(u.query).get("name", [""])[0]))
        if m := re.fullmatch(r"/api/parts/([^/]+)/(setup|solve|solve/stop|brief|notes|archive|export-step|dfm|drawing|raw)", path):
            pd = self.part(m.group(1))
            body = self.json_body() if pd else None
            return body is not None and self.send(*{
                "setup": save_setup, "solve": start_solve, "solve/stop": stop_solve, "brief": save_brief, "notes": add_note,
                "archive": lambda p, b: set_archived(p, b.get("archived", True) is not False),
                "export-step": lambda p, b: (halt_step if b.get("stop") is True else export_step)(p),
                "dfm": lambda p, b: start_dfm(p), "drawing": lambda p, b: write_drawing(pd), "raw": lambda p, b: write_raw(pd)}[m.group(2)](pd.name, body))
        return self.send(404, {"error": "not found"})

    def part(self, name):
        pd = PARTS / name
        if PART_RE.match(name) and pd.is_dir():
            return pd
        self.send(404, {"error": "no such part"})

    def body_length(self):
        """Content-Length of a raw upload; not a number is a 400 (sent here) and None."""
        try:
            return int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self.send(400, {"error": "Bad request."})

    def cad_body(self):
        """The bytes of a raw STEP or IGES upload, or None after the refusal is sent."""
        if (n := self.body_length()) is None:
            return
        if not 0 < n <= MAX_UPLOAD:
            return self.send(413, {"error": "Choose a STEP or IGES file of 50 MB or less."})
        return self.rfile.read(n)

    def json_body(self, limit=1_000_000):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > limit or n < 0:
                raise ValueError
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
            return body
        except ValueError:
            self.send(400, {"error": "bad JSON body"})

    def static(self, f):
        """A file of the pages. The browser keeps it and asks whether it is still the same: then it also keeps the script compiled."""
        b = f.read_bytes(); tag = f'"{hashlib.sha1(b).hexdigest()}"'  # its content, not its date: a package can give every file the same date
        if self.headers.get("If-None-Match") != tag: return self.send(200, b, TYPES.get(f.suffix, "application/octet-stream"), [("ETag", tag)])
        self.sent = True; self.send_response(304); self.send_header("ETag", tag); self.send_header("Cache-Control", "no-cache"); self.end_headers()

    def serve_part_file(self, part, rel):
        pd = self.part(part)
        if not pd:
            return
        if not FILE_RE.match(rel):
            return self.send(403, {"error": "forbidden"})
        f = (pd / rel).resolve()
        if not f.is_relative_to(pd.resolve()):
            return self.send(403, {"error": "forbidden"})
        if not f.is_file() and rel.startswith("pics/") and "/" not in rel[5:]: picwait.wait(pd, rel[5:])
        if not f.is_file() and rel.startswith("pics/") and "/" not in rel[5:] and set_aside(pd) is not None:
            f = pd / ".mcp" / "prev" / "pics" / rel[5:]  # the set-aside result's pictures while its rerun runs
            if not f.is_file(): picwait.wait(pd / ".mcp" / "prev", rel[5:])
        try:
            fh = f.open("rb")  # streamed in chunks, never read whole: a 14 MB viz file read in one piece failed (ENOMEM, a 500) while a solve held the memory
        except (FileNotFoundError, IsADirectoryError, PermissionError):
            return self.send(404, {"error": "not found"})
        with fh:
            # an export can have any name: sent as a download, or its .html and .js would run as the console's own page and script (past the CSP's 'self')
            out = send_name(pd, rel)
            named = [("Content-Disposition", "attachment" + (f'; filename="{out}"' if out else ""))] if rel.startswith("export/") or f.suffix.lower() in (".step", ".stp") else ()
            kind = ("application/octet-stream" if rel.startswith("export/") else TYPES.get(f.suffix, "application/octet-stream"), named)
            self.send(200, b"", *kind, os.fstat(fh.fileno()).st_size)
            if self.command != "HEAD":
                shutil.copyfileobj(fh, self.wfile, 1 << 16)

    def do_GET(self):
        self.guard("GET")

    do_HEAD = do_GET

    def do_POST(self):
        self.guard("POST")

    def do_OPTIONS(self):
        self.guard("OPTIONS")

    def guard(self, method):
        self.sent = False
        try:
            self.route(method)
        except Exception as e:  # noqa: BLE001
            log("error", self.path, repr(e))
            if self.sent:  # the response had started: a second one would corrupt the stream, so the connection just ends
                self.close_connection = True
                return
            # out of memory (a solve holding the RAM) is a passing state, not a server fault: 503 with a reason and a retry time
            short = isinstance(e, MemoryError) or getattr(e, "errno", None) == errno.ENOMEM
            try:
                if space.full(e):
                    self.send(507, {"error": space.FULL})
                elif short:
                    self.send(503, {"error": "This PC is short of memory while a solve runs. Try again in a few seconds."}, headers=[("Retry-After", "5")])
                else:
                    self.send(500, {"error": "server error"})
            except OSError:
                pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128   # a page load asks for many files at once; the default backlog of 5 refuses some

    def shutdown_request(self, request):
        """Ends an answered request. What the page still sends is taken in first: closing with a body unread throws the answer away, so a refused change would look like a server that is gone."""
        try:
            request.shutdown(socket.SHUT_WR); request.settimeout(1); end, left = time.monotonic() + 5, 64 << 20  # at most 5 s and 64 MB
            while time.monotonic() < end and left > 0 and (got := len(request.recv(1 << 16))): left -= got
        except OSError: pass  # the page has closed it already, or keeps it open for longer than we wait
        self.close_request(request)


def main():
    terminal.listen_to_launcher()
    end_with_children()
    srv = Server((HOST, PORT), H)
    log(f"Ratchet Console on http://{HOST}:{PORT}  parts={PARTS}")
    threading.Thread(target=rest, daemon=True).start()  # the page comes first, then these
    live._W["early"] = True; check.warm()  # so the first saved setup is as quick as the next
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
