"""space: a part's size, Free up space (the solver's working files go; setup, results, pictures, views and the small .json files stay; nothing is
touched under a run), the check before a run, and a full disk in one sentence."""
import errno, json, os, shutil, subprocess, sys, tempfile, threading, urllib.error, urllib.request
from pathlib import Path
from testkit import FAIL, ok as check

T = Path(tempfile.mkdtemp()); os.environ["PARTS_DIR"] = str(T / "parts"); os.environ["ENGINE_LOCK"] = str(T / "engine.lock")
APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "console"))
import server as con
import space

con.log = lambda *a: None
srv = con.ThreadingHTTPServer(("127.0.0.1", 0), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}"


def ask(path, data=None):
    req = urllib.request.Request(BASE + path, data=data, method="GET" if data is None else "POST", headers={"Origin": BASE} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=60) as r: return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())


pd = con.PARTS / "bracket"
WORK = ["fea/fine/job.frd", "fea/meshcache/a.pkl", "mesh/part-fine.inp", "analyses/modal/fea/fine/job.frd", "optimize/c1/fea/fine/job.dat", ".mcp/between/cad/part.step"]
KEPT = ["setup.json", "results.json", "report.md", "pics/fine-sf.png", "viz/fine.json", "fea/coarse/level.json", "fea/topo/topo.json", "export/part.step", "optimize/size.json", "analyses/modal/results.json", "cad/part.step", "inputs/part.step"]
for f in WORK + KEPT: (pd / f).parent.mkdir(parents=True, exist_ok=True); (pd / f).write_bytes(b"x" * 1000)
(pd / "brief.json").write_text(json.dumps({"part": "bracket", "format": 2}))

code, r = ask("/api/space")
row = next(p for p in r["parts"] if p["part"] == "bracket")
check("size and what can go", code == 200 and row["freeable"] == 1000 * len(WORK) and row["bytes"] >= 1000 * len(WORK + KEPT) and r["free"] > 0, (code, row))

# another process holds the part's run lock, as jobs.py does while it runs
holder = subprocess.Popen([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(APP)!r}); import space; f = space.run_lock({str(pd)!r}); print('held', flush=True); sys.stdin.read()"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
holder.stdout.readline()
code, r = ask("/api/parts/bracket/free-space", b"{}")
check("nothing is freed under a run", code == 409 and all((pd / f).is_file() for f in WORK), (code, r))
holder.stdin.close(); holder.wait()

code, r = ask("/api/parts/bracket/free-space", b"{}")
check("freed", code == 200 and r["freed"] == 1000 * len(WORK) and r["freeable"] == 0, (code, r))
check("the working files are gone", not any((pd / f).exists() for f in WORK), [f for f in WORK if (pd / f).exists()])
check("setup, verdict and pictures stay", all((pd / f).is_file() for f in KEPT), [f for f in KEPT if not (pd / f).exists()])

os.environ["RATCHET_MIN_FREE_MB"] = str(shutil.disk_usage(T).free // 2**20 + 10000)
code, r = ask("/api/parts/bracket/solve", b'{"mode": "full"}')
check("a run is refused on a full disk, in one sentence", code == 507 and r["error"].startswith("The disk is nearly full (") and r["error"].count(". ") == 0, (code, r))
check("and so says the job runner's own check", bool(space.before_run(pd)))
del os.environ["RATCHET_MIN_FREE_MB"]
check("with room there is no sentence", space.before_run(pd) is None)


def out_of_room(*a): raise OSError(errno.ENOSPC, "No space left on device")


real, con.save_brief = con.save_brief, out_of_room
code, r = ask("/api/parts/bracket/brief", b"{}")
con.save_brief = real
check("a write on a full disk says so", code == 507 and r["error"] == space.FULL, (code, r))
srv.shutdown()
sys.exit(1 if FAIL else 0)
