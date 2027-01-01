"""settings and desktop: the settings file and GET/POST /api/settings (an environment variable wins and the reply says so),
the limits a job hands its engine, what the notice at the end of a run says and when it is sent, and keeping the PC awake."""
import json, os, sys, tempfile, threading, urllib.error, urllib.request
from pathlib import Path
from testkit import FAIL, ok as check

T = Path(tempfile.mkdtemp())
for k in ("RATCHET_UNITS", "RATCHET_THEME", "RATCHET_CORES", "RATCHET_MEMORY_GB", "RUN_TIME_LIMIT_MIN", "RATCHET_NOTIFY"): os.environ.pop(k, None)
os.environ["RATCHET_HOME"] = str(T / "home"); os.environ["PARTS_DIR"] = str(T / "parts"); os.environ["ENGINE_LOCK"] = str(T / "engine.lock")
os.environ["RATCHET_EXTERNAL_SOLVER"] = os.environ["RATCHET_EXTERNAL_MESHER"] = "off"
APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "console"))
import server as con
import contract, desktop, oskit, settings, solvers
os.environ.pop("RUN_TIME_LIMIT_MIN", None)  # an app/.env of this checkout

con.log = lambda *a: None
srv = con.ThreadingHTTPServer(("127.0.0.1", 0), con.H); threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}"


def ask(body=None, origin=BASE):
    req = urllib.request.Request(BASE + "/api/settings", data=None if body is None else json.dumps(body).encode(), method="GET" if body is None else "POST", headers={"Origin": origin} if body is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=60) as r: return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())


code, r = ask()
s = r["settings"]
check("defaults", code == 200 and {k: s[k]["value"] for k in s} == {"units": "mm", "theme": "system", "cores": None, "memory_limit_gb": None, "time_limit_min": 60, "notice": True, "gpu": False, "guide_done": False, "company": None, "author": None} and all(v["source"] == "default" for v in s.values()), r)
check("data folder, solver and programs", r["data_dir"]["path"] == str(T / "home") and r["data_dir"]["source"] == "env" and r["solver"]["found"] and r["solver"]["version"] and r["programs"] == {"solver": f"CalculiX {r['solver']['version']} (the Ratchet Solver is switched off)", "mesher": "Gmsh (the Ratchet Mesher is switched off)"} and r["cpu_count"] >= 1, r)

code, r = ask({"units": "inch", "theme": "dark", "cores": 1, "memory_limit_gb": 2.5, "time_limit_min": 5, "notice": False})
check("saved", code == 200 and r["settings"]["cores"] == {"value": 1, "source": "file", "default": None, "env": "RATCHET_CORES"} and r["settings"]["notice"]["value"] is False, r)
check("in the data folder", json.loads((T / "home" / "settings.json").read_text())["memory_limit_gb"] == 2.5)
code, r = ask({"theme": None})
check("null takes it back", code == 200 and r["settings"]["theme"] == {"value": "system", "source": "default", "default": "system", "env": "RATCHET_THEME"} and r["settings"]["units"]["value"] == "inch", r)
for body, word in (({"cores": 0}, "cores"), ({"cores": 1.5}, "cores"), ({"memory_limit_gb": "8"}, "memory_limit_gb"), ({"notice": 1}, "notice"), ({"units": "ft"}, "units"),
                   ({"data_dir": str(T)}, "RATCHET_HOME"), ({"colour": "red"}, "colour"), ({}, "settings")):
    code, r = ask(body)
    check(f"refused {body}", code == 400 and word in r["error"], (code, r))
check("a page of another site cannot change them", ask({"units": "mm"}, origin="http://example.com")[0] == 403)

os.environ["RUN_TIME_LIMIT_MIN"] = "7"
code, r = ask({"time_limit_min": 9})
row = r["settings"]["time_limit_min"]
check("an environment variable wins and says so", code == 200 and row["value"] == 7 and row["source"] == "env" and "RUN_TIME_LIMIT_MIN" in row["note"], r)
check("the queue's limit is the same one", con.queue_info()["limit_min"] == 7)
os.environ.pop("RUN_TIME_LIMIT_MIN")
check("without it the file's", con.queue_info()["limit_min"] == 9)

# a job's engine: the file's limits in its environment, the environment's own left alone
os.environ["RATCHET_MEMORY_GB"] = "3"; before = contract.RUN_LIMIT_S
settings.apply()
check("applied", (os.environ.get("RATCHET_CORES"), os.environ.get("RATCHET_MEMORY_GB"), os.environ.get("RUN_TIME_LIMIT_MIN"), contract.RUN_LIMIT_S) == ("1", "3", "9", 540), (dict(os.environ).get("RATCHET_CORES"), contract.RUN_LIMIT_S))
ns = {"os": os, "oskit": oskit, "contract": contract, "_vm": lambda f: 64 * 10 ** 9, "_cgroup_mem": lambda: (None, None)}  # engine.py's own lines for cores and memory (it needs a part to import)
src = (APP / "engine.py").read_text(encoding="utf-8")
exec(src[src.index("CPU = THREADS"):src.index("def _cgroup_mem")], ns)
exec(src[src.index("def mem_free():"):src.index("ABORT, PROCS")], ns)
got = ns["CPU"], ns["THREADS"], ns["CORES"], ns["mem_total"](), ns["mem_free"]()
check("the engine keeps to them", got == (1, 1, 1, 3_000_000_000, 3_000_000_000), got)
for k in ("RATCHET_CORES", "RATCHET_MEMORY_GB", "RUN_TIME_LIMIT_MIN"): os.environ.pop(k, None)
keep, contract.quota = contract.quota, lambda: 1; exec(src[src.index("CPU = THREADS"):src.index("def _cgroup_mem")], ns); told = solvers.External.env(None, 1).get("OMP_NUM_THREADS")
check("and to what a container may use", (ns["CPU"], ns["THREADS"], ns["CORES"]) == (1, 1, 1) and (told == "1" or os.cpu_count() == 1), (ns["CPU"], ns["CORES"], told)); contract.quota = keep
f = T / "ccx-plain"; f.write_bytes(b"\x7fELF PARDISO"); g = T / "ccx-other"; g.write_bytes(b"\x7fELF libmkl_rt.so.2"); check("a fast CalculiX is known by what it is linked to, not by its folder", (contract.fast_ccx(f), contract.fast_ccx(g)) == (False, True))
(T / "linux").mkdir(); s = T / "linux" / "ccx"; s.write_bytes(b"#!/bin/sh\nMKL_CBWR=AVX2 exec ccx.bin"); b = T / "linux" / "ccx.bin"; b.write_bytes(b"PARDISO error"); was = contract.old_fast(s); b.write_bytes(b"PARDISO error %d (not enough memory)"); os.utime(b, ns=(1, 1))
check("a fast CalculiX from 0.1.0 is known, a new one and a plain one are not", (contract.old_fast(g), was, contract.old_fast(s), contract.old_fast(f)) == (True, True, False, False))
contract.RUN_LIMIT_S = before

# three clicks at once on the settings page: none takes another's change back
lost = 0
for _ in range(15):
    settings.save({"theme": None, "units": None, "notice": None}); L = [threading.Thread(target=settings.save, args=(c,)) for c in ({"theme": "light"}, {"units": "inch"}, {"notice": False})]
    [t.start() for t in L]; [t.join() for t in L]; now = settings.load(); lost += (now.get("theme"), now.get("units"), now.get("notice")) != ("light", "inch", False)
settings.save({"theme": None, "units": None, "notice": None}); check("saves at the same moment all count", lost == 0, f"{lost} of 15 lost one")

# the notice
pd = T / "parts" / "bar"; pd.mkdir(parents=True)
(pd / "brief.json").write_text(json.dumps({"title": "A 'bar'; $(x)"})); (pd / "results.json").write_text(json.dumps(R := {"analysis": "static", "pass": True, "converged": True, "loads": [], "sf": {"value": 4.2008, "required": 2, "pass": True}}))
check("a pass", desktop.said(pd, 0) == ("Ratchet: run finished", "A 'bar'; $(x): PASS (SF 4.20 of 2 pass)."), desktop.said(pd, 0))
for what, more, words in (("a fail", {"pass": False, "sf": {"value": 1.25, "required": 2, "pass": False}}, ("FAIL (", "SF 1.25 of 2 FAIL")), ("a mesh that did not settle", {"pass": False, "converged": False}, ("NOT PROVEN (", "SF 4.20 of 2")),
                          ("a bolt that governs", {"joints": {"bolts": [{"name": "M6", "sf": 1.6, "required": 1.5, "pass": True}]}}, ("PASS (M6", "1.60 of 1.5")), ("fatigue", {"pass": False, "fatigue": {"n_min": 1.1, "required": 1.5, "pass": False}}, ("FAIL (", "fatigue n 1.10 of 1.5 FAIL"))):
    (pd / "results.json").write_text(json.dumps(R | more)); t = desktop.said(pd, 1)[1]; check(f"the notice says what the parts list says: {what}", con.verdict_line(pd) in t and all(w in t for w in words), t)
(pd / "results.json").unlink(); check("no verdict", desktop.said(pd, 0)[1].endswith(": open Ratchet for the result."))
check("a run that died", desktop.said(pd, 2) == ("Ratchet: the run did not finish", "A 'bar'; $(x): open Ratchet to see why."))
sent = []; desktop.notify = lambda *a: sent.append(a)
ask({"notice": True}); desktop.finished(pd, 0, 5); check("a short run: none", not sent, sent)
desktop.finished(pd, 0, 45); check("a long run: one", len(sent) == 1, sent)
ask({"notice": False}); desktop.finished(pd, 0, 45); check("switched off", len(sent) == 1, sent)

desktop.keep_awake()
if os.name == "nt":
    import ctypes
    held = ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)  # gives back what this thread held, and drops it
    check("the PC is kept awake", held & 0x1, hex(held))
ico = desktop.icon_file()
check("Ratchet's icon", ico and ico.stat().st_size > 1000, ico)

sys.exit(bool(FAIL))
