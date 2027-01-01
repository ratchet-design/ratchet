"""check.py: the setup check in a kept process gives engine.py's own answers, and a hung or dead process stops nobody. Run: python tests/test_check.py"""
import json, os, subprocess, sys, tempfile, threading, time
APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, APP)
import check
fails = []
def ok(name, cond, note=""): print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  {note}")); cond or fails.append(name)

pd = tempfile.mkdtemp(prefix="check-"); os.makedirs(pd + "/cad"); json.dump({"H": 4}, open(pd + "/cad/params.json", "w"))
GOOD = {"analysis": "static", "material": {"E_MPa": 200000, "nu": 0.3}, "mesh": {"size_mm": 2}, "regions": {"root": {"plane": {"axis": "x", "at": 0}}},
        "bcs": [{"name": "fix", "region": "root", "dofs": [1, 2, 3]}], "loads": [{"name": "f", "region": "ALL", "type": "force", "vector": ["=H*2", 0, 0]}]}
cases = {"a good setup": GOOD, "no supports": {**GOOD, "bcs": []}, "no material": {k: v for k, v in GOOD.items() if k != "material"},
         "an unknown name in a formula": {**GOOD, "loads": [{**GOOD["loads"][0], "vector": ["=nope", 0, 0]}]}, "a list for regions": {**GOOD, "regions": 5}, "a name with an accent": {**GOOD, "regions": {"é": 3}}}
old, th = {}, []
def direct(n, S): old[n] = subprocess.run([sys.executable, os.path.join(APP, "engine.py"), pd, "check"], input=json.dumps(S), capture_output=True, text=True, encoding="utf-8")
for n, S in cases.items(): th.append(threading.Thread(target=direct, args=(n, S))); th[-1].start()
for t in th: t.join()
for n, S in cases.items():
    r = check.run(pd, S); ok(f"{n}: the command line's answer", (r.returncode, r.stdout, r.stderr) == (old[n].returncode, old[n].stdout, old[n].stderr), (r, old[n]))
ok("the good setup passes and the others do not", old["a good setup"].returncode == 0 and all(r.returncode == 5 for n, r in old.items() if n != "a good setup"))
json.dump({"H": "x"}, open(pd + "/cad/params.json", "w"))
ok("changed dimensions are read anew", "cannot be worked out" in check.run(pd, GOOD).stdout)
json.dump({"H": 4}, open(pd + "/cad/params.json", "w"))
p = check._IDLE[0]; p.kill(); p.wait()
ok("a dead process: the next check starts a new one", check.run(pd, GOOD).returncode == 0)
hung = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8")
kept, check._IDLE[:] = check._IDLE[:], [hung]; got = []
def slow():
    try: check.run(pd, GOOD, timeout=4)
    except subprocess.TimeoutExpired as ex: got.append(ex)
t = threading.Thread(target=slow); t.start(); time.sleep(0.2); check._IDLE[:] = kept
ok("a hung check: another part's check answers meanwhile", check.run(pd, GOOD).returncode == 0 and t.is_alive()); t.join()
ok("... and it ends as a timeout, its process gone", len(got) == 1 and hung.poll() is not None)
for p in check._IDLE: check.end(p)
# A kept process takes the environment of whoever starts the run. Without numpy's own limit in it every 3 x 3 product started threads with OMP_NUM_THREADS set: a bolted check took 31 s beside a solve of 0.45 s. In a thread of its own, as the levels of a check are: the limit is read once per thread
SMALL = f"""import os, subprocess, sys, threading; sys.path.insert(0, {APP!r}); import check, numpy as np
check.become({{"env": {{**{{k: v for k, v in os.environ.items() if not k.startswith("BLIS")}}, "OMP_NUM_THREADS": "4"}}, "run": [], "out": None}}, "x")
def last(): p = subprocess.Popen([sys.executable, "-c", ""]); p.wait(); return p.pid
t = threading.Thread(target=lambda: np.eye(3) @ np.ones((2000, 3, 3))); a = last(); t.start(); t.join(); print(last() - a)"""
n = int(subprocess.run([sys.executable, "-c", SMALL], capture_output=True, text=True, check=True).stdout); print(f"     {n} process and thread numbers used up by 2000 small products")
ok("small products start no threads in a kept process", n < 200 or sys.platform != "linux", n)  # the numbers say nothing on Windows and macOS, whose libraries do small products on one thread
print(f"\n{'FAIL' if fails else 'ok'}: {len(fails)} failure(s)"); sys.exit(1 if fails else 0)
