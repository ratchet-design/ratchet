"""Every wait can be stopped: the quick solve after a change and the drawing of a shape. No solver and no CAD run here: the worker and the build are stand-ins.
Run: python tests/test_wait_stop.py"""
import importlib.util, os, subprocess, sys, tempfile, time
from pathlib import Path
APP = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "console"))
tmp = tempfile.mkdtemp(); os.environ.update(PARTS_DIR=tmp, DATA_HOME=tmp, ENGINE_LOCK=os.path.join(tmp, "engine.lock"), RATCHET_NO_UPDATE_CHECK="1")
import events, live, studio
spec = importlib.util.spec_from_file_location("server", APP / "console" / "server.py"); con = importlib.util.module_from_spec(spec); spec.loader.exec_module(con); con.PARTS = Path(tmp)
bad = []


def ok(name, got):
    print("PASS" if got else "FAIL", name)
    if not got: bad.append(name)


def until(f, s=5):
    t = time.time() + s
    while time.time() < t and not f(): time.sleep(0.02)
    return f()


class Pipe:  # a worker that never answers
    def send(self, job): sent.append(job)
    def poll(self, s): time.sleep(min(s, 0.05)); return False
    def close(self): pass


sent, woke, told = [], [], []
live._worker = lambda ahead=False: live._W.update(c=Pipe()) or live._W["c"]; live.wake = lambda part=False: woke.append(1)
events.result = lambda pd, i, r: told.append((i, r)); events.lines = lambda pd: []
pd = Path(tmp) / "bar"; (pd / "cad").mkdir(parents=True); k = str(pd)
ok("nothing runs: nothing is stopped", studio.halt(pd) == {"stopped": False} and k not in studio._TROUBLE)
studio.submit(pd, {"event": {"id": 4, "after": {}}, "refine": True}); until(lambda: sent); t = time.time()
ok("the quick solve under way is stopped", studio.halt(pd)["stopped"] and until(lambda: studio._NOW[0] is None) and time.time() - t < 1)
ok("the page is told once, as a stop", until(lambda: woke) and studio._TROUBLE[k] == [1, {"stopped": True}])
ok("its change is not logged as failed, and it is not tried again", told and all(r["ok"] is None for _, r in told) and not studio._WAIT)
studio.submit(pd, {"event": None, "refine": True}); ok("the next change is solved again", until(lambda: len(sent) == 2) and time.sleep(0.3) is None and studio._NOW[0] == k); studio.halt(pd); until(lambda: studio._NOW[0] is None)

(pd / "cad" / "part.py").write_text("x = 1"); real, runs = subprocess.Popen, []
class Slow(real):
    def __init__(self, a, **kw): super().__init__([sys.executable, "-c", "import time; time.sleep(30)"], **kw); runs.append(self)
live.shape = lambda pd: False; con.subprocess.Popen = Slow
con.export_step("bar"); until(lambda: runs); t = time.time(); r = con.halt_step("bar"); st = con.step_state(pd)
ok("the drawing of the shape is stopped", r == (200, {"stopped": True}) and time.time() - t < 3 and runs[0].poll() is not None)
ok("it says so, and the page offers to draw it again", st["state"] == "failed" and st["msg"].startswith("You stopped"))
con.export_step("bar"); ok("it can be drawn again", until(lambda: len(runs) == 2) and con.step_state(pd)["state"] == "running"); con.halt_step("bar")
ok("no drawing runs: nothing is stopped", con.halt_step("bar") == (200, {"stopped": False}))
sys.exit(1 if bad else print("all passed") or 0)
