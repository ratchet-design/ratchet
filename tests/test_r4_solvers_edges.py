"""solvers.py edges: a deck that includes itself is refused (not a RecursionError), a file two others include is read, a
*BOUNDARY value that is no number does not crash, stop() clears the resident solver under its lock.
Usage (from app/): pixi run python tests/test_r4_solvers_edges.py   Exit 1 on any failure."""
import os, subprocess, sys, tempfile
from pathlib import Path
import testkit  # noqa: F401
import solvers

fails = 0
def check(name, ok, got=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f"  {got}" if got != "" else "")); fails += not ok

d = Path(tempfile.mkdtemp())
(d / "a.inp").write_text("*INCLUDE, INPUT=b.inp\n*STEP\n*STATIC\n*END STEP\n"); (d / "b.inp").write_text("*INCLUDE, INPUT=a.inp\n")
try: solvers.deck_words(d / "a.inp"); err = None
except ValueError as e: err = e
except RecursionError as e: err = None
check("an include loop is a ValueError", err is not None and "loop" in str(err), repr(err))
(d / "m.inp").write_text("*INCLUDE, INPUT=x.inp\n*INCLUDE, INPUT=y.inp\n"); (d / "x.inp").write_text("*INCLUDE, INPUT=c.inp\n"); (d / "y.inp").write_text("*INCLUDE, INPUT=c.inp\n")
(d / "c.inp").write_text("*BOUNDARY\nN1, 1, 1, abc\nN2, 2, 2, 0.5\n")
f = []; w = solvers.deck_words(d / "m.inp", f)
check("a file included by two others is read, not a loop", "boundary_value" in w and sum(p.name == "c.inp" for p in f) == 2, (w, [p.name for p in f]))
(d / "n.inp").write_text("*BOUNDARY\nN1, 1, 1, abc\n")
check("a *BOUNDARY value that is no number is no moving support", "boundary_value" not in solvers.deck_words(d / "n.inp"))
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], stdin=subprocess.PIPE)
solvers._R.update(p=p, cmd=["x"], said=None, job="j"); solvers.stop()
check("stop() ends the process and clears the slot", p.poll() is not None and solvers._R == {"p": None, "cmd": None, "said": None, "job": None}, solvers._R)
with solvers._LOCK: solvers.stop()  # serve() holds the lock while start() calls stop()
check("stop() inside the lock does not deadlock", True)
sys.exit(1 if fails else 0)
