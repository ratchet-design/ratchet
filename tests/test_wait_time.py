"""What a running check says about its time: the pace of its solve, and how far a CalculiX solve with contact is. Run: python tests/test_wait_time.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import solvers
import studio

fails = []


def check(name, ok, info=""):
    print(f"{name}: {'PASS' if ok else 'FAIL'}{'' if ok else f' {info}'}")
    if not ok: fails.append(name)


d = Path(tempfile.mkdtemp()); (d / "job.inp").write_text("*STEP\n*END STEP\n*STEP\n*END STEP\n")
head = "SUMMARY OF JOB INFORMATION\n  STEP      INC     ATT  ITRS     TOT TIME     STEP TIME      INC TIME\n"
cvg = lambda *rows: (d / "job.cvg").write_text("SUMMARY\n" + "".join(f" {s} {i} 1 {k} 120 0.1 0.2 0.0 0.0\n" for s, i, k in rows))
(d / "job.sta").write_text(head); cvg((1, 1, 1))
check("one iteration: solved once, as before", solvers.ccx_share(str(d)) is None and solvers.CalculiX("").progress("Factoring", str(d))[0] == 0.5)
cvg(*[(1, 1, k) for k in range(1, 5)]); a = solvers.ccx_share(str(d)); cvg(*[(1, 1, k) for k in range(1, 9)]); b = solvers.ccx_share(str(d))
check("it moves while the first increment is being found", 0 < a[0] < b[0] < 0.2, (a, b))
(d / "job.sta").write_text(head + " 1 1 1 9 0.5 0.5 0.5\n 1 2 1U 9 1.0 1.0 0.5\n"); c = solvers.ccx_share(str(d))
check("half of the first of two load steps", c == (0.25, "25 % of the load"), c)
(d / "job.sta").write_text(head + " 1 1 1 9 1.0 1.0 1.0\n 2 1 1 9 2.0 1.0 1.0\n"); check("the end", solvers.ccx_share(str(d))[0] == 1)

run = lambda s, pct, **k: studio.left("x", {"started": 1, "elapsed_s": s, "pct": pct, "phase": "solve", "first": 100.0, **k})
check("no time before the coarser mesh is done", run(20, 40, first=None) is None)
check("nor right after it", run(30, 60) is None and run(35, 62) is None)
check("then at the pace of the solve", run(50, 70) == round(25 * 15 / 8), run(50, 70))
check("it stands still: the time that is left grows", run(80, 70) > 50, run(80, 70))
check("a later round: none", run(90, 92, **{"pass": {"n": 2}}) is None)

root = Path(tempfile.mkdtemp()); a, b = root / "a", root / "b"
class Con:  # b holds the solver, a waits for it
    PARTS, holder = root, "b"
    queue_info = lambda self: {"part": self.holder} if self.holder else {"outside": True}
    progress_of = lambda self, pd: {"started": 5, "elapsed_s": 30, "pct": 40, "phase": "solve"} if pd == b else None
    solve_state = lambda self, pd: {"mode": "full"}
    title_of = lambda self, n, brief: n.upper()
    rj = lambda self, f, d=None: d
con = Con(); studio.estimate.forecast = lambda pd: {"most_s": 100}
check("a waiting check says how long the one before it still takes", studio.ahead(con, a) == {"title": "B", "left": 70}, studio.ahead(con, a))
con.holder = None; check("another program holds the solver: nothing is said", studio.ahead(con, a) is None)
sys.exit(bool(fails))
