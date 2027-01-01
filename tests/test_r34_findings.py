"""Regression checks for the round-34 e2e findings. Run (needs gmsh and the engine): pixi run python tests/test_r34_findings.py
F1 job_results gives the singularity advice only for a verdict stress that rose with refinement (a falling one is an exclusion-boundary
effect); F2 an empty plane region (probe or bc) names the cause and mesh.split_planes; F5 the console solve record keeps the queue wait apart;
F6 faces regions and mesh.local faces work with mesh.split_planes (split pieces map back to inspect_part face ids); F8 ccx progress lines."""
import json, os, sys, tempfile
from pathlib import Path
from testkit import FAIL, seg, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "console"))
rd = lambda *p: open(os.path.join(HERE, *p), encoding="utf-8").read()
src, msrc = rd("engine.py"), rd("mcp_server.py")

# the MCP text follows the sign of the verdict change
check("F1: job_results splits rising and falling verdict near an excluded zone", "exclusion-boundary effect, not a growing singularity" in msrc and 'vc_ < 0' in msrc)
check("F1: the rising case names the zone's limit", "A zone wider than 0.4 x the wall thickness starts to hide the part's own stress" in msrc)

# the empty-region message (nset and the probe pre-check) names split_planes; the probe path gives why_empty (through empty_words) too
check("F2: plane message names mesh.split_planes", 'to put mesh nodes exactly on that plane add mesh.split_planes' in src)
check("F2: probe region with no nodes gives the cause", "+ f\": {empty_words(p_['region'])}\"" in src)

# ccx_progress reads job.sta
from solvers import ccx_progress; ns = {"ccx_progress": ccx_progress}
d = Path(tempfile.mkdtemp(prefix="r34-"))
(d / "job.sta").write_text(" SUMMARY OF JOB INFORMATION\n  STEP      INC     ATT   ITRS     TOT TIME     STEP TIME           INC TIME\n   1        1       1      2  0.1000000E+01  0.1000000E+01  0.1000000E+01\n   2        8       1      5  0.1760000E+01  0.7600000E+00  0.1000000E+00\n")
check("F8: job.sta newest row in words", ns["ccx_progress"](str(d / "job.sta")) == "step 2, increment 8, 76% of the step", ns["ccx_progress"](str(d / "job.sta")))
check("F8: no job.sta yet -> ''", ns["ccx_progress"](str(d / "nope.sta")) == "")
check("F8: engine logs ccx started and still solving", '{sv.short} started ({n} nodes)' in src and "{sv.short} solving, {mn_} min so far" in src)

# queue_wait reads the engine's timestamped queue lines
import server
pd = d / "p"; pd.mkdir()
(pd / "log.jsonl").write_text("\n".join(json.dumps(x) for x in [
    {"t": "2026-12-12T02:35:00+00:00", "step": "queue", "ev": "queue-wait", "msg": "waiting for another part's run to finish"},
    {"t": "2026-12-12T02:54:00+00:00", "step": "queue", "ev": "queue-turn", "msg": "our turn, starting"}]) + "\n")
check("F5: queue wait in seconds", server.queue_wait(pd, "2026-12-12T02:34:30+00:00") == 1170, server.queue_wait(pd, "2026-12-12T02:34:30+00:00"))
check("F5: an older run's wait is not counted", server.queue_wait(pd, "2026-12-12T03:00:00+00:00") == 0)

# the mesh maps split pieces to CAD ids for regions and mesh.local
try:
    import gmsh, numpy as np, time, viz  # engine.py runs on import: its mesh functions are exec'd alone
    def _die(c, st, m, note=None, end=None): raise RuntimeError(m)
    E = {"viz": viz, "np": np, "time": time, "die": _die, "NoMesh": SystemExit, "CPU": 2}; exec(seg(src, "load"), E); exec(seg(src, "draw_circles"), E); exec(seg(src, "on_faces"), E); exec(seg(src, "meshgmsh"), E)
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ
    bx = o.addBox(0, 0, 0, 18, 90, 40); cy = o.addCylinder(0, 76, 20, 18, 0, 0, 5); o.cut([(3, bx)], [(3, cy)]); o.synchronize()
    stp = str(d / "p.step"); gmsh.write(stp); gmsh.finalize()
    g = viz.load_step(stp); cad = {t for _, t in g.model.getEntities(2)}; g.finalize()
    tags, xyz, et, en, fid, fn = E["meshgmsh"](stp, [{"axis": "y", "at": 38}], 6.0, 0, "coarse", [([1, 2], 3.0)])
    check("F6: face -> nodes keyed by CAD ids only", set(fn) <= cad and len(fn) == len(cad), (sorted(fn), sorted(cad)))
    check("F6: mesh face ids are CAD ids (or -1 for the split plane)", set(fid.values()) <= cad | {-1}, sorted(set(fid.values())))
    X = xyz.reshape(-1, 3); ix = {int(t): i for i, t in enumerate(tags)}
    side = [f for f in cad if f in fn and np.ptp(X[[ix[n] for n in fn[f]], 1]) > 80]
    check("F6: a CAD face cut by the split keeps all its pieces (spans the full y range)", len(side) >= 1, side)
except ImportError as ex:
    check("F6: gmsh/engine importable (run it with pixi run)", False, ex)

print("FAILED" if FAIL else "ALL PASS"); sys.exit(1 if FAIL else 0)
