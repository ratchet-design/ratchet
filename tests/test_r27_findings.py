"""Regression checks for the round-27 e2e findings. Run: python tests/test_r27_findings.py (the split-face part needs gmsh: run it with pixi run).
F1/F2 a redo answer at Report: list_parts names it, get_answers moves the part back to Analysis (so home list, part page and list_parts agree),
and the answer stays reopenable there; F3 a run past "[queue] our turn" is starting, not waiting; F5/F11 mesh.split_planes keeps the
inspect_part face ids (pieces map back, the split plane inside the part is not a surface face); F8 an agent run that replaced a console
solve reports its own duration."""
import json, os, shutil, sys, tempfile, time
from pathlib import Path
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "console"))

import server as S

TMP = Path(tempfile.mkdtemp())
try:
    S.PARTS = TMP

    def part(name, gate, state, ans, extra=None):
        pd = TMP / name; (pd / "questions").mkdir(parents=True); (pd / "answers").mkdir()
        (pd / "status.json").write_text(json.dumps({"gate": gate, "state": state, **(extra or {})}))
        (pd / "questions" / "q-001.json").write_text(json.dumps({"id": "q-001", "step": "report", "text": "t", "options": ["accept", "rerun with finer mesh", "change"]}))
        (pd / "answers" / "q-001.json").write_text(json.dumps({"answer": ans, "at": "2026-12-11T10:00:00"}))
        return pd

    a = part("f1", "report", "waiting", "rerun with finer mesh")
    check("F1: change_gate sends a rerun answer at report to analysis", S.change_gate(a, S.rj(a / "status.json")) == "analysis")
    check("F2: the home row carries change_gate", S.summary(a)["change_gate"] == "analysis")
    b = part("f1b", "analysis", "running", "rerun with finer mesh", {"redo_from": "report"})
    check("F1: a redo answer moved back to analysis (redo_from) can still be reopened", S.reopen_answer("f1b", "q-001")[0] == 200, S.reopen_answer("f1b", "q-001"))
    st = S.rj(b / "status.json")
    check("F1: reopen puts the gate back and clears redo_from", st.get("gate") == "report" and "redo_from" not in st, st)
    c = part("f1c", "analysis", "running", "rerun with finer mesh")
    check("F1: without redo_from, analysis is not the report gate for reopening", S.reopen_answer("f1c", "q-001")[0] == 409)

    # the last queue line "our turn" means starting
    d = TMP / "f3"; (d / ".console").mkdir(parents=True)
    (d / ".console" / "solve.json").write_text(json.dumps({"state": "running", "mode": "full", "at": S.now()}))
    (d / ".console" / "solve.out").write_text("[queue] waiting for another part's run to finish\n[queue] our turn, starting\n")
    S._alive = lambda *_: True
    s = S.solve_state(d)
    check("F3: after [queue] our turn the step is start, not queued", s.get("step") == "start" and not s.get("queued"), s)
    (d / ".console" / "solve.out").write_text("[queue] waiting for another part's run to finish\n")
    s = S.solve_state(d)
    check("F3: still waiting reads queued", s.get("step") == "queue" and s.get("queued"), s)

    # a console solve replaced by a later agent run gives the agent run's time
    e = TMP / "f8"; (e / ".console").mkdir(parents=True); (e / ".mcp").mkdir()
    (e / ".console" / "solve.json").write_text(json.dumps({"state": "done", "mode": "full", "at": "2026-12-11T10:00:00+00:00", "end": "2026-12-11T10:00:36+00:00"}))
    (e / "results.json").write_text(json.dumps({"analysis": "static", "pass": True}))
    t0 = time.time() - 200
    (e / ".mcp" / "job.json").write_text(json.dumps({"started": t0, "pid": 1})); (e / ".mcp" / "rc").write_text("0")
    os.utime(e / ".mcp" / "rc", (t0 + 152, t0 + 152))
    s = S.solve_state(e)
    check("F8: agent run replaced the console solve: its own duration", s.get("agent_run") and s.get("run_took_s") == 152, s)
finally:
    shutil.rmtree(TMP, ignore_errors=True)

msrc = Path(HERE, "mcp_server.py").read_text(encoding="utf-8")
check("F1: get_answers moves a redo answer's part to the redo gate", "if cg := console.change_gate(pd, st):" in msrc and 'redo_from=st.get("gate")' in msrc)
check("F1: list_parts names a pending redo", "changes requested: back to {cg}" in msrc)
check("F1: set_status clears redo_from", "waiting_on=still or None, redo_from=None)" in msrc)

# split planes keep the CAD face ids (needs gmsh)
try:
    import gmsh  # noqa: F401
except ImportError:
    print("F5: split-face mapping SKIPPED (no gmsh in this Python; run it with pixi run)")
else:
    import numpy as np
    import viz
    d = tempfile.mkdtemp()
    try:
        gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ
        bx = o.addBox(0, 0, 0, 18, 90, 40); cy = o.addCylinder(0, 76, 20, 18, 0, 0, 5); o.cut([(3, bx)], [(3, cy)]); o.synchronize()
        stp = os.path.join(d, "p.step"); gmsh.write(stp); gmsh.finalize()
        g = viz.load_step(stp); ref = {t: (g.model.getType(2, t), g.model.occ.getCenterOfMass(2, t)) for _, t in g.model.getEntities(2)}; g.finalize()
        g = viz.load_step(stp, [{"axis": "y", "at": 38}])
        m = {t: viz.cad_id(g, t) for _, t in g.model.getEntities(2)}
        internal = [t for t, c in m.items() if c is None]
        ok = len(internal) == 1 and abs(g.model.occ.getCenterOfMass(2, internal[0])[1] - 38) < 1e-6
        for t, c in m.items():
            if c is None: continue
            p = g.model.occ.getCenterOfMass(2, t); tp = g.model.getType(2, t)
            # a piece lies on its CAD face: same type, and the CAD face of a flat piece shares its plane coordinate
            ok &= tp == ref[c][0] and (tp != "Plane" or any(abs(p[i] - ref[c][1][i]) < 1e-6 and abs(ref[c][1][i]) in (0, 18, 40, 90) for i in range(3)))
        check("F5: every split piece maps to its inspect_part face, the split plane to None", ok and sorted(set(c for c in m.values() if c)) == sorted(ref), (m, ref))
        g.model.mesh.generate(2); P, tr, fd = viz.extract_surface(g); g.finalize()
        check("F11: the split plane is not part of the surface; face ids are CAD ids", set(fd.tolist()) == set(ref), sorted(set(fd.tolist())))
        V, T, F = viz.tessellate_step(stp, [{"axis": "y", "at": 38}])
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        side = [k for k, (tp, c) in ref.items() if tp == "Plane" and abs(c[0] - 18) < 1e-6][0]
        check("F11: the flat x=18 side keeps one outward normal after a split (not read as curved)", np.all(n[F == side][:, 0] > 0), n[F == side][:3])
        # two plates on top of each other with one hole through both: the edge of the hole belongs to four faces
        gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0); o = gmsh.model.occ
        for x, z in ((0, 0), (40, 8)): o.cut([(3, o.addBox(x, 0, z, 100, 40, 8))], [(3, o.addCylinder(70, 20, z, 0, 0, 8, 5))])
        o.synchronize(); stp = os.path.join(d, "plates.step"); gmsh.write(stp); gmsh.finalize()
        g = viz.load_step(stp); own = {v: ([int(f) for f in g.model.getAdjacencies(3, v)[1]], g.model.occ.getMass(3, v)) for _, v in g.model.getEntities(3)}; g.finalize()
        V, T, F = viz.tessellate_step(stp); n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); vol = np.einsum("ij,ij->i", V[T[:, 0]], n) / 6
        got = {v: (float(vol[np.isin(F, f)].sum()), m) for v, (f, m) in own.items()}
        check("two touching plates: every face of both is turned outward", len(got) == 2 and all(abs(a / m - 1) < 0.01 for a, m in got.values()), got)
    finally:
        shutil.rmtree(d, ignore_errors=True)

print("test_r27_findings:", "all passed" if not FAIL else f"{len(FAIL)} FAILED")
sys.exit(1 if FAIL else 0)
