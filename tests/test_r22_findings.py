"""Regression checks for the round-22 e2e findings. Run natively with pixi: pixi run python tests/test_r22_findings.py (the mcp_server checks need the mcp package).
F1 an IGES re-import tolerance miss is a warning (exit 1), not a tool failure; F2 a DFM / export tool failure after the confirming solve keeps the result
(exit 1, not a refunded exit 2); F3 the failed-run cause line (feed and Solve error box); F4 topology.keep takes inline regions; F8 export_part states the
volume check; F14 no follow-on "in no member" error for a node of a rejected member; F15 job_status says how long an ended job took."""
import json, os, sys, tempfile
from pathlib import Path
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "console"))

# export.py gives IGES its own tolerance and a neutral-file mismatch exits 1 with a warning
import export as X
tol = X.iges_vol_tol(600.0, 1000.0)  # box-like body: area 600 mm2, volume 1000 mm3
bb = [[0, 0, 0], [10, 10, 10]]
ok_small = X.compare((1005.0, bb), (1000.0, bb), tol)["match"]   # 0.5 % off: inside the tessellation bound
bad_big = X.compare((1015.0, bb), (1000.0, bb), tol)["match"]    # 1.5 % off: outside it
check("F1: IGES volume tolerance derived from area and MESH_TOL", abs(tol - 2 * 600 * X.MESH_TOL / 1000) < 1e-12 and X.iges_vol_tol(600.0, 2000.0) == tol / 2, tol)
check("F1: a 0.5 % IGES volume error passes, 1.5 % fails at that tolerance", ok_small is True and bad_big is False, (ok_small, bad_big))
# F1 (behavioral): export.main on a neutral-file mismatch exits 1 with the warning. build123d and the neutral writer are stubbed
# (the real STEP/IGES/STL/3MF pass needs the full pixi environment); the mismatch branch and its exit code run as they do in the tool.
import contextlib, io, types
class _Ref:
    wrapped = None; volume = 1000.0
_fake_b123 = types.ModuleType("build123d"); _fake_b123.import_step = lambda p: _Ref()
_proj = Path(tempfile.mkdtemp(prefix="r22-export-")); (_proj / "cad").mkdir(); (_proj / "cad" / "part.step").write_text("stub")
_saved = (X.P, X.props, X.write_neutral, sys.argv, sys.modules.get("build123d"), X.area_of)
X.area_of = lambda w: 600.0  # export.main now meshes ref.wrapped for the volume error bound; the stub has no shape
X.P = str(_proj); X.props = lambda w: (1000.0, bb); sys.modules["build123d"] = _fake_b123; sys.argv = ["export.py", str(_proj), "neutral"]
X.write_neutral = lambda ref, out, ref_props: {"iges": {"file": "part.iges", "match": False, "volume_mm3": 1015.0, "d_volume_pct": 1.5, "d_bbox_mm": 0.0}}
_code, _buf = None, io.StringIO()
try:
    with contextlib.redirect_stdout(_buf): X.main()
except SystemExit as e: _code = e.code
finally:
    X.P, X.props, X.write_neutral, sys.argv = _saved[:4]; X.area_of = _saved[5]
    if _saved[4] is None: sys.modules.pop("build123d", None)
    else: sys.modules["build123d"] = _saved[4]
check("F1: a neutral-file mismatch exits 1 with the warning, never 2", _code == 1 and "warning: re-imported files do not match the analysed body: iges" in _buf.getvalue(), (_code, _buf.getvalue()[-300:]))

# run_chain turns a tool failure (exit 2) of a post-solve stage into exit 1; a failure before the solve stays exit 2
import jobs
tmp = Path(tempfile.mkdtemp(prefix="r22-"))
for name, rc in (("okstage", 0), ("dfm", 2), ("recon", 2)):
    (tmp / f"{name}.py").write_text(f"import sys; print('[{name}] boom'); sys.exit({rc})\n")
old_here, old_chains = jobs.HERE, dict(jobs.CHAINS)
try:
    jobs.HERE = tmp
    jobs.CHAINS["t_post"] = ("okstage", "dfm"); jobs.CHAINS["t_pre"] = ("okstage", "recon")
    import contextlib, io
    _o = io.StringIO()
    with contextlib.redirect_stdout(_o): rc, stage = jobs.run_chain(tmp, "t_post")
    out = _o.getvalue()
    check("F2: DFM tool failure after the solve ends exit 1 with the result kept", rc == 1 and stage == "dfm" and "results are kept" in out, (rc, stage, out))
    with contextlib.redirect_stdout(io.StringIO()): rc, stage = jobs.run_chain(tmp, "t_pre")
    check("F2: a failure before the confirming solve stays exit 2", rc == 2 and stage == "recon", (rc, stage))
finally:
    jobs.HERE = old_here; jobs.CHAINS.clear(); jobs.CHAINS.update(old_chains)
check("F2: post-solve stages are dfm and export", jobs.POST_SOLVE == ("dfm", "export"))

# the cause line of a failed run
import server as S
out = "[jobs] stage export\n[export] neutral files: step ok, iges MISMATCH\n[export] re-imported files do not match the analysed body: iges\n"
check("F3: cause is the last stage line, not the runner's", S.fail_cause(out) == "re-imported files do not match the analysed body: iges", S.fail_cause(out))
check("F3: an ERROR line wins", S.fail_cause("[mesh] ok\nERROR: member AX: node X is not in frame.nodes\n[frame] done\n") == "member AX: node X is not in frame.nodes")
check("F3: no output, no cause", S.fail_cause("") == "" and S.fail_cause("[jobs] stage topo\n") == "")
pd = Path(tempfile.mkdtemp(prefix="r22pd-")); (pd / ".mcp").mkdir(); (pd / ".mcp" / "engine.out").write_text(out)
note = S.mcp_fail_note(pd)
check("F3: Solve error note names the cause, no refund", note.startswith("The run failed: re-imported files") and "refund" not in note, note)
jsrc = open(os.path.join(HERE, "jobs.py"), encoding="utf-8").read()
check("F3: jobs.py writes the failure to the feed", 'console.append_log(pd, f"{lead} (exit {rc}' in jsrc and '"Run failed"' in jsrc)

# a node of a rejected member gets no follow-on "in no member" error; a node truly in no member still does
import frame
setup = {"analysis": "frame", "material": {"E_MPa": 200000, "nu": 0.3, "yield_MPa": 250}, "criteria": {"sf_required": 1.5},
         "frame": {"nodes": {"A": [0, 0, 0], "B": [1000, 0, 0]}, "sections": {"T": {"shape": "tube", "od": 25, "t": 2}},
                   "members": [{"name": "AX", "a": "A", "b": "X", "section": "T"}],
                   "supports": [{"node": "A", "dofs": [1, 2, 3, 4, 5, 6]}], "steps": [{"name": "static", "loads": [{"node": "B", "force": [0, 0, -100]}]}]}}
_, errs = frame.parse(setup)
check("F14: root error reported", any("node X is not in frame.nodes" in e for e in errs), errs)
check("F14: no follow-on error for node A", not any("support 0" in e and "no member" in e for e in errs), errs)
check("F14: node B (in no member at all) still reported", any("load 0" in e and "node B is in no member" in e for e in errs), errs)

import mcp_server as M
S_ = {"regions": {"BOREZONE": {"cylinder": {"center": [0, 0, 0], "axis": "x", "radius": 8, "inside": True}}, "PAD": {"faces": [5]}}}
try: M.lighten.check({"volume_fraction": 0.4, "keep": ["BOREZONE", {"box": {"y": [86, 90]}}], "extrude": "x"}, S_); ok = True
except Exception as e: ok = e
check("F4: inline keep region accepted", ok is True, ok)
try: M.lighten.check({"volume_fraction": 0.4, "keep": ["NOPE"]}, S_); bad = None
except Exception as e: bad = str(e)
check("F4: unknown region name still refused, message names inline regions", bad and "inline regions" in bad, bad)
chk = {"analysed": {"volume_mm3": 25339.6033}, "step": {"file": "part.step", "volume_mm3": 25339.6, "d_volume_pct": 0.0, "match": True},
       "iges": {"file": "part.iges", "volume_mm3": 25296.2179, "d_volume_pct": -0.17122, "match": True}, "native": {}}
v = M.export_verdict(0, "", chk, ["neutral"])
check("F8: export reply states the volume check", "Volume check against the analysed 25339.6 mm3" in v and "iges 25296.2 mm3 (-0.171 %)" in v, v)
check("F2: stage note for export says the results are kept", "results are kept" in M.STAGE_RC1["export"] and "results are kept" in M.STAGE_RC1["dfm"])

print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
sys.exit(1 if FAIL else 0)
