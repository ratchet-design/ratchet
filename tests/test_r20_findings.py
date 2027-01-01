"""Regression checks for the round-20 e2e findings (engine, MCP, pictures and console server side). Run natively with pixi: pixi run python tests/test_r20_findings.py.
F1 the plausibility heading says which flags fail; F2 a mode carried by a few nodes is flagged local and its picture marks the peak;
F3 a run that judged nothing reads CHECKED everywhere; F6 the node-limit advice names thin walls; F8 job_results gives one verdict with DFM;
F11 mesh_inverted words fit a buckle run; F12 mode 1 pictures are named fine-mode-1-umag.png."""
import os, sys
from testkit import FAIL, seg, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda *p: open(os.path.join(HERE, *p), encoding="utf-8").read()
src, msrc, ssrc, psrc = rd("engine.py"), rd("mcp_server.py"), rd("console", "server.py"), rd("pics.py")

import numpy as np
ns = {"np": np}
for k in ("mode_spread", "lowest_buckle", "plausibility"): exec(seg(src, k), ns)
pl, spread = ns["plausibility"], ns["mode_spread"]

# the inverted-mesh warning names what the run reports
b = pl(100.0, inv=(2000, 100000), an="buckle", bfs=[155.38])
check("F11: buckle mesh_inverted words", any(f["code"] == "mesh_inverted" and "buckling factors" in f["msg"] and "stress" not in f["msg"] for f in b), b)
s = pl(100.0, inv=(2000, 100000))
check("F11: static mesh_inverted keeps the stress words", any("stress there is less reliable" in f["msg"] for f in s), s)

# a mode on one node is local; a mode over the part is not
blk_local = np.zeros((20000, 4)); blk_local[:, 0] = np.arange(1, 20001); blk_local[13295, 1:4] = [0, 0, 1.0]; blk_local[13296, 1:4] = [0, 0.3, 0]
blk_glob = np.zeros((20000, 4)); blk_glob[:, 0] = np.arange(1, 20001); blk_glob[:, 3] = np.linspace(0, 1, 20000)
sp = spread([blk_local, blk_glob])
check("F2: mode_spread counts and finds the peak node", sp[0] == (2, 20000, 13296) and sp[1][0] > 15000, sp)
f2 = pl(100.0, an="buckle", bfs=[155.38, 161.9], spread=sp)
loc = [f for f in f2 if f["code"] == "mode_local"]
check("F2: local mode flagged with its mode and factor, global one not", len(loc) == 1 and loc[0]["mode"] == 1 and "bf1 155.38" in loc[0]["msg"] and "node 13296" in loc[0]["msg"], f2)
sys.path.insert(0, HERE); import contract
check("F2: mode_local only warns", "mode_local" in contract.WARN_ONLY and "WARN_ONLY = contract.WARN_ONLY" in ssrc)
check("F2: engine reads the last N mode blocks of the frd", 'values=True); Db_ = Bf_.get("DISP", [])' in src and "else Db_[-N_:]; spr_ = mode_spread(mb_)" in src and "mode_spread(mb_)" in src and "an=AN, spread=spr_" in src)

# the heading names the warn-only codes and each line says FAILS or WARNING
sys.path.insert(0, HERE); import record  # noqa: E402
d_ = record._doubts(record.Names({}), {"plausibility": []}, {"plausibility": [{"code": "mode_local", "msg": "mode 1 (f = 1.8) is local"}, {"code": "displacement", "msg": "the peak displacement is 90% of the model size"}]})
check("F1: each doubt says whether it fails the result", [x.split(",")[0] for x in d_[2:4]] == ["- Fails the result", "- Warning"]
      and 'if f_["code"] not in WARN_ONLY]' in src and "a flagged fine level fails the overall result, except free_body" not in src)

# SF NOT COMPUTED in the engine report, the console verdict line and job_results
check("F3: engine writes SF NOT COMPUTED for a static or vibration run that judged nothing", 'nosf = ok and (SU.get("analysis", "static") in ("static", "transient", *vibration.KINDS) or SU["analysis"] == "thermal_stress" and not tmp) and not pla and not sf and not fat and not fdl and (jnt or {}).get("pass") is None and not [c for c in checks if c["pass"] is not None]' in src and "contract.unjudged(R)" in open(os.path.join(HERE, "record.py"), encoding="utf-8").read())
sys.path.insert(0, os.path.join(HERE, "console"))
import server as S
R = {"analysis": "static", "pass": True, "converged": True, "mesh_checked": False, "levels": {"fine": {"probes": {}}}}
check("F3: sf_missing on a static run with no SF", S.sf_missing(R) and not S.sf_missing({**R, "sf": {"value": 2.0}}) and not S.sf_missing({**R, "analysis": "modal"}) and S.sf_missing({"sf_missing": True}))
import tempfile, json, pathlib
d = pathlib.Path(tempfile.mkdtemp()); (d / "results.json").write_text(json.dumps(R))
vl = S.verdict_line(d)
check("F3: list_parts / START_HERE line reads CHECKED, not PASS", vl.startswith("CHECKED (") and "nothing checks the result against a limit" in vl, vl)
check("F12: START_HERE ranks mode 1 first among mode pictures", sorted(["pics/fine-mode-2-umag.png", "pics/fine-mode-1-umag.png"], key=S.pic_rank)[0] == "pics/fine-mode-1-umag.png")
check("F3: job_results first line and submit note", 'contract.unjudged(R)[0] if nosf' in msrc and "reads 'CHECKED', not PASS" in msrc)

# F12 pictures: mode 1 named like the others
import picwait
check("F12: mode 1 picture name", [picwait.base({"tag": t, "mode": k}) for t, k in (("fine", 1), ("fine--mode-2", 2), ("fine", None))] == ["fine-mode-1", "fine-mode-2", "fine"])
print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED"); sys.exit(1 if FAIL else 0)
