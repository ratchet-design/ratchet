"""Regression checks for the round-29 e2e findings. Run: python tests/test_r29_findings.py (host).
F1 a confirming solve that ends exit 1 still runs DFM and export; F2 the engine records the gap from the verdict point to the nearest
excluded region and job_results gives the singularity advice; F3 one moment-residual reference; F4 the frame picture names the lowest
yield SF and says when buckling governs; F7 the frame reactions table has a heading and units. (F8, the digits of the report tables: test_record.)"""
import os, sys, tempfile
from pathlib import Path
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import jobs
tmp = Path(tempfile.mkdtemp(prefix="r29-"))
for name, rc in (("engine", 1), ("dfm", 0), ("export", 0), ("recon", 0), ("eng2", 2)):
    (tmp / f"{name}.py").write_text(f"import sys; print('[{name}] ran'); sys.exit({rc})\n")
old_here, old_chains = jobs.HERE, dict(jobs.CHAINS)
try:
    jobs.HERE = tmp
    jobs.CHAINS["t1"] = ("recon", "engine", "dfm", "export"); jobs.CHAINS["t2"] = ("recon", "eng2", "dfm")
    def chain(mode):  # run_chain lets the stages print to this process's stdout: capture it at the fd level
        sys.stdout.flush(); saved = os.dup(1)
        with open(tmp / "chain.out", "w", encoding="utf-8") as f: os.dup2(f.fileno(), 1)
        try: rc, stage = jobs.run_chain(tmp, mode)
        finally: sys.stdout.flush(); os.dup2(saved, 1); os.close(saved)
        return rc, stage, (tmp / "chain.out").read_text(encoding="utf-8")
    rc, stage, out = chain("t1")
    check("F1: engine exit 1 still runs dfm and export", rc == 1 and stage == "engine" and "[dfm] ran" in out and "[export] ran" in out, (rc, stage, out))
    rc, stage, out = chain("t2")
    check("F1: an engine tool failure (exit 2) still stops the chain", rc == 2 and stage == "eng2" and "[dfm] ran" not in out, (rc, stage, out))
finally:
    jobs.HERE = old_here; jobs.CHAINS.clear(); jobs.CHAINS.update(old_chains)

esrc = open(os.path.join(HERE, "engine.py"), encoding="utf-8").read()
msrc = open(os.path.join(HERE, "mcp_server.py"), encoding="utf-8").read()
fsrc = open(os.path.join(HERE, "frame.py"), encoding="utf-8").read()
check("F1: job_status says DFM and export still ran", "DFM and export still ran on the rebuilt part" in msrc)
check("F2: engine stores stress_at.near_excluded from the excluded nodes", 'out["stress_at"]["near_excluded"] = {"region": zones.entry(x_)[0], "name": rlabel(x_), "gap_mm": round(d_, 3)}' in esrc)
check("F2: job_results gives the near-excluded advice", 'at.get("near_excluded")' in msrc and "the verdict stress sits" in msrc)
check("F3: one moment reference, both terms named", "the larger of applied moment" in esrc and 'f"of applied moment {sm_:.4g} N mm" if' not in esrc)
check("F4: frame picture label", "lowest yield SF:" in fsrc and "buckling governs at" in fsrc and '" governing: ' not in fsrc)
check("F7: reactions heading and units", "Reactions at the held nodes (forces in N, moments in N mm)" in fsrc and "| Fx (N) |" in fsrc and "| Mx (N mm) |" in fsrc)
print("FAILS", len(FAIL)); sys.exit(1 if FAIL else 0)
