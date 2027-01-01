"""Regression checks for the round-16 e2e findings (engine side). Run natively with pixi: pixi run python tests/test_r16_findings.py (one small buckling run)."""
import json, os, re, tempfile, types
from pathlib import Path
import testkit
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(HERE, "engine.py"), encoding="utf-8").read()

# buckle factors far from ccx's eigensolver shift (1) are wrong (4 identical modes): the step load is rescaled and ccx runs again
fn = re.search(r"def buckle_rescale.*?\n    return r\n", src, re.S).group(0)
seq = [[-5.758e6, -3.868e5, -1.281e5, 3.4995e5], [1.23, 1.25, 1.3, 1.4]]
calls = {"solve": 0, "deck": 0}; written = {}
ns = {"BS": 1e-3, "BUCKLE_OK": {}, "dat_table": lambda tag, head, col: seq[min(calls["solve"], len(seq) - 1)],
      "log": lambda *a: None, "path": lambda *a: "/".join(a), "jwrite": lambda p, d: written.update({p: d}),
      "level_deck_job": lambda SU, tag, Z: calls.__setitem__("deck", calls["deck"] + 1),
      "level_solve": lambda tag, size, Z, rf: (calls.__setitem__("solve", calls["solve"] + 1), "r%d" % calls["solve"])[1]}
exec(fn, ns)
Z = types.SimpleNamespace(bs=1e-3); ns["BUCKLE_OK"].clear()
r = ns["buckle_rescale"]({"buckle": 4, "mesh": {}}, "coarse", 2.1, Z, "r0")
check("F1 far factors rescale once and stop in range", calls["solve"] == 1 and r == "r1" and abs(Z.bs - 3.4995e5 * 1e-3 / 3) < 1e-9)
check("F1 scale written for viz.py", written.get("fea/coarse/buckle_scale.json") == {"scale": Z.bs})
seq[:] = [[2.5, 3.0, 4.0, 5.0]]; calls.update(solve=0, deck=0); Z = types.SimpleNamespace(bs=1e-3); ns["BUCKLE_OK"].clear()
ns["buckle_rescale"]({"buckle": 4, "mesh": {}}, "fine", 2.1, Z, "r0")
check("F1 factors already in range: no second solve", calls["solve"] == 0 and Z.bs == 1e-3)
seq[:] = [[5e4, 6e4, 7e4, 8e4], [0.5e-0 * 3, 2.0], [2.0, 2.5, 3.0, 3.5]]; calls.update(solve=0); Z = types.SimpleNamespace(bs=1e-3); ns["BUCKLE_OK"].clear()
ns["buckle_rescale"]({"buckle": 4, "mesh": {}}, "fine", 2.1, Z, "r0")  # the rescale overshot (ccx dropped factors below 1): scale cut 10x
check("F1 overshoot (fewer factors than asked) cuts the scale", calls["solve"] == 2 and abs(Z.bs - 5e4 * 1e-3 / 3 / 10) < 1e-12)
# the same in a run: a 5 x 5 x 100 column under 1 N. Euler, one end free: pi^2 E I / (4 L^2) = 2570 N, so the first scale is far off
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    pd = Path(tmp) / "column"; (pd / "cad").mkdir(parents=True); (pd / "cad" / "part.py").write_text("from build123d import Box, Pos\npart = Pos(0, 0, 50) * Box(5, 5, 100)\n"); end = lambda z: {"plane": {"axis": "z", "at": z}}
    (pd / "setup.json").write_text(json.dumps({"analysis": "buckle", "buckle": 2, "material": {"name": "steel", "E_MPa": 200000, "nu": 0.3}, "mesh": {"size_mm": 5}, "bcs": [{"region": end(0), "dofs": [1, 2, 3]}], "loads": [{"type": "force", "region": end(100), "vector": [0, 0, -1]}]}))
    testkit.run("engine.py", pd, "coarse", env={"ENGINE_LOCK": str(pd / "lock"), "RATCHET_EXTERNAL_SOLVER": "off"}); d = pd / "fea" / "coarse"; job = (d / "job.inp").read_text(); scale = json.loads((d / "buckle_scale.json").read_text())["scale"]
    bf = json.loads((d / "level.json").read_text())["probes"]["bf1"]; put = -sum(float(l.split(",")[2]) for l in re.search(r"\*BUCKLE.*?\*CLOAD[^\n]*\n(.*?)\n\*", job, re.S).group(1).splitlines() if l.split(",")[1].strip() == "3")
    check(f"F1 the deck carries the load x the level's scale ({put:.4g} against {scale:.4g}) and the factor is that of the real load ({bf:.5g} against 2570)", scale != 1e-3 and abs(put / scale - 1) < 1e-4 and abs(bf / 2570 - 1) < 0.03)


# a faces region loads only element faces meshed on its CAD faces
check("F5 pressure, bearing and distributed loads use the CAD-face filter", src.count('over("force", l["region"], LFc(m, l["region"]))') == 2 and src.count('over("pressure", l["region"], LFc(m, l["region"]))') == 2 and "keep = [np.isin(Z.cad[b_].of(" in src)

# a free body held only by contact pairs that start apart is a setup error (exit 5), named with the gap
check("F15 contact gap refusal is a setup error", re.search(r'die\(5, "setup", f"Nothing holds \{fb_\}: it has no support', src) is not None)

# the results record the node limit for the refine advice
check("F6 results carry mesh.max_nodes", '"max_nodes": int(os.environ["MAX_NODES"])' in src)

print("ALL PASS" if not FAIL else f"{len(FAIL)} FAILED")
raise SystemExit(1 if FAIL else 0)
