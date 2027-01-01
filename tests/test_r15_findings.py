"""Regression test for r15 findings F2 (get_setup side), F4, F12, F13 (modal density line) and the r13 F12 backlog (RAM size to 0.5 mm):
python tests/test_r15_findings.py. Hand-worked values are in each check. engine.py imports build123d and gmsh, so its functions are cut
out of its source and exec'd with stubs (as test_r13_messages.py does); topo_lines and WORKFLOW come from mcp_server."""
import json, math, os, shutil, sys, tempfile
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
ok = []


def check(name, cond, info=""):
    assert cond, f"{name}: {info}"
    ok.append(name)


src = (APP / "engine.py").read_text(encoding="utf-8")


def block(start):  # the source from one def to the next top-level def
    i = src.index(start)
    return src[i:src.index("\ndef ", i + 1) + 1]


# the RAM size rounds up to 0.5 mm (fit_size gives 2.9 -> 3.0)
ns = {"os": os, "solvers": __import__("solvers"), "math": math, "json": json, "path": lambda *a: str(APP / "__no_such_dir__", *a), "P": str(APP)}
os.environ.pop("MAX_NODES", None)
exec(block("def sizes("), ns)
exec(block("def memsafe("), ns)
ns["mem_total"] = lambda: 16e9
ns["prev_fine"] = lambda: None
ns["fit_size"] = lambda ms, rf, n, p: 2.9
check("backlog RAM size 2.9 -> 3.0", ns["sizes"](2.0, 2.0)[1] == 3.0, ns["sizes"](2.0, 2.0))
ns["fit_size"] = lambda ms, rf, n, p: 3.0
check("backlog RAM size 3.0 stays 3.0", ns["sizes"](2.0, 2.0)[1] == 3.0, ns["sizes"](2.0, 2.0))
ns["fit_size"] = lambda ms, rf, n, p: 2.01
check("backlog RAM size 2.01 -> 2.5", ns["sizes"](2.0, 2.0)[1] == 2.5, ns["sizes"](2.0, 2.0))

# a modal Material line shows density, a static one keeps yield
from record import model_lines  # noqa: E402
mm = {"name": "steel", "E_MPa": 200000, "nu": 0.3, "yield_MPa": 250, "density_t_mm3": 7.85e-9}
modal = model_lines({"analysis": "modal", "material": mm})[0]
static = model_lines({"analysis": "static", "material": mm})[0]
check("F13 modal shows density", modal == "Material: steel (E 200000 MPa, nu 0.3, density 7850 kg/m3).", modal)
check("F13 static keeps yield", static == "Material: steel (E 200000 MPa, nu 0.3, yield 250 MPa).", static)

# the one reopen rule, in the workflow the agent reads (get_workflow) and nowhere else with the old wording
rule = "it reopens your newest answer (only until you ask the next question or move past the next gate; the part then waits again, so redo the work that used it)"
import mcp_server as M  # noqa: E402
check("F12 workflow carries the rule", rule in M.WORKFLOW, "")

# the built Part is judged against the target relatively (2 %), as recon.py does: 0.41732 / 0.4 is +4.3 %, so WARNING
d = tempfile.mkdtemp(prefix="r15-topo-")
try:
    def topo(bvf, tgt=0.4):
        os.makedirs(os.path.join(d, "fea", "topo"), exist_ok=True)
        json.dump({"volume_fraction_target": tgt, "volume_fraction": 0.4, "built_volume_fraction": bvf, "iterations": 60, "converged": True, "compliance_ratio": 1.5, "mass_kg": 0.1, "built_mass_kg": 0.12},
                  open(os.path.join(d, "fea", "topo", "topo.json"), "w"))
        return M.topo_lines(Path(d))
    warn = [l for l in topo(0.41732) if l.startswith("WARNING: the built Part")]
    check("F4 +4.3 % flags the warning", len(warn) == 1, warn)
    check("F4 warning names the built share", "keeps 42% of the domain volume" in warn[0], warn)
    check("F4 0.405 vs 0.4 (+1.25 %) is quiet", not [l for l in topo(0.405) if l.startswith("WARNING")], "")
    check("F4 0.3852 vs 0.4 (-3.7 %) flags", any(l.startswith("WARNING") for l in topo(0.3852)), "")
finally:
    shutil.rmtree(d, ignore_errors=True)

# a refused run (exit 5) puts back the setup of the last solved run; get_setup reads setup.json
import jobs  # noqa: E402
d = tempfile.mkdtemp(prefix="r15-setup-")
try:
    pd = Path(d)
    os.makedirs(pd / ".mcp")
    (pd / "setup.json").write_text('{"v": "solved"}')
    (pd / "results.json").write_text("{}")
    jobs.solved_setup(pd, 0)
    check("F2 snapshot taken on a solved run", (pd / ".mcp" / "solved-setup.json").read_text() == '{"v": "solved"}', "")
    (pd / "setup.json").write_text('{"v": "refused"}')
    (pd / "results.json").unlink()
    jobs.solved_setup(pd, 5)
    check("F2 refused setup replaced by the solved one", (pd / "setup.json").read_text() == '{"v": "solved"}', (pd / "setup.json").read_text())
    (pd / "setup.json").write_text('{"v": "failed"}')
    jobs.solved_setup(pd, 2)
    (pd / "setup.json").write_text('{"v": "changed while it ran"}')
    jobs.solved_setup(pd, 5, {"v": "failed"})
    check("a setup changed while a failing run was at work stays", (pd / "setup.json").read_text() == '{"v": "changed while it ran"}', (pd / "setup.json").read_text())
    (pd / "setup.json").write_text('{"v": "failed"}')
    jobs.solved_setup(pd, 2, {"v": "failed"})
    check("F2 exit 2 restores too", (pd / "setup.json").read_text() == '{"v": "solved"}', "")
finally:
    shutil.rmtree(d, ignore_errors=True)

# F4 (part): recon.py writes the missed-target warning into recon.json, where the console Recon card reads it
check("F4 recon.json gets the warnings list", 'R["warnings"] = warns; json.dump(R, open(path("recon.json"), "w", encoding="utf-8")' in (APP / "recon.py").read_text(encoding="utf-8"), "")

# export_part says what export.py refused (file and % off) and names the native rebuilds not written
mm_line = "[export] cad/features.json rebuild does not match cad/part.step (volume +24.5800 % off, bbox 0.0000 mm): no native rebuild written, cad/features.json not shipped in export/"
nat_no = {"fusion": "not written: the IR does not rebuild the analysed body", "freecad": "not written: the IR does not rebuild the analysed body"}
v = M.export_verdict(1, "[export] neutral files: part.step ok\n" + mm_line + "\n", {"native": nat_no}, ["fusion", "freecad", "neutral"])
check("F5 mismatch names the file and the % off", v.startswith("Export finished with a mismatch: cad/features.json rebuild does not match cad/part.step (volume +24.5800 % off"), v)
check("F5 mismatch lists the native targets not written", v.endswith("Native rebuilds NOT written: fusion (not written: the IR does not rebuild the analysed body); freecad (not written: the IR does not rebuild the analysed body)."), v)
check("F5 no native target is claimed written", "Native rebuilds written" not in v, v)
check("F5 a target not requested is not named", "onshape" not in M.export_verdict(1, mm_line, {"native": {"onshape": "x"}}, ["neutral"]), "")
v0 = M.export_verdict(0, "", {"native": {"fusion": "written (not run live)"}}, ["fusion"])
check("F5 passed export names the native target written", v0 == "Export passed. Native rebuilds written: fusion.", v0)

# props.json volume and bbox come from the STEP the child just exported (the file the mass and the exports use), not the in-memory part
cad_child = src[src.index('CAD_CHILD = """'):src.index('def cad(')]
check("F16 props read the exported STEP", "q = import_step(sys.argv[2])" in cad_child and "export.volume_of(q)" in cad_child and "volume_of(p)" not in cad_child, "")
check("F16 props bbox from the same STEP", "b = q.bounding_box()" in cad_child and "b = p.bounding_box()" not in cad_child, "")
check("F16 STEP read before the parent renames it", cad_child.index("import_step(sys.argv[2])") < cad_child.index("print('@@STEP@@'"), "")

print(f"test_r15_findings: {len(ok)} checks passed")
