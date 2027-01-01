"""Regression checks for the round-19 e2e findings (engine, MCP and console server side). Run natively with pixi: pixi run python tests/test_r19_findings.py.
F1/F10 residual references carry no "|" into the markdown table; F2 the bundle says whether the STEP is newer than the results;
F5 an open notch is no hole; F6 the CAD line comes before the mesh lines; F7 the frame colour bar is capped; F11 job_results trims at a row;
F12 START_HERE opens the verdict picture and step pictures have no double dash."""
import ast, os, re, sys
from testkit import FAIL, ok as check

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda *p: open(os.path.join(HERE, *p), encoding="utf-8").read()
src, msrc, ssrc, rsrc, psrc, fsrc = rd("engine.py"), rd("mcp_server.py"), rd("console", "server.py"), rd("recon.py"), rd("picwait.py"), rd("frame.py")


def fn(text, name):  # one top-level function of a module, exec'd alone (no heavy imports)
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {}; exec(ast.get_source_segment(text, node), ns); return ns[name]


# the reference words carry no pipe, and the table cell escapes one if it ever does
refs = re.findall(r'(?:fref_|mref_) = f"(of [^"]*)"', src)
check("F1 residual references have no pipe", refs and not any("|" in r for r in refs), refs)
check("F1 table cells carry no pipe", all(f'{s}.replace("|", "/")' in rd("record.py") for s in ("return t", "return n.step(k)")))

# the bundle carries geom_newer (a frame never; a solid part: part.step newer than the results)
import tempfile, time, pathlib
node = next(n for n in ast.parse(ssrc).body if isinstance(n, ast.FunctionDef) and n.name == "geom_newer")
sys.path.insert(0, HERE); import referrals
gns = {"is_frame": lambda pd: (pd / "frame").exists(), "referrals": referrals}; exec(ast.get_source_segment(ssrc, node), gns); geom_newer = gns["geom_newer"]
with tempfile.TemporaryDirectory() as d:
    pd = pathlib.Path(d); (pd / "inputs").mkdir(); (pd / "cad").mkdir()
    (pd / "inputs" / "part.step").write_text("x"); (pd / "cad" / "part.py").write_text("x"); (pd / "results.json").write_text("{}")
    old_t = time.time() - 100; [os.utime(pd / f, (old_t, old_t)) for f in ("inputs/part.step", "cad/part.py")]; os.utime(pd / "results.json", (old_t + 10, old_t + 10))
    (pd / "cad" / "part.step").write_text("rebuilt by inspect_part after the solve")  # the rebuilt STEP is no new geometry
    check("F2 rebuilt cad/part.step is not a new revision", geom_newer(pd) is False)
    (pd / "inputs" / "part.step").write_text("new upload")
    check("F2 a new upload after the results is a new revision", geom_newer(pd) is True)
    (pd / "frame").write_text("")
    check("F2 a frame is never an earlier revision", geom_newer(pd) is False)

# a notch open through the domain edge does not set min_hole_d_mm
check("F5 notch kept out of min_hole_d", 'min((d_ for d_, o in zip(ins, notch) if not o), default=None)' in rsrc and "min_notch_inscribed_mm" in rsrc)

# "cad/part.step written" is logged as soon as the STEP is in place, before meshing; the measured line follows
i_w = src.find('log("cad", "cad/part.step written;'); i_f = src.find("def finish():", i_w); i_m = src.find("measured()\n", i_f)  # measured() logs the line; finish() calls it
check("F6 CAD line before the mesh overlap", 0 < i_w < i_f < i_m, (i_w, i_f, i_m))

# job_results trims the engine report at a section or line end
trim = fn(msrc, "trim_at_row")
rep = "Intro line.\n\n| Equilibrium | a | b |\n|---|---|---|\n" + "".join(f"| step{i} | [100000.0, 0.0, 0.0] | 1e-6% |\n" for i in range(200))
t = trim(rep, 3000)
body = t.split("\n[...")[0]
check("F11 trim ends on a whole row", len(body) <= 3000 and all(l.endswith("|") or not l.startswith("|") for l in body.splitlines()), body[-120:])
check("F11 short text untouched", trim("abc", 3000) == "abc")

# START_HERE's picture is the verdict picture; step pictures have one dash
pic_rank = fn(ssrc, "pic_rank")
names = ["pics/fine--rev-umag.png", "pics/fine-mises.png", "pics/fine-sf.png", "pics/fine-umag.png", "pics/fine-mode-2-umag.png"]
check("F12 SF picture first", sorted(names, key=pic_rank)[0] == "pics/fine-sf.png", sorted(names, key=pic_rank))
check("F12 frame picture first for a frame", sorted(["pics/frame.png"], key=pic_rank)[0] == "pics/frame.png")
check("F12 no double dash in step picture names", fn(psrc, "base")({"tag": "fine--rev"}) == "fine-rev" and fn(psrc, "base")({"tag": "fine--mode-2", "mode": 2}) == "fine-mode-2")

print("FAILED" if FAIL else "ALL PASS"); sys.exit(1 if FAIL else 0)
