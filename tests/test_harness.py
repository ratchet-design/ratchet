"""Tests for the 4 Ratchet MCP harness upgrades:
1. Upfront DFM playbook (get_dfm_rules + ratchet://dfm/index & ratchet://dfm/{process})
2. Classical hand-calc tool (hand_calc + handcalc.py 24 calculators)
3. Design Loop prompts, resources & 4 validated gold examples (engine.py check / frame.py check)
4. Parametric size optimization (optimize_size + job_results size.json summary), manufacturing_options guards, and _clean_err traceback sanitization.
Run: pixi run python -m pytest -q tests/test_harness.py"""
import asyncio, json, os, re, socket, subprocess, sys, tempfile, time
from pathlib import Path
import pytest
import testkit

HERE = Path(__file__).resolve().parents[1]
tmp = Path(tempfile.mkdtemp(prefix="harness-test-"))
PARTS = tmp / "parts"
PARTS.mkdir()
_s = socket.socket()
_s.bind(("127.0.0.1", 0))
PORT = _s.getsockname()[1]
_s.close()
BASE = f"http://127.0.0.1:{PORT}"
ENV = {**os.environ, "PARTS_DIR": str(PARTS), "DATA_HOME": str(tmp), "MCP_PORT": str(PORT), "ENGINE_LOCK": str(tmp / "engine.lock")}
ENV.pop("ENGINE_LOCK_HELD", None)
os.environ.update(PARTS_DIR=ENV["PARTS_DIR"], DATA_HOME=ENV["DATA_HOME"], MCP_PORT=ENV["MCP_PORT"], ENGINE_LOCK=ENV["ENGINE_LOCK"])
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "console"))

import dfm, handcalc, harness
import mcp_server as ms


@pytest.fixture(scope="module")
def server():
    yield from testkit.mcp_server(ENV, tmp / "server.log")


@pytest.fixture(scope="module")
def box_step():
    p = tmp / "box.step"
    subprocess.run(
        [sys.executable, "-c", f"from build123d import Box, Align, export_step; export_step(Box(100, 20, 10, align=(Align.MIN, Align.MIN, Align.MIN)), r'{p}')"],
        check=True,
    )
    return p


def call(tool, **a): return testkit.mcp_call(BASE, tool, **a)[:2]


# ---------------------------------------------------------------- 1. Upfront DFM Playbook
def test_dfm_playbook_all_processes():
    idx = harness.dfm_index()
    for p in dfm.PROCESSES:
        assert p in idx and f"ratchet://dfm/{p}" in idx
        pb = harness.dfm_playbook(p, material="6061-T6" if not p.startswith("am_") else "PLA", thickness_mm=3.0)
        assert f"# DFM Playbook: `{p}`" in pb and "## Hard Rules" in pb and "## Advisory Notes" in pb
    with pytest.raises(ValueError):
        harness.dfm_playbook("laser_magic")
    with pytest.raises(ValueError):
        harness.dfm_playbook("cnc_3axis", thickness_mm=-1.0)
    with pytest.raises(ValueError):
        harness.dfm_playbook("cnc_3axis", supports=True)


def test_get_dfm_rules_mcp(server):
    err, txt = call("get_dfm_rules", process="sheet_metal", material="5052", thickness_mm=2.0)
    assert not err and "sheet_metal" in txt and "2 mm" in txt and "Hard Rules" in txt
    err, txt = call("get_dfm_rules", process="am_fdm", material="PLA", supports=False)
    assert not err and "Supports allowed: `False`" in txt and "max_overhang_deg" in txt
    err, txt = call("get_dfm_rules", process="bad_process")
    assert err and "process must be one of" in txt


# ---------------------------------------------------------------- 2. Classical Hand Calcs
def test_handcalc_unit_and_errors():
    cat = handcalc.run("list")
    assert len(cat["calculators"]) == 24
    for expected in ("rect", "tube", "bolt_lug", "euler_johnson", "plate_buckling", "steel_fatigue", "sn_fatigue", "planar_frame"):
        assert expected in cat["calculators"]
    res = handcalc.run("cantilever_point", {"F_N": 500, "L_mm": 100, "E_MPa": 68900, "I_mm4": 1666.6667, "c_mm": 5})
    assert abs(res["tip_deflection_mm"] - 1.45138) < 1e-2 and abs(res["sigma_root_MPa"] - 150.0) < 1e-2
    with pytest.raises(ValueError, match="unknown calculator"):
        handcalc.run("nope", {})
    with pytest.raises(ValueError, match="missing required"):
        handcalc.run("rect", {"b_mm": 10})
    with pytest.raises(ValueError, match="unknown parameter"):
        handcalc.run("rect", {"b_mm": 10, "h_mm": 5, "bogus": 1})


def test_hand_calc_mcp(server):
    err, txt = call("hand_calc", calc="list")
    assert not err and len(json.loads(txt)["calculators"]) == 24
    err, txt = call("hand_calc", calc="bolt_lug", params={"F_N": 10000, "d_mm": 10, "t_mm": 8, "w_mm": 30, "e_mm": 18, "yield_MPa": 276})
    d = json.loads(txt)
    assert not err and d["calc"] == "bolt_lug" and abs(d["sigma_bearing_MPa"] - 125.0) < 1e-3
    # JSON string params accepted too
    err, txt = call("hand_calc", calc="rect", params=json.dumps({"b_mm": 20, "h_mm": 10}))
    assert not err and abs(json.loads(txt)["I_mm4"] - 1666.6667) < 0.01
    # Formula strings rejected
    err, txt = call("hand_calc", calc="rect", params={"b_mm": "=10+10", "h_mm": 10})
    assert err and "=' are not allowed" in txt
    # Non-finite results serialized as strict JSON
    err, txt = call("hand_calc", calc="steel_fatigue", params={"Sut_MPa": 500, "surface": "machined", "d_mm": 10, "sa_MPa": 0.0, "sm_MPa": -50.0})
    assert not err and json.loads(txt)["goodman_sf"] == "infinite"


# ---------------------------------------------------------------- 3. Prompts, Resources & Gold Examples
@pytest.mark.parametrize("name", list(harness.GOLD_EXAMPLES))
def test_gold_examples_validate(name):
    ex = harness.GOLD_EXAMPLES[name]
    for hc in ex["hand_calc_calls"]:
        res = handcalc.run(hc["calc"], hc["params"])
        assert res["calc"] == hc["calc"]
    pd = Path(tempfile.mkdtemp(prefix=f"gold-{name}-"))
    setup = ex["setup"]
    if setup.get("analysis") == "frame":
        (pd / "setup.json").write_text(json.dumps(setup), encoding="utf-8")
        p = subprocess.run([sys.executable, str(HERE / "frame.py"), str(pd), "check"], capture_output=True, text=True, timeout=60)
    else:
        p = subprocess.run([sys.executable, str(HERE / "engine.py"), str(pd), "check"], input=json.dumps(setup), capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, f"{name}: rc={p.returncode}\n{p.stdout}\n{p.stderr}"


def test_prompts_and_resources_mcp(server):
    async def go():
        async with testkit.mcp_client(BASE) as c:
            prompts = {p.name for p in (await c.list_prompts()).prompts}
            assert {"design_part", "analyse_part"} <= prompts
            p1 = await c.get_prompt("design_part", {"description": "camera bracket", "process": "cnc_3axis", "material": "6061-T6"})
            t1 = "\n".join(m.content.text for m in p1.messages)
            assert "camera bracket" in t1 and "get_dfm_rules" in t1 and "hand_calc" in t1
            p2 = await c.get_prompt("analyse_part", {"part_id": "p-123", "goal": "check SF >= 2"})
            t2 = "\n".join(m.content.text for m in p2.messages)
            assert "p-123" in t2 and "inspect_part" in t2

            res_uris = {str(r.uri) for r in (await c.list_resources()).resources}
            assert {"ratchet://dfm/index", "ratchet://workflow/design-loop", "ratchet://examples/index"} <= res_uris
            tpl_uris = {str(t.uri_template) for t in (await c.list_resource_templates()).resource_templates}
            assert {"ratchet://dfm/{process}", "ratchet://examples/{name}"} <= tpl_uris

            for uri, needle in (
                ("ratchet://dfm/index", "cnc_3axis"),
                ("ratchet://dfm/am_fdm", "max_overhang_deg"),
                ("ratchet://workflow/design-loop", "9-Gate Loop"),
                ("ratchet://examples/index", "cantilever-bracket"),
                ("ratchet://examples/cantilever-bracket", "optimize_size"),
                ("ratchet://examples/cnc-bell-crank", "7075-T6"),
                ("ratchet://examples/fdm-mount", "PETG-print"),
                ("ratchet://examples/tube-frame", "4130"),
            ):
                rr = await c.read_resource(uri)
                body = "\n".join(x.text for x in rr.contents if hasattr(x, "text"))
                assert needle in body, (uri, needle)
    asyncio.run(go())


# ---------------------------------------------------------------- 4. optimize_size, manufacturing_options & _clean_err
def _make_parametric_part(name="param-01", with_criteria=True):
    pd = ms.new_part(name)
    (pd / "cad" / "part.py").write_text("# parametric test part\n", encoding="utf-8")
    S = {
        "analysis": "static",
        "material": {"name": "6061-T6", "E_MPa": 68900, "nu": 0.33, "yield_MPa": 276, "density_t_mm3": 2.7e-9},
        "mesh": {"size_mm": 3},
        "regions": {"ROOT": {"plane": {"axis": "x", "at": 0}}, "TIP": {"plane": {"axis": "x", "at": 100}}},
        "bcs": [{"region": "ROOT", "dofs": [1, 2, 3]}],
        "loads": [{"type": "force", "region": "TIP", "vector": [0, 0, -500]}],
        "probes": {"tip_uz": {"region": "TIP", "field": "U", "comp": "uz", "reduce": "mean"}, "vm_max": {"region": "ALL", "field": "S", "comp": "mises", "reduce": "max"}},
        "convergence": {"probes": ["tip_uz"], "tol_pct": 5},
    }
    if with_criteria:
        S["criteria"] = {"stress_probe": "vm_max", "sf_required": 1.5, "exclude": ["ROOT"]}
    (pd / "setup.json").write_text(json.dumps(S), encoding="utf-8")
    return pd


def test_optimize_size_validation_and_launch(monkeypatch):
    # 1. STEP stub rejected
    pd_stub = ms.new_part("stub-part")
    (pd_stub / "cad" / "part.py").write_text(ms.STUB, encoding="utf-8")
    (pd_stub / "setup.json").write_text(json.dumps({"analysis": "static", "criteria": {"stress_probe": "vm", "sf_required": 1.5}}), encoding="utf-8")
    with pytest.raises(ms.ToolError, match="parametric cad/part.py"):
        ms.optimize_size(pd_stub.name, {"params": {"h": [8, 16]}})

    # 2. Validation errors on parametric part
    pd = _make_parametric_part("opt-bad", with_criteria=False)
    with pytest.raises(ms.ToolError, match="at least one constraint"):
        ms.optimize_size(pd.name, {"params": {"h": [8, 16]}})
    with pytest.raises(ms.ToolError, match="lo < hi"):
        ms.optimize_size(pd.name, {"params": {"h": [16, 8]}, "limits": [{"probe": "tip_uz", "min": -2.0}]})
    with pytest.raises(ms.ToolError, match='objective must be "mass"'):
        ms.optimize_size(pd.name, {"params": {"h": [8, 16]}, "objective": "stiffness", "limits": [{"probe": "tip_uz", "min": -2.0}]})
    with pytest.raises(ms.ToolError, match="not defined"):
        ms.optimize_size(pd.name, {"params": {"h": [8, 16]}, "limits": [{"probe": "missing_probe", "min": -2.0}]})
    with pytest.raises(ms.ToolError, match="existing setup file"):
        ms.optimize_size(pd.name, {"params": {"h": [8, 16]}, "limits": [{"setup": "../evil.json", "probe": "tip_uz", "min": -2.0}]})
    with pytest.raises(ms.ToolError, match="unknown optimize key"):
        ms.optimize_size(pd.name, {"params": {"h": [8, 16]}, "bogus": 1, "limits": [{"probe": "tip_uz", "min": -2.0}]})

    # 3. Valid call writes setup.json and invokes launch(pd, "size")
    pd_ok = _make_parametric_part("opt-ok", with_criteria=True)
    launched = []
    monkeypatch.setattr(ms, "launch", lambda p, mode="": launched.append((p.name, mode)))
    opt = {"params": {"h": [8, 16], "b": [14, 28]}, "objective": "mass", "runs": 8, "confirm": 2, "limits": [{"probe": "tip_uz", "min": -1.5}]}
    msg = ms.optimize_size(pd_ok.name, opt)
    assert "Submitted parametric size optimisation" in msg and launched == [(pd_ok.name, "size")]
    saved = json.loads((pd_ok / "setup.json").read_text(encoding="utf-8"))
    assert saved["optimize"] == opt


def test_job_results_size_summary_and_stale():
    # 1. Confirmed size optimization with results.json
    pd = _make_parametric_part("size-ok")
    (pd / ".mcp" / "job.json").write_text(json.dumps({"pid": 1, "started": time.time() - 5, "mode": "size"}), encoding="utf-8")
    (pd / ".mcp" / "stage").write_text("done", encoding="utf-8")
    (pd / ".mcp" / "rc").write_text("0", encoding="utf-8")
    (pd / "results.json").write_text(json.dumps({
        "analysis": "static", "pass": True, "converged": True,
        "sf": {"value": 1.62, "required": 1.5, "pass": True, "probe": "vm_max", "yield_MPa": 276, "stress_MPa": 170.4},
        "levels": {"fine": {"nodes": 1000, "elements": 500, "probes": {"tip_uz": -1.2, "vm_max": 170.4}}},
    }), encoding="utf-8")
    (pd / "optimize").mkdir(exist_ok=True)
    (pd / "optimize" / "size.json").write_text(json.dumps({
        "status": "confirmed",
        "runs": [{"id": "r01"}, {"id": "r02"}],
        "best": {"params": {"h": 11.2, "b": 16.5}, "mass_kg": 0.0499, "mass_change_pct": -22.5, "values": {"sf": 1.62}, "margins": {"sf": 1.08}, "converged": True},
        "confirm_attempts": [{"attempt": 1, "run": "r02", "params": {"h": 11.2, "b": 16.5}, "rc": 0, "pass": True, "margins": {"sf": 1.08}}],
    }), encoding="utf-8")
    out = ms.job_results(pd.name)[0]
    assert "size optimisation: confirmed" in out and "h=11.2, b=16.5" in out and "-22.5%" in out and "confirm 1" in out and "manufacturing_options" in out

    # 2. Confirm failed with results_stale=True
    (pd / ".mcp" / "stage").write_text("size", encoding="utf-8")
    (pd / ".mcp" / "rc").write_text("1", encoding="utf-8")
    (pd / "optimize" / "size.json").write_text(json.dumps({
        "status": "confirm failed", "results_stale": True,
        "runs": [{"id": "r01"}], "best": None,
        "confirm_attempts": [{"attempt": 1, "run": "r01", "params": {"h": 9.0, "b": 14.0}, "rc": 1, "pass": False, "margins": {"sf": 0.85}}],
    }), encoding="utf-8")
    out2 = ms.job_results(pd.name)[0]
    assert "results_stale" in out2 and "confirm failed" in out2 and "manufacturing_options" not in out2
    assert "size job, stage size" in ms.status_text(pd)

    # 3. No feasible run (rc=1, no results.json)
    (pd / "results.json").unlink()
    (pd / "optimize" / "size.json").write_text(json.dumps({"status": "no feasible run", "runs": [{"id": "r01"}], "best": None, "confirm_attempts": []}), encoding="utf-8")
    out3 = ms.job_results(pd.name)[0]
    assert "size optimisation: no feasible run" in out3 and "Job failed:" not in out3


def test_manufacturing_options_guards(server, box_step):
    # 1. Frame part -> ToolError
    _, t = call("create_upload", name="truss", frame=True)
    fpid = re.search(r"part_id: (\S+)", t).group(1)
    err, msg = call("manufacturing_options", part_id=fpid)
    assert err and "tube frames" in msg

    # 2. Awaiting upload (no STEP/export files) -> ToolError
    _, t = call("create_upload", name="empty-part")
    epid = re.search(r"part_id: (\S+)", t).group(1)
    err, msg = call("manufacturing_options", part_id=epid)
    assert err and "no STEP or exported CAD files" in msg

    # 3. Imported STEP without results.json -> succeeds with note warning
    _, t = call("import_step", path=str(box_step), name="mfg-warn")
    pid = re.search(r"part_id: (\S+)", t).group(1)
    err, txt = call("manufacturing_options", part_id=pid)
    o = json.loads(txt)
    assert not err and "No FEA result yet" in o.get("note", "")

    # 4. Failed DFM & failed FEA -> note warns about both
    (PARTS / pid / "results.json").write_text(json.dumps({"analysis": "static", "pass": False, "sf": {"value": 0.9, "required": 1.5, "pass": False}}), encoding="utf-8")
    (PARTS / pid / "dfm.json").write_text(json.dumps({"process": "cnc_3axis", "pass": False, "violations": [{"rule": "min_wall_mm"}]}), encoding="utf-8")
    err, txt = call("manufacturing_options", part_id=pid)
    o = json.loads(txt)
    assert not err and "not PASS" in o.get("note", "") and "breaks 1 make rule for 3-axis milling" in o.get("note", "")

    # 5. Clean PASS FEA + PASS DFM -> no warning note
    (PARTS / pid / "results.json").write_text(json.dumps({"analysis": "static", "pass": True, "sf": {"value": 2.4, "required": 1.5, "pass": True}}), encoding="utf-8")
    (PARTS / pid / "dfm.json").write_text(json.dumps({"process": "cnc_3axis", "pass": True, "violations": []}), encoding="utf-8")
    err, txt = call("manufacturing_options", part_id=pid)
    o = json.loads(txt)
    assert not err and "note" not in o


def test_clean_err_strips_tracebacks():
    tb = (
        "\x1b[31m[engine] starting\x1b[0m\n"
        "Traceback (most recent call last):\n"
        '  File "C:\\app\\engine.py", line 101, in main\n'
        "    solve(mesh)\n"
        "    ^^^^^^^^^^^\n"
        '  File "C:\\app\\solver.py", line 42, in solve\n'
        '    raise RuntimeError("mesh has inverted elements")\n'
        "RuntimeError: mesh has inverted elements\n"
    )
    cleaned = ms._clean_err(tb, tail_n=5, hint="Use a coarser mesh.size_mm.")
    assert "Traceback" not in cleaned and 'File "' not in cleaned and "^^^^^" not in cleaned
    assert "RuntimeError: mesh has inverted elements" in cleaned and "Hint: Use a coarser mesh.size_mm." in cleaned

    # Failed job_results also sanitizes tracebacks from engine.out
    pd = ms.new_part("tb-job")
    (pd / ".mcp" / "job.json").write_text(json.dumps({"pid": 1, "started": time.time() - 5}), encoding="utf-8")
    (pd / ".mcp" / "rc").write_text("2", encoding="utf-8")
    (pd / ".mcp" / "engine.out").write_text(tb, encoding="utf-8")
    res = ms.job_results(pd.name)[0]
    assert "Traceback" not in res and 'File "' not in res and "RuntimeError: mesh has inverted elements" in res and "Hint:" in res
