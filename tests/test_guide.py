"""python tests/test_guide.py: the texts get_workflow hands out (guide/*.md) name every key contract.py reads, their JSON is valid and their setups pass the setup checks."""
import json, re, subprocess, sys, tempfile
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP)); sys.path.insert(0, str(APP / "console"))
import check, contract, materials  # noqa: E402
import mcp_server as M  # noqa: E402

TEXT = {p.stem: p.read_text(encoding="utf-8") for p in sorted((APP / "guide").glob("*.md"))}
ALL = "\n".join(TEXT.values())


def test_files_and_sizes():
    assert set(TEXT) == {"core", *M.CHAPTERS}, set(TEXT) ^ {"core", *M.CHAPTERS}
    assert len(TEXT["core"]) < 12500, len(TEXT["core"])
    for c in M.CHAPTERS: assert f"| `{c}` |" in TEXT["core"], f"the core does not name the chapter {c}"
    for a in contract.ANALYSES:
        if a != "static": assert M.chapter_of(a), f"no chapter answers to {a}"


def test_every_key_is_explained():
    hid = {"E_MPa", "topology", "optimize", "frame"}
    keys = set(contract._TOP) | contract._MESH | contract._PROBE | contract._CONVERGENCE | contract._STEP | contract.BC_KEYS | {"temperature_C", "phase_deg", "curve", "conductance_W_m2K"} | set(contract._TEMP_KEYS)
    keys |= set(contract.LOAD_KEYS) | set().union(*contract.LOAD_KEYS.values()) | set().union(*contract._CRITERIA.values()) | {k for ks, _ in contract._BLOCKS.values() for k in ks}
    keys |= {k for f, (cs, _) in contract.FIELDS.items() for k in (f, *cs)}
    if missing := sorted(k for k in keys - hid if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(k)}(?![A-Za-z0-9_])", ALL)): raise AssertionError(f"no text in guide/ names {', '.join(missing)}")


def test_the_json_is_right():
    n = 0
    for name, t in TEXT.items():
        for b in re.findall(r"```json\n(.*?)```", t, re.S):
            S = json.loads(b if b.lstrip().startswith("{") else "{" + b + "}")
            if "analysis" not in S: continue
            n += 1
            S["material"] = materials.fill(S["material"])
            with tempfile.TemporaryDirectory() as d:  # what the engine itself says to it; no CAD, no mesh
                (Path(d) / "setup.json").write_text(json.dumps(S), encoding="utf-8")
                p = check.run(Path(d), S) if S["analysis"] != "frame" else subprocess.run([sys.executable, str(APP / "frame.py"), d, "check"], capture_output=True, text=True, encoding="utf-8")
            assert p.returncode == 0, (name, p.stdout, p.stderr)
            if S["analysis"] == "frame": continue
            named = [x["region"] for k in ("bcs", "loads") for x in S.get(k, []) if "region" in x] + [p["region"] for p in S.get("probes", {}).values()]
            assert not (bad := [r for r in named if r != "ALL" and r not in S["regions"]]), (name, bad)
    assert n >= 6, n


def test_a_refused_setup_names_its_chapter():
    f = M.chapters_for
    assert f({"analysis": "static", "loads": [{"type": "force"}]}) == [] and f({"analysis": "random"}) == ["vibration"] and f({"loads": [{"type": "gravity"}], "shell": {"faces": "all"}}) == ["sheet-metal", "loads"]
    assert f({"analysis": "modal", "preload": {"loads": []}, "connections": [{}]}) == ["modal", "vibration", "assembly"] and f({"steps": 3, "analysis": ["x"]}) == ["loads"] and f({"analysis": "transient", "nonlinear": {"plasticity": True}}) == ["transient", "nonlinear"] and f([]) == []


if __name__ == "__main__":
    bad = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try: f(); print("PASS", k)
            except AssertionError as ex: bad += 1; print("FAIL", k, ex)
    print("ALL PASS" if not bad else f"{bad} FAILED"); sys.exit(bool(bad))
