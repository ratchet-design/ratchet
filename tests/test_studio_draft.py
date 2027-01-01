"""An assembly in the making (Studio): a setup that is only not finished is kept, whatever was clicked first, and the page and the engine say the same about it.
Run from app/: python tests/test_studio_draft.py   (the comparison with the page's rule needs node)"""
import copy, itertools, json, random, shutil, subprocess, sys, tempfile, types
from pathlib import Path
from testkit import FAIL, ok

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tests"), str(HERE / "console")]
import assembly, check, contract, estimate, studio

STEEL = {"name": "4130", "E_MPa": 205000, "nu": 0.29, "yield_MPa": 460, "density_t_mm3": 7.85e-9}
CORNER = "align=(Align.MIN, Align.MIN, Align.MIN)"


def setups(n=300):
    """Assemblies of two to four bodies with any supports and any joints, by face, by named region and by combined region."""
    R = random.Random(7)
    for _ in range(n):
        mates = [f"b{i}" for i in range(R.randint(1, 3))]; names = ["PART", *mates]; regions = {}
        def face(b):
            spec = {"faces": [R.randint(1, 6)]} if b == "PART" else {"plane": {"axis": "z", "at": 1.0}, "body": b}; how = R.random()
            if how < 0.2: spec = {"and": [spec, {"box": [[0, 0, 0], [9, 9, 9]]}], **({} if b == "PART" else {"body": b})}
            if how < 0.6: regions[k := f"R{len(regions)}"] = spec; return k
            return spec
        S = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 5}, "regions": regions, "mating_parts": [{"name": m, "step": f"inputs/{m}.step", "material": STEEL} for m in mates], "bcs": [], "loads": [], "connections": []}
        for b in R.sample(names, R.randint(0, 2)): S["bcs"].append({"name": f"on {b}", "region": face(b), **({"dofs": [1, 2, 3]} if R.random() < 0.85 else {"temperature_C": 50})})
        for i in range(R.randint(0, 3)):
            a, b = R.sample(names, 2); kind = R.choice(["bonded", "contact", "bolt"])
            S["connections"].append({"name": f"J{i}", "type": kind, **({"head": face(a), "thread": face(b), "d_mm": 6, "preload_N": 100} if kind == "bolt" else {"a": face(a), "b": face(b)})})
        yield S


def rules():
    if not shutil.which("node"): print("SKIP: no node here"); return
    all_ = list(setups()); js = "import * as M from './console/static/studio/model.js'; let t = ''; for await (const c of process.stdin) t += c; console.log(JSON.stringify(JSON.parse(t).map((s) => M.loose(s))));"
    r = subprocess.run(["node", "--input-type=module", "-e", js], cwd=HERE, input=json.dumps(all_), capture_output=True, text=True, encoding="utf-8", timeout=60)
    if r.returncode: return ok("the page's rule runs", False, r.stderr[-600:])
    want = [assembly.loose(s) for s in all_]; bad = [(s, w, g) for s, w, g in zip(all_, want, json.loads(r.stdout)) if w != g]
    ok(f"the page and the engine name the same loose bodies in {len(all_)} assemblies", not bad and 50 < sum(map(bool, want)) < 280, json.dumps(bad[:1]) if bad else sum(map(bool, want)))


def first_support(root):
    """Two cubes 0.5 mm apart. Each step of the setup is what the page has after one more click, in every order of the first three."""
    pd = root / "cubes"; (pd / "cad").mkdir(parents=True); (pd / "inputs").mkdir()
    r = subprocess.run([sys.executable, "-c", f"from build123d import *\nexport_step(Pos(0, 0, 10.5) * Box(10, 10, 10, {CORNER}), {str(pd / 'inputs' / 'gap.step')!r})"], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-600:]
    (pd / "cad" / "part.py").write_text(f"from build123d import *\npart = Box(10, 10, 10, {CORNER})\n", encoding="utf-8")
    base = {"analysis": "static", "material": {}, "mesh": {"size_mm": 5}, "mating_parts": [{"name": "gap", "step": "inputs/gap.step", "material": {}}], "bcs": [], "loads": [], "regions": {}, "connections": []}
    def both(s): s["material"] = dict(STEEL); s["mating_parts"][0]["material"] = dict(STEEL)
    clicks = {"material": both, "support": lambda s: s["bcs"].append({"name": "foot", "region": {"plane": {"axis": "z", "at": 0.0}}, "dofs": [1, 2, 3]}), "load": lambda s: s["loads"].append({"type": "distributed", "region": {"plane": {"axis": "z", "at": 20.5}, "body": "gap"}, "vector": [0, 0, -100]})}
    errs = lambda s: [l[7:] for l in check.run(pd, s).stdout.splitlines() if l.startswith("ERROR: ")]
    for order in itertools.permutations(clicks):
        s = copy.deepcopy(base); no = []
        for c in order:
            clicks[c](s)
            if (e := errs(s)) and not contract.draft(e): no.append((c, e))
        ok(f"{', '.join(order)}: every step is kept", not no, no)
    e = errs(s); ok("and the engine still refuses to solve it", any(x.startswith("Nothing holds gap: ") for x in e), e)
    (pd / "setup.json").write_text(json.dumps(s), encoding="utf-8"); con = types.SimpleNamespace(is_frame=lambda pd: False, rj=lambda f: json.loads(Path(f).read_text(encoding="utf-8")))
    ok("no live solve starts from it", not studio.solvable(con, pd))
    s["connections"].append({"name": "J", "type": "bonded", "a": {"plane": {"axis": "z", "at": 10.0}}, "b": {"plane": {"axis": "z", "at": 10.5}, "body": "gap"}, "tol_mm": 1}); e = errs(s); ok("a joint over the gap ends it", not e, e)
    (pd / "setup.json").write_text(json.dumps(s), encoding="utf-8"); ok("and the live solve may start", studio.solvable(con, pd))


BASE = {"analysis": "static", "material": STEEL, "mesh": {"size_mm": 5}, "mating_parts": [{"name": "top", "step": "inputs/gap.step", "material": STEEL}], "loads": [], "regions": {},
        "bcs": [{"name": "foot", "region": {"plane": {"axis": "z", "at": 0.0}}, "dofs": [1, 2, 3]}], "connections": [{"name": "J", "type": "bonded", "a": {"plane": {"axis": "z", "at": 10.0}}, "b": {"plane": {"axis": "z", "at": 10.5}, "body": "top"}, "tol_mm": 1}]}
PUSH = {"type": "distributed", "region": {"plane": {"axis": "z", "at": 20.5}, "body": "top"}, "vector": [0, 0, -100]}
ONLY_E = {"name": "Mine", "E_MPa": 2000, "nu": 0.35, "yield_MPa": 40}


def later(root):
    """What the person gives later: a setup that lacks it is kept. What is wrong is said at the click that makes it wrong, whatever else is still missing."""
    pd = root / "cubes"; con = types.SimpleNamespace(is_frame=lambda pd: False, rj=lambda f: json.loads(Path(f).read_text(encoding="utf-8")))
    def errs(**x): s = copy.deepcopy({**BASE, **x}); return s, [l[7:] for l in check.run(pd, s).stdout.splitlines() if l.startswith("ERROR: ")]
    top = [{**BASE["mating_parts"][0], "material": ONLY_E}]; shut = [{**BASE["connections"][0], "type": "contact"}]
    cases = {"heat with a part that does not say how it conducts": dict(analysis="thermal", mating_parts=top, bcs=[{"region": BASE["bcs"][0]["region"], "temperature_C": 80}]), "vibration with a part without a density": dict(analysis="modal", modes=3, mating_parts=top),
             "gravity on a part without a density": dict(mating_parts=top, loads=[{"type": "gravity", "vector": [0, 0, -9810]}]), "spinning a part without a density": dict(material=ONLY_E, loads=[{"type": "centrifugal", "rpm": 100, "axis": [0, 0, 1], "center": [5, 5, 0]}]),
             "a contact in a vibration run that nothing presses together yet": dict(analysis="modal", modes=3, connections=shut)}
    for name, x in cases.items():
        s, e = errs(**x); ok(f"{name}: kept, and not solved", e and contract.draft(e), e)
        if x.get("analysis") in ("thermal", "modal"): (pd / "setup.json").write_text(json.dumps(s), encoding="utf-8"); ok("  no live solve starts from it", not studio.solvable(con, pd))
    hot = {**STEEL, "conductivity_W_mK": 42, "expansion_per_K": 1.2e-5}; warm = dict(analysis="thermal_stress", material=hot, mating_parts=[{**BASE["mating_parts"][0], "material": hot}]); s, e = errs(**warm)  # a support is not a temperature: the run would stop on a fault
    ok("heat and stress with a support and no temperature: kept, and not solved", e and contract.draft(e), e); (pd / "setup.json").write_text(json.dumps(s), encoding="utf-8"); ok("  no live solve starts from it", not studio.solvable(con, pd))
    s["bcs"].append({"name": "hot", "region": PUSH["region"], "temperature_C": 80}); (pd / "setup.json").write_text(json.dumps(s), encoding="utf-8"); ok("  with a temperature the live solve may start", studio.solvable(con, pd))
    r = subprocess.run([sys.executable, "engine.py", str(pd), "faces"], cwd=HERE, capture_output=True, text=True); assert r.returncode == 0, r.stdout[-600:]  # a gap is measured on the built CAD
    wrong = {"apart": dict(material={}, bcs=[], connections=[{k: v for k, v in BASE["connections"][0].items() if k != "tol_mm"}]), "does nothing": dict(material={}, connections=[], bcs=[{**BASE["bcs"][0], "region": PUSH["region"]}], loads=[PUSH]), "unknown body": dict(material={}, mating_parts=[], connections=[], loads=[PUSH])}
    for word, x in wrong.items(): _, e = errs(**x); m = contract.mistakes(e); ok(f"said at once, with a material, a support or a joint still missing: {word}", len(m) >= 1 and all(word in t for t in m) and len(m) < len(e) + (word == "unknown body"), e)


def page(root):
    """The rules of the page itself, on the same setups."""
    if not shutil.which("node"): return
    js = '''globalThis.document={addEventListener(){},querySelector(){return null},documentElement:{dataset:{}},body:{}};globalThis.window=globalThis;globalThis.location={search:'',href:'',hash:''};globalThis.localStorage={getItem(){return null},setItem(){}};globalThis.addEventListener=()=>{};globalThis.matchMedia=()=>({matches:false,addEventListener(){}});
    const M = await import('./console/static/studio/model.js'), { missing } = await import('./console/static/studio/items.js'), { change } = await import('./console/static/studio/switch.js'); let t = ''; for await (const c of process.stdin) t += c; const { B, P, E } = JSON.parse(t), c = structuredClone, out = {}, top = (s) => { s.mating_parts[0].material = E; return s; };
    const wrong = (s) => M.validate(M.toEngine(s), {}).filter((p) => p.level === 'error').map((p) => p.msg), shut = { ...c(B), analysis: 'modal', modes: 3, connections: [{ ...B.connections[0], type: 'contact' }] };
    out.heat = missing(top({ ...c(B), material: { ...B.material, conductivity_W_mK: 42 }, analysis: 'thermal', bcs: [{ ...B.bcs[0], temperature_C: 80 }] })); const warm = (x) => missing({ ...c(B), material: { ...B.material, conductivity_W_mK: 42, expansion_per_K: 1.2e-5 }, mating_parts: [], connections: [], analysis: 'thermal_stress', ...x }); out.cold = warm({}); out.flow = warm({ loads: [{ type: 'heat_flux', region: P.region, q_W_m2: 100 }] }); out.warm = warm({ bcs: [...B.bcs, { region: P.region, temperature_C: 80 }] }); out.density = missing(top({ ...c(B), analysis: 'modal', modes: 3 })); out.weight = missing(top({ ...c(B), loads: [{ type: 'gravity', vector: [0, 0, -9810] }] })); out.shut = missing(shut); out.shutWrong = wrong(shut); out.dense = wrong(top({ ...c(B), analysis: 'modal', modes: 3 }));
    const gone = M.remove({ ...c(B), loads: [P], bcs: [...B.bcs, { name: 'lid', region: P.region, dofs: [1] }] }, 'geometry/mp/0'); out.gone = [gone.setup.mating_parts?.length || 0, gone.setup.connections?.length || 0, gone.setup.loads.length, gone.setup.bcs.map((b) => b.name)]; out.also = gone.also?.length;
    const bolt = M.insert({ ...c(B), analysis: 'modal', modes: 3 }, 'bolt', { faces: [], nodeId: null }).setup; out.bolt = bolt.preload; out.turn = change({ ...c(B), loads: [{ type: 'remote', region: P.region, at: [5, 5, 30], force: [0, 0, 0], moment: [0, 0, 500] }] }, 'modal', null, {}).setup.loads?.length || 0;
    console.log(JSON.stringify(out));'''
    r = subprocess.run(["node", "--input-type=module", "-e", js], cwd=HERE, input=json.dumps({"B": BASE, "P": PUSH, "E": ONLY_E}), capture_output=True, text=True, encoding="utf-8", timeout=60)
    if r.returncode: return ok("the page's rules run", False, r.stderr[-900:])
    g = json.loads(r.stdout); ok("heat: the page asks for the number on the card of the added part", "how well it conducts heat" in g["heat"] and "card of top" in g["heat"], g["heat"])
    ok("heat and stress with only a support: the page asks for a temperature or a heat flow; with a flow alone for a temperature; with a temperature for nothing", "a temperature or a heat flow" in g["cold"] and "sets a temperature" in g["flow"] and not g["warm"], g)
    ok("vibration and gravity: it asks for the density", "its density" in g["density"] and "its density" in g["weight"] and not g["dense"], g); ok("a contact in a vibration run: it says that a load comes first, and the card can be kept", "Loaded first" in g["shut"] and not g["shutWrong"], g)
    ok("a part that is removed takes its joint, its load and its support along", g["gone"] == [0, 0, 0, ["foot"]] and g["also"] == 3, g); ok("a bolt in a vibration run is tightened first", g["bolt"] == {"loads": []}, g["bolt"]); ok("a moment does not go along into a frequency run", g["turn"] == 0, g["turn"])


def sizes(root):
    """Each body starts with elements of its own size, so an assembly of compact bodies does not begin with some 200000 nodes. `cubes` is first_support's part."""
    pd = root / "cubes"; con = types.SimpleNamespace(APP_DIR=HERE, log=print, rj=lambda f, d=None: json.loads(Path(f).read_text(encoding="utf-8")) if Path(f).is_file() else d); subprocess.run([sys.executable, "-c", f"from build123d import *\nexport_step(Box(100, 100, 100), {str(pd / 'inputs' / 'block.step')!r})"], check=True, capture_output=True)
    code, d = studio.shape(con, pd, "block"); ok("the shape of an uploaded part is there before the setup names it, with its volume and box", code == 200 and abs(d.get("volume_mm3", 0) - 1e6) < 1e3 and abs(d["bbox"][1][0] - 50) < 0.1, code)
    ok("a part that was not uploaded: 404", studio.shape(con, pd, "none")[0] == 404 and studio.shape(con, pd, "../../x")[0] == 404)
    (pd / "cad" / "props.json").write_text(json.dumps({"volume_mm3": 1000.0, "bbox": [[0, 0, 0], [10, 10, 10]]})); one = {"material": STEEL}; at = lambda **k: ((pd / "setup.json").write_text(json.dumps({**one, **k})), estimate.guess(pd)[0])[1]
    if shutil.which("node"):
        js = """const M = await import('./console/static/fea-model.js'); let t = ''; for await (const c of process.stdin) t += c; const d = JSON.parse(t), p = (x, y, z) => ({ volume_mm3: x * y * z, bbox: [[0, 0, 0], [x, y, z]] }), s = M.defaultSetup({ props: p(10, 10, 10) }), add = (shape) => M.insert(s, 'mating_part', { props: p(10, 10, 10), mating: 'block', shape }).setup.mating_parts[0];
        console.log(JSON.stringify({ cube: s.mesh.size_mm, plate: M.elementSize(p(100, 60, 5)), none: M.defaultSetup({}).mesh.size_mm, block: add(d), same: add(p(10, 10, 10)), unread: add(null) }));"""
        r = subprocess.run(["node", "--input-type=module", "-e", js], cwd=HERE, input=json.dumps({k: d.get(k) for k in ("volume_mm3", "bbox")}), capture_output=True, text=True, encoding="utf-8", timeout=60)
        g = json.loads(r.stdout) if not r.returncode else r.stderr[-600:]; ok("the page: ten elements along a cube, a plate as before, a large block in proportion", not r.returncode and (g["cube"], g["plate"], g["none"], g["block"].get("mesh_scale"), "mesh_scale" in g["same"], "mesh_scale" in g["unread"]) == (1, 3.9, 5, 10, False, False), g)
    alone, two = at(mesh={"size_mm": 1}), at(mesh={"size_mm": 1}, mating_parts=[{"name": "block", "step": "inputs/block.step", "mesh_scale": 10}])
    ok("the estimate starts at the same size and counts the added body by its own volume", abs(alone - at()) < 1 and alone < 40000 and abs(two / alone - 2) < 0.01, (alone, at(), two))


def main():
    root = Path(tempfile.mkdtemp(prefix="studio-draft-"))
    try: rules(); first_support(root); later(root); page(root); sizes(root)
    finally: shutil.rmtree(root, ignore_errors=True)
    print(f"{len(FAIL)} failed" if FAIL else "all passed"); return bool(FAIL)


if __name__ == "__main__": sys.exit(main())
