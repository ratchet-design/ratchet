"""Self-check: python tests/test_viz.py (needs numpy; run with pixi run python)."""
import json, os, shutil, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the app folder (viz.py)
import viz


def test_multistep_excluded_and_midside():
    d = tempfile.mkdtemp(prefix="viz-reg-")
    try:
        p = os.path.join(d, "p")
        os.makedirs(os.path.join(p, "mesh")); os.makedirs(os.path.join(p, "fea", "fine"))
        def tet_nodes(base):
            c = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]], float) + base
            m = np.array([(c[i] + c[j]) / 2 for i, j in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))])
            return np.vstack([c, m])
        X = np.vstack([tet_nodes([0, 0, 0]), tet_nodes([20, 0, 0]), [[50.0, 50.0, 50.0]]])  # node 21: a bolt / remote-load reference node, in no element
        inp = ["*NODE"] + [f"{i+1}, {x[0]}, {x[1]}, {x[2]}" for i, x in enumerate(X)] + [
            "*ELEMENT, TYPE=C3D10, ELSET=EALL",
            "1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10",
            "2, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20",
            "*ELSET, ELSET=PART, GENERATE", "1, 1",
            "*ELSET, ELSET=MATE, GENERATE", "2, 2",
        ]
        open(os.path.join(p, "mesh", "part-fine.inp"), "w").write("\n".join(inp) + "\n")
        json.dump({"material": {"yield_MPa": 300.0}, "steps": [{"name": "step1", "loads": []}, {"name": "step2", "loads": []}]}, open(os.path.join(p, "setup.json"), "w"))
        json.dump([1] + list(range(11, 21)), open(os.path.join(p, "fea", "fine", "excluded.json"), "w"))
        def blk(name, rows):
            return f"\n -4  {name}      1\n" + "".join(f" -1{nid:10d}" + "".join(f"{v:12.5E}" for v in vals) + "\n" for nid, vals in rows) + " -3\n"
        disp1 = [(i, [0.0, 0.0, -0.1]) for i in range(1, 21)] + [(21, [0.0, 0.0, -9.0])]  # the reference node moves most; it is no mesh node
        # step1: excluded nodes (1, 11..20) at 500 MPa, live PART corners at 40, live PART midsides at 50
        s1 = [(i, [500.0 if (i == 1 or i >= 11) else (40.0 if i <= 4 else 50.0), 0, 0, 0, 0, 0]) for i in range(1, 21)]
        # step2: excluded nodes at 80 MPa, live PART corners at 100, live PART midside node 5 at 200 (governing step!)
        s2 = [(i, [80.0 if (i == 1 or i >= 11) else (200.0 if i == 5 else 100.0), 0, 0, 0, 0, 0]) for i in range(1, 21)]
        open(os.path.join(p, "fea", "fine", "job.frd"), "wb").write((blk("DISP", disp1) + blk("STRESS", s1) + blk("DISP", disp1) + blk("STRESS", s2)).encode())
        fat = {str(i): (0.5 if i == 1 else 1.4 if i == 5 else 2.5) for i in range(1, 21)}
        json.dump(fat, open(os.path.join(p, "fea", "fine", "fatigue.json"), "w"))
        viz.main(p, "fine")
        v = json.load(open(os.path.join(p, "viz", "fine.json")))
        v1 = json.load(open(os.path.join(p, "viz", "fine--step1.json")))
        assert v["step"] == "step2", f"expected step2, got {v.get('step')}"
        def chk(e, val, node, step, xyz=None):
            assert abs(e["value"] - val) < 1e-3 * max(1, abs(val)), (e, val)
            assert e["node"] == node and e["step"] == step, (e, node, step)
            if xyz: assert np.allclose(e["xyz"], xyz), (e, xyz)
        assert v["step"] == "step2" and v1["step"] == "step1"
        ex2, ex1 = v["extremes"], v1["extremes"]
        # governing step2: midside node 5 at (5,0,0) wins max (200) over corners (100); excluded 500/80 never count
        chk(ex2["mises"]["max"], 200.0, 5, "step2", [5, 0, 0]); chk(ex2["mises"]["min"], 100.0, 2, "step2")
        chk(ex2["sf"]["min"], 1.5, 5, "step2"); chk(ex2["sf"]["max"], 3.0, 2, "step2")
        chk(ex2["umag"]["max"], 0.1, 1, "step2")  # criteria.exclude nodes stay in deflection; all 20 nodes move 0.1, so the tie goes to the lowest id (node 1, excluded for stress only)
        chk(ex1["mises"]["max"], 50.0, 5, "step1"); chk(ex1["mises"]["min"], 40.0, 2, "step1")
        chk(ex1["sf"]["min"], 6.0, 5, "step1"); chk(ex1["sf"]["max"], 7.5, 2, "step1")
        # fatigue is whole-history: same extremes in every step file, no step label; excluded node 1 (n 0.5) ignored
        for e in (ex1, ex2):
            chk(e["fatigue_n"]["min"], 1.4, 5, None); chk(e["fatigue_n"]["max"], 2.5, 2, None)
        # legend ranges for stress and SF are the node extremes (excluded 500/80 MPa never count), not vertex blends
        assert np.allclose(v["ranges"]["mises"], [100.0, 200.0], rtol=1e-3), v["ranges"]["mises"]
        assert np.allclose(v["ranges"]["sf"], [1.5, 3.0], rtol=1e-3), v["ranges"]["sf"]
        assert np.allclose(v["ranges"]["fatigue_n"], [1.4, 2.5], rtol=1e-3), v["ranges"]["fatigue_n"]  # the fatigue legend min is n_min (excluded node 1 left out), not a vertex blend
        # the engine makes what depends on the mesh alone while the solver works: the same files, byte for byte, and the same again when that failed
        read = lambda: {f: open(os.path.join(p, "viz", f), "rb").read() for f in sorted(os.listdir(os.path.join(p, "viz"))) if f.endswith(".json")}
        was, made = read(), {}; got = viz.shape(p, "fine", {}, made); assert len(was) > 1 and len(made) >= 5
        for give in (lambda m: (m.update(made), got)[1], lambda m: None):
            shutil.rmtree(os.path.join(p, "viz")); viz.main(p, "fine", preloaded={"shape": give}); assert read() == was
        assert np.allclose(v1["ranges"]["mises"], [40.0, 50.0], rtol=1e-3), v1["ranges"]["mises"]
        # max principal (here = sxx) leaves the excluded nodes (500 MPa) out of its legend too, as von Mises does
        assert np.allclose(v["ranges"]["s1"], [100.0, 200.0], rtol=1e-3), v["ranges"]["s1"]
        assert np.allclose(v1["ranges"]["s1"], [40.0, 50.0], rtol=1e-3), v1["ranges"]["s1"]
        assert np.allclose(v1["ranges"]["sf"], [6.0, 7.5], rtol=1e-3), v1["ranges"]["sf"]
        # the reference node (21, |u| 9) is in no element: never an extreme; the umag legend is the node extremes too
        assert np.allclose(v["ranges"]["umag"], [ex2["umag"]["min"]["value"], ex2["umag"]["max"]["value"]], rtol=1e-3), v["ranges"]["umag"]
        assert all(e_[k_]["node"] != 21 for x_ in (ex1, ex2) for e_ in x_.values() for k_ in ("max", "min")), (ex1, ex2)
        import pics  # every field viz writes must have a legend range pics can draw it with (a field pics renders but the legend misses is a blank key)
        assert [f_ for f_ in v["fields"] if f_ in pics.FIELDS and f_ not in v["ranges"]] == [], (sorted(v["fields"]), sorted(v["ranges"]))
        assert {"mises", "sf", "fatigue_n", "umag"} <= set(v["fields"]) & set(pics.FIELDS), sorted(v["fields"])  # the fixture really exercises the check
        print("multistep_excluded_and_midside: PASS")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _one_tet(d, setup):  # a part folder with one tet10, its setup and no excluded node
    p = os.path.join(d, "p")
    os.makedirs(os.path.join(p, "mesh")); os.makedirs(os.path.join(p, "fea", "fine"))
    c = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]], float)
    X = np.vstack([c, [(c[i] + c[j]) / 2 for i, j in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))]])
    inp = ["*NODE"] + [f"{i+1}, {x[0]}, {x[1]}, {x[2]}" for i, x in enumerate(X)] + ["*ELEMENT, TYPE=C3D10, ELSET=EALL", "1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10", "*ELSET, ELSET=PART, GENERATE", "1, 1"]
    open(os.path.join(p, "mesh", "part-fine.inp"), "w").write("\n".join(inp) + "\n")
    json.dump(setup, open(os.path.join(p, "setup.json"), "w"))
    json.dump([], open(os.path.join(p, "fea", "fine", "excluded.json"), "w"))
    return p


def test_buckle_mode_numbers():
    """A negative buckling factor is a real mode; Mode k and its label carry bfk, never the k-th positive one."""
    d = tempfile.mkdtemp(prefix="viz-buckle-")
    try:
        p = _one_tet(d, {"analysis": "buckle", "buckle": 3, "material": {"yield_MPa": 300.0}})
        def blk(fac, k):  # frd factors are 1000x the load factor (engine.py BS = 1e-3)
            return f" 100CL  10{k} {fac * 1000:12.5E}\n -4  DISP        4\n" + "".join(f" -1{n:10d}" + "".join(f"{v:12.5E}" for v in (0.0, 0.0, 0.1 * (k + 1) * (n % 3 + 1))) + "\n" for n in range(1, 11)) + " -3\n"
        open(os.path.join(p, "fea", "fine", "job.frd"), "wb").write("".join(blk(f, k) for k, f in enumerate([0.0, -769.66, -176.81, 8996.3])).encode())
        viz.main(p, "fine")
        v = json.load(open(os.path.join(p, "viz", "fine.json")))
        labels = [s["label"] for s in v["steps"]]
        assert v["mode"] == 1 and labels == ["Mode 1 (bf -769.7)", "Mode 2 (bf -176.8)", "Mode 3 (bf 8996)"], (v.get("mode"), labels)
        assert json.load(open(os.path.join(p, "viz", "fine--mode-3.json")))["mode"] == 3
        print("buckle_mode_numbers: PASS")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_modal_hz_labels_five_figures():
    """A modal mode label gives the frequency to 5 significant figures, as the engine log and report do (834.51 Hz, not 834.5)."""
    d = tempfile.mkdtemp(prefix="viz-modal-")
    try:
        p = _one_tet(d, {"analysis": "modal", "modes": 2, "material": {"yield_MPa": 300.0}})
        def blk(hz, k):  # modal frd factors are the frequency in Hz (no load scale)
            return f" 100CL  10{k} {hz:12.5E}\n -4  DISP        4\n" + "".join(f" -1{n:10d}" + "".join(f"{v:12.5E}" for v in (0.0, 0.0, 0.1 * (k + 1) * (n % 3 + 1))) + "\n" for n in range(1, 11)) + " -3\n"
        open(os.path.join(p, "fea", "fine", "job.frd"), "wb").write("".join(blk(f, k) for k, f in enumerate([834.512, 1009.87])).encode())
        viz.main(p, "fine")
        v = json.load(open(os.path.join(p, "viz", "fine.json")))
        labels = [s["label"] for s in v["steps"]]
        assert labels == ["Mode 1 (f 834.51 Hz)", "Mode 2 (f 1009.9 Hz)"], labels
        print("modal_hz_labels_five_figures: PASS")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_mode_legend_peak_is_one():
    """The mode shape legend peaks at 1 like the picture. Hand-worked: corners 1..4 |u| 0.4, midside node 5 (between 1 and 2) |u| 1.0,
    midsides 6..10 0.2. The peak is a midside, which the corner-only surface never shows, so the legend must come from the node extremes."""
    d = tempfile.mkdtemp(prefix="viz-mode-")
    try:
        p = _one_tet(d, {"analysis": "modal", "modes": 1})
        uz = {n: 0.4 for n in range(1, 5)}; uz.update({5: -1.0}); uz.update({n: 0.2 for n in range(6, 11)})
        rows = "".join(f" -1{n:10d}" + "".join(f"{v:12.5E}" for v in (0.0, 0.0, uz[n])) + "\n" for n in range(1, 11))
        open(os.path.join(p, "fea", "fine", "job.frd"), "wb").write((" 100CL  101 1.00000E+02\n -4  DISP        4\n" + rows + " -3\n").encode())
        viz.main(p, "fine")
        v = json.load(open(os.path.join(p, "viz", "fine.json")))
        assert v["mode"] == 1 and v["extremes"]["umag"]["max"]["node"] == 5, v.get("extremes")
        assert abs(v["extremes"]["umag"]["max"]["value"] - 1.0) < 1e-9, v["extremes"]["umag"]
        assert abs(v["ranges"]["umag"][1] - 1.0) < 1e-9, v["ranges"]["umag"]  # the legend peak is 1, as the picture's max
        assert max(v["fields"]["umag"]) <= 1.0 + 1e-9, max(v["fields"]["umag"])
        print("mode_legend_peak_is_one: PASS")
    finally:
        shutil.rmtree(d, ignore_errors=True)


test_multistep_excluded_and_midside()
test_buckle_mode_numbers()
test_modal_hz_labels_five_figures()
test_mode_legend_peak_is_one()


def test_each_mode_picture_uses_its_own_eigenvector():
    """F3 (r13 jacket-print-buckle): Mode 1 and Mode 4 pictures showed the same shape. Each mode file must carry its own block, normalised by its own peak."""
    d = tempfile.mkdtemp(prefix="viz-modes-")
    try:
        p = _one_tet(d, {"analysis": "buckle", "buckle": 4, "material": {"yield_MPa": 300.0}})
        rng = np.random.default_rng(3)
        shapes = {k: rng.normal(size=(10, 3)) for k in range(4)}  # four distinct eigenvectors, none a scaled copy of another
        def blk(fac, k):
            return f" 100CL  10{k} {fac * 1000:12.5E}\n -4  DISP        4\n" + "".join(f" -1{n + 1:10d}" + "".join(f"{v:12.5E}" for v in shapes[k][n]) + "\n" for n in range(10)) + " -3\n"
        open(os.path.join(p, "fea", "fine", "job.frd"), "wb").write("".join(blk(f, k) for k, f in enumerate([0.0, -720.02, -300.5, 1103.0])).encode())
        viz.main(p, "fine")
        for m in (1, 2, 3):  # block k+1 is mode k (block 0 is the preload)
            tag = "fine" if m == 1 else f"fine--mode-{m}"
            v = json.load(open(os.path.join(p, "viz", f"{tag}.json")))
            mag = np.linalg.norm(shapes[m], axis=1); want = mag / mag.max()  # the picture's peak is the largest |u| over every node
            got = np.asarray(v["fields"]["umag"], float)
            assert v["mode"] == m and len(got) == 4, (tag, v["mode"], len(got))  # one tet: the surface vertices are its 4 corner nodes
            assert np.allclose(np.sort(got), np.sort(want[:4]), atol=1e-4), (tag, np.sort(got), np.sort(want[:4]))
        m1 = json.load(open(os.path.join(p, "viz", "fine.json")))["fields"]["umag"]
        m3 = json.load(open(os.path.join(p, "viz", "fine--mode-3.json")))["fields"]["umag"]
        assert not np.allclose(m1, m3, atol=1e-3), "Mode 1 and Mode 3 pictures carry the same shape"
        print("each_mode_picture_uses_its_own_eigenvector: PASS")
    finally:
        shutil.rmtree(d, ignore_errors=True)


test_each_mode_picture_uses_its_own_eigenvector()


def test_text_of_a_solver_file():
    r = np.random.default_rng(0)
    for size, dec in ((3e-4, 12), (0.7, 12), (85.0, 10), (99999.7, 7)):
        X = np.concatenate([(r.random((200, 3)) * 2 - 1) * size, [[0, size, -size], [size / 1e6, -size / 1e6, -0.0]]])
        rows = [[x.strip() for x in ln.split(",")] for ln in viz.fixed_text(X, dec, {2: b" \n"}).tobytes().decode().splitlines()]
        assert rows == [["%.*f" % (dec, x + 0.0) for x in row] for row in X.tolist()], size
    n = np.array([[1, 20, 999999], [12345, 9999, 10000]])
    assert viz.fixed_text(n, 0, {1: b",\n", 2: b" \n"}).tobytes() == b"      1,      20,\n 999999 \n  12345,    9999,\n  10000 \n"
    assert viz.fixed_text(np.empty((0, 4), int)).shape[:2] == (0, 4)


test_text_of_a_solver_file()


def test_the_drawn_surface_is_round_and_closed():
    """A ball of eight curved triangles and a box of twelve flat ones: every edge has two triangles, the ball gets as round as its elements are (eight of them hold 0.85 of a ball), flat sides stay as they are, every piece keeps its face."""
    c = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float) * 10; t = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [1, 0, 5], [2, 1, 5], [3, 2, 5], [0, 3, 5]])
    e = sorted({tuple(sorted((a[i], a[(i + 1) % 3]))) for a in t.tolist() for i in range(3)}); m = (c[[a for a, _ in e]] + c[[b for _, b in e]]) / 2; row = {k: 6 + i for i, k in enumerate(e)}
    tri6 = np.column_stack([t, [[row[tuple(sorted((a[i], a[(i + 1) % 3])))] for i in range(3)] for a in t.tolist()]]); idx = np.arange(len(c) + len(m) + 1) - 1
    for name, X in (("ball", np.vstack([c, m / np.linalg.norm(m, axis=1)[:, None] * 10])), ("flat", np.vstack([c, m]))):
        V, T, own, mn, mw = viz.smooth_surface(tri6 + 1, X, idx); E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1); _, n = np.unique(E, axis=0, return_counts=True)
        assert (n == 2).all() and T.max() == len(V) - 1 and len(np.unique(T)) == len(V), name
        assert np.allclose(mw.sum(1), 1) and mw.min() > -1e-12 and np.linalg.norm((X[idx[mn]] * mw[..., None]).sum(1) - V, axis=1).max() < (1.0 if name == "ball" else 1e-9), name
        vol = np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6; mid = V[T].mean(1)
        if name == "flat": assert len(T) == 32 and abs(vol - 4000 / 3) < 1e-9 and (np.sign(mid) == np.sign(X[idx[tri6 + 1]][own][:, :3].mean(1))).all(), (len(T), vol)
        else: assert len(T) > 1000 and 0.84 < vol / (4000 * np.pi / 3) < 0.855 and np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1).max() < 1.6 and np.ptp(np.linalg.norm(V, axis=1)) < 1.1, (len(T), vol, np.ptp(np.linalg.norm(V, axis=1)))
    print("the_drawn_surface_is_round_and_closed: PASS")


test_the_drawn_surface_is_round_and_closed()
FX =os.environ.get("VIZ_FIXTURE", "/fx/cantilever")
if os.path.exists(FX):
    d = tempfile.mkdtemp()
    shutil.copytree(FX, d + "/p")
    viz.main(d + "/p", "fine")
    v = json.load(open(d + "/p/viz/fine.json"))
    V = np.array(v["vertices"]).reshape(-1, 3)
    T = np.array(v["triangles"]).reshape(-1, 3)
    assert T.max() < len(V)
    assert len(T) == 2 * len(V) - 4, (len(T), len(V))
    assert len(v["face_ids"]) == len(T)
    assert abs(min(v["fields"]["uz"]) / -0.5 - 1) < 0.05, v["ranges"]["uz"]
    assert all(len(f) == len(V) for f in v["fields"].values())
    vol = np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6
    assert abs(vol / 20000 - 1) < 0.01, vol
    os.remove(d + "/p/fea/fine/job.frd")
    viz.main(d + "/p", "fine")
    v = json.load(open(d + "/p/viz/fine.json"))
    assert v["fields"] == {} and v["ranges"] == {}
    shutil.rmtree(d)


def test_a_drawing_file_is_plain_json():
    r = np.random.default_rng(1); n = np.array([0, 7, -1, 12345]); made = {}
    for top in (3e-13, 2e-7, 0.05, 1.0, 9.99999996, 10.0, 734.2, 5e7, 2e12):
        a = np.concatenate([(r.random(300) * 2 - 1) * top, [top, -top, 0.0, -0.0, top / 1e9]])
        d = json.loads(viz.json_bytes({"tag": "x", "n": n, "fields": {"a": a, "none": np.empty(0)}, "steps": [{"id": "x", "of": 0.1}]}, made))
        assert d["n"] == n.tolist() and d["steps"] == [{"id": "x", "of": 0.1}] and d["fields"]["none"] == [] and np.abs(np.array(d["fields"]["a"]) - a).max() <= 1e-6 * top, top
    assert json.loads(viz.json_bytes({"a": {"b": np.zeros(3), "c": np.array([1.0, np.nan])}}))["a"]["b"] == [0, 0, 0]


def test_a_drawing_is_read_as_it_was_written():
    r = np.random.default_rng(2); d = tempfile.mkdtemp(prefix="viz-read-"); f = d + "/x.json"; arrays = 0
    same = lambda a, b: a.keys() == b.keys() and all(same(a[k], b[k]) for k in b) if isinstance(b, dict) else np.array_equal(a, b, equal_nan=True) if isinstance(a, np.ndarray) else a == b
    for top in (3e-13, 2e-7, 0.05, 1.0, 9.99999996, 734.2, 5e7, 2e12):
        a = np.concatenate([(r.random(3000) * 2 - 1) * top, [top, -top, 0.0]])
        x = {"tag": 'a":[ 1', "ids": r.integers(0, 90000, 3000), "excluded": list(range(10000, 13000)), "fields": {"a": a, "first": -abs(a), "gap": np.where(a > 0.9 * top, np.nan, a), "none": np.empty(0)}, "few": [1.5, 2]}
        open(f, "wb").write(viz.json_bytes(x)); got = viz.load(f); arrays += isinstance(got["fields"]["a"], np.ndarray)
        assert same(got, json.load(open(f))) and isinstance(got["ids"], np.ndarray) and isinstance(got["excluded"], list), top
    assert arrays >= 6, arrays  # else every list went the slow way
    json.dump({"a": [1.5] * 3000, "b": None}, open(f, "w")); assert viz.load(f) == {"a": [1.5] * 3000, "b": None}  # a file of another writer
    shutil.rmtree(d)


test_a_drawing_file_is_plain_json()
test_a_drawing_is_read_as_it_was_written()
print("test_viz OK")
