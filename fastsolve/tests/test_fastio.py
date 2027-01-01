"""Fast solver I/O: the *MESH BINARY card (FSMESH01 mesh files) and --write-steps (with nodal stress recovered only
for the steps that use it). Run: python -m pytest -q tests/test_fastio.py

Every *MESH BINARY deck here is made from an ASCII deck by moving its *NODE / *ELEMENT, TYPE=C3D10 rows and (some
of) its plain *NSET / *ELSET rows into the binary file, so both decks hold the same model in the same order and the
results must agree to round-off (in practice bit for bit)."""
import json
import os
import struct
import subprocess
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_nonlinear import EXE, make_c3d10_block  # noqa: E402
import test_inherent_strain as ist  # noqa: E402
import test_am_build as am  # noqa: E402


# --- FSMESH01 writer ---------------------------------------------------------------------------------------------

def fsmesh01_bytes(node_ids, xyz, elem_ids, conn, nsets=(), elsets=(), magic=b"FSMESH01", version=1, flags=0):
    """FSMESH01 file contents. xyz: one (x, y, z) per node; conn: 10 node ids per element; nsets / elsets: sequences
    of (name, ids). Header "<8sIIQQII" (40 bytes), then node ids (int64), xyz (float64), element ids (int64), conn
    (int64), then per set a "<IQ" record header (name length, id count), the name bytes and the ids (int64)."""
    n, e = len(node_ids), len(elem_ids)
    nsets, elsets = list(nsets), list(elsets)
    out = [struct.pack("<8sIIQQII", magic, version, flags, n, e, len(nsets), len(elsets)),
           struct.pack(f"<{n}q", *node_ids),
           struct.pack(f"<{3 * n}d", *[c for p in xyz for c in p]),
           struct.pack(f"<{e}q", *elem_ids),
           struct.pack(f"<{10 * e}q", *[v for row in conn for v in row])]
    for name, ids in nsets + elsets:
        nb = name.encode("ascii")
        ids = list(ids)
        out.append(struct.pack("<IQ", len(nb), len(ids)) + nb + struct.pack(f"<{len(ids)}q", *ids))
    return b"".join(out)


def compact_fsmesh(data, flags=7):
    """FSMESH01 flags-0 bytes rewritten with the compact bits of am/deck_gen.py write_fsmesh(compact=True): 1 = no
    node / element id arrays (the ids must be 1..N and 1..E in file order), 2 = int32 connectivity, 4 = int32 set ids."""
    magic, ver, fl, n, e, nns, nes = struct.unpack_from("<8sIIQQII", data, 0)
    assert fl == 0
    o = 40
    nid = struct.unpack_from(f"<{n}q", data, o); o += 8 * n
    xyz = data[o:o + 24 * n]; o += 24 * n
    eid = struct.unpack_from(f"<{e}q", data, o); o += 8 * e
    conn = struct.unpack_from(f"<{10 * e}q", data, o); o += 80 * e
    out = [struct.pack("<8sIIQQII", magic, ver, flags, n, e, nns, nes)]
    if flags & 1:
        assert list(nid) == list(range(1, n + 1)) and list(eid) == list(range(1, e + 1))
    else:
        out.append(struct.pack(f"<{n}q", *nid))
    out.append(xyz)
    if not flags & 1:
        out.append(struct.pack(f"<{e}q", *eid))
    out.append(struct.pack(f"<{10 * e}{'i' if flags & 2 else 'q'}", *conn))
    for _ in range(nns + nes):
        ln, cnt = struct.unpack_from("<IQ", data, o); o += 12
        name = data[o:o + ln]; o += ln
        ids = struct.unpack_from(f"<{cnt}q", data, o); o += 8 * cnt
        out.append(struct.pack("<IQ", ln, cnt) + name + struct.pack(f"<{cnt}{'i' if flags & 4 else 'q'}", *ids))
    assert o == len(data)
    return b"".join(out)


# --- ASCII deck -> *MESH BINARY deck -------------------------------------------------------------------------------

def _cards(text):
    """[(header line or None, [data rows])] in deck order (comments kept as rows of the card before them)."""
    cards, cur = [], [None, []]
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("*") and not s.startswith("**"):
            cards.append(cur)
            cur = [line, []]
        elif s:
            cur[1].append(line)
    cards.append(cur)
    return [c for c in cards if c[0] is not None or c[1]]


def _opts(header):
    w = [t.strip() for t in header.split(",")]
    o = {}
    for t in w[1:]:
        k, _, v = t.partition("=")
        o[k.strip().upper()] = v.strip()
    return w[0].upper(), o


def _ints(rows):
    out = []
    for r in rows:
        for t in r.replace(",", " ").split():
            if not t.lstrip("-").isdigit():
                return None
            out.append(int(t))
    return out


def to_binary_deck(text, mesh_name="mesh.fsmesh", keep_sets=(), ascii_nodes=0, ascii_elems=0, split_sets=None,
                   rename=None):
    """Move the mesh of an ASCII deck into a FSMESH01 file. keep_sets: set names left as ASCII cards; ascii_nodes /
    ascii_elems: the last so many *NODE / C3D10 rows stay ASCII (just after the *MESH BINARY card, so the deck order
    is kept); split_sets {name: k}: the first k members go to the binary file, the rest stay in an ASCII card of the
    same set; rename {name: binary name} (case changes: names are case-insensitive). Returns (deck text, bytes)."""
    keep = {k.upper() for k in keep_sets}
    split = {k.upper(): v for k, v in (split_sets or {}).items()}
    rename = {k.upper(): v for k, v in (rename or {}).items()}
    nid, xyz, eid, conn, sets = [], [], [], [], {"NSET": [], "ELSET": []}
    node_rows, elem_rows, out, placed = [], [], [], False
    tail = []  # ASCII rows that must follow the binary card: remainder nodes / elements
    for header, rows in _cards(text):
        if header is None:
            out.extend(rows)
            continue
        kw, o = _opts(header)
        if kw == "*NODE" and set(o) <= {""}:
            node_rows.extend(rows)
            if not placed:
                out.append("@MESH@")
                placed = True
            continue
        if kw == "*ELEMENT" and o.get("TYPE", "").upper() == "C3D10" and set(o) <= {"TYPE", "ELSET"}:
            first = len(elem_rows)
            elem_rows.extend(rows)
            if "ELSET" in o:
                sets["ELSET"].append((o["ELSET"].upper(), (first, len(elem_rows))))
            if not placed:
                out.append("@MESH@")
                placed = True
            continue
        if kw in ("*NSET", "*ELSET") and set(o) == {kw[1:]}:
            name = o[kw[1:]].upper()
            ids = _ints(rows)
            if ids is not None and name not in keep:
                k = split.get(name, len(ids))
                sets[kw[1:]].append((rename.get(name, name), ids[:k]))
                if k < len(ids):
                    out.append(f"{kw}, {kw[1:]}={o[kw[1:]].lower().capitalize()}")
                    out.extend(", ".join(map(str, ids[i:i + 8])) for i in range(k, len(ids), 8))
                continue
        out.append(header)
        out.extend(rows)
    for r in node_rows:
        w = [t.strip() for t in r.split(",")]
        nid.append(int(w[0]))
        xyz.append(tuple(float(v) for v in w[1:4]))
    for r in elem_rows:
        w = [int(t) for t in r.split(",")]
        eid.append(w[0])
        conn.append(w[1:11])
    n_bin_n, n_bin_e = len(nid) - ascii_nodes, len(eid) - ascii_elems
    elsets = []
    for name, ids in sets["ELSET"]:
        if isinstance(ids, tuple):  # *ELEMENT, ELSET=: the element ids of those rows (binary part only)
            a, b = ids
            ids = [eid[i] for i in range(a, min(b, n_bin_e))]
            tail_ids = [eid[i] for i in range(max(a, n_bin_e), b)]
            if tail_ids:
                tail.append(f"*ELSET, ELSET={name}")
                tail.extend(", ".join(map(str, tail_ids[i:i + 8])) for i in range(0, len(tail_ids), 8))
        elsets.append((name, ids))
    data = fsmesh01_bytes(nid[:n_bin_n], xyz[:n_bin_n], eid[:n_bin_e], conn[:n_bin_e], sets["NSET"], elsets)
    mesh_card = [f"*MESH BINARY, FILE={mesh_name}"]
    if ascii_nodes:
        mesh_card += ["*NODE"] + node_rows[n_bin_n:]
    if ascii_elems:
        mesh_card += ["*ELEMENT, TYPE=C3D10"] + elem_rows[n_bin_e:]
    mesh_card += tail
    i = out.index("@MESH@")
    out[i:i + 1] = mesh_card
    return "\n".join(out) + "\n", data


# --- running -------------------------------------------------------------------------------------------------------

def run(deck_text, *args, files=None, ok=True):
    d = tempfile.mkdtemp(prefix="fastsolve-io-")
    with open(os.path.join(d, "job.inp"), "w") as f:
        f.write(deck_text)
    for name, data in (files or {}).items():
        with open(os.path.join(d, name), "wb") as f:
            f.write(data)
    r = subprocess.run([EXE, os.path.join(d, "job.inp"), *[a.replace("@", d) for a in args]], capture_output=True, text=True)
    if not ok:
        return r
    assert r.returncode == 0, f"fastsolve failed (rc={r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return json.loads(r.stdout), d


def run_bin(deck_text, *args, **kw):
    text, data = to_binary_deck(deck_text, **kw)
    return run(text, *args, files={"mesh.fsmesh": data})


def f64(d, name):
    return am._read_f64(os.path.join(d, name))


def rel_diff(a, b):
    assert len(a) == len(b) and len(a) > 0, (len(a), len(b))
    scale = max(max(abs(v) for v in b), 1e-300)
    return max(abs(x - y) for x, y in zip(a, b)) / scale


def assert_bad(r, *words):
    assert r.returncode == 1, (r.returncode, r.stdout[-500:], r.stderr[-500:])
    assert r.stderr.startswith("fastsolve: error:"), r.stderr
    for w in words:
        assert w in r.stderr, (w, r.stderr)


OUT = ("--write-u", "@/u.bin", "--write-vm", "@/vm.bin")


# --- decks ---------------------------------------------------------------------------------------------------------

def linear_deck(n_steps=3):
    """Cantilever block clamped at x = 0, a different end load per step (linear single-material fast path)."""
    nodes, elems, nid, meta = make_c3d10_block(4, 2, 2, 4.0, 1.0, 1.0)
    gx, gy, gz = 9, 5, 5
    x0 = [nid(0, j, k) for j in range(gy) for k in range(gz)]
    tip = nid(gx - 1, gy // 2, gz // 2)
    out = ["*NODE\n", nodes, "*ELEMENT, TYPE=C3D10, ELSET=EALL\n", elems,
           "*NSET, NSET=X0\n" + am._ids(x0), f"*NSET, NSET=TIP\n{tip}\n",
           "*MATERIAL, NAME=STEEL\n*ELASTIC\n210000, 0.3\n*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL\n",
           "*BOUNDARY\nX0, 1, 3\n"]
    for s in range(n_steps):
        out.append(f"*STEP\n*STATIC\n*CLOAD\nTIP, {1 + s % 3}, {100.0 * (s + 1):g}\n*NODE FILE\nU\n*END STEP\n")
    return "".join(out)


def thermal_deck():
    """3 heat transfer steps (steady, transient, steady with OP=NEW) on a block, T fixed at x = 0, flux at a node."""
    nodes, elems, nid, meta = make_c3d10_block(3, 2, 2, 1.0, 0.5, 0.5)
    x0 = [nid(0, j, k) for j in range(5) for k in range(5)]
    hot = nid(6, 2, 2)
    return ("*NODE\n" + nodes + "*ELEMENT, TYPE=C3D10, ELSET=EALL\n" + elems
            + "*NSET, NSET=NX0\n" + am._ids(x0) + f"*NSET, NSET=HOT\n{hot}\n"
            + "*MATERIAL, NAME=M1\n*CONDUCTIVITY\n50.0\n*DENSITY\n7800.0\n*SPECIFIC HEAT\n450.0\n"
            + "*SOLID SECTION, ELSET=EALL, MATERIAL=M1\n"
            + "*STEP\n*HEAT TRANSFER, STEADY STATE\n*BOUNDARY\nNX0, 11, 11, 50.0\n*CFLUX\nHOT, 11, 5.0\n"
            + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
            + "*STEP\n*HEAT TRANSFER, DIRECT\n2.0, 10.0\n*CFLUX, OP=NEW\nHOT, 11, 20.0\n*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n"
            + "*STEP\n*HEAT TRANSFER, STEADY STATE\n*BOUNDARY, OP=NEW\nNX0, 11, 11, 80.0\n*CFLUX, OP=NEW\nHOT, 11, -4.0\n"
            + "*NODE FILE\nNT\n*EL FILE\nHFL\n*END STEP\n")


@pytest.fixture(scope="module")
def am_native():
    """AM build + baseplate cut-off: *INHERENT STRAIN (FSEIG001) + *MODEL CHANGE, NLGEOM; 4 layers = 8 steps."""
    _, deck, info = ist.am_decks(4)
    assert info["n_steps"] == 8
    return deck, info


@pytest.fixture(scope="module")
def am_all(am_native):
    """The ASCII AM deck run with all steps written (the reference of the --write-steps checks)."""
    deck, info = am_native
    j, d = run(deck, "--tol", "1e-10", *OUT)
    return j, f64(d, "u.bin"), f64(d, "vm.bin"), info


# --- a. AM build + cut-off: FSMESH01 + FSEIG001 + *MODEL CHANGE vs ASCII -------------------------------------------

def test_am_build_cutoff_binary_mesh_matches_ascii(am_native, am_all):
    deck, info = am_native
    ja, ua, vma, _ = am_all
    jb, d = run_bin(deck, "--tol", "1e-10", *OUT)
    ub, vmb = f64(d, "u.bin"), f64(d, "vm.bin")
    assert jb["n_steps"] == ja["n_steps"] == 8 and jb["n_nodes"] == ja["n_nodes"] and jb["n_elems"] == ja["n_elems"]
    assert len(ub) == 8 * 3 * info["n_nodes"] and len(vmb) == 8 * info["n_nodes"]
    assert rel_diff(ub, ua) < 1e-13 and rel_diff(vmb, vma) < 1e-13
    assert max(abs(x - y) for x, y in zip(ub, ua)) < 1e-13
    assert jb["vm_peak_per_step"] == ja["vm_peak_per_step"] and jb["u_max"] == ja["u_max"]


@pytest.mark.parametrize("flags", [7, 6, 1])
def test_am_build_cutoff_compact_mesh_matches_ascii(am_native, am_all, flags):
    """The compact FSMESH01 layout (write_fsmesh(compact=True) writes flags 7) gives the ASCII deck's results bit for bit."""
    deck, info = am_native
    ja, ua, vma, _ = am_all
    text, data = to_binary_deck(deck)
    cdata = compact_fsmesh(data, flags)
    assert len(cdata) < len(data)
    jb, d = run(text, "--tol", "1e-10", *OUT, files={"mesh.fsmesh": cdata})
    assert jb["n_nodes"] == ja["n_nodes"] and jb["n_elems"] == ja["n_elems"] and jb["n_steps"] == ja["n_steps"]
    assert f64(d, "u.bin") == ua and f64(d, "vm.bin") == vma
    assert jb["vm_peak_per_step"] == ja["vm_peak_per_step"] and jb["u_max"] == ja["u_max"]


def test_am_writer_compact_mesh_is_the_tested_layout(tmp_path):
    """am/deck_gen.py write_fsmesh(compact=True) writes exactly the flags-7 layout the solver tests above read."""
    root = os.path.dirname(os.path.dirname(HERE))
    if root not in sys.path:
        sys.path.insert(0, root)
    import fastsolve.am as fam
    m = fam.voxelize_and_mesh(fam.make_l_bracket_stl(subdivisions=2), voxel_size=2.0, layer_thickness=2.0)
    v1 = fam.write_fsmesh(tmp_path / "v1.fsmesh", m, compact=False).read_bytes()
    c7 = fam.write_fsmesh(tmp_path / "c7.fsmesh", m, compact=True).read_bytes()
    assert struct.unpack_from("<I", v1, 12)[0] == 0 and struct.unpack_from("<I", c7, 12)[0] == 7
    assert compact_fsmesh(v1, 7) == c7


# --- b. binary sets + ASCII sets / nodes / elements in the same deck ---------------------------------------------

def test_binary_mesh_coexists_with_ascii_cards():
    deck, info = am.make_am_deck(n_layers=3, cutoff=True)
    ja, da = run(deck, "--tol", "1e-10", *OUT)
    n_all = info["n_nodes"]
    # NBOT and L2 stay ASCII; NALL and L1 are split between the file (first part) and an ASCII card (rest, other
    # case); NL3 goes to the file under a lower-case name; the last 7 nodes and 11 elements stay ASCII *NODE / *ELEMENT
    text, data = to_binary_deck(deck, keep_sets=("NBOT", "L2"), split_sets={"NALL": n_all // 2, "L1": 5},
                                rename={"NL3": "nl3", "BASE": "Base"}, ascii_nodes=7, ascii_elems=11)
    assert "*NSET, NSET=Nall" in text and "*ELSET, ELSET=L1" in text and "*NSET, NSET=NBOT" in text
    assert text.count("*NODE\n") == 1 and "*ELEMENT, TYPE=C3D10\n" in text
    jb, db = run(text, "--tol", "1e-10", *OUT, files={"mesh.fsmesh": data})
    assert jb["n_nodes"] == ja["n_nodes"] and jb["n_elems"] == ja["n_elems"] and jb["n_steps"] == ja["n_steps"]
    assert rel_diff(f64(db, "u.bin"), f64(da, "u.bin")) < 1e-13
    assert rel_diff(f64(db, "vm.bin"), f64(da, "vm.bin")) < 1e-13
    # ASCII *NSET / *ELSET cards before the binary card extend the sets it brings
    text2, data2 = to_binary_deck(deck, split_sets={"NBOT": 3})
    lines = text2.split("\n")
    i_mesh = lines.index("*MESH BINARY, FILE=mesh.fsmesh")
    i_nb = lines.index("*NSET, NSET=Nbot")
    j_end = i_nb + 1
    while not lines[j_end].startswith("*"):
        j_end += 1
    block = lines[i_nb:j_end]
    del lines[i_nb:j_end]
    lines[i_mesh:i_mesh] = block  # before the *MESH BINARY card
    jc, dc = run("\n".join(lines), "--tol", "1e-10", "--write-u", "@/u.bin", files={"mesh.fsmesh": data2})
    assert rel_diff(f64(dc, "u.bin"), f64(da, "u.bin")) < 1e-13


# --- c. all physics modes --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["pmg", "amg"])
def test_linear_static_binary_mesh(method):
    deck = linear_deck(2)
    ja, da = run(deck, "--method", method, "--tol", "1e-10", *OUT)
    jb, db = run_bin(deck, "--method", method, "--tol", "1e-10", *OUT)
    assert ja["method"] == jb["method"] == method and ja["n_steps"] == 2 and "increments" not in jb
    assert rel_diff(f64(db, "u.bin"), f64(da, "u.bin")) < 1e-13
    assert rel_diff(f64(db, "vm.bin"), f64(da, "vm.bin")) < 1e-13
    assert jb["vm_peak_per_step"] == ja["vm_peak_per_step"] and jb["u_max"] == ja["u_max"]


def test_nonlinear_nlgeom_binary_mesh():
    deck = linear_deck(1).replace("*STEP\n*STATIC\n", "*STEP, NLGEOM, INC=100\n*STATIC\n0.5, 1.0, 1e-5, 1.0\n").replace(
        "TIP, 1, 100", "TIP, 2, 2000")
    ja, da = run(deck, "--tol", "1e-10", *OUT)
    jb, db = run_bin(deck, "--tol", "1e-10", *OUT)
    assert ja["nonlinear"] is True and jb["nonlinear"] is True and jb["increments"] == ja["increments"]
    assert rel_diff(f64(db, "u.bin"), f64(da, "u.bin")) < 1e-13
    assert rel_diff(f64(db, "vm.bin"), f64(da, "vm.bin")) < 1e-13


def test_thermal_binary_mesh():
    deck = thermal_deck()
    args = ("--tol", "1e-10", "--write-t", "@/t.bin", "--write-hfl", "@/hfl.bin")
    ja, da = run(deck, *args)
    jb, db = run_bin(deck, *args)
    assert ja["physics"] == jb["physics"] == "thermal" and jb["n_steps"] == 3
    assert rel_diff(f64(db, "t.bin"), f64(da, "t.bin")) < 1e-13
    assert rel_diff(f64(db, "hfl.bin"), f64(da, "hfl.bin")) < 1e-13


# --- d. --write-steps --------------------------------------------------------------------------------------------------

def _slice(vals, per_step, steps):
    return [v for s in steps for v in vals[s * per_step:(s + 1) * per_step]]


@pytest.mark.parametrize("spec,steps", [("all", range(8)), ("last", [7]), ("last2", [6, 7]), ("1,3", [0, 2]),
                                        ("2-4,last", [1, 2, 3, 7]), ("3,1,3", [0, 2]), ("LAST2, 1", [0, 6, 7])])
def test_write_steps_nonlinear_am(am_native, am_all, spec, steps):
    deck, info = am_native
    ja, ua, vma, _ = am_all
    n = info["n_nodes"]
    j, d = run(deck, "--tol", "1e-10", "--write-steps", spec, *OUT)
    u, vm = f64(d, "u.bin"), f64(d, "vm.bin")
    assert len(u) == 3 * n * len(steps) and len(vm) == n * len(steps)
    assert list(u) == _slice(ua, 3 * n, steps) and list(vm) == _slice(vma, n, steps)
    # stress was recovered only for the written steps
    assert [v != 0.0 for v in j["vm_peak_per_step"]] == [s in steps for s in range(8)]
    assert j["u_max"] == ja["u_max"]


def test_write_u_alone_skips_stress_nonlinear(am_native, am_all):
    deck, info = am_native
    ja, ua, _, _ = am_all
    j, d = run(deck, "--tol", "1e-10", "--write-u", "@/u.bin")
    assert list(f64(d, "u.bin")) == list(ua)
    assert j["vm_peak_per_step"] == [0.0] * 8 and j["t_stress"] < 1e-4 and j["u_max"] == ja["u_max"]
    j2, d2 = run(deck, "--tol", "1e-10", "--write-steps", "last2", "--write-vm", "@/vm.bin")
    assert j2["vm_peak_per_step"][:6] == [0.0] * 6 and all(v > 0 for v in j2["vm_peak_per_step"][6:])
    assert j2["vm_peak_per_step"][6:] == ja["vm_peak_per_step"][6:]
    assert list(f64(d2, "vm.bin")) == _slice(am_all[2], info["n_nodes"], [6, 7])


@pytest.mark.parametrize("spec,steps", [("last", [2]), ("last2", [1, 2]), ("1,3", [0, 2])])
def test_write_steps_thermal(spec, steps):
    deck = thermal_deck()
    args = ("--tol", "1e-10", "--write-t", "@/t.bin", "--write-hfl", "@/hfl.bin")
    ja, da = run(deck, *args)
    j, d = run(deck, *args, "--write-steps", spec)
    n = ja["n_nodes"]
    assert list(f64(d, "t.bin")) == _slice(f64(da, "t.bin"), n, steps)
    assert list(f64(d, "hfl.bin")) == _slice(f64(da, "hfl.bin"), 3 * n, steps)


def test_write_steps_linear_and_stress_skip():
    deck = linear_deck(3)
    ja, da = run(deck, "--tol", "1e-10", *OUT)
    n = ja["n_nodes"]
    ua, vma = f64(da, "u.bin"), f64(da, "vm.bin")
    assert all(v > 0 for v in ja["vm_peak_per_step"])
    for spec, steps in (("last", [2]), ("1,3", [0, 2])):
        j, d = run(deck, "--tol", "1e-10", "--write-steps", spec, *OUT)
        assert list(f64(d, "u.bin")) == _slice(ua, 3 * n, steps) and list(f64(d, "vm.bin")) == _slice(vma, n, steps)
        assert [v != 0.0 for v in j["vm_peak_per_step"]] == [s in steps for s in range(3)]
    j, d = run(deck, "--tol", "1e-10", "--write-u", "@/u.bin")
    assert list(f64(d, "u.bin")) == list(ua)
    assert j["vm_peak_per_step"] == [0.0] * 3 and j["t_stress"] < 1e-4 and j["u_max"] == ja["u_max"]
    # summary-only run with --write-steps: stress of those steps only
    j, _ = run(deck, "--tol", "1e-10", "--write-steps", "2")
    assert j["vm_peak_per_step"][1] == ja["vm_peak_per_step"][1] and j["vm_peak_per_step"][0] == 0.0 == j["vm_peak_per_step"][2]
    # one step, --write-u alone, no --write-steps: the stress summary is kept (as before)
    j, _ = run(linear_deck(1), "--tol", "1e-10", "--write-u", "@/u.bin")
    assert j["vm_peak_per_step"][0] > 0


# --- e. errors -------------------------------------------------------------------------------------------------------

TET = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, 0, 0), (.5, .5, 0), (0, .5, 0), (0, 0, .5), (.5, 0, .5), (0, .5, .5)]
TAIL = ("*NSET, NSET=BASE\n1, 2, 3, 5, 6, 7\n*MATERIAL, NAME=MAT\n*ELASTIC\n1000, 0.25\n*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n"
        "*BOUNDARY\nBASE, 3, 3\n1, 1, 2\n2, 2\n*STEP\n*STATIC\n*CLOAD\n6, 3, 1\n9, 3, 1\n10, 3, 1\n*END STEP\n")
CARD = "*MESH BINARY, FILE=mesh.fsmesh\n"


def tet_mesh(**kw):
    a = dict(node_ids=list(range(1, 11)), xyz=TET, elem_ids=[1], conn=[list(range(1, 11))], nsets=[], elsets=[("EALL", [1])])
    a.update(kw)
    return fsmesh01_bytes(**a)


@pytest.mark.parametrize("flags", [0, 7])
def test_tet_binary_mesh_exact(flags):
    data = tet_mesh() if flags == 0 else compact_fsmesh(tet_mesh(), flags)
    j, d = run(CARD + TAIL, "--tol", "1e-12", "--write-u", "@/u.bin", files={"mesh.fsmesh": data})
    assert abs(j["u_max"][0] - 0.006) < 1e-9 and abs(j["vm_peak_per_step"][0] - 6.0) < 1e-6


@pytest.mark.parametrize("label,data,words", [
    ("magic", tet_mesh(magic=b"FSMESH99"), ["bad magic"]),
    ("version", tet_mesh(version=2), ["version 2"]),
    ("flags", tet_mesh(flags=8), ["flags 8"]),
    ("compact conn", compact_fsmesh(tet_mesh())[:40 + 240 + 20], ["truncated"]),
    ("compact set ids", compact_fsmesh(tet_mesh())[:-2], ["truncated"]),
    ("short header", tet_mesh()[:39], ["40-byte header"]),
    ("node ids", tet_mesh()[:40 + 8 * 5], ["truncated"]),
    ("coords", tet_mesh()[:40 + 80 + 100], ["truncated"]),
    ("conn", tet_mesh()[:40 + 80 + 240 + 8 + 40], ["truncated"]),
    ("set ids", tet_mesh()[:-4], ["truncated"]),
    ("set header", tet_mesh()[:-(8 + 4 + 6)], ["truncated"]),
    ("trailing", tet_mesh() + b"\0", ["1 trailing bytes"]),
    ("node id 0", tet_mesh(node_ids=[0] + list(range(2, 11))), ["node id 0"]),
    ("node id -1", tet_mesh(node_ids=[-1] + list(range(2, 11))), ["node id -1"]),
    ("elem id 0", tet_mesh(elem_ids=[0]), ["element id 0"]),
    ("conn id -1", tet_mesh(conn=[[1, 2, 3, -1, 5, 6, 7, 8, 9, 10]]), ["node id -1"]),
    ("set id 0", tet_mesh(elsets=[("EALL", [0])]), ["id 0"]),
    ("empty set name", tet_mesh(nsets=[("", [1])]), ["empty name"]),
    ("non-finite", tet_mesh(xyz=[(float("nan"), 0, 0)] + TET[1:]), ["non-finite"]),
])
def test_mesh_file_errors(label, data, words):
    assert_bad(run(CARD + TAIL, files={"mesh.fsmesh": data}, ok=False), "*MESH BINARY", *words)


def test_mesh_card_errors():
    good = {"mesh.fsmesh": tet_mesh()}
    assert_bad(run(CARD + TAIL, ok=False), "cannot open")  # missing file
    assert_bad(run("*NODE\n1, 0, 0, 0\n" + TAIL.replace("*STEP\n", "*STEP\n" + CARD), files=good, ok=False), "inside a *STEP")
    assert_bad(run(CARD + "1, 0, 0, 0\n" + TAIL, files=good, ok=False), "no data lines")
    assert_bad(run("*MESH BINARY\n" + TAIL, files=good, ok=False), "needs FILE=")
    assert_bad(run("*MESH BINARY, FILE=\n" + TAIL, files=good, ok=False), "needs FILE=")
    assert_bad(run("*MESH BINARY, FILE=mesh.fsmesh, TYPE=X\n" + TAIL, files=good, ok=False), "TYPE is not handled")


@pytest.mark.parametrize("spec", ["", "abc", "0", "-1", "5-3", "1,,2", ",1", "1,", "1-2-3", "2-x", "999", "1-999", " "])
def test_write_steps_errors(spec):
    assert_bad(run(CARD + TAIL, "--write-steps", spec, files={"mesh.fsmesh": tet_mesh()}, ok=False), "--write-steps")


def test_write_steps_range_checked_before_solve():
    # a step past the deck's count fails before the solve: no output file is made
    r = run(linear_deck(2), "--write-steps", "3", "--write-u", "@/u.bin", ok=False)
    assert_bad(r, "past the last step", "has 2")
