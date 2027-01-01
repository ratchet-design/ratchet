"""Native inherent strain (*INHERENT STRAIN card, inline rows or a FSEIG001 binary sidecar) in the fastsolve
nonlinear solver: against *EXPANSION + *TEMPERATURE (fastsolve and ccx), step selection, OP=/RAMP= semantics,
an AM layered build with strain-free birth, and input errors.

Run:
    python -m pytest -q fastsolve/tests/test_inherent_strain.py
"""
import os
import struct
import subprocess
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_eigenstrain import EXE, Block, _job_dir, nset, read_bin, run_fs  # noqa: E402
import test_am_build as am  # noqa: E402

E_PRINT = "*ELASTIC\n110000.0, 0.34\n"
# native component order: exx eyy ezz exy eyz ezx (tensor shear)
A6 = (-3.0e-3, -2.0e-3, 1.0e-3, 5.0e-4, -4.0e-4, 3.0e-4)
B6 = (1.0e-3, 2.0e-3, -1.5e-3, -2.0e-4, 1.0e-4, 3.0e-4)
C6 = (5.0e-3, 5.0e-3, 5.0e-3, 0.0, 0.0, 0.0)
D6 = (-1.0e-3, 0.0, 2.0e-3, 4.0e-4, 0.0, -1.0e-4)
NL_STEP = "*STEP, NLGEOM, INC=100\n*STATIC\n0.5, 1.0, 1e-5, 1.0\n"
REQ = "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"


def write_fseig(path, steps):
    """FSEIG001 file: steps = one list of (deck_eid, e6) records per step (offsets and counts in records)."""
    table, recs, off = [], [], 0
    for rows in steps:
        table.append(struct.pack("<QQ", off, len(rows)))
        for eid, e in rows:
            recs.append(struct.pack("<q6d", eid, *e))
        off += len(rows)
    data = b"FSEIG001" + struct.pack("<II", len(steps), 0) + b"".join(table) + b"".join(recs)
    with open(path, "wb") as f:
        f.write(data)
    return path


def tmp_path_of(name):
    return os.path.join(tempfile.mkdtemp(prefix="fseig-"), name)


def row(target, e):
    return f"{target}, " + ", ".join(f"{v:.17g}" for v in e) + "\n"


class Bar:
    """Two-layer cantilever (ETOP over EBASE) clamped at x = 0."""

    def __init__(self):
        self.b = Block(4, 2, 2, 4.0, 2.0, 1.0)
        self.top = [m["eid"] for m in self.b.meta if m["iz"] == 1]
        self.base = [m["eid"] for m in self.b.meta if m["iz"] == 0]

    def head(self, top_mat=E_PRINT, temp=False):
        return (self.b.mesh() + self.b.plane("X0", 0, 0) + nset("ETOP", self.top, "ELSET") + nset("EBASE", self.base, "ELSET")
                + "*MATERIAL, NAME=PRINT\n" + top_mat + "*MATERIAL, NAME=BASE\n" + E_PRINT
                + "*SOLID SECTION, ELSET=ETOP, MATERIAL=PRINT\n*SOLID SECTION, ELSET=EBASE, MATERIAL=BASE\n"
                + ("*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 0.0\n" if temp else "") + "*BOUNDARY\nX0, 1, 3\n")

    def u(self, deck, files=None):
        _, d = run_fs(deck, "--tol", "1e-10", "--write-u", "@/u.bin", files=files)
        return read_bin(os.path.join(d, "u.bin"), 3, self.b.n)


def rel(a, b):
    """max nodal |a - b| / max |b| over one step's displacement lists."""
    da = max(abs(x - y) for p, q in zip(a, b) for x, y in zip(p, q))
    return da / max(abs(y) for q in b for y in q)


def umax(a):
    return max(abs(x) for p in a for x in p)


# --- 1. inline rows vs *EXPANSION + *TEMPERATURE --------------------------------------------------------------------

@pytest.mark.parametrize("nvals,nlgeom", [(1, False), (3, True), (6, False), (6, True)])
def test_inline_matches_expansion(nvals, nlgeom):
    """1 / 3 / 6 inline values equal an isotropic / ANISO *EXPANSION with a unit temperature change (ccx ANISO order
    11 22 33 12 13 23; native xx yy zz xy yz zx). The 6-value case lists every element by id."""
    bar = Bar()
    e = (A6[0],) if nvals == 1 else A6[:nvals]
    full = (e[0],) * 3 + (0.0,) * 3 if nvals == 1 else tuple(e) + (0.0,) * (6 - nvals)
    if nvals == 1:
        expn = f"*EXPANSION, ZERO=0.0\n{e[0]:.17g}\n"
    else:
        ccx = (full[0], full[1], full[2], full[3], full[5], full[4])
        expn = "*EXPANSION, TYPE=ANISO, ZERO=0.0\n" + ", ".join(f"{v:.17g}" for v in ccx) + "\n"
    step = "*STEP, NLGEOM\n*STATIC\n" if nlgeom else "*STEP\n*STATIC\n"
    ref = bar.head(E_PRINT + expn, temp=True) + step + "*TEMPERATURE\nNALL, 1.0\n" + REQ
    rows = "".join(row(t, e) for t in bar.top) if nvals == 6 else row("etop", e)
    nat = bar.head() + step + "*INHERENT STRAIN\n" + rows + REQ
    u_ref, u_nat = bar.u(ref), bar.u(nat)
    err = rel(u_nat[-1], u_ref[-1])
    print(f"{nvals} values nlgeom={nlgeom}: u_max={umax(u_ref[-1]):.4e} rel={err:.2e}")
    assert umax(u_ref[-1]) > 1e-4 and err < 1e-12


# --- 2. FSEIG001 sidecar vs inline, step selection, overwrite -------------------------------------------------------

def test_fseig_steps_match_inline():
    """A two-step FSEIG001 file (explicit STEP=, auto step, one-step files) equals the same strains as inline rows,
    including a later record and a later card overwriting earlier ones."""
    bar = Bar()
    t0, b1 = bar.top[0], bar.base[1]
    later = "*INHERENT STRAIN\n" + row(b1, D6)
    inline = (bar.head() + NL_STEP + "*INHERENT STRAIN\n" + row("ETOP", A6) + row(t0, C6) + REQ
              + NL_STEP + "*INHERENT STRAIN\n" + row("EBASE", B6) + later + REQ)
    s1 = [(e, A6) for e in bar.top] + [(t0, C6)]
    s2 = [(e, B6) for e in bar.base]
    two = write_fseig(tmp_path_of("s.fseig"), [s1, s2])
    one1 = write_fseig(tmp_path_of("s1.fseig"), [s1])
    one2 = write_fseig(tmp_path_of("s2.fseig"), [s2])

    def fdeck(c1, c2):
        return bar.head() + NL_STEP + c1 + REQ + NL_STEP + c2 + later + REQ

    u_ref = bar.u(inline)
    cases = {
        "explicit": (fdeck("*INHERENT STRAIN, FILE=s.fseig, STEP=1\n", "*INHERENT STRAIN, file=s.fseig, step=2\n"),
                     {"s.fseig": two}),
        "auto": (fdeck("*INHERENT STRAIN, FILE=s.fseig\n", "*INHERENT STRAIN, FILE=s.fseig\n"), {"s.fseig": two}),
        "single": (fdeck("*INHERENT STRAIN, FILE=s1.fseig\n", "*INHERENT STRAIN, FILE=s2.fseig\n"),
                   {"s1.fseig": one1, "s2.fseig": one2}),
    }
    for name, (deck, files) in cases.items():
        u = bar.u(deck, files)
        errs = [rel(u[s], u_ref[s]) for s in range(2)]
        print(f"{name}: rel {errs[0]:.2e} {errs[1]:.2e}")
        assert all(e < 1e-12 for e in errs), (name, errs)
    # the overwrites matter: without them the answer moves
    plain = (bar.head() + NL_STEP + "*INHERENT STRAIN\n" + row("ETOP", A6) + REQ
             + NL_STEP + "*INHERENT STRAIN\n" + row("EBASE", B6) + REQ)
    u_plain = bar.u(plain)
    assert rel(u_plain[0], u_ref[0]) > 1e-4 and rel(u_plain[1], u_ref[1]) > 1e-4


# --- 3. OP=MOD / OP=NEW and RAMP=YES / RAMP=NO ----------------------------------------------------------------------

def test_op_mod_and_op_new():
    bar = Bar()
    h = bar.head() + NL_STEP + "*INHERENT STRAIN\n" + row("ETOP", A6) + REQ + NL_STEP
    u_mod = bar.u(h + "*INHERENT STRAIN, op=Mod, Ramp=yes\n" + row("EBASE", B6) + REQ)
    u_both = bar.u(h + "*INHERENT STRAIN\n" + row("ETOP", A6) + row("EBASE", B6) + REQ)
    assert rel(u_mod[1], u_both[1]) < 1e-12  # OP=MOD keeps ETOP's strain
    u_empty = bar.u(h + "*INHERENT STRAIN, OP=NEW\n" + REQ)
    u_empty_jump = bar.u(h + "*INHERENT STRAIN, OP=NEW, RAMP=NO\n" + REQ)
    print(f"OP=NEW empty: |u| {umax(u_empty[1]):.2e} (RAMP=NO {umax(u_empty_jump[1]):.2e}) of {umax(u_empty[0]):.2e}")
    assert umax(u_empty[1]) < 1e-7 * umax(u_empty[0]) and umax(u_empty_jump[1]) < 1e-7 * umax(u_empty[0])
    u_new = bar.u(h + "*INHERENT STRAIN, OP=NEW\n" + row("EBASE", B6) + REQ)
    u_one = bar.u(bar.head() + NL_STEP + "*INHERENT STRAIN\n" + row("EBASE", B6) + REQ)
    print(f"OP=NEW partial vs one step: {rel(u_new[1], u_one[0]):.2e}; vs OP=MOD {rel(u_new[1], u_mod[1]):.2e}")
    assert rel(u_new[1], u_one[0]) < 1e-6 and rel(u_new[1], u_mod[1]) > 1e-3
    # OP=NEW also drops the earlier cards of its own step
    u_new2 = bar.u(h + "*INHERENT STRAIN\n" + row("ETOP", C6) + "*INHERENT STRAIN, OP=NEW\n" + row("EBASE", B6) + REQ)
    assert rel(u_new2[1], u_new[1]) < 1e-12


def test_ramp_yes_and_no():
    """RAMP=NO puts the strain on at the step start: on elements born strain-free in that step it is absorbed into
    the birth offset (no change), while RAMP=YES ramps it on after the birth. On elements already active both reach
    the same end state. Duplicate rows in one step keep the last RAMP=."""
    bar = Bar()
    h = (bar.head() + NL_STEP + "*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nEBASE\n*INHERENT STRAIN\n" + row("ETOP", A6) + REQ
         + NL_STEP + "*MODEL CHANGE, TYPE=ELEMENT, ADD\nEBASE\n")
    u_no = bar.u(h + "*INHERENT STRAIN, RAMP=NO\n" + row("EBASE", B6) + REQ)
    u_yes = bar.u(h + "*INHERENT STRAIN, RAMP=YES\n" + row("EBASE", B6) + REQ)
    print(f"birth: RAMP=NO step change {rel(u_no[1], u_no[0]):.2e}, RAMP=YES {rel(u_yes[1], u_yes[0]):.2e}")
    assert rel(u_no[1], u_no[0]) < 1e-9  # Newton round-off only (seen 3.6e-11)
    assert rel(u_yes[1], u_yes[0]) > 1e-3
    u_ny = bar.u(h + "*INHERENT STRAIN, RAMP=NO\n" + row("EBASE", B6) + "*INHERENT STRAIN\n" + row("EBASE", B6) + REQ)
    u_yn = bar.u(h + "*INHERENT STRAIN\n" + row("EBASE", B6) + "*INHERENT STRAIN, RAMP=NO\n" + row("EBASE", B6) + REQ)
    assert rel(u_ny[1], u_yes[1]) < 1e-12 and rel(u_yn[1], u_no[1]) < 1e-12
    g = bar.head() + NL_STEP + "*INHERENT STRAIN\n" + row("ETOP", A6) + REQ + NL_STEP
    e_no = bar.u(g + "*INHERENT STRAIN, RAMP=NO\n" + row("ETOP", C6) + REQ)
    e_yes = bar.u(g + "*INHERENT STRAIN\n" + row("ETOP", C6) + REQ)
    print(f"active elements: RAMP=NO vs YES end of step {rel(e_no[1], e_yes[1]):.2e}")
    assert rel(e_no[1], e_yes[1]) < 1e-6 and rel(e_yes[1], e_yes[0]) > 1e-3


# --- 4. AM layered build + baseplate cut-off from a FSEIG001 file vs ccx ---------------------------------------------

def am_decks(n_layers=4):
    """The test_am_build geometry as two decks: (a) *EXPANSION + *TEMPERATURE: a uniform T = m on all nodes in the
    step of layer m, alpha_j(T) = eps_j / (T + 1) for T >= j else 0 with ZERO = -1, so eth_j = eps_j once layer j is
    strained (exact at integer T, the only values that single-increment steps evaluate); (b) native: no *EXPANSION,
    no *TEMPERATURE, *INHERENT STRAIN, FILE= (auto step) in the layer steps. Steps: layer 1, then birth + layer
    per layer, then the baseplate cut-off. Returns (deck_exp, deck_native, info of make_am_deck)."""
    nz = am.NB + n_layers
    nodes, elems, nid, meta = am.make_c3d10_block(am.NX, am.NY, nz, am.LX, am.LY, am.H * nz)
    gx, gy = 2 * am.NX + 1, 2 * am.NY + 1
    n_nodes = gx * gy * (2 * nz + 1)
    elsets = {k: [] for k in range(n_layers + 1)}
    for m in meta:
        elsets[0 if m["iz"] < am.NB else m["iz"] - am.NB + 1].append(m["eid"])
    bottom = [nid(i, j, 0) for i in range(gx) for j in range(gy)]
    kz = 2 * am.NB
    na, nb, nc = nid(0, 0, kz), nid(gx - 1, 0, kz), nid(0, gy - 1, kz)
    fseig = tmp_path_of("build.fseig").replace("\\", "/")

    def deck(native):
        out = ["*HEADING\nAM inherent-strain build\n*NODE\n", nodes, "*ELEMENT, TYPE=C3D10\n", elems,
               "*NSET, NSET=NALL\n" + am._ids(range(1, n_nodes + 1)), "*NSET, NSET=NBOT\n" + am._ids(bottom),
               f"*NSET, NSET=NA\n{na}\n*NSET, NSET=NB\n{nb}\n*NSET, NSET=NC\n{nc}\n",
               "*ELSET, ELSET=BASE\n" + am._ids(elsets[0])]
        for k in range(1, n_layers + 1):
            out.append(f"*ELSET, ELSET=L{k}\n" + am._ids(elsets[k]))
        out.append(f"*MATERIAL, NAME=MBASE\n*ELASTIC\n{am.E_MOD:g}, {am.NU:g}\n*SOLID SECTION, ELSET=BASE, MATERIAL=MBASE\n")
        for k in range(1, n_layers + 1):
            out.append(f"*MATERIAL, NAME=ML{k}\n*ELASTIC\n{am.E_MOD:g}, {am.NU:g}\n")
            if not native:
                out.append("*EXPANSION, ZERO=-1.0\n" + "".join(
                    f"{(am.layer_strain(k) / (t + 1) if t >= k else 0.0):.17g}, {t:.1f}\n" for t in range(n_layers + 1)))
            out.append(f"*SOLID SECTION, ELSET=L{k}, MATERIAL=ML{k}\n")
        if not native:
            out.append("*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 0.0\n")
        out.append("*BOUNDARY\nNBOT, 1, 3, 0.0\n")
        st = "*STEP, NLGEOM, INC=100\n*STATIC\n1.0, 1.0, 1e-5, 1.0\n"
        strain = (lambda k: f"*INHERENT STRAIN, FILE={fseig}\n") if native else (lambda k: f"*TEMPERATURE\nNALL, {k:.1f}\n")
        out.append(st + "*MODEL CHANGE, TYPE=ELEMENT, REMOVE\n" + am._ids([f"L{k}" for k in range(2, n_layers + 1)])
                   + strain(1) + am_req)
        for k in range(2, n_layers + 1):
            out.append(st + f"*MODEL CHANGE, TYPE=ELEMENT, ADD\nL{k}\n" + am_req)
            out.append(st + strain(k) + am_req)
        out.append(st + "*MODEL CHANGE, TYPE=ELEMENT, REMOVE\nBASE\n"
                   "*BOUNDARY, OP=NEW\nNA, 1, 3, 0.0\nNB, 2, 3, 0.0\nNC, 3, 3, 0.0\n" + am_req)
        return "".join(out)

    am_req = "*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n"
    # structural step of layer 1 is 1, of layer k >= 2 is 2k - 1; birth steps and the cut-off read nothing
    steps = [[] for _ in range(2 * n_layers)]
    for k in range(1, n_layers + 1):
        e = am.layer_strain(k)
        steps[2 * k - 2] = [(eid, (e, e, e, 0.0, 0.0, 0.0)) for eid in elsets[k]]
    write_fseig(fseig, steps)
    return deck(False), deck(True), am.make_am_deck(n_layers, cutoff=True)[1]


def test_am_build_from_fseig_matches_ccx():
    deck_exp, deck_nat, info = am_decks(4)
    frd = am.run_ccx_ref(deck_exp)
    errs = am.compare_with_ccx(deck_nat, info, frd)
    am._check(errs, "FSEIG001 build")
    # native vs the *EXPANSION run of fastsolve, every step
    _, dn = am.run_fastsolve(deck_nat, "--tol", "1e-8", "--write-u", "@/u.bin", "--write-vm", "@/vm.bin")
    _, de = am.run_fastsolve(deck_exp, "--tol", "1e-8", "--write-u", "@/u.bin", "--write-vm", "@/vm.bin")
    un, ue = am._read_f64(os.path.join(dn, "u.bin")), am._read_f64(os.path.join(de, "u.bin"))
    vn, ve = am._read_f64(os.path.join(dn, "vm.bin")), am._read_f64(os.path.join(de, "vm.bin"))
    assert len(un) == len(ue) and len(vn) == len(ve) and len(un) > 0
    du = max(abs(a - b) for a, b in zip(un, ue)) / max(abs(b) for b in ue)
    dv = max(abs(a - b) for a, b in zip(vn, ve)) / max(abs(b) for b in ve)
    print(f"FSEIG build vs ccx worst u {max(e[0] for e in errs):.1e} vm {max(e[1] for e in errs):.1e}; "
          f"vs *EXPANSION fastsolve u {du:.1e} vm {dv:.1e}")
    assert du < 1e-10 and dv < 1e-10


# --- 5. input errors ------------------------------------------------------------------------------------------------

def run_bad(deck, files=None):
    d = _job_dir("fastsolve-eig-bad-", deck, files)
    r = subprocess.run([EXE, os.path.join(d, "job.inp")], capture_output=True, text=True)
    assert r.returncode != 0, f"fastsolve accepted a bad deck:\n{r.stdout[-2000:]}"
    return r.stdout + r.stderr


def _file(data):
    p = tmp_path_of("bad.fseig")
    with open(p, "wb") as f:
        f.write(data)
    return p


@pytest.fixture(scope="module")
def small():
    bar = Bar()
    good = [[(bar.top[0], A6)], [(bar.base[0], B6)]]
    return bar, good


def _one(bar, card, extra=""):
    return bar.head() + extra + "*STEP\n*STATIC\n" + card + REQ


def test_fseig_file_errors(small):
    bar, good = small
    hdr = b"FSEIG001" + struct.pack("<II", 2, 0)
    tab = struct.pack("<QQ", 0, 1) + struct.pack("<QQ", 1, 1)
    rec = struct.pack("<q6d", bar.top[0], *A6) + struct.pack("<q6d", bar.base[0], *B6)
    card = "*INHERENT STRAIN, FILE=bad.fseig, STEP=1\n"
    cases = [
        (b"FSEIG002" + hdr[8:] + tab + rec, "bad magic"),
        (b"FSEIG001" + struct.pack("<II", 2, 1) + tab + rec, "flags 1"),
        (b"FSEIG001" + struct.pack("<II", 0, 0), "n_steps is 0"),
        (hdr + tab[:20], "truncated step table"),
        (hdr + tab + rec[:-10], "truncated record array"),
        (hdr + struct.pack("<QQ", 0, 1) + struct.pack("<QQ", 1, 2) + rec, "points outside the record array"),
        (hdr + tab + struct.pack("<q6d", 999999, *A6) + rec[56:], "element 999999 does not exist"),
        (hdr + tab + struct.pack("<q6d", bar.top[0], float("nan"), 0, 0, 0, 0, 0) + rec[56:], "non-finite"),
        (b"FSEI", "too short"),
    ]
    for data, msg in cases:
        out = run_bad(_one(bar, card), {"bad.fseig": _file(data)})
        assert msg in out, (msg, out[-600:])
    two = write_fseig(tmp_path_of("two.fseig"), good)
    out = run_bad(_one(bar, "*INHERENT STRAIN, FILE=two.fseig, STEP=3\n"), {"two.fseig": two})
    assert "STEP=3 but the file holds 2 steps" in out, out[-600:]
    auto = (bar.head() + "".join("*STEP\n*STATIC\n*INHERENT STRAIN, FILE=two.fseig\n" + REQ for _ in range(3)))
    out = run_bad(auto, {"two.fseig": two})
    assert "no STEP= and the file holds 2 steps, but this is structural step 3" in out, out[-600:]
    out = run_bad(_one(bar, "*INHERENT STRAIN, FILE=missing.fseig\n"))
    assert "cannot open" in out, out[-600:]


def test_card_errors(small):
    bar, good = small
    two = write_fseig(tmp_path_of("two.fseig"), good)
    cases = [
        (_one(bar, "*INHERENT STRAIN\nNOPE, 1e-3\n"), "element set 'NOPE' does not exist"),
        (_one(bar, "*INHERENT STRAIN\n999999, 1e-3\n"), "element 999999 does not exist"),
        (_one(bar, "*INHERENT STRAIN, FILE=two.fseig\nETOP, 1e-3\n"), "with FILE= takes no data lines"),
        (_one(bar, "*INHERENT STRAIN, STEP=1\nETOP, 1e-3\n"), "STEP= needs FILE="),
        (_one(bar, "*INHERENT STRAIN, FILE=two.fseig, STEP=0\n"), "STEP="),
        (_one(bar, "*INHERENT STRAIN, OP=ADD\nETOP, 1e-3\n"), "OP="),
        (_one(bar, "*INHERENT STRAIN, RAMP=MAYBE\nETOP, 1e-3\n"), "RAMP="),
        (_one(bar, "*INHERENT STRAIN, SCALE=2\nETOP, 1e-3\n"), "SCALE"),
        (_one(bar, "*INHERENT STRAIN\nETOP, 1e-3, 2e-3\n"), "1, 3 or 6 strain values"),
        (_one(bar, "*INHERENT STRAIN\nETOP, 1e-3, abc, 0\n"), "*INHERENT STRAIN"),
        (_one(bar, "*INHERENT STRAIN\nETOP, nan\n"), "*INHERENT STRAIN"),
        (bar.head() + "*INHERENT STRAIN\nETOP, 1e-3\n" + "*STEP\n*STATIC\n" + REQ, "*INHERENT STRAIN outside a *STEP"),
    ]
    for deck, msg in cases:
        out = run_bad(deck, {"two.fseig": two})
        assert msg in out, (msg, out[-600:])


def test_card_rejected_in_heat_transfer_and_perturbation(small):
    bar, _ = small
    head = bar.head(E_PRINT + "*CONDUCTIVITY\n10.0\n")
    ht = (head + "*STEP\n*HEAT TRANSFER, STEADY STATE\n*BOUNDARY\nX0, 11, 11, 20.0\n"
          + "*INHERENT STRAIN\nETOP, 1e-3\n*NODE FILE\nNT\n*END STEP\n")
    out = run_bad(ht)
    assert "*INHERENT STRAIN in a *HEAT TRANSFER step is not handled" in out, out[-600:]
    pt = (bar.head() + "*STEP\n*STATIC\n" + REQ + "*STEP, PERTURBATION\n*STATIC\n*INHERENT STRAIN\nETOP, 1e-3\n" + REQ)
    out = run_bad(pt)
    assert "*INHERENT STRAIN in a perturbation step is not handled" in out, out[-600:]
